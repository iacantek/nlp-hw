"""Homework 3 Experimental Extensions Runner & Unified Statistical Aggregator.

Executes and aggregates all Homework 3 experimental extensions requested by
the peer review and the Homework 2 Revision Plan (W1, W2, W3, Review W3):

1. ``verify`` (W2 Mitigation 1):
   Language-Neutral Verification Prompting on all 150 items (1,200 runs/model)
   for Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (4-bit NF4), plus free
   evaluation of Combined (Verification + Order-Averaged Logit Ensembling).
2. ``majority_k3`` (W3):
   Majority-Vote Conflict Ablation (k=3: 1 EN vs. 2 paraphrased KO across all
   3 English positions x 2 counterbalanced pairs x 2 query languages = 600 runs/model)
   on the deterministic 50-item stratified clean subset (seed=42).
3. ``script_control`` (Review Weakness 3):
   Latin-in-Korean Script Control Ablation across all 50 ENTITY items
   (400 runs/model), substituting Latin-script entities into Korean passages
   to directly test the Hangul script-anchoring hypothesis.
4. ``scale`` (W1 Model Scale & 3B Precision):
   Stratified 30-item clean diagnostic subset (10E/10D/10N, 240 runs/config)
   across Qwen2.5-3B (4-bit & FP16), Llama-3.2-3B (4-bit & FP16), and
   Qwen2.5-14B (4-bit NF4).
5. ``fp16_7b8b`` (W1 Native 16-bit Precision Check on 7B/8B):
   Native FP16 diagnostic on the same 30-item stratified clean subset
   (240 runs/model) for Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct paired
   directly against 4-bit NF4.
6. ``analyze``:
   Re-analyzes the base 4,200 runs with item-level cluster bootstrap (B=10,000),
   GEE cluster-robust logistic regression, audited clean-subset (83 items) metrics,
   Order-Averaged Logit Ensembling (W2 Mitigation 2), and all completed HW3
   extension logs, exporting ``results/experiment_results.json``,
   ``results/hw3_results.json``, and ``docs/tex/tex/00_results_macros.tex``.

Usage on Google Colab (T4 GPU):
    python3 nlp-hw/src/run_hw3_extensions.py --backend hf --suite verify --resume
    python3 nlp-hw/src/run_hw3_extensions.py --backend hf --suite majority_k3 --resume
    python3 nlp-hw/src/run_hw3_extensions.py --backend hf --suite script_control --resume
    python3 nlp-hw/src/run_hw3_extensions.py --backend hf --suite scale --resume
    python3 nlp-hw/src/run_hw3_extensions.py --backend hf --suite fp16_7b8b --resume
    python3 nlp-hw/src/run_hw3_extensions.py --analyze-only --export-latex
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

# Reduce CUDA allocator fragmentation on 16GB T4 GPUs before torch is imported
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Ensure repository root is importable when invoked as a script path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audit import (
    get_clean_item_ids,
    get_stratified_clean_subset,
    get_stratified_clean_subset_w1,
    save_audit_json,
    summarize_audit,
)
from src.dataset import load_conflict_dataset
from src.export_tex import DEFAULT_MACROS_PATH, export_macros_to_file
from src.models import (
    HuggingFaceModelBackend,
    SimulatedModelBackend,
    resolve_model_id,
)
from src.prompts import (
    PromptInstance,
    build_cross_lingual_only_prompts,
    build_majority_k3_prompts,
    build_script_control_prompts,
    build_verification_prompts,
)
from src.run_experiment import (
    append_checkpoints,
    load_checkpoint,
    sample_qualitative_examples,
)
from src.stats import (
    analyze_model_runs,
    evaluate_counterbalanced_subset,
    evaluate_order_averaged_ensemble,
    paired_item_comparison,
)

PRIMARY_MODELS = [
    ("qwen", "Qwen/Qwen2.5-7B-Instruct"),
    ("llama", "meta-llama/Llama-3.1-8B-Instruct"),
]


def collect_environment_versions() -> dict[str, Any]:
    """Record exact installed Python and ML package versions for reproducibility."""
    pkgs = [
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "scipy",
        "numpy",
        "statsmodels",
        "pytest",
    ]
    versions: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    gpu_info: dict[str, Any] = {"cuda_available": False}
    try:
        import torch

        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            gpu_info["device_name"] = torch.cuda.get_device_name(0)
            gpu_info["cuda_version"] = torch.version.cuda
            gpu_info["vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "gpu": gpu_info,
    }


def _safe_filename(model_id: str) -> str:
    return model_id.replace("/", "__")


def _reclaim_cuda_memory(backend_type: str, label: str = "") -> None:
    """Run garbage collection and reclaim CUDA caching-allocator memory."""
    gc.collect()
    gc.collect()
    if backend_type == "hf":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                alloc_mb = torch.cuda.memory_allocated() / (1024**2)
                res_mb = torch.cuda.memory_reserved() / (1024**2)
                if label:
                    print(
                        f"[VRAM] Released {label}: "
                        f"allocated={alloc_mb:.1f} MiB, reserved={res_mb:.1f} MiB"
                    )
        except Exception:
            pass


def _record_timing_entry(timing_path: Path, entry: dict[str, Any]) -> None:
    """Persist per-suite wall-clock timing telemetry into ``timing_log.json``."""
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"runs": [], "by_key": {}}
    if timing_path.exists():
        try:
            with open(timing_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data["runs"] = list(loaded.get("runs", []))
                data["by_key"] = dict(loaded.get("by_key", {}))
        except Exception:
            pass

    key = f"{entry.get('suite', 'unknown')}::{entry.get('model_id')}::{entry.get('quantization')}"
    data["runs"].append(entry)
    data["by_key"][key] = entry
    data["total_load_seconds"] = round(
        sum(float(v.get("load_seconds", 0.0)) for v in data["by_key"].values()), 2
    )
    data["total_inference_seconds"] = round(
        sum(float(v.get("inference_seconds", 0.0)) for v in data["by_key"].values()), 2
    )
    data["total_wall_seconds"] = round(
        sum(float(v.get("total_seconds", 0.0)) for v in data["by_key"].values()), 2
    )
    data["total_wall_minutes"] = round(data["total_wall_seconds"] / 60.0, 2)

    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def execute_prompt_suite(
    model_name: str,
    prompts: list[PromptInstance],
    checkpoint_path: Path,
    backend_type: str = "simulate",
    quantization: str = "4bit",
    max_new_tokens: int = 12,
    batch_size: int = 16,
    seed: int = 42,
    resume: bool = True,
    shared_backend: Any | None = None,
    shared_load_seconds: float = 0.0,
    suite_name: str = "",
    timing_log_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a list of prompts with JSONL checkpointing & return (scored_runs, run_meta)."""
    model_id = resolve_model_id(model_name)
    started_at_utc = datetime.now(timezone.utc).isoformat()
    completed = (
        load_checkpoint(checkpoint_path, expected_backend=backend_type)
        if resume
        else {}
    )
    if checkpoint_path.exists() and (not resume or len(completed) == 0):
        checkpoint_path.unlink()

    pending = [p for p in prompts if p.run_id not in completed]
    # Group pending prompts by category, query language, and prompt length so each
    # batch has homogeneous candidate counts and minimal left-padding overhead.
    pending.sort(
        key=lambda p: (
            p.category,
            p.query_lang,
            len(p.system_prompt) + len(p.user_prompt),
            p.run_id,
        )
    )
    n_total = len(prompts)
    n_pending = len(pending)
    loaded_repo = model_id
    commit_hash: str | None = None
    load_seconds = float(shared_load_seconds)
    inference_seconds = 0.0
    kv_scoring_state: str | None = None

    if not pending:
        load_seconds = 0.0
        print(
            f"[{model_id} | {quantization}] All {n_total}/{n_total} runs already in {checkpoint_path.name}; skipping inference."
        )
        for rec in completed.values():
            if rec.get("loaded_repo"):
                loaded_repo = str(rec["loaded_repo"])
                commit_hash = rec.get("commit_hash")
                break
    else:
        owns_backend = shared_backend is None
        if owns_backend:
            t_load0 = time.time()
            if backend_type == "simulate":
                backend: Any = SimulatedModelBackend(model_name=model_id, seed=seed)
            elif backend_type == "hf":
                backend = HuggingFaceModelBackend(
                    model_name=model_id,
                    quantization=quantization,
                    max_new_tokens=max_new_tokens,
                )
            else:
                raise ValueError(f"Unknown backend_type: {backend_type!r}")
            load_seconds = time.time() - t_load0
        else:
            backend = shared_backend

        loaded_repo = getattr(backend, "loaded_repo", model_id)
        commit_hash = getattr(backend, "commit_hash", None)

        t0 = time.time()
        eff_batch = max(1, int(batch_size))

        try:
            for start_idx in range(0, n_pending, eff_batch):
                batch = pending[start_idx : start_idx + eff_batch]
                if hasattr(backend, "evaluate_batch") and eff_batch > 1:
                    batch_records = backend.evaluate_batch(batch)
                else:
                    batch_records = [backend.evaluate_prompt(p) for p in batch]

                for prompt, rec in zip(batch, batch_records):
                    rec["backend"] = backend_type
                    rec["quantization"] = quantization
                    rec["loaded_repo"] = loaded_repo
                    rec["commit_hash"] = commit_hash
                    completed[prompt.run_id] = rec
                append_checkpoints(checkpoint_path, batch_records)

                newly_done = start_idx + len(batch)
                done_so_far = len(completed)
                if (
                    newly_done // 100 > (newly_done - len(batch)) // 100
                    or done_so_far == n_total
                ):
                    elapsed = time.time() - t0
                    rate = newly_done / max(elapsed, 1e-6)
                    rem_sec = (n_pending - newly_done) / max(rate, 1e-6)
                    print(
                        f"[{model_id} | {quantization} | {checkpoint_path.stem}] "
                        f"{done_so_far}/{n_total} ({elapsed:.1f}s, {rate:.2f} runs/s, ETA {rem_sec/60.0:.1f}m)"
                    )
            inference_seconds = time.time() - t0
            kv_scoring_state = getattr(backend, "_kv_scoring_state", None)
        finally:
            if owns_backend:
                if hasattr(backend, "close"):
                    backend.close()
                backend = None
                _reclaim_cuda_memory(backend_type, label=f"{model_id} ({quantization})")

    finished_at_utc = datetime.now(timezone.utc).isoformat()
    total_seconds = load_seconds + inference_seconds
    runs_per_sec = (n_pending / inference_seconds) if inference_seconds > 0 else 0.0
    if n_pending > 0:
        print(
            f"[TIMING] {suite_name or checkpoint_path.stem} | {model_id} ({quantization}): "
            f"{n_pending}/{n_total} new in {inference_seconds:.1f}s "
            f"({inference_seconds/60.0:.2f}m, {runs_per_sec:.2f} runs/s, load {load_seconds:.1f}s)"
        )

    scored_runs = [completed[p.run_id] for p in prompts]
    meta = {
        "suite": suite_name or checkpoint_path.stem,
        "model_id": model_id,
        "loaded_repo": loaded_repo,
        "commit_hash": commit_hash,
        "quantization": quantization,
        "backend": backend_type,
        "n_runs": len(scored_runs),
        "n_newly_executed": n_pending,
        "reused_backend": shared_backend is not None,
        "kv_scoring_state": kv_scoring_state,
        "load_seconds": round(load_seconds, 2),
        "inference_seconds": round(inference_seconds, 2),
        "total_seconds": round(total_seconds, 2),
        "runs_per_sec": round(runs_per_sec, 3),
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "checkpoint": str(checkpoint_path),
    }
    if timing_log_path is not None and n_pending > 0:
        _record_timing_entry(timing_log_path, meta)
    return scored_runs, meta


def _load_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    recs: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def aggregate_all_results(
    results_dir: Path,
    hw3_dir: Path,
    seed: int = 42,
    n_boot: int = 10000,
    export_latex: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate base 4,200 runs + all completed HW3 extension JSONLs into unified JSON summaries."""
    clean_ids = set(get_clean_item_ids())
    subset_50_ids = set(get_stratified_clean_subset(seed=42))
    subset_30_ids = set(get_stratified_clean_subset_w1(seed=42))
    save_audit_json()

    # 1. Re-analyze base runs with item-level cluster bootstrap, GEE, order-averaged ensemble, and clean_83
    base_runs_by_model: dict[str, list[dict[str, Any]]] = {}
    base_summary: dict[str, Any] = {
        "metadata": {
            "seed": seed,
            "n_boot": n_boot,
            "n_items_all": 150,
            "n_items_clean": len(clean_ids),
            "n_items_stratified_clean_50": len(subset_50_ids),
            "n_items_stratified_clean_30_w1": len(subset_30_ids),
            "audit_summary": summarize_audit(),
        },
        "models": {},
    }

    for _alias, model_id in PRIMARY_MODELS:
        base_path = results_dir / f"runs_{_safe_filename(model_id)}.jsonl"
        runs = _load_jsonl_if_exists(base_path)
        if not runs:
            continue
        base_runs_by_model[model_id] = runs
        analysis = analyze_model_runs(
            runs,
            model_name=model_id,
            clean_item_ids=clean_ids,
            n_boot=n_boot,
            seed=seed,
        )
        analysis["sampled_examples"] = sample_qualitative_examples(runs, seed=seed, k=8)
        base_summary["models"][model_id] = analysis

    # Load optional wall-clock execution timing logs for traceability
    timing_meta: dict[str, Any] = {}
    for t_key, t_file in [
        ("suite_timing", hw3_dir / "timing_log.json"),
        ("notebook_timing", hw3_dir / "notebook_timing.json"),
    ]:
        if t_file.exists():
            try:
                with open(t_file, "r", encoding="utf-8") as tf:
                    timing_meta[t_key] = json.load(tf)
            except Exception:
                pass

    # 2. Aggregate HW3 extensions
    hw3_summary: dict[str, Any] = {
        "metadata": {
            "seed": seed,
            "n_boot": n_boot,
            "clean_83_count": len(clean_ids),
            "stratified_clean_50_ids": sorted(subset_50_ids),
            "stratified_clean_30_ids": sorted(subset_30_ids),
            "w1_diagnostic_n_items": len(subset_30_ids),
            "audit_summary": summarize_audit(),
            **timing_meta,
        },
        "mitigations_w2": {},
        "majority_k3_w3": {},
        "script_control_review_w3": {},
        "precision_and_scale_w1": {},
    }

    # --- W2: Mitigations (Baseline vs. Verification Prompting vs. Order-Averaged Ensemble vs. Combined) ---
    for _alias, model_id in PRIMARY_MODELS:
        base_runs = base_runs_by_model.get(model_id, [])
        if not base_runs:
            continue
        base_xling = [r for r in base_runs if r.get("condition") == "cross_lingual"]
        verify_path = hw3_dir / f"verify_{_safe_filename(model_id)}_4bit.jsonl"
        verify_runs = _load_jsonl_if_exists(verify_path)

        m_entry: dict[str, Any] = {}
        for scope_name, scope_ids in [("all_150", None), ("clean_83", clean_ids)]:
            b_sub = [
                r
                for r in base_xling
                if scope_ids is None or int(r["item_id"]) in scope_ids
            ]
            scope_res: dict[str, Any] = {
                "baseline": {
                    ql: evaluate_counterbalanced_subset(
                        b_sub if ql == "all" else [r for r in b_sub if r["query_lang"] == ql],
                        choice_field="combined_choice",
                        condition_filter=None,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    for ql in ("en", "ko", "all")
                },
                "order_ensemble": evaluate_order_averaged_ensemble(
                    b_sub, condition_filter=None, n_boot=n_boot, seed=seed
                ),
            }

            if verify_runs:
                v_sub = [
                    r
                    for r in verify_runs
                    if scope_ids is None or int(r["item_id"]) in scope_ids
                ]
                v_by_ql: dict[str, Any] = {}
                for ql in ("en", "ko", "all"):
                    v_q = v_sub if ql == "all" else [r for r in v_sub if r["query_lang"] == ql]
                    b_q = b_sub if ql == "all" else [r for r in b_sub if r["query_lang"] == ql]
                    v_metrics = evaluate_counterbalanced_subset(
                        v_q,
                        choice_field="combined_choice",
                        condition_filter=None,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    v_delta = paired_item_comparison(
                        runs_baseline=b_q,
                        runs_treatment=v_q,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    v_by_ql[ql] = {**v_metrics, "vs_baseline": v_delta}
                scope_res["verify_prompting"] = v_by_ql

                # Combined: Order-Averaged Logit Ensemble over Verification Prompting runs
                comb_ens = evaluate_order_averaged_ensemble(
                    v_sub, condition_filter=None, n_boot=n_boot, seed=seed
                )
                # Also compute paired delta of combined against original baseline!
                from src.stats import build_order_averaged_runs

                v_ens_runs = build_order_averaged_runs(v_sub, condition_filter=None)
                for ql in ("en", "ko", "all"):
                    ve_q = v_ens_runs if ql == "all" else [r for r in v_ens_runs if r["query_lang"] == ql]
                    b_q = b_sub if ql == "all" else [r for r in b_sub if r["query_lang"] == ql]
                    comb_ens[ql]["vs_original_baseline"] = paired_item_comparison(
                        runs_baseline=b_q,
                        runs_treatment=ve_q,
                        n_boot=n_boot,
                        seed=seed,
                    )
                scope_res["verify_plus_ensemble"] = comb_ens

            m_entry[scope_name] = scope_res
        hw3_summary["mitigations_w2"][model_id] = m_entry

    # --- W3: Majority-Vote Conflict Ablation (k=3: 1 EN vs 2 paraphrased KO on CLEAN_SUBSET_50) ---
    for _alias, model_id in PRIMARY_MODELS:
        k3_path = hw3_dir / f"majority_k3_{_safe_filename(model_id)}_4bit.jsonl"
        k3_runs = _load_jsonl_if_exists(k3_path)
        if not k3_runs:
            continue
        base_50 = [
            r
            for r in base_runs_by_model.get(model_id, [])
            if r.get("condition") == "cross_lingual" and int(r["item_id"]) in subset_50_ids
        ]
        k3_entry: dict[str, Any] = {
            "k2_baseline_on_50": {
                ql: evaluate_counterbalanced_subset(
                    base_50 if ql == "all" else [r for r in base_50 if r["query_lang"] == ql],
                    choice_field="combined_choice",
                    condition_filter=None,
                    n_boot=n_boot,
                    seed=seed,
                )
                for ql in ("en", "ko", "all")
            },
            "k3_majority": {},
            "k3_by_en_position": {},
        }
        for ql in ("en", "ko", "all"):
            k3_q = k3_runs if ql == "all" else [r for r in k3_runs if r["query_lang"] == ql]
            b_q = base_50 if ql == "all" else [r for r in base_50 if r["query_lang"] == ql]
            m = evaluate_counterbalanced_subset(
                k3_q,
                choice_field="combined_choice",
                condition_filter=None,
                n_boot=n_boot,
                seed=seed,
            )
            delta = paired_item_comparison(
                runs_baseline=b_q,
                runs_treatment=k3_q,
                n_boot=n_boot,
                seed=seed,
            )
            k3_entry["k3_majority"][ql] = {**m, "vs_k2": delta}

        for pos in ("en_pos1", "en_pos2", "en_pos3"):
            p_sub = [r for r in k3_runs if r.get("doc_order") == pos]
            k3_entry["k3_by_en_position"][pos] = evaluate_counterbalanced_subset(
                p_sub,
                choice_field="combined_choice",
                condition_filter=None,
                n_boot=n_boot,
                seed=seed,
            )
        hw3_summary["majority_k3_w3"][model_id] = k3_entry

    # --- Review W3: Latin-in-Korean Script Control Ablation (50 ENTITY items & 33 clean ENTITY items) ---
    for _alias, model_id in PRIMARY_MODELS:
        sc_path = hw3_dir / f"script_control_{_safe_filename(model_id)}_4bit.jsonl"
        sc_runs = _load_jsonl_if_exists(sc_path)
        if not sc_runs:
            continue
        base_ent = [
            r
            for r in base_runs_by_model.get(model_id, [])
            if r.get("condition") == "cross_lingual" and r.get("category") == "entity"
        ]
        sc_entry: dict[str, Any] = {}
        for scope_name, scope_ids in [("all_50_entity", None), ("clean_33_entity", clean_ids)]:
            b_sub = [r for r in base_ent if scope_ids is None or int(r["item_id"]) in scope_ids]
            t_sub = [r for r in sc_runs if scope_ids is None or int(r["item_id"]) in scope_ids]
            scope_out: dict[str, Any] = {}
            for ql in ("en", "ko", "all"):
                bq = b_sub if ql == "all" else [r for r in b_sub if r["query_lang"] == ql]
                tq = t_sub if ql == "all" else [r for r in t_sub if r["query_lang"] == ql]
                scope_out[ql] = {
                    "hangul_in_ko": evaluate_counterbalanced_subset(
                        bq, choice_field="combined_choice", condition_filter=None, n_boot=n_boot, seed=seed
                    ),
                    "latin_in_ko": evaluate_counterbalanced_subset(
                        tq, choice_field="combined_choice", condition_filter=None, n_boot=n_boot, seed=seed
                    ),
                    "latin_vs_hangul": paired_item_comparison(
                        runs_baseline=bq, runs_treatment=tq, n_boot=n_boot, seed=seed
                    ),
                }
            sc_entry[scope_name] = scope_out
        hw3_summary["script_control_review_w3"][model_id] = sc_entry

    # --- W1: Precision (4-bit vs FP16) & Model Scale (3B, 7B/8B, 14B) on CLEAN_SUBSET_30 ---
    w1_configs = [
        ("qwen3b_4bit", "Qwen/Qwen2.5-3B-Instruct", "4bit", hw3_dir / "scale_Qwen__Qwen2.5-3B-Instruct_4bit.jsonl"),
        ("qwen3b_fp16", "Qwen/Qwen2.5-3B-Instruct", "fp16", hw3_dir / "scale_Qwen__Qwen2.5-3B-Instruct_fp16.jsonl"),
        ("qwen7b_4bit", "Qwen/Qwen2.5-7B-Instruct", "4bit", None),  # from base runs filtered to 30
        ("qwen7b_fp16", "Qwen/Qwen2.5-7B-Instruct", "fp16", hw3_dir / "fp16_Qwen__Qwen2.5-7B-Instruct_fp16.jsonl"),
        ("qwen14b_4bit", "Qwen/Qwen2.5-14B-Instruct", "4bit", hw3_dir / "scale_Qwen__Qwen2.5-14B-Instruct_4bit.jsonl"),
        ("llama3b_4bit", "meta-llama/Llama-3.2-3B-Instruct", "4bit", hw3_dir / "scale_meta-llama__Llama-3.2-3B-Instruct_4bit.jsonl"),
        ("llama3b_fp16", "meta-llama/Llama-3.2-3B-Instruct", "fp16", hw3_dir / "scale_meta-llama__Llama-3.2-3B-Instruct_fp16.jsonl"),
        ("llama8b_4bit", "meta-llama/Llama-3.1-8B-Instruct", "4bit", None),  # from base runs filtered to 30
        ("llama8b_fp16", "meta-llama/Llama-3.1-8B-Instruct", "fp16", hw3_dir / "fp16_meta-llama__Llama-3.1-8B-Instruct_fp16.jsonl"),
    ]
    w1_runs_map: dict[str, list[dict[str, Any]]] = {}
    w1_results: dict[str, Any] = {
        "n_items": len(subset_30_ids),
        "configs": {},
        "paired_comparisons": {},
    }

    for cfg_key, model_id, quant, path in w1_configs:
        if path is None:
            runs = [
                r
                for r in base_runs_by_model.get(model_id, [])
                if r.get("condition") == "cross_lingual" and int(r["item_id"]) in subset_30_ids
            ]
        else:
            runs = [
                r
                for r in _load_jsonl_if_exists(path)
                if int(r["item_id"]) in subset_30_ids
            ]
        if not runs:
            continue
        w1_runs_map[cfg_key] = runs
        loaded_repo = next((r.get("loaded_repo") for r in runs if r.get("loaded_repo")), model_id)
        commit_hash = next((r.get("commit_hash") for r in runs if r.get("commit_hash")), None)
        w1_results["configs"][cfg_key] = {
            "model_id": model_id,
            "loaded_repo": loaded_repo,
            "commit_hash": commit_hash,
            "quantization": quant,
            "by_query_lang": {
                ql: evaluate_counterbalanced_subset(
                    runs if ql == "all" else [r for r in runs if r["query_lang"] == ql],
                    choice_field="combined_choice",
                    condition_filter=None,
                    n_boot=n_boot,
                    seed=seed,
                )
                for ql in ("en", "ko", "all")
            },
        }

    paired_specs = [
        ("qwen7b_fp16_vs_4bit", "qwen7b_4bit", "qwen7b_fp16"),
        ("llama8b_fp16_vs_4bit", "llama8b_4bit", "llama8b_fp16"),
        ("qwen3b_fp16_vs_4bit", "qwen3b_4bit", "qwen3b_fp16"),
        ("llama3b_fp16_vs_4bit", "llama3b_4bit", "llama3b_fp16"),
        ("qwen3b_vs_7b_4bit", "qwen7b_4bit", "qwen3b_4bit"),
        ("qwen14b_vs_7b_4bit", "qwen7b_4bit", "qwen14b_4bit"),
        ("llama3b_vs_8b_4bit", "llama8b_4bit", "llama3b_4bit"),
    ]
    for comp_name, base_k, treat_k in paired_specs:
        if base_k in w1_runs_map and treat_k in w1_runs_map:
            w1_results["paired_comparisons"][comp_name] = paired_item_comparison(
                runs_baseline=w1_runs_map[base_k],
                runs_treatment=w1_runs_map[treat_k],
                n_boot=n_boot,
                seed=seed,
            )

    hw3_summary["precision_and_scale_w1"] = w1_results

    # Save summaries
    results_dir.mkdir(parents=True, exist_ok=True)
    base_json_path = results_dir / "experiment_results.json"
    hw3_json_path = results_dir / "hw3_results.json"
    with open(base_json_path, "w", encoding="utf-8") as f:
        json.dump(base_summary, f, ensure_ascii=False, indent=2)
    with open(hw3_json_path, "w", encoding="utf-8") as f:
        json.dump(hw3_summary, f, ensure_ascii=False, indent=2)

    if export_latex:
        macro_path = export_macros_to_file(
            base_json_path,
            DEFAULT_MACROS_PATH,
            hw3_results_path=hw3_json_path,
        )
        print(f"Exported unified HW3 LaTeX macros to {macro_path}")

    return base_summary, hw3_summary


def run_hw3_suite(
    suites: list[str],
    models_filter: list[str] | None = None,
    backend: str = "simulate",
    max_new_tokens: int = 12,
    batch_size: int = 16,
    seed: int = 42,
    results_dir: Path | str = "results",
    resume: bool = True,
    export_latex: bool = False,
    analyze_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run selected HW3 experiment suites and aggregate all results."""
    random.seed(seed)
    res_dir = Path(results_dir)
    hw3_dir = res_dir / "hw3"
    hw3_dir.mkdir(parents=True, exist_ok=True)

    # Record runtime package & GPU environment (preserve GPU telemetry on --analyze-only)
    env_path = hw3_dir / "env_versions.json"
    if not analyze_only or not env_path.exists():
        env_info = collect_environment_versions()
        with open(env_path, "w", encoding="utf-8") as f:
            json.dump(env_info, f, indent=2)

    allowed_models: set[str] | None = (
        {resolve_model_id(m) for m in models_filter} if models_filter else None
    )

    timing_log_path = hw3_dir / "timing_log.json"

    if not analyze_only:
        all_examples = load_conflict_dataset()
        ex_by_id = {ex.id: ex for ex in all_examples}
        subset_50_ids = get_stratified_clean_subset(seed=42)
        subset_30_ids = get_stratified_clean_subset_w1(seed=42)
        examples_50 = [ex_by_id[i] for i in subset_50_ids]
        examples_30 = [ex_by_id[i] for i in subset_30_ids]
        examples_entity = [ex for ex in all_examples if ex.category == "entity"]

        expanded = (
            ["verify", "majority_k3", "script_control", "scale", "fp16_7b8b"]
            if "all" in suites
            else suites
        )

        # Build prompt lists once
        verify_prompts = (
            build_verification_prompts(all_examples) if "verify" in expanded else []
        )
        k3_prompts = (
            build_majority_k3_prompts(examples_50) if "majority_k3" in expanded else []
        )
        sc_prompts = (
            build_script_control_prompts(examples_entity)
            if "script_control" in expanded
            else []
        )
        w1_prompts = (
            build_cross_lingual_only_prompts(examples_30)
            if ("scale" in expanded or "fp16_7b8b" in expanded)
            else []
        )

        # Plan jobs grouped by (model_id, quantization) so each loaded checkpoint is
        # reused across verify / majority_k3 / script_control without redundant reloads.
        grouped_jobs: OrderedDict[
            tuple[str, str], list[tuple[str, int, list[PromptInstance], Path]]
        ] = OrderedDict()

        def _add_job(
            s_name: str,
            m_id: str,
            quant: str,
            bs: int,
            p_list: list[PromptInstance],
            ckpt: Path,
        ) -> None:
            if allowed_models and m_id not in allowed_models:
                return
            grouped_jobs.setdefault((m_id, quant), []).append((s_name, bs, p_list, ckpt))

        # Primary 7B/8B models: group 4-bit suites together, followed immediately by FP16
        for _alias, model_id in PRIMARY_MODELS:
            if "verify" in expanded:
                _add_job(
                    "verify",
                    model_id,
                    "4bit",
                    batch_size,
                    verify_prompts,
                    hw3_dir / f"verify_{_safe_filename(model_id)}_4bit.jsonl",
                )
            if "majority_k3" in expanded:
                _add_job(
                    "majority_k3",
                    model_id,
                    "4bit",
                    batch_size,
                    k3_prompts,
                    hw3_dir / f"majority_k3_{_safe_filename(model_id)}_4bit.jsonl",
                )
            if "script_control" in expanded:
                _add_job(
                    "script_control",
                    model_id,
                    "4bit",
                    batch_size,
                    sc_prompts,
                    hw3_dir / f"script_control_{_safe_filename(model_id)}_4bit.jsonl",
                )
            if "fp16_7b8b" in expanded:
                _add_job(
                    "fp16_7b8b",
                    model_id,
                    "fp16",
                    min(4, batch_size),
                    w1_prompts,
                    hw3_dir / f"fp16_{_safe_filename(model_id)}_fp16.jsonl",
                )

        # W1 Scale & 3B precision jobs (30-item stratified clean diagnostic subset)
        if "scale" in expanded:
            scale_jobs = [
                ("Qwen/Qwen2.5-3B-Instruct", "4bit", batch_size),
                ("Qwen/Qwen2.5-3B-Instruct", "fp16", batch_size),
                ("meta-llama/Llama-3.2-3B-Instruct", "4bit", batch_size),
                ("meta-llama/Llama-3.2-3B-Instruct", "fp16", batch_size),
                ("Qwen/Qwen2.5-14B-Instruct", "4bit", min(8, batch_size)),
            ]
            for model_id, quant, bs in scale_jobs:
                _add_job(
                    "scale",
                    model_id,
                    quant,
                    bs,
                    w1_prompts,
                    hw3_dir / f"scale_{_safe_filename(model_id)}_{quant}.jsonl",
                )

        # Execute each (model_id, quantization) group with a single shared model load
        for (model_id, quant), jobs in grouped_jobs.items():
            has_pending = False
            for _s_name, _bs, job_prompts, job_ckpt in jobs:
                existing = (
                    load_checkpoint(job_ckpt, expected_backend=backend)
                    if resume
                    else {}
                )
                if any(p.run_id not in existing for p in job_prompts):
                    has_pending = True
                    break

            shared_backend: Any | None = None
            group_load_sec = 0.0
            if has_pending:
                t_load0 = time.time()
                if backend == "simulate":
                    shared_backend = SimulatedModelBackend(model_name=model_id, seed=seed)
                elif backend == "hf":
                    shared_backend = HuggingFaceModelBackend(
                        model_name=model_id,
                        quantization=quant,
                        max_new_tokens=max_new_tokens,
                    )
                else:
                    raise ValueError(f"Unknown backend: {backend!r}")
                group_load_sec = time.time() - t_load0
                if len(jobs) > 1:
                    suite_names = ", ".join(j[0] for j in jobs)
                    print(
                        f"[SharedLoad] Loaded {model_id} ({quant}) once in {group_load_sec:.1f}s "
                        f"for suites: {suite_names}"
                    )

            try:
                load_sec_to_attribute = group_load_sec
                for s_name, bs, job_prompts, job_ckpt in jobs:
                    _runs, run_meta = execute_prompt_suite(
                        model_name=model_id,
                        prompts=job_prompts,
                        checkpoint_path=job_ckpt,
                        backend_type=backend,
                        quantization=quant,
                        max_new_tokens=max_new_tokens,
                        batch_size=bs,
                        seed=seed,
                        resume=resume,
                        shared_backend=shared_backend,
                        shared_load_seconds=load_sec_to_attribute,
                        suite_name=s_name,
                        timing_log_path=timing_log_path,
                    )
                    if run_meta.get("n_newly_executed", 0) > 0:
                        load_sec_to_attribute = 0.0
            finally:
                if shared_backend is not None:
                    if hasattr(shared_backend, "close"):
                        shared_backend.close()
                    shared_backend = None
                    _reclaim_cuda_memory(backend, label=f"{model_id} ({quant})")

    return aggregate_all_results(
        results_dir=res_dir,
        hw3_dir=hw3_dir,
        seed=seed,
        n_boot=10000,
        export_latex=export_latex,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and aggregate Homework 3 experimental extensions."
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        choices=["verify", "majority_k3", "script_control", "scale", "fp16_7b8b", "all"],
        default=["all"],
        help="Extension suite(s) to execute.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model filter (e.g. 'qwen', 'llama', 'qwen3b', 'llama3b', 'qwen14b').",
    )
    parser.add_argument(
        "--backend",
        choices=["simulate", "hf"],
        default="simulate",
        help="Inference backend ('hf' on Colab T4 GPU, 'simulate' for local dry-run).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=12,
        help="Max new tokens per greedy decode (default: 12).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for 4-bit / 3B runs (14B 4-bit auto-caps at 8; 7B/8B FP16 auto-caps at 4).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--export-latex", action="store_true")
    args = parser.parse_args()

    run_hw3_suite(
        suites=args.suite,
        models_filter=args.models,
        backend=args.backend,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        results_dir=args.output_dir,
        resume=args.resume,
        export_latex=args.export_latex,
        analyze_only=args.analyze_only,
    )


if __name__ == "__main__":
    main()
