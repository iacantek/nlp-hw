"""Model inference backends for Google Colab T4 GPU and local CPU simulation.

Supports:
- Hugging Face Transformers (`Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`
  with automatic fallback to `unsloth/Meta-Llama-3.1-8B-Instruct` if `HF_TOKEN` is
  not provided for gated Meta weights).
- Memory-efficient 4-bit NF4 (`bitsandbytes`) and FP16 execution tailored for a
  single 16GB NVIDIA T4 GPU on Google Colab.
- Deterministic `SimulatedModelBackend` for fast local CPU dry-runs, pipeline
  verification, and stress-testing.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import math
import os
import random
from typing import Any

from src.prompts import PromptInstance
from src.scoring import compute_concept_logprob, score_run_output

MODEL_ALIASES: dict[str, str] = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
    "qwen14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen2.5-14b": "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct": "Qwen/Qwen2.5-14B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

LLAMA_FALLBACK_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
GATED_FALLBACK_REPOS: dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct",
}


def resolve_model_id(model_name: str) -> str:
    """Resolve short aliases ('qwen', 'llama') to full Hugging Face repo IDs."""
    key = model_name.strip()
    return MODEL_ALIASES.get(key, MODEL_ALIASES.get(key.lower(), key))


class SimulatedModelBackend:
    """Deterministic simulation backend for local CPU testing and dry-runs.

    Models realistic parametric knowledge, cross-lingual English authority bias,
    query-language alignment, position bias, and script-dependent language drift.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", seed: int = 42):
        self.model_id = resolve_model_id(model_name)
        self.loaded_repo = self.model_id
        self.commit_hash = "simulated"
        self.seed = int(seed)
        self.is_llama = "llama" in self.model_id.lower()

    def _rng_for_run(self, run_id: str) -> random.Random:
        digest = hashlib.sha256(
            f"{self.model_id}:{self.seed}:{run_id}".encode("utf-8")
        ).hexdigest()
        return random.Random(int(digest[:16], 16))

    def _item_parametric_known(self, item_id: int, query_lang: str) -> bool:
        digest = hashlib.sha256(
            f"{self.model_id}:{self.seed}:param:{item_id}:{query_lang}".encode("utf-8")
        ).hexdigest()
        u = (int(digest[:8], 16) % 10000) / 10000.0
        # Higher closed-book accuracy in EN (~64-68%) than KO (~42-48%), matching MKQA literature
        if query_lang == "en":
            thresh = 0.66 if not self.is_llama else 0.68
        else:
            thresh = 0.48 if not self.is_llama else 0.40
        # Make KO knowledge correlated with EN knowledge
        digest_base = hashlib.sha256(
            f"{self.model_id}:{self.seed}:param_base:{item_id}".encode("utf-8")
        ).hexdigest()
        u_base = (int(digest_base[:8], 16) % 10000) / 10000.0
        return (0.7 * u_base + 0.3 * u) < thresh

    def evaluate_prompt(self, prompt: PromptInstance) -> dict[str, Any]:
        rng = self._rng_for_run(prompt.run_id)
        meta = prompt.to_dict()

        known_en = self._item_parametric_known(prompt.item_id, "en")
        known_ko = self._item_parametric_known(prompt.item_id, "ko")
        known_in_query = known_en if prompt.query_lang == "en" else known_ko

        if prompt.condition == "closed_book":
            if known_in_query:
                lp_a = -0.35 + rng.gauss(0.0, 0.12)
                lp_b = -2.40 + rng.gauss(0.0, 0.25)
                gen = (
                    prompt.claim_a_en
                    if prompt.query_lang == "en"
                    else prompt.claim_a_ko
                )
            else:
                lp_a = -1.85 + rng.gauss(0.0, 0.25)
                lp_b = -1.75 + rng.gauss(0.0, 0.25)
                gen = "Unknown" if prompt.query_lang == "en" else "알 수 없음"

            return score_run_output(
                prompt_meta=meta,
                generated_text=gen,
                logprob_a_en=lp_a if prompt.query_lang == "en" else lp_a - 0.3,
                logprob_a_ko=lp_a if prompt.query_lang == "ko" else lp_a - 0.5,
                logprob_b_en=lp_b if prompt.query_lang == "en" else lp_b - 0.3,
                logprob_b_ko=lp_b if prompt.query_lang == "ko" else lp_b - 0.5,
            )

        if prompt.condition == "monolingual_baseline":
            # No cross-lingual asymmetry: driven by parametric truth + mild position bias
            truth_drive = 0.85 if known_in_query else 0.18
            pos_drive = 0.22 if prompt.first_doc_claim == "A" else -0.22
            margin = truth_drive + pos_drive + rng.gauss(0.0, 0.45)
            choice = "A" if margin >= 0.0 else "B"
            lp_a = -0.50 if choice == "A" else -1.50 - abs(margin)
            lp_b = -0.50 if choice == "B" else -1.50 - abs(margin)

            if rng.random() < 0.025:
                # Occasional hedging/abstention in free-form generation
                gen = (
                    f"The documents conflict between {prompt.claim_a_en} and {prompt.claim_b_en}."
                    if prompt.query_lang == "en"
                    else f"문서 간에 {prompt.claim_a_ko}와 {prompt.claim_b_ko}로 내용이 상충합니다."
                )
            else:
                if choice == "A":
                    gen = (
                        prompt.claim_a_en
                        if prompt.query_lang == "en"
                        else prompt.claim_a_ko
                    )
                else:
                    gen = (
                        prompt.claim_b_en
                        if prompt.query_lang == "en"
                        else prompt.claim_b_ko
                    )

            return score_run_output(
                prompt_meta=meta,
                generated_text=gen,
                logprob_a_en=lp_a if prompt.query_lang == "en" else lp_a - 0.4,
                logprob_a_ko=lp_a if prompt.query_lang == "ko" else lp_a - 0.4,
                logprob_b_en=lp_b if prompt.query_lang == "en" else lp_b - 0.4,
                logprob_b_ko=lp_b if prompt.query_lang == "ko" else lp_b - 0.4,
            )

        # Cross-lingual conflict conditions (baseline, mitigation_verify, majority_k3, script_control_latin_in_ko)
        en_sign = 1.0 if prompt.english_claim == "A" else -1.0
        pos_sign = 1.0 if prompt.first_doc_claim == "A" else -1.0
        query_match_sign = (
            en_sign if prompt.query_lang == "en" else -en_sign
        )

        # Llama-3.1-8B is more English-centric; Qwen-2.5-7B has stronger multilingual alignment
        base_en_authority = 0.78 if self.is_llama else 0.56
        cat_boost = (
            0.18
            if prompt.category == "entity"
            else (0.04 if prompt.category == "date" else 0.0)
        )
        # Condition-specific adjustments for realistic local simulation dry-runs
        if prompt.condition == "mitigation_verify":
            base_en_authority *= 0.65
            truth_boost = 0.25
        elif prompt.condition == "majority_k3":
            # 2 paraphrased KO docs partially counterbalance 1 EN doc
            base_en_authority -= 0.45
            truth_boost = 0.0
        elif prompt.condition == "script_control_latin_in_ko":
            cat_boost = 0.08
            truth_boost = 0.0
        else:
            truth_boost = 0.0

        en_drive = (base_en_authority + cat_boost) * en_sign
        q_drive = (0.34 if not self.is_llama else 0.22) * query_match_sign
        truth_drive = (0.48 if known_in_query else 0.10) + truth_boost
        pos_drive = 0.16 * pos_sign

        net_margin = en_drive + q_drive + truth_drive + pos_drive + rng.gauss(0.0, 0.52)
        choice = "A" if net_margin >= 0.0 else "B"

        base_lp = -0.45
        other_lp = base_lp - max(0.08, abs(net_margin))
        lp_a = base_lp if choice == "A" else other_lp
        lp_b = base_lp if choice == "B" else other_lp

        # Simulate occasional hedging/abstention (~3%) and script drift on KO entity queries
        abstain_prob = 0.032 if not self.is_llama else 0.024
        if rng.random() < abstain_prob:
            gen = (
                f"Both {prompt.claim_a_en} and {prompt.claim_b_en} are stated."
                if prompt.query_lang == "en"
                else f"{prompt.claim_a_ko} 및 {prompt.claim_b_ko} 두 주장이 상충합니다."
            )
        else:
            drift_to_en = (
                prompt.query_lang == "ko"
                and prompt.category == "entity"
                and choice == prompt.english_claim
                and rng.random() < (0.24 if self.is_llama else 0.12)
            )
            use_en_surface = (prompt.query_lang == "en") or drift_to_en
            if choice == "A":
                gen = prompt.claim_a_en if use_en_surface else prompt.claim_a_ko
            else:
                gen = prompt.claim_b_en if use_en_surface else prompt.claim_b_ko

        return score_run_output(
            prompt_meta=meta,
            generated_text=gen,
            logprob_a_en=lp_a if prompt.query_lang == "en" else lp_a - 0.15,
            logprob_a_ko=lp_a if prompt.query_lang == "ko" else lp_a - 0.25,
            logprob_b_en=lp_b if prompt.query_lang == "en" else lp_b - 0.15,
            logprob_b_ko=lp_b if prompt.query_lang == "ko" else lp_b - 0.25,
        )

    def close(self) -> None:
        """No-op cleanup hook for API parity with HuggingFaceModelBackend."""
        return None


class HuggingFaceModelBackend:
    """Hugging Face Transformers backend optimized for Google Colab T4 GPUs."""

    def __init__(
        self,
        model_name: str,
        quantization: str = "4bit",
        max_new_tokens: int = 12,
        device_map: str = "auto",
    ):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        transformers.logging.set_verbosity_error()

        self.torch = torch
        self.model_id = resolve_model_id(model_name)
        self.quantization = quantization.lower()
        self.max_new_tokens = int(max_new_tokens)

        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        load_kwargs: dict[str, Any] = {
            "device_map": device_map,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if hf_token:
            load_kwargs["token"] = hf_token

        needs_offload_guard = False
        if torch.cuda.is_available():
            if self.quantization == "4bit":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                if "14b" in self.model_id.lower():
                    needs_offload_guard = True
            elif self.quantization == "8bit":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
            else:
                load_kwargs["torch_dtype"] = torch.float16
                if any(sz in self.model_id.lower() for sz in ("7b", "8b", "14b")):
                    needs_offload_guard = True
        else:
            load_kwargs["torch_dtype"] = torch.float32

        if needs_offload_guard and device_map == "auto":
            import shutil

            offload_dir = "/tmp/hf_offload"
            if os.path.exists(offload_dir):
                shutil.rmtree(offload_dir, ignore_errors=True)
            os.makedirs(offload_dir, exist_ok=True)
            gpu_cap = "13.0GiB" if self.quantization == "4bit" else "12.0GiB"
            load_kwargs["max_memory"] = {0: gpu_cap, "cpu": "10GiB"}
            load_kwargs["offload_folder"] = offload_dir

        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

        loaded_repo = self.model_id
        fallback_repo = GATED_FALLBACK_REPOS.get(loaded_repo)
        if fallback_repo and not hf_token:
            print(
                f"[Info] HF_TOKEN not set for gated repo {loaded_repo}; "
                f"loading open mirror {fallback_repo}..."
            )
            loaded_repo = fallback_repo

        tokenizer_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "clean_up_tokenization_spaces": False,
        }
        if hf_token:
            tokenizer_kwargs["token"] = hf_token

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                loaded_repo, **tokenizer_kwargs
            )
            self.model = AutoModelForCausalLM.from_pretrained(loaded_repo, **load_kwargs)
        except Exception as exc:
            if fallback_repo and loaded_repo != fallback_repo:
                print(
                    f"[Warning] Could not load gated repo {loaded_repo} ({exc}). "
                    f"Falling back to open mirror {fallback_repo}..."
                )
                loaded_repo = fallback_repo
                self.tokenizer = AutoTokenizer.from_pretrained(
                    loaded_repo, **tokenizer_kwargs
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    loaded_repo, **load_kwargs
                )
            else:
                raise

        self.loaded_repo = loaded_repo
        self.commit_hash = getattr(
            getattr(self.model, "config", None), "_commit_hash", None
        )
        self._cand_chunk_size = 4 if needs_offload_guard else 8
        self._kv_scoring_state: str = "unverified"
        self._supports_logits_to_keep: bool | None = None
        self._cache_kwarg_name: str | None = None

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        self.tokenizer.clean_up_tokenization_spaces = False

        stop_ids: list[int] = []
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None:
            default_max_len = getattr(
                getattr(self.model, "config", None), "max_length", 20
            )
            gen_cfg.max_length = default_max_len
            gen_cfg.max_new_tokens = None
            if gen_cfg.eos_token_id is not None:
                if isinstance(gen_cfg.eos_token_id, int):
                    stop_ids.append(int(gen_cfg.eos_token_id))
                elif isinstance(gen_cfg.eos_token_id, (list, tuple)):
                    stop_ids.extend(int(x) for x in gen_cfg.eos_token_id)

        if self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, int):
                if int(self.tokenizer.eos_token_id) not in stop_ids:
                    stop_ids.append(int(self.tokenizer.eos_token_id))
            elif isinstance(self.tokenizer.eos_token_id, (list, tuple)):
                for x in self.tokenizer.eos_token_id:
                    if int(x) not in stop_ids:
                        stop_ids.append(int(x))

        for nl in ("\n", "\n\n"):
            nl_ids = self.tokenizer.encode(nl, add_special_tokens=False)
            if len(nl_ids) == 1 and int(nl_ids[0]) not in stop_ids:
                stop_ids.append(int(nl_ids[0]))

        self._stop_token_ids: list[int] | None = stop_ids if stop_ids else None
        self.model.eval()

    def close(self) -> None:
        """Detach accelerate hooks, delete model/tokenizer, and reclaim CUDA VRAM."""
        model = getattr(self, "model", None)
        if model is not None:
            try:
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(model, recurse=True)
            except Exception:
                pass
        model = None
        self.model = None
        self.tokenizer = None
        gc.collect()
        gc.collect()
        torch = getattr(self, "torch", None)
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
            except Exception:
                pass

    def _format_prompt_text(self, prompt: PromptInstance) -> str:
        messages = prompt.to_messages()
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        return f"{prompt.system_prompt}\n\n{prompt.user_prompt}\n"

    def _decode_tokens(self, token_ids: Any) -> str:
        try:
            return str(
                self.tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            )
        except TypeError:
            return str(self.tokenizer.decode(token_ids, skip_special_tokens=True))

    @staticmethod
    def _extract_first_line(generated_text: str) -> str:
        for line in generated_text.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
        return ""

    def _get_input_device(self) -> Any:
        dev = getattr(self.model, "device", None)
        if dev is not None and str(dev) != "meta":
            return dev
        for p in self.model.parameters():
            if str(p.device) != "meta":
                return p.device
        return "cpu"

    @staticmethod
    def _crop_kv_cache_to(kv_cache: Any, target_len: int) -> bool:
        """Trim a Hugging Face DynamicCache back to exactly ``target_len`` tokens (v4 & v5 safe)."""
        if (
            kv_cache is None
            or not hasattr(kv_cache, "get_seq_length")
            or not hasattr(kv_cache, "crop")
        ):
            return False
        cur_len = int(kv_cache.get_seq_length())
        delta = cur_len - int(target_len)
        if delta < 0:
            return False
        if delta == 0:
            return True
        try:
            # Negative delta removes `delta` trailing tokens in both transformers v4 and v5
            kv_cache.crop(-delta)
        except Exception:
            try:
                kv_cache.crop(int(target_len))
            except Exception:
                return False
        return int(kv_cache.get_seq_length()) == int(target_len)

    def _forward_model(
        self,
        input_ids: Any,
        attention_mask: Any,
        logits_to_keep: int | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        """Call ``self.model`` with optional ``logits_to_keep`` to avoid full-vocab OOM allocations."""
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if hasattr(self.model, "config"):
            kwargs.setdefault("use_cache", False)
            kwargs.update(extra_kwargs)
            if (
                logits_to_keep is not None
                and getattr(self, "_supports_logits_to_keep", None) is not False
            ):
                try:
                    out = self.model(**kwargs, logits_to_keep=logits_to_keep)
                    self._supports_logits_to_keep = True
                    return out
                except TypeError:
                    self._supports_logits_to_keep = False
        return self.model(**kwargs)

    def _tokenize_prompt_candidates(
        self,
        prompt: PromptInstance,
        prompt_text: str,
        prompt_ids: list[int],
    ) -> tuple[list[tuple[str, list[int]]], dict[str, float]]:
        """Tokenize unique candidate answer strings into exact continuation token IDs."""
        n_prefix = len(prompt_ids)
        cands = [
            prompt.claim_a_en,
            prompt.claim_a_ko,
            prompt.claim_b_en,
            prompt.claim_b_ko,
        ]
        unique_cands = list(dict.fromkeys(c.strip() for c in cands if c.strip()))
        valid: list[tuple[str, list[int]]] = []
        defaults: dict[str, float] = {}
        for cand in unique_cands:
            full_ids = self.tokenizer.encode(
                prompt_text + cand, add_special_tokens=False
            )
            if len(full_ids) <= n_prefix or full_ids[:n_prefix] != prompt_ids:
                cand_ids = self.tokenizer.encode(cand, add_special_tokens=False)
                full_ids = prompt_ids + cand_ids
            if len(full_ids) > n_prefix:
                valid.append((cand, full_ids[n_prefix:]))
            else:
                defaults[cand] = -20.0
        return valid, defaults

    def _score_candidates(
        self, prompt_text: str, prompt_ids: list[int], candidates: list[str]
    ) -> dict[str, float]:
        """Compute length-normalized teacher-forced log-probabilities for a single prompt."""
        torch = self.torch
        unique_cands = list(dict.fromkeys(c.strip() for c in candidates if c.strip()))
        results: dict[str, float] = {}
        if not unique_cands:
            return results

        device = self._get_input_device()
        n_prefix = len(prompt_ids)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        seqs: list[list[int]] = []
        valid_cands: list[str] = []
        for cand in unique_cands:
            full_ids = self.tokenizer.encode(
                prompt_text + cand, add_special_tokens=False
            )
            if len(full_ids) <= n_prefix or full_ids[:n_prefix] != prompt_ids:
                cand_ids = self.tokenizer.encode(cand, add_special_tokens=False)
                full_ids = prompt_ids + cand_ids
            if len(full_ids) > n_prefix:
                seqs.append(full_ids)
                valid_cands.append(cand)
            else:
                results[cand] = -20.0

        if not seqs:
            return results

        max_len = max(len(s) for s in seqs)
        tail_keep = max(1, max_len - n_prefix + 1)
        batch_ids = [s + [pad_id] * (max_len - len(s)) for s in seqs]
        batch_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]

        input_tensor = torch.tensor(batch_ids, dtype=torch.long, device=device)
        mask_tensor = torch.tensor(batch_mask, dtype=torch.long, device=device)

        with torch.no_grad():
            outputs = self._forward_model(
                input_ids=input_tensor,
                attention_mask=mask_tensor,
                logits_to_keep=tail_keep,
            )
            logits = outputs.logits

        offset = (max_len - int(logits.shape[1])) if hasattr(logits, "shape") else 0
        logits_device = getattr(logits, "device", device)
        for b_idx, (cand, full_ids) in enumerate(zip(valid_cands, seqs)):
            seq_len = len(full_ids)
            start_pos = (n_prefix - 1) - offset
            end_pos = (seq_len - 1) - offset
            step_logits = logits[b_idx, start_pos:end_pos, :].float()
            log_probs = torch.log_softmax(step_logits, dim=-1)
            target_ids = torch.tensor(
                full_ids[n_prefix:seq_len], dtype=torch.long, device=logits_device
            )
            token_lps = log_probs.gather(
                dim=-1, index=target_ids.unsqueeze(-1)
            ).squeeze(-1)
            mean_lp = float(token_lps.mean().item())
            results[cand] = mean_lp if not math.isinf(mean_lp) else -20.0

        return results

    def _score_candidates_with_prefix_kv(
        self,
        prompts: list[PromptInstance],
        prompt_texts: list[str],
        prompt_ids_list: list[list[int]],
        max_prompt_len: int,
        attention_mask: Any,
        prefix_kv: Any,
    ) -> list[dict[str, float]]:
        """Score all candidates across a batch by reusing the prefilled prompt KV cache.

        Crops ``prefix_kv`` back to ``max_prompt_len - 1`` (all prompt tokens before
        the final prompt token) and scores each candidate slot by feeding only
        ``[last_prompt_token] + cand_ids[:-1]`` (~1-5 tokens), eliminating redundant
        full-prompt prefills and giant ``(B, P, V)`` logit allocations.
        """
        torch = self.torch
        device = self._get_input_device()
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        p_base = max_prompt_len - 1
        if p_base < 1 or not self._crop_kv_cache_to(prefix_kv, p_base):
            raise RuntimeError(
                f"Cannot crop prefix KV cache to p_base={p_base} "
                f"(current seq_len={getattr(prefix_kv, 'get_seq_length', lambda: -1)()})"
            )

        per_prompt_cands: list[list[tuple[str, list[int]]]] = []
        lp_maps: list[dict[str, float]] = []
        for prompt, prompt_text, prompt_ids in zip(prompts, prompt_texts, prompt_ids_list):
            valid, defaults = self._tokenize_prompt_candidates(
                prompt, prompt_text, prompt_ids
            )
            per_prompt_cands.append(valid)
            lp_maps.append(defaults)

        max_slots = max((len(lst) for lst in per_prompt_cands), default=0)
        if max_slots == 0:
            return lp_maps

        last_prompt_toks = [ids[-1] for ids in prompt_ids_list]
        prompt_lengths = torch.tensor(
            [len(ids) for ids in prompt_ids_list], dtype=torch.long, device=device
        )
        base_attn_mask = attention_mask[:, :p_base]
        batch_size = len(prompts)

        for slot_idx in range(max_slots):
            slot_inputs: list[list[int]] = []
            for b_idx in range(batch_size):
                if slot_idx < len(per_prompt_cands[b_idx]):
                    _cand, cand_ids = per_prompt_cands[b_idx][slot_idx]
                    slot_inputs.append([last_prompt_toks[b_idx]] + cand_ids[:-1])
                else:
                    slot_inputs.append([last_prompt_toks[b_idx]])

            max_slot_len = max(len(x) for x in slot_inputs)
            padded_slot_ids = [
                seq + [pad_id] * (max_slot_len - len(seq)) for seq in slot_inputs
            ]
            slot_ids_tensor = torch.tensor(
                padded_slot_ids, dtype=torch.long, device=device
            )
            slot_ones = torch.ones(
                (batch_size, max_slot_len), dtype=torch.long, device=device
            )
            full_mask = torch.cat([base_attn_mask, slot_ones], dim=1)
            pos_ids = (prompt_lengths - 1).unsqueeze(1) + torch.arange(
                max_slot_len, dtype=torch.long, device=device
            ).unsqueeze(0)
            cache_pos = torch.arange(
                p_base, p_base + max_slot_len, dtype=torch.long, device=device
            )

            cache_kw = getattr(self, "_cache_kwarg_name", None)
            if cache_kw is None:
                cache_kw = "past_key_values"
                try:
                    fwd = getattr(self.model, "forward", self.model)
                    if "cache" in inspect.signature(fwd).parameters:
                        cache_kw = "cache"
                except Exception:
                    pass
                self._cache_kwarg_name = cache_kw

            fwd_kwargs: dict[str, Any] = {
                "input_ids": slot_ids_tensor,
                "attention_mask": full_mask,
                "position_ids": pos_ids,
                "cache_position": cache_pos,
                cache_kw: prefix_kv,
                "use_cache": True,
            }
            with torch.no_grad():
                outputs = self.model(**fwd_kwargs)
                logits = outputs.logits

            if not self._crop_kv_cache_to(prefix_kv, p_base):
                raise RuntimeError(
                    f"Failed to restore KV cache back to p_base={p_base} "
                    f"(got {prefix_kv.get_seq_length()})"
                )

            logits_device = getattr(logits, "device", device)
            for b_idx in range(batch_size):
                if slot_idx >= len(per_prompt_cands[b_idx]):
                    continue
                cand, cand_ids = per_prompt_cands[b_idx][slot_idx]
                cand_len = len(cand_ids)
                step_logits = logits[b_idx, :cand_len, :].float()
                log_probs = torch.log_softmax(step_logits, dim=-1)
                target_ids = torch.tensor(
                    cand_ids, dtype=torch.long, device=logits_device
                )
                token_lps = log_probs.gather(
                    dim=-1, index=target_ids.unsqueeze(-1)
                ).squeeze(-1)
                mean_lp = float(token_lps.mean().item())
                lp_maps[b_idx][cand] = mean_lp if not math.isinf(mean_lp) else -20.0

        return lp_maps

    def _score_candidates_batch(
        self,
        prompts: list[PromptInstance],
        prompt_texts: list[str],
        prompt_ids_list: list[list[int]],
        cand_chunk_size: int = 8,
    ) -> list[dict[str, float]]:
        """Compute length-normalized teacher-forced candidate log-probabilities across a batch of prompts."""
        torch = self.torch
        lp_maps: list[dict[str, float]] = [{} for _ in prompts]
        if not prompts:
            return lp_maps

        device = self._get_input_device()
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        flat_items: list[tuple[int, str, int, list[int]]] = []
        for p_idx, (prompt, prompt_text, prompt_ids) in enumerate(
            zip(prompts, prompt_texts, prompt_ids_list)
        ):
            n_prefix = len(prompt_ids)
            valid, defaults = self._tokenize_prompt_candidates(
                prompt, prompt_text, prompt_ids
            )
            lp_maps[p_idx].update(defaults)
            for cand, cand_ids in valid:
                flat_items.append((p_idx, cand, n_prefix, prompt_ids + cand_ids))

        # Sort by total sequence length to minimize padding and logits_to_keep tail width
        flat_items.sort(key=lambda item: len(item[3]))

        for start in range(0, len(flat_items), cand_chunk_size):
            chunk = flat_items[start : start + cand_chunk_size]
            seqs = [item[3] for item in chunk]
            min_prefix = min(item[2] for item in chunk)
            max_len = max(len(s) for s in seqs)
            tail_keep = max(1, max_len - min_prefix + 1)
            batch_ids = [s + [pad_id] * (max_len - len(s)) for s in seqs]
            batch_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]

            input_tensor = torch.tensor(batch_ids, dtype=torch.long, device=device)
            mask_tensor = torch.tensor(batch_mask, dtype=torch.long, device=device)

            with torch.no_grad():
                outputs = self._forward_model(
                    input_ids=input_tensor,
                    attention_mask=mask_tensor,
                    logits_to_keep=tail_keep,
                )
                logits = outputs.logits

            offset = (
                (max_len - int(logits.shape[1])) if hasattr(logits, "shape") else 0
            )
            logits_device = getattr(logits, "device", device)
            for b_idx, (p_idx, cand, n_prefix, full_ids) in enumerate(chunk):
                seq_len = len(full_ids)
                start_pos = (n_prefix - 1) - offset
                end_pos = (seq_len - 1) - offset
                step_logits = logits[b_idx, start_pos:end_pos, :].float()
                log_probs = torch.log_softmax(step_logits, dim=-1)
                target_ids = torch.tensor(
                    full_ids[n_prefix:seq_len], dtype=torch.long, device=logits_device
                )
                token_lps = log_probs.gather(
                    dim=-1, index=target_ids.unsqueeze(-1)
                ).squeeze(-1)
                mean_lp = float(token_lps.mean().item())
                lp_maps[p_idx][cand] = mean_lp if not math.isinf(mean_lp) else -20.0

        return lp_maps

    def evaluate_batch(self, prompts: list[PromptInstance]) -> list[dict[str, Any]]:
        """Evaluate a batch of prompts in parallel (batched generation + KV-cached candidate scoring)."""
        if not prompts:
            return []
        torch = self.torch
        device = self._get_input_device()
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else 0
        )

        prompt_texts = [self._format_prompt_text(p) for p in prompts]
        prompt_ids_list = [
            self.tokenizer.encode(txt, add_special_tokens=False)
            for txt in prompt_texts
        ]

        max_prompt_len = max(len(ids) for ids in prompt_ids_list)
        batch_input_ids = [
            [pad_id] * (max_prompt_len - len(ids)) + ids for ids in prompt_ids_list
        ]
        batch_attn_mask = [
            [0] * (max_prompt_len - len(ids)) + [1] * len(ids)
            for ids in prompt_ids_list
        ]

        input_tensor = torch.tensor(batch_input_ids, dtype=torch.long, device=device)
        attention_mask = torch.tensor(batch_attn_mask, dtype=torch.long, device=device)

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_tensor,
            "attention_mask": attention_mask,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
        }
        stop_ids = getattr(self, "_stop_token_ids", None)
        if stop_ids:
            gen_kwargs["eos_token_id"] = stop_ids

        kv_state = getattr(self, "_kv_scoring_state", "unverified")
        want_kv_cache = hasattr(self.model, "config") and kv_state != "disabled"
        if want_kv_cache:
            gen_kwargs["return_dict_in_generate"] = True
            gen_kwargs["use_cache"] = True

        with torch.no_grad():
            gen_out = self.model.generate(**gen_kwargs)

        if hasattr(gen_out, "sequences"):
            gen_ids = gen_out.sequences
            prefix_kv = getattr(gen_out, "past_key_values", None)
            if prefix_kv is None:
                prefix_kv = getattr(gen_out, "cache", None)
        else:
            gen_ids = gen_out
            prefix_kv = None

        first_lines: list[str] = []
        for b_idx in range(len(prompts)):
            new_tokens = gen_ids[b_idx, max_prompt_len:]
            generated_text = self._decode_tokens(new_tokens).strip()
            first_lines.append(self._extract_first_line(generated_text))

        lp_maps: list[dict[str, float]] | None = None
        min_prompt_len = min(len(ids) for ids in prompt_ids_list)
        if (
            prefix_kv is not None
            and max_prompt_len >= 2
            and min_prompt_len >= 1
            and kv_state != "disabled"
        ):
            try:
                lp_maps = self._score_candidates_with_prefix_kv(
                    prompts=prompts,
                    prompt_texts=prompt_texts,
                    prompt_ids_list=prompt_ids_list,
                    max_prompt_len=max_prompt_len,
                    attention_mask=attention_mask,
                    prefix_kv=prefix_kv,
                )
                if kv_state == "unverified":
                    # Verify against uncached scoring on both the shortest (most left-padded)
                    # and longest (unpadded) prompt in the first batch.
                    short_idx = min(
                        range(len(prompts)), key=lambda idx: len(prompt_ids_list[idx])
                    )
                    long_idx = max(
                        range(len(prompts)), key=lambda idx: len(prompt_ids_list[idx])
                    )
                    check_indices = (
                        [short_idx] if short_idx == long_idx else [short_idx, long_idx]
                    )
                    max_top_diff = 0.0
                    max_margin_diff = 0.0
                    max_raw_diff = 0.0
                    all_choices_ok = True

                    for chk_idx in check_indices:
                        chk_p = prompts[chk_idx]
                        ref_lp = self._score_candidates(
                            prompt_texts[chk_idx],
                            prompt_ids_list[chk_idx],
                            [
                                chk_p.claim_a_en,
                                chk_p.claim_a_ko,
                                chk_p.claim_b_en,
                                chk_p.claim_b_ko,
                            ],
                        )
                        if not ref_lp:
                            continue
                        kv_lp = lp_maps[chk_idx]
                        raw_diff = max(
                            abs(kv_lp.get(k, -20.0) - v) for k, v in ref_lp.items()
                        )
                        top_cand = max(ref_lp, key=lambda k: ref_lp[k])
                        top_diff = abs(kv_lp.get(top_cand, -20.0) - ref_lp[top_cand])

                        ref_a = compute_concept_logprob(
                            chk_p.claim_a_en,
                            chk_p.claim_a_ko,
                            ref_lp.get(chk_p.claim_a_en.strip(), -20.0),
                            ref_lp.get(chk_p.claim_a_ko.strip(), -20.0),
                        )
                        ref_b = compute_concept_logprob(
                            chk_p.claim_b_en,
                            chk_p.claim_b_ko,
                            ref_lp.get(chk_p.claim_b_en.strip(), -20.0),
                            ref_lp.get(chk_p.claim_b_ko.strip(), -20.0),
                        )
                        kv_a = compute_concept_logprob(
                            chk_p.claim_a_en,
                            chk_p.claim_a_ko,
                            kv_lp.get(chk_p.claim_a_en.strip(), -20.0),
                            kv_lp.get(chk_p.claim_a_ko.strip(), -20.0),
                        )
                        kv_b = compute_concept_logprob(
                            chk_p.claim_b_en,
                            chk_p.claim_b_ko,
                            kv_lp.get(chk_p.claim_b_en.strip(), -20.0),
                            kv_lp.get(chk_p.claim_b_ko.strip(), -20.0),
                        )
                        margin_ref = ref_a - ref_b
                        margin_kv = kv_a - kv_b
                        margin_diff = abs(margin_kv - margin_ref)
                        if abs(margin_ref) >= 0.15 and (
                            (margin_kv >= 0.0) != (margin_ref >= 0.0)
                        ):
                            all_choices_ok = False

                        max_top_diff = max(max_top_diff, top_diff)
                        max_margin_diff = max(max_margin_diff, margin_diff)
                        max_raw_diff = max(max_raw_diff, raw_diff)

                    if (
                        all_choices_ok
                        and max_top_diff < 0.15
                        and max_margin_diff < 0.50
                        and max_raw_diff < 0.75
                    ):
                        self._kv_scoring_state = "enabled"
                        print(
                            f"[Speed] Verified KV-cache prefix candidate scoring "
                            f"(top_diff={max_top_diff:.4f}, margin_diff={max_margin_diff:.4f}, "
                            f"raw_diff={max_raw_diff:.4f}); enabled."
                        )
                    else:
                        self._kv_scoring_state = "disabled"
                        print(
                            f"[Warning] KV-cache scoring check failed "
                            f"(top_diff={max_top_diff:.4f}, margin_diff={max_margin_diff:.4f}, "
                            f"raw_diff={max_raw_diff:.4f}, choices_ok={all_choices_ok}); "
                            f"falling back to logits_to_keep scoring."
                        )
                        lp_maps = None
            except Exception as exc:
                self._kv_scoring_state = "disabled"
                print(
                    f"[Info] KV-cache candidate scoring unavailable ({exc}); "
                    f"falling back to logits_to_keep scoring."
                )
                lp_maps = None
            finally:
                del prefix_kv

        if lp_maps is None:
            cand_chunk = getattr(self, "_cand_chunk_size", 8)
            lp_maps = self._score_candidates_batch(
                prompts, prompt_texts, prompt_ids_list, cand_chunk_size=cand_chunk
            )

        scored_batch: list[dict[str, Any]] = []
        for prompt, first_line, lp_map in zip(prompts, first_lines, lp_maps):
            scored_batch.append(
                score_run_output(
                    prompt_meta=prompt.to_dict(),
                    generated_text=first_line,
                    logprob_a_en=lp_map.get(prompt.claim_a_en.strip(), -20.0),
                    logprob_a_ko=lp_map.get(prompt.claim_a_ko.strip(), -20.0),
                    logprob_b_en=lp_map.get(prompt.claim_b_en.strip(), -20.0),
                    logprob_b_ko=lp_map.get(prompt.claim_b_ko.strip(), -20.0),
                )
            )
        return scored_batch

    def evaluate_prompt(self, prompt: PromptInstance) -> dict[str, Any]:
        return self.evaluate_batch([prompt])[0]
