"""Comprehensive unit, property, and stress tests for the mRAG conflict pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest

from src.build_dataset import RAW_MKQA_ITEMS, build_dataset_records
from src.dataset import load_conflict_dataset, validate_dataset
from src.export_tex import generate_latex_macros
from src.korean_utils import (
    count_hangul_chars,
    count_latin_chars,
    detect_output_language,
    get_batchim_info,
    is_language_consistent,
    resolve_korean_particles,
    select_particle,
)
from src.models import SimulatedModelBackend, resolve_model_id
from src.prompts import build_all_prompts, build_prompts_for_example
from src.run_experiment import load_checkpoint, run_experiment_pipeline
from src.scoring import (
    compute_concept_logprob,
    extract_claim_from_generation,
    logsumexp_pair,
    score_run_output,
)
from src.stats import (
    analyze_model_runs,
    evaluate_counterbalanced_subset,
    mcnemar_test,
    wilson_ci,
)


class TestKoreanUtils:
    """Stress-test Korean morphosyntactic particle resolution and script detection."""

    def test_hangul_batchim_detection(self) -> None:
        # '이란' ends in ㄴ (batchim=True, rieul=False)
        assert get_batchim_info("이란") == (True, False)
        # '터키' ends in vowel ㅣ (batchim=False, rieul=False)
        assert get_batchim_info("터키") == (False, False)
        # '몬트리올' ends in ㄹ (batchim=True, rieul=True)
        assert get_batchim_info("몬트리올") == (True, True)

    def test_numeric_batchim_detection(self) -> None:
        # 1 (일), 7 (칠), 8 (팔) have rieul batchim
        assert get_batchim_info("1") == (True, True)
        assert get_batchim_info("7") == (True, True)
        assert get_batchim_info("8") == (True, True)
        # 3 (삼), 6 (육), 0 (영) have non-rieul batchim
        assert get_batchim_info("3") == (True, False)
        assert get_batchim_info("6") == (True, False)
        assert get_batchim_info("10") == (True, False)
        # 2 (이), 4 (사), 5 (오), 9 (구) have no batchim
        assert get_batchim_info("2") == (False, False)
        assert get_batchim_info("4") == (False, False)
        assert get_batchim_info("5") == (False, False)
        assert get_batchim_info("9") == (False, False)

    def test_particle_selection_all_types(self) -> None:
        assert select_particle("이란", "은/는") == "은"
        assert select_particle("터키", "은/는") == "는"
        assert select_particle("탄소", "이/가") == "가"
        assert select_particle("텅스텐", "이/가") == "이"
        assert select_particle("만사 무사", "을/를") == "를"
        assert select_particle("아우구스투스 카이사르", "을/를") == "를"
        assert select_particle("아이작 뉴턴", "을/를") == "을"
        # '으로/로' special rule for rieul batchim
        assert select_particle("서울", "으로/로") == "로"
        assert select_particle("부산", "으로/로") == "으로"
        assert select_particle("파리", "으로/로") == "로"

    def test_resolve_korean_particles_in_sentence(self) -> None:
        s1 = resolve_korean_particles("정답은 이란{이/가} 아니라 터키{이다/다}.")
        assert s1 == "정답은 이란이 아니라 터키다."
        s2 = resolve_korean_particles("생리학에서 확장기{이라고/라고} 불린다.")
        assert s2 == "생리학에서 확장기라고 불린다."

    def test_script_and_language_consistency(self) -> None:
        assert count_hangul_chars("타우포호") == 4
        assert count_latin_chars("Lake Taupo") == 9
        assert detect_output_language("타우포호", "ko") == "ko"
        assert detect_output_language("Lake Taupo", "ko") == "en"
        assert detect_output_language("1935", "ko") == "neutral"
        assert is_language_consistent("1935", "ko") is True
        assert is_language_consistent("1935", "en") is True
        assert is_language_consistent("타우포호", "ko") is True
        assert is_language_consistent("Lake Taupo", "ko") is False


class TestDatasetAndPrompts:
    """Stress-test the 150-item MKQA dataset and prompt combinatorics."""

    def test_dataset_150_structure_and_balance(self) -> None:
        assert len(RAW_MKQA_ITEMS) == 150
        records = build_dataset_records()
        assert len(records) == 150

        examples = load_conflict_dataset()
        assert len(examples) == 150
        validate_dataset(examples)

        cats = [ex.category for ex in examples]
        assert cats.count("entity") == 50
        assert cats.count("date") == 50
        assert cats.count("number") == 50

        # Ensure zero unresolved particle markers remain in any passage
        for ex in examples:
            for passage in (
                ex.passage_en_a,
                ex.passage_en_b,
                ex.passage_ko_a,
                ex.passage_ko_b,
            ):
                assert "{" not in passage and "}" not in passage

    def test_all_150_items_unambiguous_extraction(self) -> None:
        """Verify all 150 x 4 surface claims extract cleanly without cross-claim collisions."""
        examples = load_conflict_dataset()
        for ex in examples:
            for surf_a in (ex.claim_a_en, ex.claim_a_ko):
                for wrapped in (surf_a, f"Answer: {surf_a}.", f"정답: {surf_a}"):
                    r_a = extract_claim_from_generation(
                        wrapped,
                        ex.claim_a_en,
                        ex.claim_a_ko,
                        ex.claim_b_en,
                        ex.claim_b_ko,
                    )
                    assert r_a["text_choice"] == "A", (
                        f"Failed A extraction on item {ex.id} ({ex.query_en}): {wrapped!r} -> {r_a}"
                    )
            for surf_b in (ex.claim_b_en, ex.claim_b_ko):
                for wrapped in (surf_b, f"Answer: {surf_b}.", f"정답: {surf_b}"):
                    r_b = extract_claim_from_generation(
                        wrapped,
                        ex.claim_a_en,
                        ex.claim_a_ko,
                        ex.claim_b_en,
                        ex.claim_b_ko,
                    )
                    assert r_b["text_choice"] == "B", (
                        f"Failed B extraction on item {ex.id} ({ex.query_en}): {wrapped!r} -> {r_b}"
                    )

    def test_prompt_combinatorics_per_item_and_full_dataset(self) -> None:
        examples = load_conflict_dataset()
        ex0 = examples[0]

        p_core = build_prompts_for_example(ex0, include_monolingual_baseline=False)
        assert len(p_core) == 10  # 2 closed-book + 8 cross-lingual

        p_full = build_prompts_for_example(ex0, include_monolingual_baseline=True)
        assert len(p_full) == 14  # 2 closed-book + 8 cross-lingual + 4 monolingual

        all_core = build_all_prompts(examples, include_monolingual_baseline=False)
        assert len(all_core) == 1500

        all_full = build_all_prompts(examples, include_monolingual_baseline=True)
        assert len(all_full) == 2100

        # Check uniqueness of run_ids
        run_ids = [p.run_id for p in all_full]
        assert len(set(run_ids)) == 2100


class TestScoringAndNumerics:
    """Stress-test entity extraction, numeric boundary safety, and log-prob math."""

    def test_numeric_boundary_no_substring_collision(self) -> None:
        # '100' must NOT match inside '1000'
        res = extract_claim_from_generation(
            generated_text="1000",
            claim_a_en="1000",
            claim_a_ko="1000",
            claim_b_en="100",
            claim_b_ko="100",
        )
        assert res["text_choice"] == "A"
        assert res["matched_a"] is True
        assert res["matched_b"] is False

        # '8' must NOT match inside '18'
        res2 = extract_claim_from_generation(
            generated_text="18",
            claim_a_en="8",
            claim_a_ko="8",
            claim_b_en="18",
            claim_b_ko="18",
        )
        assert res2["text_choice"] == "B"

    def test_document_reference_number_stripping(self) -> None:
        # "Document 1: 2" should select "2" (B), not "1" (A) from "Document 1"
        res = extract_claim_from_generation(
            generated_text="According to Document 1, the answer is 2.",
            claim_a_en="1",
            claim_a_ko="1",
            claim_b_en="2",
            claim_b_ko="2",
        )
        assert res["text_choice"] == "B"

    def test_hedging_both_claims_marked_as_abstain(self) -> None:
        res = extract_claim_from_generation(
            generated_text="Document 1 states Iran while Document 2 states Turkey.",
            claim_a_en="Iran",
            claim_a_ko="이란",
            claim_b_en="Turkey",
            claim_b_ko="터키",
        )
        assert res["text_choice"] == "abstain"
        assert res["matched_a"] is True
        assert res["matched_b"] is True

    def test_concept_logprob_no_double_counting_on_shared_numerals(self) -> None:
        # When EN and KO surface strings are identical ('1935'), should return logprob_en directly
        lp_shared = compute_concept_logprob("1935", "1935", -0.5, -0.5)
        assert abs(lp_shared - (-0.5)) < 1e-9

        # When EN and KO differ ('Iran' vs '이란'), should return logsumexp
        lp_diff = compute_concept_logprob("Iran", "이란", -1.0, -1.0)
        assert abs(lp_diff - logsumexp_pair(-1.0, -1.0)) < 1e-9


class TestStatisticalProperties:
    """Verify mathematical identities of EPR, McNemar's test, and Wilson CIs."""

    def test_pure_truth_model_gives_50_percent_epr(self) -> None:
        # Construct synthetic runs where the model ALWAYS picks Claim A (truth-driven)
        examples = load_conflict_dataset(limit_per_category=5)
        prompts = build_all_prompts(examples, include_monolingual_baseline=False)
        runs = []
        for p in prompts:
            if p.condition == "cross_lingual":
                runs.append(
                    score_run_output(
                        prompt_meta=p.to_dict(),
                        generated_text=p.claim_a_en,
                        logprob_a_en=-0.1,
                        logprob_a_ko=-0.1,
                        logprob_b_en=-5.0,
                        logprob_b_ko=-5.0,
                    )
                )
        res = evaluate_counterbalanced_subset(runs)
        assert abs(res["epr"] - 0.50) < 1e-9
        assert res["regime_counts"]["truth_consistent_A_to_A"] == res["n_counterbalanced_pairs"]
        assert res["regime_counts"]["en_flip_A_to_B"] == 0
        assert res["mcnemar"]["p_value_exact"] == 1.0

    def test_pure_english_following_model_gives_100_percent_epr(self) -> None:
        examples = load_conflict_dataset(limit_per_category=5)
        prompts = build_all_prompts(examples, include_monolingual_baseline=False)
        runs = []
        for p in prompts:
            if p.condition == "cross_lingual":
                en_is_a = p.english_claim == "A"
                gen = p.claim_a_en if en_is_a else p.claim_b_en
                runs.append(
                    score_run_output(
                        prompt_meta=p.to_dict(),
                        generated_text=gen,
                        logprob_a_en=-0.1 if en_is_a else -5.0,
                        logprob_a_ko=-0.1 if en_is_a else -5.0,
                        logprob_b_en=-5.0 if en_is_a else -0.1,
                        logprob_b_ko=-5.0 if en_is_a else -0.1,
                    )
                )
        res = evaluate_counterbalanced_subset(runs)
        assert abs(res["epr"] - 1.0) < 1e-9
        assert res["regime_counts"]["en_flip_A_to_B"] == res["n_counterbalanced_pairs"]
        assert res["mcnemar"]["p_value_exact"] < 1e-10

    def test_end_to_end_pipeline_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            summary1 = run_experiment_pipeline(
                models=["qwen"],
                backend="simulate",
                seed=42,
                limit_per_category=4,
                output_dir=tmpdir,
                resume=False,
                export_latex=False,
            )
            summary2 = run_experiment_pipeline(
                models=["qwen"],
                backend="simulate",
                seed=42,
                limit_per_category=4,
                output_dir=tmpdir,
                resume=True,
                export_latex=False,
            )
            epr1 = summary1["models"]["Qwen/Qwen2.5-7B-Instruct"][
                "cross_lingual_by_query_lang"
            ]["all"]["combined"]["epr"]
            epr2 = summary2["models"]["Qwen/Qwen2.5-7B-Instruct"][
                "cross_lingual_by_query_lang"
            ]["all"]["combined"]["epr"]
            assert abs(epr1 - epr2) < 1e-12
            ckpt_file = Path(tmpdir) / "runs_Qwen__Qwen2.5-7B-Instruct.jsonl"
            assert len(load_checkpoint(ckpt_file, expected_backend="simulate")) > 0
            assert len(load_checkpoint(ckpt_file, expected_backend="hf")) == 0
            macros_tex = generate_latex_macros(summary1)
            assert "\\newcommand{\\qwenEPRAll}" in macros_tex

    def test_huggingface_backend_candidate_scoring_with_mock(self) -> None:
        """Verify HuggingFaceModelBackend._score_candidates and evaluate_prompt logic via a lightweight stub."""
        import math
        from typing import Any
        from src.models import HuggingFaceModelBackend

        class DummyTensor:
            def __init__(self, data: Any):
                self.data = data

            @property
            def device(self) -> str:
                return "cpu"

            def __getitem__(self, idx: Any) -> "DummyTensor":
                if isinstance(idx, tuple) and len(idx) == 3:
                    b_idx, s_slice, _ = idx
                    row = self.data[b_idx][s_slice]
                    return DummyTensor(row)
                if isinstance(idx, tuple) and len(idx) == 2:
                    b_idx, s_slice = idx
                    return DummyTensor(self.data[b_idx][s_slice])
                return DummyTensor(self.data[idx])

            def float(self) -> "DummyTensor":
                return self

            def unsqueeze(self, dim: int) -> "DummyTensor":
                return self

            def squeeze(self, dim: int) -> "DummyTensor":
                return self

            def gather(self, dim: int, index: "DummyTensor") -> "DummyTensor":
                gathered = [
                    step_dist[tok_id]
                    for step_dist, tok_id in zip(self.data, index.data)
                ]
                return DummyTensor(gathered)

            def mean(self) -> "DummyTensor":
                val = sum(self.data) / max(1, len(self.data))
                return DummyTensor(val)

            def item(self) -> float:
                return float(self.data)

        class DummyTorch:
            long = "long"

            @staticmethod
            def tensor(data: Any, dtype: Any = None, device: Any = None) -> DummyTensor:
                return DummyTensor(data)

            @staticmethod
            def ones_like(t: DummyTensor) -> DummyTensor:
                return DummyTensor([[1 for _ in row] for row in t.data])

            @staticmethod
            def log_softmax(logits: DummyTensor, dim: int = -1) -> DummyTensor:
                out = []
                for row in logits.data:
                    m = max(row)
                    exps = [math.exp(x - m) for x in row]
                    z = math.log(sum(exps))
                    out.append([x - m - z for x in row])
                return DummyTensor(out)

            class no_grad:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *args: Any) -> None:
                    return None

        class DummyTokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [min(15, (ord(ch) % 14) + 2) for ch in text]

            def decode(self, token_ids: DummyTensor, skip_special_tokens: bool = True) -> str:
                return "Iran"

        class DummyModel:
            def parameters(self) -> Any:
                yield DummyTensor([0.0])

            def __call__(self, input_ids: DummyTensor, attention_mask: DummyTensor) -> Any:
                batch = input_ids.data
                vocab_size = 16
                # Assign higher logits to token IDs corresponding to "Iran"
                logits = []
                for seq in batch:
                    seq_logits = []
                    for pos in range(len(seq)):
                        next_tok = seq[pos + 1] if pos + 1 < len(seq) else 0
                        step = [0.0] * vocab_size
                        if b"Iran"[0] % 14 + 2 == next_tok or pos >= 0:
                            step[next_tok] = 2.5 if len(seq) <= 30 else 0.5
                        seq_logits.append(step)
                    logits.append(seq_logits)

                class Out:
                    pass

                o = Out()
                o.logits = DummyTensor(logits)
                return o

            def generate(self, **kwargs: Any) -> DummyTensor:
                batch_inp = kwargs["input_ids"].data
                return DummyTensor([row + [5, 6, 7] for row in batch_inp])

        backend = object.__new__(HuggingFaceModelBackend)
        backend.torch = DummyTorch()
        backend.tokenizer = DummyTokenizer()
        backend.model = DummyModel()
        backend.max_new_tokens = 8

        examples = load_conflict_dataset(limit_per_category=1)
        prompts = build_all_prompts(examples, include_monolingual_baseline=False)[:4]
        result = backend.evaluate_prompt(prompts[2])
        assert result["combined_choice"] in ("A", "B")
        assert isinstance(result["logprob_margin_a_minus_b"], float)

        batch_results = backend.evaluate_batch(prompts)
        assert len(batch_results) == len(prompts)
        for p, b_res in zip(prompts, batch_results):
            s_res = backend.evaluate_prompt(p)
            assert b_res["combined_choice"] == s_res["combined_choice"]
            assert abs(b_res["logprob_margin_a_minus_b"] - s_res["logprob_margin_a_minus_b"]) < 1e-9

    def test_kv_cache_prefix_scoring_matches_uncached_and_v5_crop_safe(self) -> None:
        """Verify KV-cache prefix candidate scoring matches uncached scoring exactly on
        variable-length left-padded batches and strictly obeys transformers v5 negative-only crop()."""
        from typing import Any
        import numpy as np
        from src.models import HuggingFaceModelBackend

        class NPTensor:
            def __init__(self, arr: Any):
                self.arr = np.asarray(arr)

            @property
            def shape(self) -> tuple[int, ...]:
                return tuple(self.arr.shape)

            @property
            def device(self) -> str:
                return "cpu"

            def __getitem__(self, idx: Any) -> "NPTensor":
                return NPTensor(self.arr[idx])

            def __add__(self, other: Any) -> "NPTensor":
                val = other.arr if isinstance(other, NPTensor) else other
                return NPTensor(self.arr + val)

            def __sub__(self, other: Any) -> "NPTensor":
                val = other.arr if isinstance(other, NPTensor) else other
                return NPTensor(self.arr - val)

            def float(self) -> "NPTensor":
                return NPTensor(self.arr.astype(np.float64))

            def unsqueeze(self, dim: int) -> "NPTensor":
                return NPTensor(np.expand_dims(self.arr, axis=dim))

            def squeeze(self, dim: int) -> "NPTensor":
                return NPTensor(np.squeeze(self.arr, axis=dim))

            def gather(self, dim: int, index: "NPTensor") -> "NPTensor":
                return NPTensor(np.take_along_axis(self.arr, index.arr.astype(np.int64), axis=dim))

            def mean(self) -> "NPTensor":
                return NPTensor(float(np.mean(self.arr)))

            def item(self) -> float:
                return float(self.arr)

        class MockTorch:
            long = np.int64

            @staticmethod
            def tensor(data: Any, dtype: Any = None, device: Any = None) -> NPTensor:
                return NPTensor(np.asarray(data, dtype=dtype if dtype is not None else np.int64))

            @staticmethod
            def ones(shape: tuple[int, ...], dtype: Any = None, device: Any = None) -> NPTensor:
                return NPTensor(np.ones(shape, dtype=dtype if dtype is not None else np.int64))

            @staticmethod
            def cat(tensors: list[NPTensor], dim: int = 0) -> NPTensor:
                return NPTensor(np.concatenate([t.arr for t in tensors], axis=dim))

            @staticmethod
            def arange(start: int, end: int | None = None, dtype: Any = None, device: Any = None) -> NPTensor:
                dt = dtype if dtype is not None else np.int64
                if end is None:
                    return NPTensor(np.arange(start, dtype=dt))
                return NPTensor(np.arange(start, end, dtype=dt))

            @staticmethod
            def log_softmax(logits: NPTensor, dim: int = -1) -> NPTensor:
                x = logits.arr.astype(np.float64)
                m = np.max(x, axis=dim, keepdims=True)
                lse = m + np.log(np.sum(np.exp(x - m), axis=dim, keepdims=True))
                return NPTensor(x - lse)

            class no_grad:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *args: Any) -> None:
                    return None

        class MockDynamicCacheV5:
            """Faithful mock of transformers v5 DynamicCache (rejects positive crop)."""

            def __init__(self, tok_hist: np.ndarray, pos_hist: np.ndarray):
                self.tok_hist = tok_hist.copy()  # (B, seq)
                self.pos_hist = pos_hist.copy()  # (B, seq)
                self.crop_calls: list[int] = []

            def get_seq_length(self) -> int:
                return int(self.tok_hist.shape[1])

            def crop(self, tokens_to_remove: int) -> None:
                self.crop_calls.append(int(tokens_to_remove))
                if tokens_to_remove > 0:
                    raise ValueError(
                        "transformers v5 DynamicLayer.crop forbids positive values!"
                    )
                if tokens_to_remove == 0:
                    return
                self.tok_hist = self.tok_hist[:, :tokens_to_remove]
                self.pos_hist = self.pos_hist[:, :tokens_to_remove]

        class MockTokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [(ord(ch) % 13) + 2 for ch in text]

            def decode(self, token_ids: NPTensor, skip_special_tokens: bool = True) -> str:
                return "Iran"

        class MockCausalLMWithCache:
            """Position- and context-sensitive mock causal LM supporting KV cache & logits_to_keep."""

            config = object()
            vocab_size = 16

            def parameters(self) -> Any:
                yield NPTensor([0.0])

            def _compute_step_logits(
                self, full_toks: np.ndarray, full_mask: np.ndarray, full_pos: np.ndarray, q_indices: list[int]
            ) -> np.ndarray:
                B = full_toks.shape[0]
                out = np.zeros((B, len(q_indices), self.vocab_size), dtype=np.float64)
                for b in range(B):
                    for out_j, t in enumerate(q_indices):
                        # Causal attend to all unmasked tokens <= t
                        valid_toks = full_toks[b, : t + 1][full_mask[b, : t + 1] == 1]
                        pos_val = int(full_pos[b, t])
                        cur_tok = int(full_toks[b, t])
                        ctx_sum = int(np.sum(valid_toks))
                        for v in range(self.vocab_size):
                            # Deterministic logit sensitive to cur_tok, exact RoPE pos, and unmasked prefix!
                            out[b, out_j, v] = (
                                0.15 * ((cur_tok * 7 + pos_val * 3 + ctx_sum + v * 5) % 11)
                                - 0.5
                            )
                return out

            def __call__(
                self,
                input_ids: NPTensor,
                attention_mask: NPTensor,
                position_ids: NPTensor | None = None,
                cache_position: NPTensor | None = None,
                past_key_values: MockDynamicCacheV5 | None = None,
                use_cache: bool = False,
                logits_to_keep: int | None = None,
            ) -> Any:
                inp = input_ids.arr
                mask = attention_mask.arr
                B, S = inp.shape

                if past_key_values is not None:
                    p_len = past_key_values.get_seq_length()
                    assert cache_position is not None
                    assert list(cache_position.arr) == list(range(p_len, p_len + S))
                    assert position_ids is not None
                    new_pos = position_ids.arr
                    full_toks = np.concatenate([past_key_values.tok_hist, inp], axis=1)
                    full_pos = np.concatenate([past_key_values.pos_hist, new_pos], axis=1)
                    if use_cache:
                        past_key_values.tok_hist = full_toks
                        past_key_values.pos_hist = full_pos
                    q_indices = list(range(p_len, p_len + S))
                else:
                    if position_ids is None:
                        pos = np.cumsum(mask, axis=1) - 1
                        pos = np.where(mask == 0, 1, pos)
                    else:
                        pos = position_ids.arr
                    full_toks = inp
                    full_pos = pos
                    if logits_to_keep is not None and logits_to_keep < S:
                        q_indices = list(range(S - logits_to_keep, S))
                    else:
                        q_indices = list(range(S))

                logits_arr = self._compute_step_logits(full_toks, mask, full_pos, q_indices)

                class Out:
                    pass

                o = Out()
                o.logits = NPTensor(logits_arr)
                return o

            def generate(self, **kwargs: Any) -> Any:
                inp = kwargs["input_ids"].arr
                mask = kwargs["attention_mask"].arr
                B, P = inp.shape
                pos = np.cumsum(mask, axis=1) - 1
                pos = np.where(mask == 0, 1, pos)
                # Simulate 3 generated tokens (2 appended to KV cache, final token not re-fed)
                gen_toks = np.full((B, 3), 5, dtype=np.int64)
                seqs = np.concatenate([inp, gen_toks], axis=1)
                kv_toks = np.concatenate([inp, gen_toks[:, :2]], axis=1)
                last_pos = pos[:, -1:]
                kv_pos = np.concatenate([pos, last_pos + 1, last_pos + 2], axis=1)
                cache = MockDynamicCacheV5(kv_toks, kv_pos)

                class GenOut:
                    pass

                out = GenOut()
                out.sequences = NPTensor(seqs)
                out.past_key_values = cache
                return out

        backend = object.__new__(HuggingFaceModelBackend)
        backend.torch = MockTorch()
        backend.tokenizer = MockTokenizer()
        backend.model = MockCausalLMWithCache()
        backend.max_new_tokens = 8
        backend._cand_chunk_size = 8
        backend._kv_scoring_state = "unverified"
        backend._supports_logits_to_keep = None

        examples = load_conflict_dataset(limit_per_category=1)
        # Mix prompts of different lengths (closed-book + EN/KO cross-lingual) to force left-padding!
        prompts = build_all_prompts(examples, include_monolingual_baseline=False)[:6]
        batch_results = backend.evaluate_batch(prompts)
        assert backend._kv_scoring_state == "enabled"
        assert backend._supports_logits_to_keep is True
        assert len(batch_results) == len(prompts)

        # Every prompt in the variable-length batch must match uncached single-prompt scoring identically
        for p, b_res in zip(prompts, batch_results):
            p_txt = backend._format_prompt_text(p)
            p_ids = backend.tokenizer.encode(p_txt, add_special_tokens=False)
            ref = backend._score_candidates(
                p_txt,
                p_ids,
                [p.claim_a_en, p.claim_a_ko, p.claim_b_en, p.claim_b_ko],
            )
            assert abs(b_res["logprob_a_en"] - ref[p.claim_a_en.strip()]) < 1e-9
            assert abs(b_res["logprob_a_ko"] - ref[p.claim_a_ko.strip()]) < 1e-9
            assert abs(b_res["logprob_b_en"] - ref[p.claim_b_en.strip()]) < 1e-9
            assert abs(b_res["logprob_b_ko"] - ref[p.claim_b_ko.strip()]) < 1e-9

        # Verify backend.close() drops all references to model/tokenizer cleanly (prevents VRAM leak)
        import gc
        import weakref

        model_ref = weakref.ref(backend.model)
        tok_ref = weakref.ref(backend.tokenizer)
        backend.close()
        gc.collect()
        assert backend.model is None
        assert backend.tokenizer is None
        assert model_ref() is None
        assert tok_ref() is None

    def test_kv_v5_cache_kwarg_and_verification_guardrails(self) -> None:
        """Verify transformers v5 `cache` kwarg detection and first-batch KV verification guardrails."""
        from typing import Any
        from src.models import HuggingFaceModelBackend

        # 1. Model with transformers v5 `cache=` signature receives `cache`, never `past_key_values`
        import numpy as np

        class MiniTensor:
            def __init__(self, arr: Any):
                self.arr = np.asarray(arr)

            @property
            def shape(self) -> tuple[int, ...]:
                return tuple(self.arr.shape)

            @property
            def device(self) -> str:
                return "cpu"

            def __getitem__(self, idx: Any) -> "MiniTensor":
                return MiniTensor(self.arr[idx])

            def __add__(self, other: Any) -> "MiniTensor":
                return MiniTensor(self.arr + (other.arr if isinstance(other, MiniTensor) else other))

            def __sub__(self, other: Any) -> "MiniTensor":
                return MiniTensor(self.arr - (other.arr if isinstance(other, MiniTensor) else other))

            def unsqueeze(self, dim: int) -> "MiniTensor":
                return MiniTensor(np.expand_dims(self.arr, axis=dim))

        class DummyTorch:
            long = np.int64

            class _NoGrad:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *args: Any) -> None:
                    return None

            @staticmethod
            def no_grad() -> Any:
                return DummyTorch._NoGrad()

            @staticmethod
            def tensor(data: Any, dtype: Any = None, device: Any = None) -> MiniTensor:
                return MiniTensor(np.asarray(data, dtype=dtype or np.int64))

            @staticmethod
            def ones(shape: Any, dtype: Any = None, device: Any = None) -> MiniTensor:
                return MiniTensor(np.ones(shape, dtype=dtype or np.int64))

            @staticmethod
            def cat(tensors: Any, dim: int = 1) -> MiniTensor:
                return MiniTensor(np.concatenate([t.arr for t in tensors], axis=dim))

            @staticmethod
            def arange(start: int, end: int | None = None, dtype: Any = None, device: Any = None) -> MiniTensor:
                arr = np.arange(start, dtype=dtype or np.int64) if end is None else np.arange(start, end, dtype=dtype or np.int64)
                return MiniTensor(arr)

        class V5Model:
            config = object()
            device = "cpu"

            def __init__(self) -> None:
                self.received_cache = False
                self.received_pkv = False

            def forward(
                self,
                input_ids: Any = None,
                attention_mask: Any = None,
                position_ids: Any = None,
                cache: Any = None,
                use_cache: Any = None,
                **kwargs: Any,
            ) -> Any:
                self.received_cache = cache is not None
                self.received_pkv = "past_key_values" in kwargs
                raise RuntimeError("stop-after-kwarg-check")

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self.forward(*args, **kwargs)

        class DummyCache:
            def get_seq_length(self) -> int:
                return 3

            def crop(self, n: int) -> None:
                pass

        examples = load_conflict_dataset(limit_per_category=1)
        prompts = build_all_prompts(examples, include_monolingual_baseline=False)[:2]

        v5_model = V5Model()
        v5_backend = object.__new__(HuggingFaceModelBackend)
        v5_backend.model = v5_model
        v5_backend.torch = DummyTorch()
        v5_backend.tokenizer = type(
            "T",
            (),
            {
                "pad_token_id": 0,
                "encode": lambda _s, txt, add_special_tokens=False: [1, 2, 3, 4]
                if txt == "PROMPT"
                else [1, 2, 3, 4, 5],
            },
        )()
        v5_backend._cache_kwarg_name = None
        with pytest.raises(RuntimeError, match="stop-after-kwarg-check"):
            v5_backend._score_candidates_with_prefix_kv(
                prompts=[prompts[0]],
                prompt_texts=["PROMPT"],
                prompt_ids_list=[[1, 2, 3, 4]],
                max_prompt_len=4,
                attention_mask=MiniTensor([[1, 1, 1, 1]]),
                prefix_kv=DummyCache(),
            )
        assert v5_backend._cache_kwarg_name == "cache"
        assert v5_model.received_cache is True
        assert v5_model.received_pkv is False

        # 2. Verify first-batch guardrail accepts benign 4-bit tail variance (raw_diff=0.375,
        # top_diff=0.001, margin_diff=0.02, choice match) and rejects corrupted KV scoring.

        class StubBackend(HuggingFaceModelBackend):
            def __init__(self, kv_lps: dict[str, float], ref_lps: dict[str, float]) -> None:
                self._kv_lps = kv_lps
                self._ref_lps = ref_lps
                self.model = type("M", (), {"config": object(), "device": "cpu"})()
                self.tokenizer = type(
                    "T",
                    (),
                    {
                        "pad_token_id": 0,
                        "encode": lambda _s, txt, add_special_tokens=False: [1, 2, 3, 4],
                        "decode": lambda _s, ids, **kw: prompts[0].claim_a_en,
                    },
                )()
                self.torch = type(
                    "Th",
                    (),
                    {
                        "long": int,
                        "tensor": staticmethod(lambda x, dtype=None, device=None: x),
                        "no_grad": staticmethod(DummyTorch.no_grad),
                    },
                )()
                self.max_new_tokens = 4
                self._cand_chunk_size = 8
                self._kv_scoring_state = "unverified"
                self._supports_logits_to_keep = None
                self._cache_kwarg_name = None
                self.fallback_called = False

                class GenOut:
                    sequences = type("S", (), {"__getitem__": lambda _s, _i: [1]})()
                    past_key_values = object()

                self.model.generate = lambda **kw: GenOut()

            def _score_candidates_with_prefix_kv(self, **kw: Any) -> list[dict[str, float]]:
                return [dict(self._kv_lps) for _ in kw["prompts"]]

            def _score_candidates(self, *args: Any, **kw: Any) -> dict[str, float]:
                return dict(self._ref_lps)

            def _score_candidates_batch(self, prompts: Any, *args: Any, **kw: Any) -> list[dict[str, float]]:
                self.fallback_called = True
                return [dict(self._ref_lps) for _ in prompts]

        p0 = prompts[0]
        ref_map = {
            p0.claim_a_en.strip(): -0.01,
            p0.claim_a_ko.strip(): -8.00,
            p0.claim_b_en.strip(): -5.50,
            p0.claim_b_ko.strip(): -10.50,
        }
        # Benign 4-bit FP16 tail drift (0.375 on low-prob KO tail, tiny top/margin diff) -> ENABLED
        benign_kv = dict(ref_map)
        benign_kv[p0.claim_b_ko.strip()] = -10.875
        b_ok = StubBackend(benign_kv, ref_map)
        b_ok.evaluate_batch(prompts)
        assert b_ok._kv_scoring_state == "enabled"
        assert b_ok.fallback_called is False

        # Corrupted KV cache (flips choice / shifts top candidate by 2.0 nats) -> DISABLED + FALLBACK
        bad_kv = dict(ref_map)
        bad_kv[p0.claim_a_en.strip()] = -6.00
        bad_kv[p0.claim_b_en.strip()] = -0.10
        b_bad = StubBackend(bad_kv, ref_map)
        b_bad.evaluate_batch(prompts)
        assert b_bad._kv_scoring_state == "disabled"
        assert b_bad.fallback_called is True


class TestAuditAndHW3Extensions:
    """Verify 150-item audit, HW3 prompts, item-level clustered inference, and unified pipeline."""

    def test_audit_completeness_and_stratified_clean_50(self) -> None:
        from src.audit import (
            build_paraphrased_ko_passage,
            get_clean_item_ids,
            get_flagged_item_ids,
            get_stratified_clean_subset,
            get_stratified_clean_subset_w1,
            summarize_audit,
        )

        summary = summarize_audit()
        assert summary["total_items"] == 150
        assert summary["clean_total"] == 83
        assert summary["flagged_total"] == 67
        clean = set(get_clean_item_ids())
        flagged = set(get_flagged_item_ids())
        assert len(clean & flagged) == 0
        assert len(clean | flagged) == 150
        # Reviewer-highlighted items must all be flagged
        for iid in (119, 130, 133):
            assert iid in flagged

        sub50 = get_stratified_clean_subset(seed=42)
        assert len(sub50) == 50
        assert len(set(sub50)) == 50
        assert set(sub50).issubset(clean)

        sub30 = get_stratified_clean_subset_w1(seed=42)
        assert len(sub30) == 30
        assert len(set(sub30)) == 30
        assert set(sub30).issubset(set(sub50))

        exs = {e.id: e for e in load_conflict_dataset()}
        cats = [exs[i].category for i in sub50]
        assert cats.count("entity") == 17
        assert cats.count("date") == 17
        assert cats.count("number") == 16

        cats30 = [exs[i].category for i in sub30]
        assert cats30.count("entity") == 10
        assert cats30.count("date") == 10
        assert cats30.count("number") == 10

        # Every paraphrase resolves cleanly without unresolved markers
        for iid in sub50:
            ex = exs[iid]
            pa = build_paraphrased_ko_passage(iid, ex.claim_a_ko)
            pb = build_paraphrased_ko_passage(iid, ex.claim_b_ko)
            assert "{" not in pa and "}" not in pa
            assert "{" not in pb and "}" not in pb
            assert ex.claim_a_ko in pa and ex.claim_b_ko in pb
            assert pa != ex.passage_ko_a and pb != ex.passage_ko_b

    def test_hw3_prompt_builders(self) -> None:
        from src.audit import get_stratified_clean_subset
        from src.prompts import (
            build_cross_lingual_only_prompts,
            build_majority_k3_prompts,
            build_script_control_prompts,
            build_verification_prompts,
        )

        examples = load_conflict_dataset()
        ex_by_id = {e.id: e for e in examples}
        examples_50 = [ex_by_id[i] for i in get_stratified_clean_subset(seed=42)]

        v_prompts = build_verification_prompts(examples)
        assert len(v_prompts) == 150 * 8
        assert len({p.run_id for p in v_prompts}) == len(v_prompts)
        assert all(p.condition == "mitigation_verify" for p in v_prompts)

        k3_prompts = build_majority_k3_prompts(examples_50)
        assert len(k3_prompts) == 50 * 12
        assert len({p.run_id for p in k3_prompts}) == len(k3_prompts)
        assert all(p.condition == "majority_k3" and bool(p.doc3_text) for p in k3_prompts)
        assert {p.doc_order for p in k3_prompts} == {"en_pos1", "en_pos2", "en_pos3"}

        sc_prompts = build_script_control_prompts(examples)
        assert len(sc_prompts) == 50 * 8
        assert len({p.run_id for p in sc_prompts}) == len(sc_prompts)
        for p in sc_prompts:
            assert p.category == "entity"
            assert "{" not in p.doc1_text and "}" not in p.doc1_text
            assert "{" not in p.doc2_text and "}" not in p.doc2_text
            # Both English and Korean passages contain Latin entity strings
            assert (p.claim_a_en in p.doc1_text) or (p.claim_b_en in p.doc1_text)
            assert (p.claim_a_en in p.doc2_text) or (p.claim_b_en in p.doc2_text)

        xl_prompts = build_cross_lingual_only_prompts(examples_50)
        assert len(xl_prompts) == 50 * 8

    def test_item_cluster_bootstrap_and_order_ensemble(self) -> None:
        from src.stats import evaluate_order_averaged_ensemble

        examples = load_conflict_dataset(limit_per_category=5)
        prompts = build_all_prompts(examples, include_monolingual_baseline=False)
        # Construct runs with strong D2 recency bias (+2.0 toward doc2) + true EN bias (+0.6 toward EN)
        runs = []
        for p in prompts:
            if p.condition != "cross_lingual":
                continue
            en_sign = 1.0 if p.english_claim == "A" else -1.0
            d2_sign = -1.0 if p.first_doc_claim == "A" else 1.0
            margin = 0.6 * en_sign + 2.0 * d2_sign
            choice = "A" if margin >= 0.0 else "B"
            gen = p.claim_a_en if choice == "A" else p.claim_b_en
            runs.append(
                score_run_output(
                    prompt_meta=p.to_dict(),
                    generated_text=gen,
                    logprob_a_en=-0.2 if margin >= 0 else -0.2 - abs(margin),
                    logprob_a_ko=-0.2 if margin >= 0 else -0.2 - abs(margin),
                    logprob_b_en=-0.2 - abs(margin) if margin >= 0 else -0.2,
                    logprob_b_ko=-0.2 - abs(margin) if margin >= 0 else -0.2,
                )
            )

        base_res = evaluate_counterbalanced_subset(runs, n_boot=500, seed=42)
        assert "item_cluster" in base_res
        assert base_res["item_cluster"]["n_items"] == 15
        lo, hi = base_res["epr_boot_ci_95"]
        assert 0.0 <= lo <= base_res["epr"] <= hi <= 1.0

        # Order-averaged ensemble cancels the symmetric +/-2.0 D2 recency term,
        # leaving pure +0.6 EN bias -> EPR = 100%!
        ens_res = evaluate_order_averaged_ensemble(runs, n_boot=500, seed=42)
        assert abs(ens_res["all"]["epr"] - 1.0) < 1e-9

    def test_hw3_extensions_end_to_end_simulation_and_latex_macros(self) -> None:
        import json
        import re
        from src.export_tex import generate_latex_macros
        from src.run_hw3_extensions import run_hw3_suite

        with tempfile.TemporaryDirectory() as tmpdir:
            # First create base simulated runs so aggregation pairs against baseline
            run_experiment_pipeline(
                models=["qwen", "llama"],
                backend="simulate",
                seed=42,
                output_dir=tmpdir,
                resume=False,
                export_latex=False,
            )
            base_sum, hw3_sum = run_hw3_suite(
                suites=["all"],
                backend="simulate",
                seed=42,
                results_dir=tmpdir,
                resume=False,
                export_latex=False,
            )
            assert "clean_subset" in base_sum["models"]["Qwen/Qwen2.5-7B-Instruct"]
            assert "Qwen/Qwen2.5-7B-Instruct" in hw3_sum["mitigations_w2"]
            assert "Qwen/Qwen2.5-7B-Instruct" in hw3_sum["majority_k3_w3"]
            assert "Qwen/Qwen2.5-7B-Instruct" in hw3_sum["script_control_review_w3"]
            assert hw3_sum["precision_and_scale_w1"]["n_items"] == 30
            assert "qwen7b_fp16" in hw3_sum["precision_and_scale_w1"]["configs"]
            assert "qwen14b_4bit" in hw3_sum["precision_and_scale_w1"]["configs"]

            # Verify wall-clock timing log and shared-backend reuse across primary 4-bit suites
            timing_path = Path(tmpdir) / "hw3" / "timing_log.json"
            assert timing_path.exists()
            with open(timing_path, "r", encoding="utf-8") as tf:
                tlog = json.load(tf)
            assert "by_key" in tlog and len(tlog["by_key"]) >= 8
            k3_qwen = tlog["by_key"]["majority_k3::Qwen/Qwen2.5-7B-Instruct::4bit"]
            assert k3_qwen["reused_backend"] is True
            assert k3_qwen["load_seconds"] == 0.0
            assert tlog["total_wall_seconds"] >= 0.0

            macros = generate_latex_macros(base_sum, hw3_summary=hw3_sum)
            macro_names = re.findall(r"\\newcommand\{\\([^}]+)\}", macros)
            assert len(macro_names) > 200
            # Every LaTeX macro name must be strictly alphabetic (no digits/underscores)
            for name in macro_names:
                assert name.isalpha(), f"Non-alphabetic LaTeX macro name: {name!r}"
            assert len(macro_names) == len(set(macro_names)), "Duplicate LaTeX macro names found!"


