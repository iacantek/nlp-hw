# Language Bias in Conflicting Multilingual RAG Evidence

This repository contains the benchmark dataset, item-level factual audit, evaluation pipeline, statistical analysis suite, Google Colab notebook, run logs, and ACL LaTeX manuscript for **"Language Bias in Conflicting Multilingual RAG Evidence"** (CSE4057 Final Paper).

## Licenses

- **Source Code (`src/`, tests, scripts):** Licensed under the **MIT License** ([`LICENSE`](LICENSE)).
- **Benchmark Dataset & Audit Metadata (`src/data/mkqa_conflict_150.json`, `src/data/mkqa_conflict_150_audit.json`):** Derived from the Apple Multilingual Knowledge Questions and Answers (MKQA) dataset (Longpre et al., 2021; distributed under CC BY-SA 3.0). In compliance with its ShareAlike terms, `MKQA-Conflict-150` and its audit metadata are released under **Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)** ([`src/data/LICENSE`](src/data/LICENSE)).

## Repository Structure

```text
nlp-hw/
├── src/
│   ├── __init__.py
│   ├── korean_utils.py            # Korean particle resolution (은/는, 이/가, 을/를, 과/와, 으로/로, 이라고/라고) & script checks
│   ├── build_dataset.py           # Deterministic builder for MKQA-Conflict-150
│   ├── audit.py                   # Complete 150-item audit (Clean-83, stratified Clean-50/30, 50 paraphrased KO templates)
│   ├── dataset.py                 # Dataset loader and integrity validator
│   ├── prompts.py                 # Prompt builders: base, verification prompting (W2), k=3 majority (W3), Latin-in-KO control
│   ├── models.py                  # Hugging Face T4 GPU engine (4-bit NF4 / FP16, shared-KV prefix scoring, VRAM cleanup)
│   ├── scoring.py                 # Dual response scoring (exact extraction + concept-marginalized log-probabilities)
│   ├── stats.py                   # Item-cluster bootstrap (B=10,000), item t/Wilcoxon/perm, GEE logistic, McNemar, paired deltas
│   ├── run_experiment.py          # Core 4,200-run evaluation runner with JSONL checkpointing & resume
│   ├── run_hw3_extensions.py      # Unified 6,240-run HW3 extension runner (W1 precision/scale, W2 mitigations, W3 k=3, script control)
│   ├── export_tex.py              # Automated exporter from results JSONs to LaTeX macros (00_results_macros.tex)
│   ├── colab_runner.ipynb         # End-to-end Google Colab T4 GPU notebook (82.1 min total wall-clock)
│   ├── data/
│   │   ├── LICENSE                # CC BY-SA 3.0 dataset license & MKQA attribution
│   │   ├── mkqa_conflict_150.json # 150-item EN-KO conflict benchmark (50 Entity, 50 Date, 50 Number)
│   │   └── mkqa_conflict_150_audit.json # Item-by-item factual audit (83 clean, 8 mislabeled, 16 time-dependent, 43 ambiguous)
│   └── tests/
│       └── test_pipeline.py       # 22 unit, property, KV-cache, and end-to-end test suites (1,800+ assertions)
├── results/
│   ├── runs_*.jsonl               # Full 4,200 base GPU runs (Qwen2.5-7B & Llama-3.1-8B)
│   ├── experiment_results.json    # Aggregated All-150 & Clean-83 statistics
│   ├── hw3_results.json           # Aggregated W1, W2, W3, and Latin-in-KO statistics
│   └── hw3/                       # Full 6,240 HW3 extension JSONLs, timing logs, and Colab environment snapshot
├── docs/
│   └── tex/
│       ├── acl_latex.tex          # Camera-ready ACL LaTeX manuscript (8 pages main text, 13 pages total)
│       ├── custom.bib             # Verified BibTeX bibliography
│       └── tex/                   # Modular section files and auto-generated 00_results_macros.tex
├── requirements.txt               # Exact pinned package versions verified on Google Colab T4
├── pytest.ini                     # Pytest configuration
└── LICENSE                        # MIT code license
```

## Environment & Models Evaluated

- **Hardware (Full GPU Execution):** Google Colab Free Tier — single NVIDIA Tesla T4 GPU (14.56 GB usable VRAM, CUDA 13.0).
- **Exact Pinned Environment (Python `3.13.16`; see [`results/hw3/env_versions.json`](results/hw3/env_versions.json) and [`results/hw3/colab_pip_freeze.txt`](results/hw3/colab_pip_freeze.txt)):**
  - `torch==2.14.1` (`2.14.1+cu130` on Colab CUDA 13.0)
  - `transformers==5.24.1`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`
  - `scipy==1.16.3`, `numpy==2.4.6`, `statsmodels==0.15.0`, `pytest==9.2.0`
- **Exact Checkpoints Evaluated (10,440 GPU runs total; `--seed 42`):**
  - `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 + FP16 diagnostic)
  - `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 + FP16 diagnostic)
  - `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4 scale ablation)
  - `unsloth/Meta-Llama-3.1-8B-Instruct` (open-weight mirror of `meta-llama/Llama-3.1-8B-Instruct`; 4-bit NF4 + FP16 diagnostic)
  - `unsloth/Llama-3.2-3B-Instruct` (open-weight mirror of `meta-llama/Llama-3.2-3B-Instruct`; 4-bit NF4 + FP16 diagnostic)

## Reproducing All Results and Paper Tables

### 1. Local Verification & Instant Macro Regeneration (CPU, ~20s)

All JSONL inference logs from Google Colab T4 are included under `results/` and `results/hw3/`. To verify all unit tests and deterministically recompute every paper table and LaTeX macro without a GPU:

```bash
pip install -r requirements.txt
python3 -m pytest src/tests/test_pipeline.py -v
python3 src/run_hw3_extensions.py --analyze-only --output-dir results --export-latex
```

This refreshes `results/experiment_results.json`, `results/hw3_results.json`, and `docs/tex/tex/00_results_macros.tex`.

### 2. Full End-to-End GPU Reproduction on Google Colab (T4, 82.1 min)

1. Open [`src/colab_runner.ipynb`](src/colab_runner.ipynb) in [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → T4 GPU**.
2. _(Optional)_ Add `HF_TOKEN` under Colab **Secrets** to pull gated `meta-llama/*` repositories directly; if omitted, the runner automatically uses the verified open-weight `unsloth/*` mirrors.
3. Click **Runtime → Run all**. The notebook installs pinned dependencies, runs all 22 pytest suites, executes the full 6,240-run HW3 extension suites with subprocess VRAM isolation and verified shared-KV-cache prefix scoring (`kv=enabled` across all 9 model–precision configs; `82.1 min` total wall-clock), recomputes all statistics and LaTeX macros, and exports `hw3_results_bundle.zip`.

### 3. Compiling the ACL LaTeX Manuscript

```bash
cd docs/tex
pdflatex acl_latex.tex && bibtex acl_latex && pdflatex acl_latex.tex && pdflatex acl_latex.tex
```
