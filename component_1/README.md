# Component 1 — OG-UST v3 research execution package

**Research scope:** Ontology-guided, uncertainty-aware selective transfer for smartphone/laptop aspect-based sentiment analysis, with joint aspect–sentiment reliability estimation.

This package implements the research experiments, not a completed empirical claim. Real pretrained RoBERTa training, independent human annotations, ontology expert review, and final confirmation are pending. The v2 archive and old B1–B4 results are historical only; do not compare their scores directly with v3's expanded benchmark and changed selection protocol.

## VS Code quick start (Windows PowerShell)

Open the extracted `component_1` folder (the folder containing `run_research.py`) in VS Code. Use a 64-bit Python 3.11 environment; choose the `.venv` interpreter. If using an NVIDIA GPU, install a compatible CUDA-enabled PyTorch wheel according to the official PyTorch installation selector before the other dependencies. The first real run needs internet to download the pretrained model; a CPU run is possible but full experiments are expensive.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-final.txt
.\.venv\Scripts\python.exe run_research.py check
.\.venv\Scripts\python.exe run_research.py smoke --batch 4
.\.venv\Scripts\python.exe run_research.py bundle
```

**Stop after smoke and inspect results.** Upload `c1_results_*.zip` for review. A smoke run uses small samples and 1 epoch; scores are not research results. If smoke completes and the environment is suitable, run:

```powershell
.\.venv\Scripts\python.exe run_research.py main --batch 8 --epochs 8 --seeds 42 43 44
.\.venv\Scripts\python.exe run_research.py low --batch 8 --epochs 8 --seeds 42 43 44
.\.venv\Scripts\python.exe run_research.py bundle
```

Reduce batch to 4 or 2 if CUDA runs out of memory; keep settings matched across comparisons and document any change. Use a distinct `--run-id` when retrying. There is no automatic checkpoint-resume. Avoid running `all` before smoke validation; low-resource experiments train many models. Bundle omits checkpoint weights by default. Keep trained weights locally.

## Research workflow

Read `FINAL_RESEARCH_GUIDE.md` for data/ontology review, annotation, augmentation, external evaluation, metrics, and handoff. The default benchmark is `data/research_benchmark`, which includes 4,221 reviews and explicitly mapped out-of-scope examples. The original `data/final` is preserved. The ontology is unchanged to preserve the approved label schema until reviewed. `OGUST_PLAN.md`, Colab notebooks, and archived B1–B4 guides describe earlier iterations, not the default v3 execution path.

## What was verified

- Original unit tests plus four new v3 tests passed (38 total; one existing PyTorch warning).
- A tiny, offline mock-encoder integration run exercised B1/B2, B5/B6, OG-UST, shuffled/uncertainty controls, sentiment, joint confidence, low-resource evaluation and aggregate outputs. It is a code-path test only; no mock scores are included.
- Real pretrained model training/download and GPU runs were not performed in the authoring environment (Transformers unavailable). Human gold labels and expert approval are not included.
