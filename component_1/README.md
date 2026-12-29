# Component 1 — OG-UST v3 | Notebook edition

The active research workflow is in `notebooks/`. Core reusable neural model, metric, calibration, and dataset functions remain in `src/`. The notebooks call these directly; no terminal training runner or legacy notebooks are required. The scientific architecture remains OG-UST v3.

## Setup on Windows (VS Code)

Open the extracted `component_1` folder. Use the existing working Python 3.14.2 virtual environment, or create a fresh one with `py -3.14 -m venv .venv`. Install dependencies (including Jupyter kernel and plotting support):

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-final.txt
.\.venv\Scripts\python.exe -m pip check
```

Install the VS Code Python and Jupyter extensions. In the notebook's **Select Kernel**, choose the project's `.venv\Scripts\python.exe`. If a registered kernel is needed:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name ogust-v3 --display-name "OG-UST v3 (.venv)"
```

## Execution order

| Notebook | Purpose |
|---|---|
| 01_Data_Preparation.ipynb | Environment, 38 tests, benchmark rebuild, EDA and support audit |
| 02_Annotation_and_External_Data.ipynb | Ontology review, human annotation, rare-label enrichment, independent test preparation; gated by switches |
| 03_Main_Training_and_Ablations.ipynb | B1–B6, OG-UST, ablation, sentiment, calibration, statistical summary |
| 04_Low_Resource_Experiments.ipynb | Both target directions and four fractions; no duplicate main experiments |
| 05_Results_Analysis_and_Bundle.ipynb | Results, charts, diagnostics and upload ZIP |
| 06_Final_Inference_and_Export.ipynb | Validated checkpoint inference and real C2–C4 outputs |

For the initial exploratory benchmark, run 01 → 03 → 04 → 05. Notebook 02 is required before confirmatory external testing (set `DATASET='external'` in 03 once ready); 06 needs a chosen real checkpoint and verified shared data. All training notebooks default to batch 4, 8 epochs and seeds 42/43/44. Optional `MODE='quick'` in 03 is solely a smoke experiment, not evidence of superiority. Use CUDA if available; CPU-only can be extremely slow. First pretrained run requires internet access to the model repository.

Run cells in order. Each training initialization creates a unique output directory; completed job markers prevent overwrite within the same live kernel. On failure preserve partial files, then archive only the incomplete job folder before retrying that cell, or start a new run. Do not reset configuration halfway through a run. 05 can bundle partial results for troubleshooting; it does not plot partial or quick runs as scientific evidence. The bundle excludes model checkpoints and review-text CSVs by default; check remaining pseudonymous IDs and paths before sharing.

The raw, processed, final and current benchmark data are kept for reproducibility. Two historical prediction CSVs in `tests/fixtures/historical/` are required for the regression test, not new experimental results. Keep the original ZIP as a historical evidence archive. `FINAL_RESEARCH_GUIDE.md` specifies the research protocol and limitations. No new human annotations, approved ontology, real trained checkpoints or confirmatory outcomes are supplied.
