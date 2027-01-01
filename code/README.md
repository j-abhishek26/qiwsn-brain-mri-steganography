# QIWSN reproducibility package

| file | purpose |
|---|---|
| `qiwsn.py` | model, training, evaluation, ablation switches, steganalysis, efficiency (one run per call) |
| `run_all.sh` | runs all 16 experiments used in the paper, then calls `make_tables.py` |
| `make_tables.py` | turns `results/*.json` into `results/tab_*.tex`, `results/numbers.tex`, `figures/fig_*.pdf` |

## Workflow
1. Upload `qiwsn.py`, `make_tables.py`, `run_all.sh` to a Kaggle notebook (GPU + Internet on), add your dataset.
2. `!bash run_all.sh` (about 16 runs; with base=16 and 100 epochs expect roughly 15-30 min per run on a T4 - adjust `EP`).
3. Download `results/` and `figures/` into the LaTeX folder (`results/` next to `main.tex`).
4. Compile: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
   Red `TBD` markers disappear as tables fill in. Set `\draftfalse` in `main.tex` when done.

## NOTE (results version)
The results in `results/` were produced by a modified training script that is not included here (see JOURNAL_RECOMMENDATION_AND_NOTES.md). `make_tables.py` matches that result schema.

## Earlier note
The scripts were syntax-checked and the tensor logic (Haar analysis, patch orthogonal map, reshape round-trip) was verified
in NumPy, but training was **not run** (no GPU, no dataset in the authoring environment). Expect to fix small runtime issues
on first launch (e.g. PyTorch version differences).
