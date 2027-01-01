# QIWSN: A Lightweight Wavelet-Conditioned Network for Hiding Brain MRI in Natural Images

Companion repository of code, per-run result files, training logs, saved test-pair samples, and generated figures for the manuscript:

> **QIWSN: A Lightweight Wavelet-Conditioned Network for Hiding Brain MRI in Natural Images — Fidelity, Training Stability, Robustness and Detectability**  
> Linu Tess Antony, S. N. Kumar, J. Rajasingh, J. Abhishek, and S. Kannadashan.

## Repository contents

| Path | Description |
|---|---|
| `results/` | Raw outputs of all **16 runs** reported in the manuscript (`*_seed*.json`), 9 saved test-pair arrays (`samples_*_seed*.npz`), summary (`RESULTS_SUMMARY.txt`), generated LaTeX macros (`numbers.tex`), and LaTeX tables (`tab_*.tex`). |
| `logs/` | Complete epoch-by-epoch training and evaluation logs for all 16 runs (`*_seed*.log`). |
| `figures/` | Publication figures generated directly from `results/` and `logs/` by `code/make_tables.py`. |
| `code/make_tables.py` | Aggregates `results/*.json`, `logs/*.log`, and `results/samples_*.npz` into `results/numbers.tex`, `results/tab_*.tex`, and `figures/fig_*.pdf`. |
| `code/qiwsn.py` | Earlier reference training/evaluation script (architecture, Haar DWT, orthogonal patch map, losses, evaluation, independent KV-filter steganalyzer, efficiency profiling). Parameter counts match all 16 reported runs exactly. |
| `code/run_all.sh` | Shell runner covering the 16 experiments in the manuscript. |
| `code/v2_patched/` | Subsequent patched revision (`qiwsn.py`, `make_tables.py`, `inspect_data.py`, `report.py`, `run_all.sh`, `RUN_ME.ipynb`) adding MD5 content deduplication, in-memory image caching, independent cover/secret splits, restart logic, fidelity-loss warm-up (`--ramp`), and balanced checkpoint selection. **Not** the script that produced `results/`. |

## Provenance note

The exact intermediate v1 training script that produced `results/` (which added restarts, adversary/quantisation warm-ups, `lr=5e-4`, and independent cover/secret splits to `code/qiwsn.py`) was not archived. Every run's complete hyperparameter dictionary (`args`), restart history (`attempts`), validation history (`history`), test metrics (`test`), robustness results (`robust`), steganalysis metrics/ROC (`steganalysis`), and efficiency measurements (`efficiency`) are preserved verbatim in `results/*.json` and `logs/*.log`.

`code/make_tables.py` is the exact script that regenerates every table, macro, and figure in the manuscript from `results/` and `logs/`.

## Datasets

Neither dataset is redistributed here. Both are publicly available on Kaggle (accessed 13 November 2026; licence: *Data files © Original Authors*):

- **Covers (73 rose photographs):** Muhammed Tausif, *Rose Flowers*, `muhammedtausif/rose-flowers` — https://www.kaggle.com/datasets/muhammedtausif/rose-flowers
- **Secrets (228 unique brain-MRI slices; 141 tumour, 87 no-tumour):** Navoneel Chakrabarty, *Brain MRI Images for Brain Tumor Detection*, `navoneel/brain-mri-images-for-brain-tumor-detection` — https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection

The downloaded brain-MRI archive shipped the dataset twice (506 files across `brain_tumor_dataset/` and loose `yes/`/`no/` folders). Dropping the redundant copy left 253 images (155 tumour, 98 no-tumour); MD5 content deduplication then removed 25 byte-identical duplicate files (14 tumour, 11 no-tumour) across 22 within-class groups (20 pairs, one triple, one quadruple) to yield 228 unique slices.

## Regenerating tables and figures

```bash
python code/make_tables.py --results results --logs logs --figures figures
```

Requires `numpy`, `matplotlib`, and `scipy`.

## Summary of reported results (`results/`)

- **16 runs total:** 9 learned (`full` seeds 0–2, `no_quantum`, `gauss_quantum`, `no_adv`, `no_resid`, `no_wloss`, `ddh`), 7 failed to escape the trivial no-hiding plateau (`b8`, `b32`, `b64`, `no_attn`, `no_wavelet`, `no_wlat`, `robust`).
- **Full model (3 seeds, 47 held-out pairs):** stego PSNR `32.75 ± 0.50` dB (SSIM `0.923`), recovered-MRI PSNR `33.50 ± 1.11` dB (foreground `31.81` dB, SSIM `0.968`), `1.06 M` parameters, `7.65` GFLOPs, `18.1` ms median latency, `88` MB peak GPU memory.
- **Independent KV-filter CNN steganalyzer:** accuracy `1.000`, AUC `1.000` (`P_E = 0.000`) on all 9 runs that hide data.
- **Robustness:** survives mild Gaussian noise; fails under JPEG (including QF 95), blur (`σ ≥ 1`), and down/up-sampling.
