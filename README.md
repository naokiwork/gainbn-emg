# GainBN: calibration-free cross-subject EMG gesture recognition

Gain augmentation + adaptive batch normalization (AdaBN) for recognizing hand gestures from
**new users** on the UCI *EMG data for gestures* dataset (36 subjects, 8-channel MYO armband, 6 gestures).
No labeled data from the new user, no calibration gestures, no change to network weights.

![Method overview](paper/hero.png)

## How it works
1. **Train** a small 1D-CNN (~46k parameters) on labeled windows from the training subjects, multiplying each channel by a random gain in U(0.7, 1.3).
2. **Deploy** on a new subject: reset and re-estimate every BatchNorm layer's mean/variance on that subject's *unlabeled* windows (AdaBN, Li et al. 2016), then predict with the same weights.

## Results

Leave-one-subject-out, 6 gestures, 250 ms windows, 50 ms step (the protocol used by EMGBench and CSIN).
Our rows: mean over 36 held-out subjects, 3 seeds.

| Method | Accuracy (%) | Macro-F1 (%) | Worst subject (%) |
|---|---|---|---|
| EMGBench, EfficientNet/STFT (Yang et al., 2024)* | 78.2 | – | – |
| CSIN (Rafiei & Mousavi, 2026)* | 84.48 | – | 22.36 |
| TD features + LDA | 80.64 | 78.96 | 29.7 |
| 1D-CNN | 83.08 | 81.83 | 35.9 |
| 1D-CNN + gain aug. | 83.47 | 82.28 | 36.4 |
| 1D-CNN + AdaBN | 87.78 | 87.55 | 33.7 |
| **GainBN (ours)** | **88.21** | **87.96** | 34.2 |

\* Numbers copied from the papers, not re-run. Their preprocessing differs from ours, and our unadapted CNN already scores above EMGBench's number, so only the rows we re-ran under one pipeline are a controlled comparison.

GainBN improves 28 of 36 subjects over the unadapted CNN (Wilcoxon p = 6e-6). Adaptation does **not** help the hardest subjects.

**Fixed subject split of TinyMyo** (train on subjects 1–24, test on 31–36; subjects 11 and 30 excluded; 5 seeds):

| Method | Window | Accuracy (%) |
|---|---|---|
| TinyMyo (Fasulo et al., 2025/26)*: pretrained foundation model | 5 s | 97.1 ± 0.27 |
| 1D-CNN | 250 ms | 88.08 ± 0.54 |
| **GainBN (ours)** | 250 ms | **95.16 ± 0.36** |

GainBN is about 2 points below TinyMyo. It uses windows 20× shorter, no external pre-training data, and about 46k parameters.

**Ablation** (subject-grouped 6-fold CV, 200 ms windows, 5 seeds; see `paper/table_ablation.tex`):
- AdaBN: +4.5 points.
- Gain augmentation: about +0.2 points on its own and +0.5 points on top of AdaBN.
- Circular electrode-shift ("rotation") augmentation: about −4 points.

![Per-subject accuracy](paper/loso_subjects.png)

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python bash scripts/reproduce.sh     # downloads data, runs all experiments (~1.5 h on Apple M4 Pro)
cd paper && tectonic main.tex                    # or pdflatex + bibtex
```
Runs on CPU, CUDA is not required; Apple-silicon GPUs (MPS) are used automatically.
Every run is logged with timestamp, protocol, method, fold or subject, seed, accuracy and macro-F1 in `results/runs.csv` (6-fold), `results/runs_loso.csv` (LOSO) and `results/runs_fixed.csv` (fixed split).

| Path | Contents |
|---|---|
| `code/data.py` | Loading and windowing (label-pure windows, gestures 1–6) |
| `code/run.py` | Classical baselines, CNN, augmentations, AdaBN; 6-fold ablation |
| `code/loso.py` | Leave-one-subject-out protocol |
| `code/fixed_split.py` | Fixed subject split of TinyMyo |
| `code/summarize*.py`, `code/hero.py` | Tables and figures for the paper |
| `paper/` | LaTeX source, figures, generated tables |

## Data
Krilova N., Kastalskiy I., Kazantsev V., Makarov V. A., Lobov S. *EMG Data for Gestures*. UCI Machine Learning Repository, 2018. doi:10.24432/C5ZP5C (CC BY 4.0).
Lobov S. et al. *Latent Factors Limiting the Performance of sEMG-Interfaces*. Sensors 18(4):1122, 2018.

## How to cite
See `CITATION.cff`, or:
```bibtex
@misc{gainbn2026,
  author = {[Author Name]},
  title  = {Calibration-Free Cross-Subject Gesture Recognition from Armband EMG via Gain Augmentation and Adaptive Batch Normalization},
  year   = {2026},
  note   = {[arXiv ID / venue]}
}
```

## License
Code: MIT (see `LICENSE`). The dataset keeps its own CC BY 4.0 license and is not redistributed here.
