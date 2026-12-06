# Adaptive Test-Time Training & Uncertainty-Aware MLP Bottlenecks for Real-Time Polyp Segmentation

A systematic 15-architecture benchmark and mechanistic study of modern Multilayer Perceptron (MLP) bottlenecks for colonoscopy polyp segmentation on **Kvasir-SEG**, evaluated against matched **CNN (`conv_anchor`)** and **Transformer (`mhsa_anchor`)** controls across in-distribution clinical metrics, synthetic endoscope corruptions, and **698 real unseen hospital frames** (**CVC-ClinicDB**, **CVC-ColonDB**, **ETIS-LaribPolypDB**, and **CVC-300**).

---

## Key Highlights

* **Flagship Architecture (`hybrid_v4`):** Replaces self-attention in the segmentation bottleneck with a dual **Test-Time Training MLP (`TTT-MLP`)** sandwich around a **Spatial Gating (`gMLP`)** block (`TTT-MLP → gMLP → TTT-MLP`), paired with a noise-robust **`NormedResidualTabMHead`** for pixel-wise epistemic uncertainty.
* **Pareto-Optimal Clinical Safety & Efficiency:** Achieves **0.9010 Test Dice**, **21.57 px HD95** (#1 overall), and **94.5% Lesion Recall@0.5** (#1 overall) on Kvasir-SEG while using **fewer parameters (9.64M)** than both `mhsa_anchor` (10.10M) and `conv_anchor` (11.41M) and running at **77.4 FPS** (2.5× faster than the 30 FPS clinical real-time threshold).
* **Statistically Significant Cross-Hospital Generalization:** Trained *only* on 700 Kvasir-SEG images at $256 \times 256$, `hybrid_v4` leads all evaluated models on **698 unseen cross-hospital frames** (**0.7622 Mean External Dice**, $+2.53\%$ over Transformer, $p = 1.12 \times 10^{-7}$), including a **+5.05% Dice** gain ($p = 2.90 \times 10^{-7}$) over Transformer and **+3.98% Dice** ($p = 8.07 \times 10^{-4}$) over CNN on the notoriously difficult **ETIS-LaribPolypDB** small-polyp benchmark.
* **Clinically Validated Uncertainty Triage:** `NormedResidualTabMHead` achieves **0.9150 Error-Uncertainty AUROC** (ECE `0.0217`) on Kvasir-SEG and **0.9504–0.9853 AUROC** zero-shot on unseen hospital datasets (`ETIS-LaribPolypDB` and `CVC-300`), enabling automated flagging of ambiguous polyp borders.
* **Mechanistic Insights Across 15 Architectures:**
  * **Router Fragility (`sparse_moe`):** Ranks #1 on clean Kvasir-SEG (`0.9030` Dice), but drops to #9 on unseen hospitals (`0.7452`) with the worst external boundary error (`42.64 px` Mean HD95) and collapses under sensor noise (`0.6304`).
  * **Standalone Speed Champion (`swiglu`):** Fastest model in the suite (**119.3 FPS**), ranking #2 Clean (`0.9021`), #3 Cross-Hospital (`0.7503`), and #1 on `CVC-ClinicDB` (`0.7921`), though with higher boundary error on tiny ETIS polyps (`70.82 px` HD95).
  * **Synthetic vs. Real Shift Divergence (`vanilla_mlp`):** Point-wise MLPs resist synthetic Gaussian noise (`0.7188`, #2 OOD) because they do not spread pixel noise spatially, yet fall to #12 on real unseen hospitals (`0.7334` Mean Ext, `0.6003` ETIS).
  * **Coordinate Encoding Limitation (`coord_siren`):** Ranks last on both clean (`0.8878`) and cross-hospital (`0.7274`) benchmarks, showing that explicit spatial coordinate priors hurt generalization when polyp locations vary freely across endoscopic views.

---

## Architecture Overview

All 15 benchmarked models share an identical **ResNet34 (`timm`)** encoder (or scratch 4-stage UNet for Track A inductive-bias studies), checkerboard-free bilinear upsampling decoder with deep supervision, **Structure Loss** (boundary-weighted BCE + weighted IoU), **Pre-RMSNorm**, $1/\sqrt{2L}$ residual scaling, and $\mu$**P-style AdamW** optimization.

```text
Input Colonoscopy Frame (3 × 256 × 256)
        │
        ▼
Pretrained ResNet34 Encoder (Stages 0–3 → 256 × 16 × 16 bottleneck, S = 256 tokens)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                hybrid_v4 MLP Bottleneck                  │
│  1. TTT-MLP Block (2-step FP32 per-image fast-weight GD) │
│  2. gMLP Block    (Spatial Gating Unit token mixing)     │
│  3. TTT-MLP Block (2-step FP32 per-image refinement)     │
└──────────────────────────────────────────────────────────┘
        │
        ▼
Bilinear UNet Decoder + Deep Supervision (Skip Connections f2, f1, f0)
        │
        ▼
NormedResidualTabMHead (GroupNorm + Linear Conv1×1 Anchor + K=4 Residual BatchEnsemble)
        │
        ├──► Mean Probability Map ──► Polyp Segmentation Mask
        └──► Member Std Map       ──► Epistemic Uncertainty & Low-Confidence Triage Flag
```

### Benchmarked Bottleneck Variants (15 Total)

* **Control Anchors (2):** `conv_anchor` (Residual Conv2D), `mhsa_anchor` (Multi-Head Self-Attention / ViT)
* **Standalone MLPs (9):** `vanilla_mlp`, `swiglu`, `sparse_moe` (Top-$k$ routed + shared expert), `mlp_mixer`, `gmlp`, `kan` (Fast-KAN RBF), `coord_siren` (Fourier + SIREN), `ttt_mlp` (Test-Time Training), `tabm_ensemble` (BatchEnsemble)
* **Mechanistic Hybrids (4):** `hybrid_v2` (`gMLP → KAN → TTT + TabM`), `gtt_lite` (`gMLP → TTT + TabM`), `hybrid_v3` (`gMLP → SwiGLU → TTT + TabM`), **`hybrid_v4`** (`TTT → gMLP → TTT + NormedResidualTabMHead`)

---

## Benchmark Results

### 1. In-Distribution Kvasir-SEG (Held-Out Blind Test Set, $n = 200$, ResNet34 @ $256 \times 256$)

| Rank | Variant | Test Dice $\uparrow$ | Test mIoU $\uparrow$ | HD95 (px) $\downarrow$ | Small Dice $\uparrow$ | Recall@0.5 $\uparrow$ | Params (M) $\downarrow$ | GPU ms/img $\downarrow$ | FPS $\uparrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `sparse_moe` | **0.9030** | **0.8416** | 22.57 | 0.9039 | 0.920 | 11.02 | 12.60 | 79.3 |
| 2 | `swiglu` | 0.9021 | 0.8401 | 22.84 | 0.9020 | 0.930 | 10.13 | **8.39** | **119.3** |
| 3 | **`hybrid_v4`** | 0.9010 | 0.8376 | **21.57** | 0.8956 | **0.945** | 9.64 | 12.92 | 77.4 |
| 4 | `mlp_mixer` | 0.8980 | 0.8342 | 22.59 | 0.9007 | 0.925 | 9.71 | 8.89 | 112.5 |
| 5 | `hybrid_v3` | 0.8974 | 0.8333 | 22.47 | 0.9033 | 0.930 | 9.75 | 11.29 | 88.6 |
| 6 | `mhsa_anchor` | 0.8974 | 0.8372 | 23.61 | 0.8970 | 0.925 | 10.10 | 9.93 | 100.7 |
| 7 | `hybrid_v2` | 0.8966 | 0.8347 | 22.58 | 0.9125 | 0.930 | 10.07 | 11.51 | 86.9 |
| 8 | `vanilla_mlp` | 0.8965 | 0.8342 | 24.62 | 0.9067 | 0.920 | 10.10 | 10.81 | 92.5 |
| 9 | `tabm_ensemble` | 0.8955 | 0.8319 | 23.29 | **0.9129** | 0.925 | 9.59 | 8.45 | 118.3 |
| 10 | `conv_anchor` | 0.8928 | 0.8297 | 23.64 | 0.9109 | 0.905 | 11.41 | 8.84 | 113.2 |
| 11 | `ttt_mlp` | 0.8917 | 0.8288 | 23.13 | 0.8803 | 0.920 | **9.38** | 12.06 | 82.9 |
| 12 | `gmlp` | 0.8891 | 0.8256 | 24.20 | 0.8880 | 0.910 | 9.57 | 11.45 | 87.3 |
| 13 | `kan` | 0.8887 | 0.8226 | 22.97 | 0.9010 | 0.915 | 10.23 | 9.42 | 106.2 |
| 14 | `gtt_lite` | 0.8884 | 0.8233 | 22.72 | 0.9074 | 0.915 | 9.48 | 10.72 | 93.3 |
| 15 | `coord_siren` | 0.8878 | 0.8219 | 24.91 | 0.8999 | 0.910 | 9.74 | 8.78 | 113.9 |

---

### 2. Zero-Shot Synthetic Endoscope Stress Test (All 15 Models, $n = 200$)

| Rank | Variant | Clean Dice | Specular Glare | Motion Blur | Color Shift | Gaussian Noise | Mean OOD Dice $\uparrow$ | Drop (%) $\downarrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`hybrid_v4`** | 0.9010 | **0.8845** | **0.8308** | 0.8961 | **0.7238** | **0.8338** | **6.72%** |
| 2 | `vanilla_mlp` | 0.8965 | 0.8779 | 0.8000 | 0.8972 | 0.7188 | 0.8235 | 7.30% |
| 3 | `ttt_mlp` | 0.8917 | 0.8760 | 0.8162 | 0.8889 | 0.7083 | 0.8224 | 6.93% |
| 4 | `swiglu` | 0.9021 | 0.8787 | 0.8151 | 0.8963 | 0.6978 | 0.8220 | 8.01% |
| 5 | `gmlp` | 0.8891 | 0.8711 | 0.8063 | 0.8854 | 0.6984 | 0.8153 | 7.38% |
| 6 | `conv_anchor` | 0.8928 | 0.8768 | 0.8075 | 0.8881 | 0.6771 | 0.8123 | 8.05% |
| 7 | `coord_siren` | 0.8878 | 0.8708 | 0.8103 | 0.8851 | 0.6820 | 0.8120 | 7.58% |
| 8 | `sparse_moe` | **0.9030** | 0.8806 | 0.8232 | **0.9005** | 0.6304 | 0.8087 | 9.43% |
| 9 | `mhsa_anchor` | 0.8974 | 0.8786 | 0.8083 | 0.8974 | 0.6484 | 0.8082 | 8.92% |
| 10 | `hybrid_v3` | 0.8974 | 0.8795 | 0.7941 | 0.8966 | 0.6582 | 0.8071 | 9.03% |
| 11 | `hybrid_v2` | 0.8966 | 0.8670 | 0.8133 | 0.8917 | 0.6484 | 0.8051 | 9.15% |
| 12 | `tabm_ensemble` | 0.8955 | 0.8742 | 0.8058 | 0.8948 | 0.6451 | 0.8050 | 9.05% |
| 13 | `gtt_lite` | 0.8884 | 0.8760 | 0.8108 | 0.8835 | 0.6446 | 0.8037 | 8.47% |
| 14 | `mlp_mixer` | 0.8980 | 0.8746 | 0.7991 | 0.8943 | 0.6266 | 0.7987 | 9.93% |
| 15 | `kan` | 0.8887 | 0.8697 | 0.7831 | 0.8913 | 0.6054 | 0.7874 | 10.13% |

> **Paired Wilcoxon Signed-Rank Test (`hybrid_v4`):**
> * vs. `mhsa_anchor`: $+0.0256$ Mean OOD Dice ($p = 1.64 \times 10^{-5}$), $+0.0754$ Gaussian Noise ($p = 1.49 \times 10^{-6}$)
> * vs. `conv_anchor`: $+0.0215$ Mean OOD Dice ($p = 1.11 \times 10^{-4}$), $+0.0468$ Gaussian Noise ($p = 3.78 \times 10^{-5}$)
> * vs. `hybrid_v3`: $+0.0267$ Mean OOD Dice ($p = 2.67 \times 10^{-9}$), $+0.0656$ Gaussian Noise ($p = 6.67 \times 10^{-11}$)

---

### 3. Real Cross-Hospital Zero-Shot OOD Benchmark ($n = 698$ Unseen Frames, Trained ONLY on Kvasir-SEG)

| Rank | Variant | CVC-300 (60) | CVC-ClinicDB (62) | CVC-ColonDB (380) | ETIS-LaribPolypDB (196) | Mean Ext Dice $\uparrow$ | Mean Ext HD95 (px) $\downarrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`hybrid_v4`** | 0.8616 | 0.7862 | 0.7194 | **0.6816** | **0.7622** | 36.06 |
| 2 | `tabm_ensemble` | 0.8547 | 0.7791 | **0.7287** | 0.6464 | 0.7522 | 39.26 |
| 3 | `swiglu` | 0.8481 | **0.7921** | 0.7221 | 0.6387 | 0.7503 | 40.69 |
| 4 | `conv_anchor` | 0.8538 | 0.7790 | 0.7225 | 0.6418 | 0.7493 | 37.37 |
| 5 | `ttt_mlp` | 0.8556 | 0.7915 | 0.7112 | 0.6385 | 0.7492 | 38.51 |
| 6 | `hybrid_v3` | 0.8611 | 0.7779 | 0.7212 | 0.6331 | 0.7483 | 35.60 |
| 7 | `mlp_mixer` | 0.8582 | 0.7714 | 0.7266 | 0.6292 | 0.7464 | **35.44** |
| 8 | `mhsa_anchor` | **0.8700** | 0.7854 | 0.6977 | 0.6311 | 0.7460 | 40.87 |
| 9 | `sparse_moe` | 0.8477 | 0.7699 | 0.7203 | 0.6431 | 0.7452 | 42.64 |
| 10 | `kan` | 0.8575 | 0.7670 | 0.7133 | 0.6314 | 0.7423 | 37.14 |
| 11 | `gmlp` | 0.8406 | 0.7868 | 0.6977 | 0.6252 | 0.7376 | 37.78 |
| 12 | `vanilla_mlp` | 0.8576 | 0.7696 | 0.7062 | 0.6003 | 0.7334 | 41.21 |
| 13 | `coord_siren` | 0.8533 | 0.7738 | 0.7012 | 0.5813 | 0.7274 | 42.56 |

> **Pooled Cross-Hospital Wilcoxon Test ($n = 698$):** `hybrid_v4` vs. `mhsa_anchor` $+0.0253$ Dice ($p = 1.12 \times 10^{-7}$); vs. `ttt_mlp` $+0.0166$ Dice ($p = 7.37 \times 10^{-4}$); vs. `kan` $+0.0195$ Dice ($p = 4.27 \times 10^{-9}$). On **ETIS-LaribPolypDB**, `hybrid_v4` beats `conv_anchor` by $+3.98\%$ ($p = 8.07 \times 10^{-4}$) and `mhsa_anchor` by $+5.05\%$ ($p = 2.90 \times 10^{-7}$).

---

### 4. Clinical Uncertainty & Calibration Audit (`hybrid_v4` — `NormedResidualTabMHead`)

| Dataset | Split Type | $n$ | Brier Score $\downarrow$ | ECE (10 bins) $\downarrow$ | Error-Uncertainty AUROC $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kvasir-SEG** | In-Distribution Test | 200 | 0.0284 | 0.0217 | **0.9150** |
| **CVC-300** | Zero-Shot External | 60 | 0.0092 | 0.0087 | **0.9853** |
| **ETIS-LaribPolypDB** | Zero-Shot External | 196 | 0.0218 | 0.0228 | **0.9504** |
| **CVC-ColonDB** | Zero-Shot External | 380 | 0.0360 | 0.0310 | **0.8874** |
| **CVC-ClinicDB** | Zero-Shot External | 62 | 0.0264 | 0.0230 | 0.7360 |

---

## Repository Structure

```text
kvasir_project/
├── ADVANCED_MLP_ON_Kvasir_SEG.ipynb             # Main end-to-end training & evaluation notebook
├── auto_push.py                                 # Timestamped GitHub auto-sync utility
├── .gitignore                                   # Excludes kvasir_env/, data/, and *.pt weights
├── README.md                                    # Project documentation
├── pareto_15models_camera_ready.png             # 2-panel Clean vs. Synthetic & Cross-Hospital Pareto plot
├── kvasir_master_15models_clean.csv             # Complete 15-model Kvasir-SEG test metrics
├── kvasir_master_15models_stress.csv            # Complete 15-model synthetic corruption OOD results
├── kvasir_master_external_ood_dice.csv          # Complete cross-hospital zero-shot Dice
├── kvasir_master_external_ood_hd95.csv          # Complete cross-hospital zero-shot HD95
├── kvasir_external_ood_calibration_v4.csv       # TabM uncertainty & calibration audit
├── checkpoints_resnet34/                        # Local model weights (gitignored)
└── data/                                        # Kvasir-SEG & PraNet TestDataset (gitignored)
```

---

## Quickstart & Local Environment Setup

### Google Colab
1. Open `ADVANCED_MLP_ON_Kvasir_SEG.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run **Cells 1–12** in order. Both **Kvasir-SEG** and the **PraNet External TestDataset** download and extract automatically into `./data/`.

### Local Setup (Windows + NVIDIA RTX 4060 / CUDA 13.x)
```cmd
mkdir kvasir_project && cd kvasir_project
python -m venv kvasir_env
kvasir_env\Scripts\activate.bat

python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install timm scipy scikit-learn numpy pandas pillow matplotlib gdown jupyterlab ipykernel
python -m ipykernel install --user --name=kvasir_env --display-name="Python (kvasir_env)"
```

Launch JupyterLab and select the **Python (kvasir_env)** kernel:
```cmd
jupyter lab
```
> **Windows Note:** Set `num_workers=0` in `DataLoader` calls inside the notebook to avoid Windows multiprocessing hangs (`FastKvasirSegDataset` caches all resized tensors in RAM, so `num_workers=0` remains fast).

### Automated GitHub Sync
After each experiment run, call `auto_push.py` from the final notebook cell to commit and push updated notebooks, figures, and `.csv` benchmark tables (while `.gitignore` keeps datasets and `.pt` checkpoints local):
```python
from auto_push import git_auto_push
git_auto_push("Completed full 15-model ResNet34 + 698-image cross-hospital OOD benchmark")
```

---

## Roadmap

* [x] **Phase 1:** Bug-fixed 10-MLP + CNN/Transformer benchmark on Kvasir-SEG (`ResNet34` + Structure Loss + Deep Supervision)
* [x] **Phase 2:** Mechanistic ablations (`hybrid_v2 → hybrid_v3 → hybrid_v4`), zero-retrain `TTT-MLP` step sweep, synthetic OOD stress tests, and 698-image cross-hospital zero-shot validation
* [x] **Phase 3:** Completed all 6 remaining standalone MLP baselines (`vanilla_mlp`, `swiglu`, `sparse_moe`, `mlp_mixer`, `coord_siren`, `tabm_ensemble`) and merged full 15-model master tables & Pareto figures
* [ ] **Phase 4:** Scale top models (`conv_anchor`, `mhsa_anchor`, `swiglu`, `hybrid_v4`) to $352 \times 352$ on official PraNet `TrainDataset` (1,450 images) with 3-seed / 5-fold cross-validation
* [ ] **Phase 5:** Deploy real-time **FastAPI + Streamlit/Gradio** clinical triage app with live `TabM` uncertainty overlays and low-confidence border alerts
