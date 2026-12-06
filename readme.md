# Adaptive Test-Time Training & Uncertainty-Aware MLP Bottlenecks for Real-Time Polyp Segmentation

A systematic benchmark and architectural study of modern Multilayer Perceptron (MLP) architectures for colonoscopy polyp segmentation on **Kvasir-SEG**, evaluated against matched **CNN (`conv_anchor`)** and **Transformer (`mhsa_anchor`)** controls across in-distribution clinical metrics, synthetic endoscope corruptions, and **698 real unseen hospital frames** (**CVC-ClinicDB**, **CVC-ColonDB**, **ETIS-LaribPolypDB**, and **CVC-300**).

---

## Key Highlights

* **Flagship Architecture (`hybrid_v4`):** Replaces attention in the segmentation bottleneck with a dual **Test-Time Training MLP (`TTT-MLP`)** sandwich around a **Spatial Gating (`gMLP`)** block (`TTT-MLP → gMLP → TTT-MLP`), paired with a noise-robust **`NormedResidualTabMHead`** for pixel-wise epistemic uncertainty.
* **Outperforms CNN & Transformer Controls:** Achieves **0.9010 Test Dice**, **21.57 px HD95**, and **94.5% Lesion Recall@0.5** on Kvasir-SEG while using **fewer parameters (9.64M)** than both `mhsa_anchor` (10.10M) and `conv_anchor` (11.41M) and running at **77.4 FPS** (2.5× faster than the 30 FPS clinical real-time threshold).
* **Statistically Significant OOD Generalization:** Trained *only* on 700 Kvasir-SEG images at $256 \times 256$, `hybrid_v4` leads all models on **698 unseen cross-hospital frames** (**0.7622 Mean External Dice**, $+2.53\%$ over Transformer, $p = 1.12 \times 10^{-7}$), including a **+5.05% Dice** gain ($p = 2.90 \times 10^{-7}$) on the notoriously difficult **ETIS-LaribPolypDB** small-polyp benchmark.
* **Clinically Validated Uncertainty Triage:** The `NormedResidualTabMHead` achieves **0.9150 Error-Uncertainty AUROC** (ECE `0.0217`) on Kvasir-SEG and **0.9504–0.9853 AUROC** zero-shot on unseen hospital datasets (`ETIS-LaribPolypDB` and `CVC-300`), enabling automated flagging of ambiguous polyp borders.

---

## Architecture Overview

All benchmarked models share an identical **ResNet34 (`timm`)** encoder (or scratch 4-stage UNet for Track A inductive-bias studies), checkerboard-free bilinear upsampling decoder with deep supervision, **Structure Loss** (boundary-weighted BCE + weighted IoU), **Pre-RMSNorm**, $1/\sqrt{2L}$ residual scaling, and **$\mu$P-style AdamW** optimization.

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

### Benchmarked Bottleneck Variants
* **Controls:** `conv_anchor` (Residual Conv2D), `mhsa_anchor` (Multi-Head Self-Attention / ViT)
* **Standalone MLPs:** `vanilla_mlp`, `swiglu`, `sparse_moe` (Top-$k$ routed + shared expert), `mlp_mixer`, `gmlp`, `kan` (Fast-KAN RBF), `coord_siren` (Fourier + SIREN), `ttt_mlp` (Test-Time Training), `tabm_ensemble` (BatchEnsemble)
* **Ablation Hybrids:** `hybrid_v2` (`gMLP → KAN → TTT + TabM`), `gtt_lite` (`gMLP → TTT + TabM`), `hybrid_v3` (`gMLP → SwiGLU → TTT + TabM`), **`hybrid_v4`** (`TTT → gMLP → TTT + NormedResidualTabMHead`)

---

## Benchmark Results

### 1. In-Distribution Kvasir-SEG (Held-Out Blind Test Set, $n = 200$, ResNet34 @ $256 \times 256$)

| Variant | Test Dice ↑ | Test mIoU ↑ | HD95 (px) ↓ | Small Dice ↑ | Recall@0.5 ↑ | Params (M) ↓ | GPU ms/img ↓ | FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_v4`** | **0.9010** | **0.8376** | **21.57** | 0.8956 | **0.945** | 9.64 | 12.92 | 77.4 |
| `mhsa_anchor` | 0.8974 | 0.8372 | 23.61 | 0.8970 | 0.925 | 10.10 | 9.93 | 100.7 |
| `hybrid_v3` | 0.8974 | 0.8333 | 22.47 | 0.9033 | 0.930 | 9.75 | 11.29 | 88.6 |
| `hybrid_v2` | 0.8966 | 0.8347 | 22.58 | **0.9125** | 0.930 | 10.07 | 11.51 | 86.9 |
| `conv_anchor` | 0.8928 | 0.8297 | 23.64 | 0.9109 | 0.905 | 11.41 | **8.84** | **113.2** |
| `ttt_mlp` | 0.8917 | 0.8288 | 23.13 | 0.8803 | 0.920 | **9.38** | 12.06 | 82.9 |
| `gmlp` | 0.8891 | 0.8256 | 24.20 | 0.8880 | 0.910 | 9.57 | 11.45 | 87.3 |
| `kan` | 0.8887 | 0.8226 | 22.97 | 0.9010 | 0.915 | 10.23 | 9.42 | 106.2 |
| `gtt_lite` | 0.8884 | 0.8233 | 22.72 | 0.9074 | 0.915 | 9.48 | 10.72 | 93.3 |

### 2. Zero-Shot Synthetic Endoscope Stress Test ($n = 200$)

| Variant | Clean Dice | Specular Glare | Motion Blur | Color Shift | Gaussian Noise | Mean OOD Dice ↑ | Drop (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_v4`** | **0.9010** | **0.8845** | **0.8308** | 0.8961 | **0.7238** | **0.8338** | **6.72%** |
| `ttt_mlp` | 0.8917 | 0.8760 | 0.8162 | 0.8889 | 0.7083 | 0.8224 | 6.93% |
| `gmlp` | 0.8891 | 0.8711 | 0.8063 | 0.8854 | 0.6984 | 0.8153 | 7.38% |
| `conv_anchor` | 0.8928 | 0.8768 | 0.8075 | 0.8881 | 0.6771 | 0.8123 | 8.05% |
| `mhsa_anchor` | 0.8974 | 0.8786 | 0.8083 | **0.8974** | 0.6484 | 0.8082 | 8.92% |
| `hybrid_v3` | 0.8974 | 0.8795 | 0.7941 | 0.8966 | 0.6582 | 0.8071 | 9.03% |
| `hybrid_v2` | 0.8966 | 0.8670 | 0.8133 | 0.8917 | 0.6484 | 0.8051 | 9.15% |
| `gtt_lite` | 0.8884 | 0.8760 | 0.8108 | 0.8835 | 0.6446 | 0.8037 | 8.47% |
| `kan` | 0.8887 | 0.8697 | 0.7831 | 0.8913 | 0.6054 | 0.7874 | 10.13% |

> **Paired Wilcoxon Signed-Rank Test (`hybrid_v4`):**
> * vs. `mhsa_anchor`: $+0.0256$ Mean OOD Dice ($p = 1.64 \times 10^{-5}$), $+0.0754$ Gaussian Noise ($p = 1.49 \times 10^{-6}$)
> * vs. `conv_anchor`: $+0.0215$ Mean OOD Dice ($p = 1.11 \times 10^{-4}$), $+0.0468$ Gaussian Noise ($p = 3.78 \times 10^{-5}$)
> * vs. `hybrid_v3`: $+0.0267$ Mean OOD Dice ($p = 2.67 \times 10^{-9}$), $+0.0656$ Gaussian Noise ($p = 6.67 \times 10^{-11}$)

### 3. Real Cross-Hospital Zero-Shot OOD Benchmark ($n = 698$ Unseen Frames, Trained ONLY on Kvasir-SEG)

| Variant | CVC-300 (60) | CVC-ClinicDB (62) | CVC-ColonDB (380) | ETIS-LaribPolypDB (196) | Mean Ext Dice ↑ | Mean Ext HD95 (px) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_v4`** | 0.8616 | 0.7862 | 0.7194 | **0.6816** | **0.7622** | 36.06 |
| `conv_anchor` | 0.8538 | 0.7790 | **0.7225** | 0.6418 | 0.7493 | 37.37 |
| `ttt_mlp` | 0.8556 | **0.7915** | 0.7112 | 0.6385 | 0.7492 | 38.51 |
| `hybrid_v3` | 0.8611 | 0.7779 | 0.7212 | 0.6331 | 0.7483 | **35.60** |
| `mhsa_anchor` | **0.8700** | 0.7854 | 0.6977 | 0.6311 | 0.7460 | 40.87 |
| `kan` | 0.8575 | 0.7670 | 0.7133 | 0.6314 | 0.7423 | 37.14 |
| `gmlp` | 0.8406 | 0.7868 | 0.6977 | 0.6252 | 0.7376 | 37.78 |

> **Pooled Cross-Hospital Wilcoxon Test ($n = 698$):** `hybrid_v4` vs. `mhsa_anchor` $+0.0253$ Dice ($p = 1.12 \times 10^{-7}$); vs. `ttt_mlp` $+0.0166$ Dice ($p = 7.37 \times 10^{-4}$); vs. `kan` $+0.0195$ Dice ($p = 4.27 \times 10^{-9}$). On **ETIS-LaribPolypDB**, `hybrid_v4` beats `conv_anchor` by $+3.98\%$ ($p = 8.07 \times 10^{-4}$) and `mhsa_anchor` by $+5.05\%$ ($p = 2.90 \times 10^{-7}$).

### 4. Clinical Uncertainty & Calibration Audit (`hybrid_v4` — `NormedResidualTabMHead`)

| Dataset | Split Type | $n$ | Brier Score ↓ | ECE (10 bins) ↓ | Error-Uncertainty AUROC ↑ |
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
├── kvasir_benchmark_resnet34_v4.csv             # Clean Kvasir-SEG test metrics
├── kvasir_stress_test_resnet34_v4.csv           # Synthetic corruption OOD results
├── kvasir_external_ood_dice_resnet34.csv        # Cross-hospital zero-shot Dice
├── kvasir_external_ood_hd95_resnet34.csv        # Cross-hospital zero-shot HD95
├── kvasir_external_ood_calibration_v4.csv       # TabM uncertainty & calibration audit
├── checkpoints_resnet34/                        # Local model weights (gitignored)
└── data/                                        # Kvasir-SEG & PraNet TestDataset (gitignored)
```

---

## Quickstart & Local Environment Setup

### Google Colab
1. Open `ADVANCED_MLP_ON_Kvasir_SEG.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run **Cells 1–11** in order. Datasets (**Kvasir-SEG** and the **PraNet External TestDataset**) download and extract automatically into `./data/`.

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
After each experiment run, call `auto_push.py` from the final notebook cell to commit and push updated notebooks and `.csv` benchmark tables (while `.gitignore` keeps datasets and `.pt` checkpoints local):
```python
from auto_push import git_auto_push
git_auto_push("Updated Kvasir-SEG + Cross-Hospital OOD benchmark")
```

---

## Roadmap
- [x] **Phase 1:** Bug-fixed 10-MLP + CNN/Transformer benchmark on Kvasir-SEG (`ResNet34` + Structure Loss + Deep Supervision)
- [x] **Phase 2:** Mechanistic ablations (`hybrid_v2 → hybrid_v3 → hybrid_v4`), zero-retrain `TTT-MLP` step sweep, synthetic OOD stress tests, and 698-image cross-hospital zero-shot validation
- [ ] **Phase 3:** Complete remaining 6 standalone MLP baselines (`vanilla_mlp`, `swiglu`, `sparse_moe`, `mlp_mixer`, `coord_siren`, `tabm_ensemble`) on local RTX 4060
- [ ] **Phase 4:** Scale top models to $352 \times 352$ on official PraNet `TrainDataset` (1,450 images) with 3-seed / 5-fold cross-validation
- [ ] **Phase 5:** Deploy real-time **FastAPI + Streamlit/Gradio** clinical triage app with live `TabM` uncertainty overlays and low-confidence border alerts
