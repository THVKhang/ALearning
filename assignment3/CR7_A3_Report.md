# CO3133 – Assignment 3 Technical Report: Multimodal Deep Learning

**Course:** Deep Learning and Its Applications (`CO3133`) — Semester `261`  
**Instructor:** Assoc. Prof. Lê Thành Sách  
**Group:** CR7 (`Trần Hoàng Vỹ Khang – 2352502`, `Đỗ Đăng Khoa – 2352554`, `Dương Đăng Khoa – 2352551`)  
**Repository:** [https://github.com/THVKhang/ALearning/tree/main/assignment3](https://github.com/THVKhang/ALearning/tree/main/assignment3)  
**Assignment Page:** [https://thvkhang.github.io/ALearning/assignment3/](https://thvkhang.github.io/ALearning/assignment3/)  
**Slides:** _<link>_ · **YouTube video:** _<link>_ · **Checkpoints:** _<link or "reproduce with `bash run_all.sh`">_

---

## 1. Problem and Data Description

### 1.1 Problem Formulation and Multimodal Motivation
Mobile robots, drones and AR headsets with RGB-D sensors need to know both the **environment domain** (*Indoor* vs. *Outdoor*) and the **camera elevation regime** (*Level 0°–10°*, *Mid 20°–30°*, *High 40°–50°*) to set navigation priors, plane-detection heuristics and exposure control. We formulate a **6-class single-label multimodal classification task** over $\{\text{Indoor}, \text{Outdoor}\} \times \{\text{Level}, \text{Mid}, \text{High}\}$.

- **Prediction unit:** one co-registered RGB–LiDAR pair (one scanner pose).
- **Input:** Modality A $x_{\text{rgb}} \in \mathbb{R}^{3 \times 72 \times 96}$ and Modality B $x_{\text{depth}} \in \mathbb{R}^{3 \times 72 \times 96}$, plus the scalar valid-LiDAR ratio $r_{\text{valid}} \in [0,1]$.
- **Output:** class index $y \in \{0,\dots,5\}$.
- **Formulation:** learn $f_\theta(x_{\text{rgb}}, x_{\text{depth}}, r_{\text{valid}}) \rightarrow \hat{p} \in \Delta^5$ minimising cross-entropy; prediction $\hat{y} = \arg\max \hat{p}$.

Why two modalities:
- **Modality A (RGB appearance)** carries semantic texture (sky, foliage, brick vs. drywall, ceiling lamps, furniture) that separates Indoor from Outdoor, but gives weak cues for camera pitch on textureless walls or dense tree canopies without a visible horizon.
- **Modality B (LiDAR geometry)** encodes metric range, laser-return validity and the vertical depth gradient, which relates directly to surface tilt relative to the optical axis. Its weakness is outdoor upward views, where **37.8%–37.9%** of laser pulses hit open sky and never return.

**Main difficulties:** (1) adjacent elevation classes differ by only a 10° pitch step (`010°` vs `020°`, `030°` vs `040°`); (2) heavy, class-dependent LiDAR dropout outdoors; (3) strong appearance shift between buildings, because splits are by scene.

### 1.2 Dataset Description
| Item | Value |
|---|---|
| Dataset | **DIODE** (*Dense Indoor and Outdoor DEpth*, Vasiljevic et al., arXiv:1908.00463, 2019) |
| Source / version | Official DIODE release, Kaggle mirror Version 8 |
| License | MIT |
| Collection | FARO Focus S350 laser scanner; each RGB image and depth map come from the **same scanner pose**, so pairs are aligned by construction |
| Modalities per sample | RGB `.jpg`, laser depth `_depth.npy` (metres), validity mask `_depth_mask.npy` |
| Used subset | **7,195 pairs**, **15 scenes**, **144 scans**, 6 classes |
| Storage | ≈ 2.5 GB at 384 × 288 (RGB JPEG; depth `float16` `.npy`; mask `uint8` `.npy`); a 72 × 96 tensor cache is built on first load |

**Labelling process.** No manual annotation was done. Labels are derived deterministically from DIODE scanner metadata encoded in each file name `<scene>_<scan>_<domain>_<h_angle>_<v_angle>` (`src/data/dataset.py::parse_sample_id`): domain from `indoors`/`outdoor`, elevation from the vertical scan angle `v_angle` (`≤10°` → Level, `≤30°` → Mid, otherwise High). Label noise is therefore limited to scanner metadata errors, but the classes are *geometric* by definition, which favours Modality B (discussed in §3.4).

**Subset selection rule.** The subset is the one built for Assignment 2 with `assignment2/scripts/data/make_subset.py` (seed 42): scenes are visited in random order and at most **700 pairs per indoor scene** and **400 per outdoor scene** are sampled, so no large scene dominates. Images are resized 1024 × 768 → 384 × 288 (bilinear for RGB, nearest-neighbour for depth/mask so invalid zeros are not blended into valid pixels). Assignment 3 reuses the data but solves a different task (multimodal classification instead of monocular depth estimation).

**Bias and limitations of the data.** Only 15 scenes; val and test each contain **one indoor and one outdoor scene**, so test scores reflect two locations. Outdoor scenes are mostly campus buildings and trees. The elevation classes only cover the discrete scanner angles present in DIODE.

### 1.3 Multimodal EDA (Section 31)
- **Pair counts:** 7,195 RGB–depth–mask triplets.
- **Missing-modality rate:** **0%** at file level — `scripts/eda.py` checks that every `.jpg` has both `_depth.npy` and `_depth_mask.npy`.
- **Within-sample missingness (pair quality):** valid LiDAR pixels average **98.1%–99.4%** indoors, **84.8%** for Outdoor-Level, and only **62.1%–62.2%** for Outdoor-Mid/High (sky returns lost). We treat samples with `< 65%` valid pixels as the *noisy-LiDAR* regime (150 of 1,100 test samples).
- **Mismatched pairs:** none possible by construction (same pose); visually spot-checked in Figure 2.
- **Text length:** not applicable (no text modality).

| Class ID | Class Name | Train ($n=4,995$) | Val ($n=1,100$) | Test ($n=1,100$) | Total ($n=7,195$) | Train Mean Valid LiDAR % | Train Mean Depth (m) |
|---|---|---|---|---|---|---|---|
| `0` | `Indoor-Level (00-10°)` | 934 (18.7%) | 183 (16.6%) | 217 (19.7%) | 1,334 (18.5%) | 98.1% | 4.00 m |
| `1` | `Indoor-Mid (20-30°)` | 908 (18.2%) | 274 (24.9%) | 235 (21.4%) | 1,417 (19.7%) | 98.7% | 3.66 m |
| `2` | `Indoor-High (40-50°)` | 764 (15.3%) | 243 (22.1%) | 248 (22.5%) | 1,255 (17.4%) | 99.4% | 2.75 m |
| `3` | `Outdoor-Level (00-10°)` | 775 (15.5%) | 134 (12.2%) | 142 (12.9%) | 1,051 (14.6%) | 84.8% | 11.53 m |
| `4` | `Outdoor-Mid (20-30°)` | 851 (17.0%) | 140 (12.7%) | 155 (14.1%) | 1,146 (15.9%) | 62.2% | 14.50 m |
| `5` | `Outdoor-High (40-50°)` | 763 (15.3%) | 126 (11.5%) | 103 (9.4%) | 992 (13.8%) | 62.1% | 9.19 m |

The training set is close to balanced (max/min class ratio 1.22); Macro-F1 is still used as the primary metric because val/test are less balanced (Outdoor-High is only 9.4% of test).

![Figure 1. Class distribution per split and valid-LiDAR percentage per class](assets/eda_class_and_validity.png)

![Figure 2. Representative co-registered pairs: RGB, log-depth, validity mask, vertical gradient](assets/eda_paired_modalities.png)

### 1.4 Data Splitting
| Split | Scenes | Indoor / Outdoor scene | Pairs |
|---|---|---|---|
| Train | 11 (`00002–00008`, `00010`, `00013–00015`) | 5 / 6 | 4,995 |
| Val | 2 (`00001`, `00017`) | 1 / 1 | 1,100 |
| Test | 2 (`00000`, `00018`) | 1 / 1 | 1,100 |

- **Split unit:** physical **scene**. All scans and images of a scene are in exactly one split (**0 shared scenes**; manifest in `proposal/scenes_used.csv`). This prevents leakage, because images of the same room/site from neighbouring poses are near-duplicates.
- **Custom split** (DIODE's official split is not scene-balanced for our classes), fixed with **seed 42**, inherited from Assignment 2. No stratification beyond keeping one indoor and one outdoor scene in val and test.

### 1.5 Preprocessing
1. **Resize** to 72 × 96 (4× downsample of 288 × 384): RGB bilinear; depth and mask by nearest-index sampling (no blending of invalid zeros).
2. **Depth cleaning:** a pixel is valid if mask = 1, depth is finite and in `[0.6, 50] m` indoors / `[0.6, 200] m` outdoors; invalid pixels are set to 0. $r_{\text{valid}}$ = fraction of valid pixels.
3. **Modality A:** scale to `[0,1]`, ImageNet mean/std normalisation.
4. **Modality B (3 channels):** (i) $\tilde{d} = \frac{\log(1+d)}{\log(1+200)} \cdot m$; (ii) mask $m \in \{0,1\}$; (iii) vertical gradient $\partial_y \tilde{d} = 10\,(\tilde{d}_{i,j} - \tilde{d}_{i-1,j})$ computed **only where both pixels are valid** (else 0), clipped to `[-2, 2]`, so sensor dropouts do not create artificial depth edges.
5. **Augmentation (train only):** random horizontal flip with p = 0.5, applied **synchronously** to RGB, depth and mask so the pair stays aligned. Flipping does not change domain or vertical elevation, so labels are preserved. No vertical flip or crop, since these would change the apparent pitch.

**Example batch after preprocessing** (batch size 64):

| Key | Shape | dtype | Range |
|---|---|---|---|
| `rgb` | `[64, 3, 72, 96]` | float32 | ≈ `[-2.1, 2.6]` (ImageNet-normalised) |
| `depth_geo` | `[64, 3, 72, 96]` | float32 | ch0 `[0, 1]`, ch1 `{0, 1}`, ch2 `[-2, 2]` |
| `valid_ratio` | `[64, 1]` | float32 | `[0, 1]` |
| `label` | `[64]` | int64 | `{0, …, 5}` |

---

## 2. Methodology

### 2.1 Pipeline Overview
```
Raw paired data (RGB .jpg + LiDAR _depth.npy + _depth_mask.npy, same scanner pose)
 → Preprocessing & alignment (72×96; RGB ImageNet norm; depth → [log-depth, mask, ∂y] + r_valid)
 → Data loader (scene-disjoint splits; synchronous horizontal flip on train)
 → Encoders (one 4-stage ConvNet per modality → 12 spatial tokens + 128-d vector)
 → Fusion (late concat | cross-modal attention + validity-conditioned gate)
 → Loss (fused CE + 0.3 · per-modality auxiliary CE)
 → Optimisation (AdamW + cosine LR, AMP)
 → Prediction (argmax over 6 logits)
 → Evaluation (Acc, Macro-F1, domain/elevation acc, support/conflict, missing-modality stress test)
```

### 2.2 Modality Encoders and Representations
Both modalities use the **same** `ModalityEncoder` (`src/models/encoders.py`) so unimodal and multimodal comparisons are fair:
- 4 stages, each two `Conv2d(3×3, bias=False) → BatchNorm2d → GELU` blocks; `MaxPool2d(2)` after stages 1–3 (`72×96 → 36×48 → 18×24 → 9×12`), channels `3 → 32 → 64 → 96 → 128`.
- `AvgPool2d(3,3)` gives a 3 × 4 grid → **12 spatial tokens** $T \in \mathbb{R}^{B\times12\times128}$ (with `LayerNorm`); their mean is the modality embedding $z \in \mathbb{R}^{B\times128}$.
- **Representation of each modality:** RGB → appearance embedding $z_{\text{rgb}}$; LiDAR → geometry embedding $z_{\text{depth}}$; both keep coarse spatial layout in the tokens, which matters because pitch changes *where* floor, wall and sky appear vertically.
- **Data alignment:** pixel-level alignment is given by the shared scanner pose; we keep it by resizing both modalities to the same grid and applying identical flips. Tokens at the same grid position therefore refer to the same image region.

### 2.3 Mandatory Models and Ablations (Section 29.1)
| # | Model | Fusion stage / operation | Loss | Params |
|---|---|---|---|---|
| 1 | **Unimodal A** `rgb_only` | — (RGB only), `Dropout(0.2) → Linear(128,6)` | CE | 463,974 |
| 2 | **Unimodal B** `depth_only` | — (LiDAR only), same head | CE | 463,974 |
| 3 | **Simple fusion** `simple_fusion` | **Late**: concat $[z_{\text{rgb}}; z_{\text{depth}}] \in \mathbb{R}^{256}$ → `Linear(256,128) → LN → GELU → Dropout(0.2) → Linear(128,6)` | CE | 960,326 |
| 4 | **Improved fusion** `improved_fusion` | **Intermediate** cross-attention on tokens + validity-conditioned gate | CE + aux CE | 1,137,236 |
| A1 | `ablation_no_gate` | Model 4 **without** cross-attention and gate ($g \equiv 0.5$) | CE + aux CE | 978,258 |
| A2 | `ablation_no_aux` | Model 4 **without** aux loss and modality dropout | CE | 1,137,236 |

**Improved fusion components (Model 4):**
1. **Bidirectional cross-modal attention** (`src/fusion/modules.py`): two 4-head `nn.MultiheadAttention` blocks over the 12 tokens with learnable 2-D positional embeddings (RGB queries attend to depth tokens and vice versa), added through learnable residual scales $\alpha$; the RGB←depth path is also scaled by $r_{\text{valid}}$:
   $$z_{\text{rgb}} = \text{LN}\big(z_{\text{rgb}}^{\text{raw}} + \alpha_{\text{rgb}}\, r_{\text{valid}}\, \text{Attn}(T_{\text{rgb}}, T_{\text{depth}})\big), \quad z_{\text{depth}} = \text{LN}\big(z_{\text{depth}}^{\text{raw}} + \alpha_{\text{depth}}\, \text{Attn}(T_{\text{depth}}, T_{\text{rgb}})\big)$$
2. **Validity-conditioned gate:** $g = \sigma(\text{MLP}([z_{\text{rgb}}, r_{\text{valid}} z_{\text{depth}}, r_{\text{valid}}])) \in (0,1)^{128}$, and
   $z_{\text{fused}} = \text{MLP}([g \odot z_{\text{rgb}} \,;\, (1-g) r_{\text{valid}} z_{\text{depth}} \,;\, g \odot z_{\text{rgb}} + (1-g) r_{\text{valid}} z_{\text{depth}}])$.
   Intended effect: rely more on RGB when LiDAR is sparse.
3. **Auxiliary per-modality heads:** `head_rgb`, `head_depth` on the raw embeddings, used only for the loss.
4. **Modality dropout (missing-modality handling):** during training, the whole LiDAR input of a sample (and its $r_{\text{valid}}$) is zeroed with probability $p_{\text{drop}} = 0.15$. RGB is never dropped in training.

**Losses.** Per-modality: $\mathcal{L}_{\text{rgb}} = \text{CE}(\hat{y}_{\text{rgb}}, y)$, $\mathcal{L}_{\text{depth}} = \text{CE}(\hat{y}_{\text{depth}}, y)$. Overall (`src/engine/loss.py`):
$$\mathcal{L}_{\text{total}} = \text{CE}(\hat{y}_{\text{fused}}, y) + \lambda_{\text{aux}}\big(\mathcal{L}_{\text{rgb}} + \mathcal{L}_{\text{depth}}\big), \qquad \lambda_{\text{aux}} = 0.3$$
Models 1–3 and A2 use the plain CE term only. Only the fused head is used at inference.

**Missing-modality handling at test time.** A missing modality is fed as an all-zero tensor (and $r_{\text{valid}} = 0$ for missing LiDAR). We evaluate this explicitly in §3.5.

**Pretraining / fine-tuning strategy.** All models are **trained from scratch** — no ImageNet or depth pretraining. Reasons: (i) Modality B is a 3-channel geometric tensor for which no standard pretrained encoder exists, and using a pretrained RGB encoder only would give Modality A an unfair advantage in the unimodal comparison; (ii) inputs are small (72 × 96) and the ~0.46 M-parameter encoder trains in about one minute, which allowed all six configurations to be run under identical conditions on a 4 GB GPU.

**Metrics.** Primary: **Macro-F1** (6 classes). Secondary: accuracy, **domain accuracy** (Indoor vs Outdoor, after collapsing classes) and **elevation accuracy** (Level/Mid/High). Also per-class F1, confusion matrices, and Macro-F1 on clean vs noisy LiDAR subsets and with a dropped modality.

**Self-implemented vs. library code.** Libraries: **PyTorch** (`nn.Conv2d`, `nn.MultiheadAttention`, `AdamW`, `CosineAnnealingLR`, AMP), **NumPy**, **Pillow** (image loading/resizing), **scikit-learn** (F1 and confusion matrix), **matplotlib** (figures), **PyYAML** (configs). Self-implemented: dataset and Modality-B feature construction, all encoders, fusion modules (cross-attention wrapper, gate, concat fusion), multimodal models, joint loss, modality dropout, trainer and checkpointing, support/conflict and missing-modality evaluation, EDA and report scripts.

### 2.4 Training Setup
| Item | Value |
|---|---|
| Optimiser | AdamW, lr = `1e-3`, weight decay = `1e-4` |
| Scheduler | CosineAnnealingLR, $T_{\max}$ = 12 epochs |
| Batch size / epochs | 64 / 12 (no early stopping; all epochs run) |
| Regularisation | Dropout 0.2 in heads/fusion, weight decay, horizontal flip; plus aux loss and modality dropout for Model 4 / A1 |
| Mixed precision | Yes (`torch.autocast` float16 + `GradScaler`) |
| Checkpoint rule | Save `best.pth` at the epoch with **highest validation Macro-F1**; test is evaluated once on that checkpoint |
| Seed | 42; `cudnn.deterministic = True`, `cudnn.benchmark = False`; seeded DataLoader generator |
| Hyperparameter selection | Fixed shared values, chosen once and applied to all runs (no per-model tuning, no use of the test set) so that only the studied factor changes |
| Hardware | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB); peak training VRAM 0.43 GB (unimodal) – 0.79 GB (fusion) |
| Software | Python 3.13.14, PyTorch 2.14.0+cu130, CUDA 13.0, cuDNN 92400, NumPy 2.5.3 |
| Training time | 62–123 s per run (table in §3.2) |

### 2.5 Experimental Design
| Experiment | Hypothesis | Changed factor | Fixed factors | Metrics & conclusion criterion |
|---|---|---|---|---|
| **E1: Unimodal vs. simple fusion** (`rgb_only`, `depth_only`, `simple_fusion`) | Depth dominates elevation because $\partial_y \tilde{d}$ encodes pitch; RGB helps the domain; naive concat may overfit to RGB textures of training rooms. | Input modality (A, B, A+B concat) | Encoder, optimiser, schedule, epochs, batch, seed, split, checkpoint rule | Test Macro-F1, Acc, domain/elevation acc. Fusion "helps" if its Macro-F1 exceeds the best unimodal model. |
| **E2: Improved fusion vs. simple fusion** (`improved_fusion` vs `simple_fusion`) | Token cross-attention, validity gate, aux loss and modality dropout together improve Macro-F1, especially on noisy-LiDAR outdoor classes. | Fusion design (4 components together) | Same as E1 | Full-test Macro-F1, noisy-LiDAR Macro-F1, per-class F1. |
| **E3: Ablation A1** (`improved_fusion` vs `ablation_no_gate`) | Cross-attention + gate contribute on top of aux loss/dropout. | Cross-attention + gate on/off | Aux loss 0.3, dropout 0.15, everything else | Component is useful if removing it lowers **validation** Macro-F1 (selection metric); test used to confirm. |
| **E4: Ablation A2** (`improved_fusion` vs `ablation_no_aux`) | Aux loss + modality dropout prevent one branch from being ignored ("modality laziness"). | Aux loss + modality dropout on/off | Cross-attention + gate, everything else | Same criterion; plus Macro-F1 when LiDAR is dropped at test. |
| **E5: Missing-modality stress test** (all fusion models) | Models trained with modality dropout degrade gracefully without LiDAR. | Test-time input: full / no LiDAR / no RGB | Trained checkpoints | Macro-F1 under each condition. |

---

## 3. Implementation Results

### 3.1 Training Behaviour
![Figure 3. Validation loss and Macro-F1 per epoch for all models](assets/curves_all_models.png)

- **Selected checkpoints:** epoch 11/12 for all models except `rgb_only` (epoch 9). With a cosine schedule the learning rate is already near zero at the end, so late best epochs reflect convergence rather than stopping too early.
- **Overfitting:** training loss decreases steadily for all models (e.g. RGB `1.21 → 0.26`), while validation loss for `rgb_only` and `simple_fusion` stops improving after epoch 6–8 (≈ 0.8–0.9) — the RGB branch memorises the appearance of the 11 training scenes. This is the expected effect of a scene split.
- **Validation instability:** validation curves fluctuate strongly from epoch to epoch (e.g. `depth_only` drops to Macro-F1 0.18 at epoch 3; `improved_fusion` drops to 0.59 at epoch 8). The validation set contains only **two scenes**, so a shift in BatchNorm statistics or one scene's predictions changes the score a lot. This is why the checkpoint rule matters and why single-seed differences of a few points must be read with caution.
- **Implementation issues and fixes:** (1) invalid LiDAR zeros created fake depth edges in $\partial_y \tilde{d}$ → gradient is computed only where both neighbouring pixels are valid; (2) loading 7,195 full-size `.npy` files per run was slow → 72 × 96 tensor cache built once; (3) vertical flips/crops were excluded because they alter the elevation label.

### 3.2 Quantitative Results and Compute Cost (`seed = 42`)
| Model | Params | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Test Domain Acc | Test Elev Acc | Train Time (s) | Infer (ms/pair) | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|---|
| Unimodal A: RGB-only | 463,974 | 68.18% | 69.38% | 64.73% | 65.62% | 90.91% | 70.36% | 62.0 (5.17/ep) | 1.787 | 0.43 GB |
| **Unimodal B: Depth-only** | 463,974 | 83.73% | 80.20% | **92.91%** | **90.84%** | 97.45% | **95.45%** | 63.4 (5.28/ep) | 1.796 | 0.43 GB |
| Simple fusion (late concat) | 960,326 | 70.55% | 71.14% | 68.73% | 71.30% | 95.55% | 71.91% | 111.9 (9.31/ep) | 4.841 | 0.78 GB |
| Improved fusion (cross-attn + gate + aux + drop) | 1,137,236 | 81.55% | 80.87% | 87.91% | 87.12% | 96.36% | 91.18% | 99.1 (8.25/ep) | 5.548 | 0.79 GB |
| A1: no cross-attn / no gate | 978,258 | **85.91%** | **83.91%** | 92.00% | 90.64% | **97.73%** | 94.09% | 112.2 (9.33/ep) | 5.117 | 0.78 GB |
| A2: no aux loss / no modality dropout | 1,137,236 | 73.27% | 73.76% | 73.55% | 74.74% | 95.64% | 76.36% | 122.6 (10.21/ep) | 7.409 | 0.79 GB |

All numbers come from `outputs/<run>/eval_{val,test}.json` and `train_summary.json` (single run, seed 42; **no mean ± std** — see Limitations). Inference time is per pair on the same GPU.

**Accuracy–speed–size trade-off.** Fusion roughly doubles parameters (0.46 M → 0.96–1.14 M) and triples inference time (1.8 → 4.8–5.5 ms/pair). The best fusion model (A1, 90.64%) does **not** beat `depth_only` (90.84%) on full-test Macro-F1, so on this test split the extra cost buys robustness (§3.5) and better outdoor-class F1, not a higher overall score.

### 3.3 Per-Class Results
| Class | Valid LiDAR % (train) | RGB-only | Depth-only | Simple Fusion | Improved Fusion |
|---|---|---|---|---|---|
| `Indoor-Level` | 98.1% | 67.09% | **97.22%** | 65.08% | 88.36% |
| `Indoor-Mid` | 98.7% | 51.27% | **96.68%** | 53.24% | 86.52% |
| `Indoor-High` | 99.4% | 60.53% | **97.12%** | 63.62% | 91.98% |
| `Outdoor-Level` | 84.8% | 83.92% | **96.45%** | 91.03% | 90.17% |
| `Outdoor-Mid` | 62.2% | 71.71% | 83.91% | 80.39% | **85.27%** |
| `Outdoor-High` | 62.1% | 59.20% | 73.63% | 74.47% | **80.41%** |

![Figure 4. Row-normalised test confusion matrices of the four mandatory models](assets/confusion_matrices.png)

### 3.4 Comparison and Discussion
- **E1 — Depth is the strongest single modality, and naive fusion does not help.** `depth_only` beats `rgb_only` by **+25.2 pts** Macro-F1 (90.84 vs 65.62) and by +25.1 pts in elevation accuracy (95.45 vs 70.36). The class definition is geometric (scanner pitch), and $\partial_y \tilde{d}$ measures it almost directly, so depth generalises across buildings; RGB must infer pitch from appearance and suffers from the shift to the unseen test building `00000`. Even for the *domain* sub-task depth is better (97.45% vs 90.91%), since outdoor range (9–15 m mean) and sky dropout are themselves strong cues. `simple_fusion` (71.30%) is far below `depth_only`: trained with a single CE loss, it fits the RGB branch, which reduces training loss faster, and largely ignores depth — confirmed by its collapse to **3.41%** Macro-F1 when depth is removed versus 44.77% when RGB is removed (§3.5). Hypothesis E1 is supported for depth dominance; fusion did **not** beat the best unimodal model.
- **E2 — Improved fusion fixes naive fusion (+15.82 pts)** (71.30 → 87.12) and closes most of the gap to `depth_only` (−3.72 pts). Indoor-class F1 rises from 53–65% to 87–92%.
- **Where fusion helps (outdoor, sparse LiDAR).** On `Outdoor-Mid` and `Outdoor-High`, where ~38% of laser returns are missing, `improved_fusion` beats both unimodal models (**85.27%** and **80.41%** F1; +1.36 and +6.78 pts over depth-only; A1 reaches 84.44% and 82.54%). On the 150 noisy-LiDAR test samples it reaches **91.92%** Macro-F1 vs **80.39%** for depth-only (89.66% for A1, 91.09% for A2). RGB therefore adds information exactly where the geometry is incomplete.
- **Where fusion hurts (indoor, clean LiDAR).** On indoor classes depth-only is near-perfect (96.7–97.2%) and every fusion model is lower (86.5–92.0% for Model 4): adding an RGB branch that generalises poorly across buildings injects noise into an already reliable decision.
- **Which hypotheses are not supported.** The ablations (§3.6) show that the gain of Model 4 over simple fusion comes from **auxiliary supervision + modality dropout**, not from cross-attention or the gate. The learned gate also does not behave as designed: its mean RGB weight is **0.455** on clean-LiDAR samples and **0.402** on noisy ones, i.e. it shifts weight *away* from RGB when LiDAR is sparse.
- **Conclusions we cannot draw yet.** With one seed and two test scenes, differences below ~2–3 pts (e.g. A1 90.64% vs depth-only 90.84%, or 91.92% vs 91.09% on noisy LiDAR) are within run-to-run and scene-to-scene variation and are not claimed as significant.

### 3.5 Modality Interaction: Support vs. Conflict Cases (Section 30)
Test samples are grouped by whether each unimodal baseline is correct:

| Regime (test, $n=1,100$) | Samples (%) | Simple fusion correct | Improved fusion correct |
|---|---|---|---|
| **Support** — both unimodal correct (RGB ✓, Depth ✓) | 671 (61.0%) | 578 / 671 (86.1%) | **643 / 671 (95.8%)** |
| **Conflict** — RGB ✓, Depth ✗ | 41 (3.7%) | 27 / 41 (65.9%) | **30 / 41 (73.2%)** |
| **Conflict** — RGB ✗, Depth ✓ | 351 (31.9%) | 140 / 351 (39.9%) | **275 / 351 (78.3%)** |
| **Complementary** — both unimodal wrong (RGB ✗, Depth ✗) | 37 (3.4%) | 11 / 37 (29.7%) | **19 / 37 (51.4%)** |

- **Support:** when both modalities agree, improved fusion is almost always right (95.8%); simple fusion still loses 13.9% of these "easy" cases, another sign that it does not use depth properly.
- **Conflict:** conflicts are dominated by RGB being wrong (351 vs 41 cases). Improved fusion follows the correct modality in **78.3%** and **73.2%** of the two conflict types; simple fusion mostly follows RGB and fails in 60.1% of the "depth right, RGB wrong" cases. Typical RGB-right/depth-wrong cases are sky-dominated outdoor frames with few valid returns; typical depth-right/RGB-wrong cases are indoor rooms whose colours and furniture differ from the training buildings.
- **Complementary evidence:** in 19 of 37 samples where *both* unimodal models fail, improved fusion is correct — the combination contains information neither branch exploits alone.

![Figure 5. Qualitative test examples for each regime: complementary success, conflict resolved via RGB, conflict resolved via depth, shared failure](assets/support_conflict_examples.png)

**Missing-modality stress test (E5)** and LiDAR-validity breakdown (test Macro-F1):

| Fusion model | Full test | Clean LiDAR (≥65%, n=950) | Noisy LiDAR (<65%, n=150) | Drop depth at test | Drop RGB at test |
|---|---|---|---|---|---|
| Simple fusion | 71.30% | 65.37% | 67.10% | 3.41% | 44.77% |
| Improved fusion | 87.12% | 84.74% | **91.92%** | 59.36% | 73.24% |
| A1: no cross-attn / no gate | **90.64%** | **87.99%** | 89.66% | **63.99%** | **76.76%** |
| A2: no aux / no modality drop | 74.74% | 69.89% | 91.09% | 23.59% | 49.95% |

Models trained with aux loss and depth dropout keep **59–64%** Macro-F1 with no LiDAR at all, whereas simple fusion collapses to near chance (3.41%). Dropping RGB costs Model 4 about 14 pts (87.12 → 73.24), which shows the fused model does use RGB, even though RGB was never dropped during training.

### 3.6 Ablation Study
| Comparison | Changed component | Val Macro-F1 | Test Macro-F1 | Drop-depth Macro-F1 | Conclusion |
|---|---|---|---|---|---|
| Model 4 → **A1** | remove cross-attention + validity gate | 80.87 → **83.91** (+3.04) | 87.12 → **90.64** (+3.52) | 59.36 → 63.99 | Cross-attention + gate **do not help** on this data; the simpler gated-average fusion is better on val (the selection metric) and on test. |
| Model 4 → **A2** | remove aux loss + modality dropout | 80.87 → 73.76 (−7.11) | 87.12 → 74.74 (−12.38) | 59.36 → 23.59 | Aux supervision + modality dropout are the **key component**: without them the model behaves like simple fusion and becomes fragile to missing LiDAR. |

Interpretation: with only 12 tokens of 128-d and ~5 k training pairs, the extra cross-attention and gate parameters (+158,978) add variance without adding usable signal; the main problem of naive fusion was **optimisation imbalance** (one branch dominating), which auxiliary per-modality losses address directly. Based on validation Macro-F1, **A1 is the configuration we would select** as the final multimodal model.

### 3.7 Error Analysis
Error groups are computed from the saved test confusion matrices (`outputs/*/eval_test.json`). Share of each model's misclassified test samples:

| Error group | RGB-only (388 errors) | Depth-only (78) | Simple fusion (344) | Improved fusion (133) |
|---|---|---|---|---|
| **G1** Adjacent elevation, same domain | 230 (59.3%) | 49 (62.8%) | 228 (66.3%) | 91 (68.4%) |
| **G2** Wrong domain (Indoor↔Outdoor) | 100 (25.8%) | 28 (35.9%) | 49 (14.2%) | 40 (30.1%) |
| **G3** Level↔High, same domain | 58 (14.9%) | 1 (1.3%) | 67 (19.5%) | 2 (1.5%) |

**Error taxonomy** (numbers for improved fusion on the test split unless stated):

| Group | Description | Frequency / rate | Examples | Hypothesised cause | Improvement ideas |
|---|---|---|---|---|---|
| **G1** Adjacent-elevation confusion | Correct domain, elevation off by one regime (Level↔Mid, Mid↔High) | 91 / 133 errors (68.4%); 25 / 103 `Outdoor-High` → `Outdoor-Mid` (24.3%); 28 / 235 `Indoor-Mid` → `Indoor-High` (11.9%) | Upward outdoor views into tree canopies or tall façades (Figure 5, shared-failure row) | Regimes differ by a 10° pitch step (030° vs 040°), which moves the horizon/floor line by only a few rows at 72 × 96; canopies and façades hide the sky that normally marks a high view | Higher input resolution; ordinal or regression loss on `v_angle`; explicit horizon / plane-normal features |
| **G2** Domain error | Indoor predicted as outdoor or vice versa | 40 / 133 errors (30.1%); 16 / 217 `Indoor-Level` → `Outdoor-Level`; 9 / 142 `Outdoor-Level` → `Indoor-Level` | Level views of large indoor halls; outdoor views close to a building wall | Long indoor range with windows and short outdoor range with few sky pixels give overlapping depth statistics and ambiguous appearance | Pretrained RGB features for scene semantics; global depth statistics (max range, sky fraction) as explicit inputs |
| **G3** Two-step elevation error | Level↔High within the same domain | 2 / 133 for improved fusion, 1 / 78 for depth-only, but 58 / 388 for RGB-only and 67 / 344 for simple fusion | — | Only models that ignore the geometric cue make this error, which confirms that simple fusion does not use depth | Auxiliary per-modality supervision (already in Model 4) |
| **G4** Over-reliance on one modality | Fused prediction follows the wrong modality in a conflict | Simple fusion fails 211 / 351 (60.1%) of "depth right, RGB wrong" conflicts; improved fusion fails 76 / 351 (21.7%) | Indoor rooms whose colours and furniture differ from the training buildings (Figure 5) | Single-loss fusion lets the faster-learning RGB branch dominate | Aux loss + modality dropout (A2 ablation shows −12.38 pts without them); also dropping RGB in training |

### 3.8 Limitations, Generalisation and Future Work
- **Data:** only 15 scenes; val and test have **one indoor and one outdoor scene each**, so results measure generalisation to two locations, and validation curves are noisy. Labels come from scanner metadata and are geometric by construction, which structurally favours the depth modality. All splits come from DIODE's training partition, so numbers are not comparable to the public benchmark.
- **Method:** small from-scratch ConvNets at 72 × 96; no pretrained RGB encoder; modality dropout only drops LiDAR (never RGB); the validity gate did not learn the intended behaviour.
- **Experimental:** a single seed (42) per configuration, so no mean ± std; hyperparameters were fixed, not tuned per model. Checkpoints are selected on val and every main number is also reported on the untouched test split.
- **Generalisation:** results may not transfer to other sensors (sparse automotive LiDAR, consumer depth cameras) or to continuous pitch angles.
- **Future work:** multi-seed runs and scene-level cross-validation; pretrained RGB backbone; ordinal loss for elevation; dropping RGB as well during training; replacing the gate with a simpler reliability weighting based on $r_{\text{valid}}$.

### 3.9 Conclusion
*Does combining RGB and LiDAR help classify environment domain and camera elevation?* Partly. Depth alone is already very strong (90.84% Macro-F1) because the target is geometric, and **naive late fusion is worse than depth alone** (71.30%). Fusion becomes competitive only when each branch is supervised separately and trained with modality dropout (87.12%–90.64%); it then outperforms depth-only on sparse-LiDAR outdoor classes (up to +6.78 pts F1 on `Outdoor-High`), resolves most RGB–depth conflicts, and stays usable when LiDAR is missing (59–64% vs 3.41%). Cross-attention and the validity gate did not contribute on this dataset; the simpler A1 configuration is the one we would select.

---

## 4. AI Usage Disclosure
In accordance with Sections 5.1 and 5.2 of the CO3133 Course Handbook, this section records the AI tools reported by the three members of Group CR7, their purposes, affected work, verification, and sources. The group also maintains a detailed disclosure record with all log entries in `assignment3/AI_USAGE.md`; the entry numbers below refer to that file.

### 4.1 Group Member Roles and AI Usage Overview

| Member | Assignment contributions | AI tools reported | Verification role |
|---|---|---|---|
| **Trần Hoàng Vỹ Khang** (`2352502`) | Paired-data collection and pair-validity checks, scene-level split and scene manifest, multimodal data pipeline, seeds and configs, repository and checkpoint instructions. | Claude Code CLI / Antigravity AI Assistant (Claude Sonnet 5, Claude Opus 5); log entry 1. | Verified 0 missing pairs, 0 shared scenes and the EDA statistics; reviewed the final report. |
| **Đỗ Đăng Khoa** (`2352554`) | Unimodal vs. multimodal comparison, metrics, support/conflict analysis, error analysis, compute cost, assignment page, final report, slides and video. | Antigravity AI Assistant (Claude model), log entry 4; Claude Code VS Code extension (Claude Opus 5.5), log entry 5. | Primary verifier of run artefacts, figures and every number in this report. |
| **Dương Đăng Khoa** (`2352551`) | Modality encoders, simple and improved fusion, joint loss, modality dropout, ablation design, methodology. | Antigravity AI Assistant (Claude model); log entries 2–3. | Verified tensor shapes, gradient flow, loss formulas and parameter counts via unit tests; reviewed the final report. |

### 4.2 Detailed Disclosure Entries
The entries below summarise the reported AI assistance and verification process. Each entry records the tool, user, stage, purpose, affected work, representative prompts or log location, treatment of AI output, responsible verification, and verification sources.

#### 4.2.1 Entry 1: Cross-Modal Pair Validity and Scene-Disjoint Split Review
- **Tool and model:** Claude Code CLI / Antigravity AI Assistant (Claude Sonnet 5, Claude Opus 5).
- **Member and stage:** Trần Hoàng Vỹ Khang (`2352502`), M1 Proposal and multimodal EDA, October 2026.
- **Purpose and category:** Data-pipeline review and cross-modal compliance check against Handbook Sections 27, 28.1, 28.2 and 31.
- **Affected work:** `src/data/dataset.py`, `scripts/eda.py`, `proposal/scenes_used.csv`, `outputs/eda/summary.md`. Report Sections 1.2–1.5.
- **Representative prompts and log:** *"Kiểm tra thiết kế bài toán phân loại đa phương thức 6 lớp (Domain x Camera Elevation) trên 7,195 cặp RGB-Depth của DIODE theo đúng các ràng buộc Section 28.1 và 28.2 của handbook"* (check the 6-class multimodal formulation on 7,195 DIODE RGB–depth pairs against handbook Sections 28.1 and 28.2). Recorded as log entry 1.
- **Editing and verification:** The review confirmed the class and pair thresholds, that synchronous horizontal flipping preserves both domain and elevation labels, and that invalid laser returns must be excluded from the vertical gradient. The member ran `scripts/eda.py` on all 7,195 samples, confirming 0 missing files and 0 shared scenes, and checked the class-balance and LiDAR-validity statistics.
- **Responsible verification:** Trần Hoàng Vỹ Khang (`2352502`).
- **Verification sources:** Course Handbook Sections 27, 28.1, 28.2 and 31; Vasiljevic et al. (2019); `outputs/eda/summary.md`.

#### 4.2.2 Entry 2: Architecture Review of Unimodal Encoders and Simple Late Fusion
- **Tool and model:** Antigravity AI Assistant (Claude model).
- **Member and stage:** Dương Đăng Khoa (`2352551`), M2 Draft, October 2026.
- **Purpose and category:** Architecture review and test verification; no direct code modification.
- **Affected work:** `src/models/encoders.py`, `src/fusion/modules.py`, `src/models/multimodal.py`, `tests/test_multimodal.py`. Report Sections 2.2–2.3.
- **Representative prompts and log:** *"Rà soát kiến trúc ModalityEncoder cho nhánh RGB (Modality A) và nhánh Depth-Geometry (Modality B) cùng SimpleConcatFusion để đảm bảo so sánh công bằng về số chiều embedding và số tham số"* (review the encoders of both branches and the concatenation fusion for a fair comparison of embedding size and parameter count). Recorded as log entry 2.
- **Editing and verification:** The review confirmed identical encoder capacity for both modalities (463,974 parameters each) and that all heads return raw logits for `nn.CrossEntropyLoss`. The member ran `tests/test_multimodal.py` (output shape `(B, 6)`, non-zero gradients for all model families) and then trained and evaluated `rgb_only`, `depth_only` and `simple_fusion`.
- **Responsible verification:** Dương Đăng Khoa (`2352551`).
- **Verification sources:** PyTorch `nn.Module`, `nn.MultiheadAttention` and `nn.CrossEntropyLoss` documentation; Course Handbook Sections 29.1–29.2.

#### 4.2.3 Entry 3: Review of Cross-Modal Attention, Validity Gate and Ablation Design
- **Tool and model:** Antigravity AI Assistant (Claude model).
- **Member and stage:** Dương Đăng Khoa (`2352551`), M3 improved fusion and ablations, October 2026.
- **Purpose and category:** Architecture review and controlled-experiment design check (Handbook Sections 29.2 and 30).
- **Affected work:** `src/fusion/modules.py`, `src/models/multimodal.py`, `src/engine/loss.py`, `configs/*.yaml`. Report Sections 2.3, 2.5 and 3.6.
- **Representative prompts and log:** *"Kiểm tra cơ chế BidirectionalCrossModalAttention trên 12 vùng không gian (3x4) kết hợp cổng tin cậy ValidityConditionedGatedFusion nhận tỉ lệ valid_ratio của LiDAR và hàm loss phụ trợ unimodal"* (check the cross-attention over 12 spatial regions, the validity-conditioned gate and the auxiliary unimodal loss). Recorded as log entry 3.
- **Editing and verification:** The review checked that modality dropout is active only in training mode and that the two ablations each change one component group while seed, optimiser, epochs and splits stay fixed. The member computed gate activations on clean vs. noisy LiDAR test samples and ran the missing-modality stress tests in `evaluate.py`.
- **Responsible verification:** Dương Đăng Khoa (`2352551`) and Đỗ Đăng Khoa (`2352554`).
- **Verification sources:** Course Handbook Sections 29.2 and 30; run outputs in `outputs/`.

#### 4.2.4 Entry 4: Review of the Support/Conflict Taxonomy and Cross-Artefact Consistency
- **Tool and model:** Antigravity AI Assistant (Claude model).
- **Member and stage:** Đỗ Đăng Khoa (`2352554`), with Trần Hoàng Vỹ Khang (`2352502`) and Dương Đăng Khoa (`2352551`), M3 evaluation and documentation, October 2026.
- **Purpose and category:** Result-analysis review and numerical consistency check.
- **Affected work:** `evaluate.py`, `scripts/make_report.py`, `results/tables.md`, `README.md`, `index.html`. Report Sections 3.2 and 3.5.
- **Representative prompts and log:** *"Kiểm tra script phân loại 4 nhóm đồng thuận/xung đột giữa RGB-only, Depth-only và Fusion trên tập test (1,100 mẫu), và đối chiếu toàn bộ bảng biểu trong README, index.html, CR7_A3_Report.md với JSON thực nghiệm"* (check the four-regime support/conflict script on the 1,100 test samples and cross-check all tables against the run JSON files). Recorded as log entry 4.
- **Editing and verification:** The review confirmed that the four regimes are mutually exclusive and sum to 1,100. All three members inspected the confusion matrices, learning curves and qualitative support/conflict examples against the raw test predictions.
- **Responsible verification:** Đỗ Đăng Khoa (`2352554`), Trần Hoàng Vỹ Khang (`2352502`) and Dương Đăng Khoa (`2352551`).
- **Verification sources:** `outputs/*/eval_test.json`, `outputs/support_conflict_test.json`; Course Handbook Sections 3, 5.2 and 29–32.

#### 4.2.5 Entry 5: M3 Compliance Check and Report Completion
- **Tool and model:** Claude Code (VS Code extension), using Claude Opus 5.5.
- **Member and stage:** Đỗ Đăng Khoa (`2352554`), M1 proposal check (17 November 2026) and M3 Final report (30 November – 01 December 2026).
- **Purpose and category:** Handbook compliance check of the A3 deliverables, result analysis and report drafting.
- **Affected work:** this report — new or rewritten Sections 1.1–1.5 (labelling, subset rule, EDA, split, preprocessing and example batch), 2.1–2.5 (pipeline, losses, pretraining strategy, library vs. self-implemented code, training setup, experimental design), 3.1, 3.4, 3.6–3.9 and this Section 4. No source code, configuration or run output was changed by the tool, and no new experiment was run.
- **Representative prompts and log:** *"bạn đọc handbook-ene-v2 xem ass3 bên tôi đủ chưa còn thiếu gì nữa ko?"* (read the handbook and check whether Assignment 3 is complete and what is missing); *"đọc file .md xem đủ chưa"* (check whether the Markdown report is complete); *"bạn bổ sung sao cho hoàn chỉnh đi"* (complete the missing parts of the report). Recorded as log entry 5.
- **Editing and verification:** Every number was cross-checked against `outputs/*/eval_{val,test}.json`, `train_summary.json`, `history.csv`, `configs/*.yaml` and `proposal/scenes_used.csv`; error-group counts were recomputed from the saved confusion matrices. The check corrected earlier claims that did not match the run outputs (that cross-attention and the gate improve results, the share of adjacent-elevation errors, peak VRAM and Python version). The group edited the wording and confirmed the interpretations in Sections 3.4–3.9.
- **Responsible verification:** Đỗ Đăng Khoa (`2352554`), with review by Trần Hoàng Vỹ Khang (`2352502`) and Dương Đăng Khoa (`2352551`).
- **Verification sources:** Saved run outputs and source code in `assignment3/`; Course Handbook Sections 3, 4 and 24–32; Vasiljevic et al. (2019).

### 4.3 Declaration
The group declares that the task formulation, scene-level split, model implementations, controlled-experiment design and conclusions are the group's own work, and that every reported number comes from runs executed on group hardware. All AI-assisted code, figures and text were reviewed and verified by the responsible members as described above. The group accepts that the instructor may interview any member and request explanation, live edits, metric interpretation or partial reproduction (Handbook Section 5.5).
