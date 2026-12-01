# CO3133-Semester-261 – Group CR7 – Assignment 3
## Multimodal Classification on DIODE: RGB Appearance + LiDAR Geometry

> Slide outline for the Assignment 3 presentation, covering the whole assignment (~15 slides, ~12–15 min).
> Coverage follows Handbook §2.3: problem & data → method → experimental setup → main results → **modality interaction (support vs. conflict)** → error analysis → conclusion (+ short demo).
> All three members present a part. **Speaker** and **Notes** lines are for the presenters, not for the slides.

| Part | Slides | Speaker |
| :--- | :--- | :--- |
| Problem & data | 1–4 | Trần Hoàng Vỹ Khang (2352502) |
| Method, setup, experiments, main results | 5–10 | Dương Đăng Khoa (2352551) |
| Support/conflict + demo, robustness & ablation, error analysis, conclusion | 11–15 | Đỗ Đăng Khoa (2352554) |

---

### Slide 1 — Title
- **Multimodal Scene & Camera-Elevation Classification from RGB + LiDAR (DIODE)**
- CO3133 Deep Learning and Its Applications · Semester 261 · Lecturer: Lê Thành Sách
- Group CR7: Trần Hoàng Vỹ Khang (2352502) · Đỗ Đăng Khoa (2352554) · Dương Đăng Khoa (2352551)

**Speaker:** Khang. **Notes:** Giới thiệu nhóm, chủ đề, ai trình bày phần nào.

---

### Slide 2 — Problem
- Input: **two aligned modalities** of the same scanner pose
  - Modality A: RGB image (3 × 72 × 96)
  - Modality B: LiDAR geometry (3 × 72 × 96): log-depth, validity mask, vertical depth gradient
- Output: **6 classes** = {Indoor, Outdoor} × {Level 0–10°, Mid 20–30°, High 40–50°}
- Uses: robots, drones, AR headsets need to know *where* they are and *how the camera is tilted*
- Main difficulties:
  - Adjacent elevation classes differ by only **10°**
  - Outdoors, **~38 % of laser points are lost** to the sky
  - Strong appearance change between buildings (split by scene)
- **Research question:** does fusing RGB and LiDAR beat each modality alone, and which fusion design matters?

**Speaker:** Khang.

---

### Slide 3 — Dataset & Multimodal EDA
- DIODE (Vasiljevic et al., 2019), MIT license, Kaggle mirror v8
- **7,195 paired samples**, 15 scenes, 6 classes (≥ 5 classes, ≥ 5,000 pairs → Handbook §28.2 ✓)
- Pairs are aligned **by construction** (same FARO scanner pose); **0 missing files**
- Labels come from scanner metadata in the file name (`indoors/outdoor`, vertical angle `v_angle`) — no manual labelling
- Visuals: `assets/eda_class_and_validity.png`, `assets/eda_paired_modalities.png`
- Key findings:
  - Classes almost balanced in train (max/min = 1.22)
  - Valid LiDAR: **98–99 % indoor**, **62 % for Outdoor-Mid/High** → depth is partly missing exactly where the sky is

**Speaker:** Khang.

---

### Slide 4 — Split & Preprocessing
- **Scene-level split**, 0 shared scenes:
  - train 4,995 (11 scenes) · val 1,100 (00001 + 00017) · test 1,100 (00000 + 00018)
- Resize to 72 × 96; RGB → ImageNet norm
- LiDAR → 3 channels: log-depth · validity mask · vertical gradient (only where both pixels are valid, so missing points do not create fake edges)
- **Synchronous horizontal flip** of RGB + depth + mask (keeps the label); no vertical flip / crop (would change the tilt)
- Batch: `rgb [64,3,72,96]`, `depth_geo [64,3,72,96]`, `valid_ratio [64,1]`, `label [64]`

**Speaker:** Khang. **Notes:** Nhấn mạnh chia theo scene để tránh leakage, và lý do không lật dọc.

---

### Slide 5 — Pipeline
- Raw paired data → preprocessing & alignment → data loader → **two encoders** → **fusion** → loss → AdamW + cosine → prediction → evaluation
- Metrics: **Macro-F1** (primary), accuracy, domain accuracy, elevation accuracy
- Extra evaluation: support/conflict regimes, clean vs noisy LiDAR, **missing-modality stress test**

**Speaker:** Dương Đăng Khoa.

---

### Slide 6 — Models (4 mandatory + 2 ablations)
| # | Model | Fusion | Params |
| :--- | :--- | :--- | ---: |
| 1 | RGB-only | — | 0.46 M |
| 2 | Depth-only | — | 0.46 M |
| 3 | Simple fusion | late concat, single CE loss | 0.96 M |
| 4 | Improved fusion | cross-attention + validity gate + aux loss + modality dropout | 1.14 M |
| A1 | Ablation | Model 4 **without** cross-attention & gate | 0.98 M |
| A2 | Ablation | Model 4 **without** aux loss & modality dropout | 1.14 M |

- Same 4-stage ConvNet encoder for both modalities (fair comparison), trained **from scratch**
- Improved fusion: 12 spatial tokens per modality, 4-head **cross-attention**, gate conditioned on the valid-LiDAR ratio
- Loss: CE(fused) + 0.3 · (CE(RGB head) + CE(depth head)); LiDAR dropped with p = 0.15 during training

**Speaker:** Dương Đăng Khoa.

---

### Slide 7 — Training Setup
- AdamW (lr 1e-3, wd 1e-4), cosine schedule, **12 epochs**, batch 64, AMP
- **Same settings for all 6 runs** — only the studied factor changes
- Checkpoint = highest val Macro-F1; **test evaluated once**
- Seed 42, deterministic cuDNN
- Hardware: RTX 3050 Laptop (4 GB), 1–2 min per run, ≤ 0.79 GB VRAM

**Speaker:** Dương Đăng Khoa.

---

### Slide 8 — Experiments
| # | Question | Changed factor |
| :--- | :--- | :--- |
| E1 | Unimodal vs simple fusion | input modality |
| E2 | Does the improved design fix fusion? | fusion design |
| **E3 (ablation A1)** | Do cross-attention + gate help? | **attention + gate on/off** |
| **E4 (ablation A2)** | Do aux loss + modality dropout help? | **aux loss + dropout on/off** |
| E5 | Robust to a missing modality? | test input: full / no LiDAR / no RGB |

- Decision rule: a component is useful only if removing it **lowers val Macro-F1**

**Speaker:** Dương Đăng Khoa. **Notes:** Nêu rõ tiêu chí quyết định dựa trên val, test chỉ để xác nhận.

---

### Slide 9 — Training Behaviour
- Visual: `assets/curves_all_models.png`
- Best checkpoints at epoch 11/12 (RGB-only: 9); LR near zero at the end → converged
- RGB-only and simple fusion: train loss keeps falling, val loss flat after epoch 6–8 → **overfit to training buildings**
- Val curves jump a lot (val = only 2 scenes) → small differences must be read with caution

**Speaker:** Dương Đăng Khoa.

---

### Slide 10 — Main Results (test)
| Model | Macro-F1 ↑ | Domain Acc | Elev. Acc | ms/pair |
| :--- | ---: | ---: | ---: | ---: |
| RGB-only | 65.62 % | 90.91 % | 70.36 % | 1.8 |
| **Depth-only** | **90.84 %** | 97.45 % | **95.45 %** | 1.8 |
| Simple fusion | 71.30 % | 95.55 % | 71.91 % | 4.8 |
| Improved fusion | 87.12 % | 96.36 % | 91.18 % | 5.5 |
| A1: no attn / gate | 90.64 % | **97.73 %** | 94.09 % | 5.1 |

- **E1:** depth ≫ RGB (+25 pts) — the classes are geometric (camera tilt)
- **Simple fusion is worse than depth alone** — it learns mostly from RGB
- **E2:** improved fusion fixes this: **+15.8 pts** over simple fusion
- Fusion does **not** beat depth-only overall — but wins outdoors (next slides)

**Speaker:** Dương Đăng Khoa. **Notes:** Nói thẳng fusion không thắng depth-only trên toàn test; handbook cho phép nhưng phải giải thích.

---

### Slide 11 — Modality Interaction: Support vs Conflict
| Regime (test, n = 1,100) | Samples | Simple fusion | Improved fusion |
| :--- | ---: | ---: | ---: |
| **Support** (RGB ✓, Depth ✓) | 671 | 86.1 % | **95.8 %** |
| **Conflict** (RGB ✓, Depth ✗) | 41 | 65.9 % | **73.2 %** |
| **Conflict** (RGB ✗, Depth ✓) | 351 | 39.9 % | **78.3 %** |
| **Complementary** (both ✗) | 37 | 29.7 % | **51.4 %** |

- Visual: `assets/support_conflict_examples.png`
- Simple fusion follows RGB in conflicts → wrong in 60 % of "depth right, RGB wrong" cases
- Improved fusion picks the right modality most of the time, and **solves 19 of 37 cases both single models get wrong**
- Where RGB helps: **Outdoor-High** F1 80.4 % vs 73.6 % depth-only (sky-heavy, sparse LiDAR)

**Speaker:** Đỗ Đăng Khoa. **Notes:** Đây là phần handbook bắt buộc cho A3 (§2.3). Nói xong thì chạy demo.

---

### Slide 12 — Robustness & Ablation
| Model | Full test | Noisy LiDAR (< 65 %) | No LiDAR at test | No RGB at test |
| :--- | ---: | ---: | ---: | ---: |
| Simple fusion | 71.30 % | 67.10 % | **3.41 %** | 44.77 % |
| Improved fusion | 87.12 % | **91.92 %** | 59.36 % | 73.24 % |
| A1: no attn / gate | **90.64 %** | 89.66 % | **63.99 %** | **76.76 %** |
| A2: no aux / dropout | 74.74 % | 91.09 % | 23.59 % | 49.95 % |

- **A2 (remove aux loss + dropout): −12.4 pts** → this is the **key component**
- **A1 (remove attention + gate): +3.5 pts** → attention and gate **do not help** here
- Gate shifts weight *away* from RGB when LiDAR is sparse (0.455 → 0.402) — opposite of the design
- Simple fusion collapses without LiDAR (3.4 %); improved models stay usable (59–64 %)

**Speaker:** Đỗ Đăng Khoa.

---

### Slide 13 — Error Analysis
- Visual: `assets/confusion_matrices.png`
- **G1 Adjacent elevation** (68 % of errors): e.g. 24 % of Outdoor-High → Outdoor-Mid; a 10° step moves the horizon only a few rows at 72 × 96
- **G2 Wrong domain** (30 %): large indoor halls vs outdoor views close to a wall
- **G3 Level ↔ High** (2 steps): almost 0 for models using depth, but 58–67 cases for RGB-only and simple fusion → they ignore geometry
- **G4 Following the wrong modality** in conflicts: 60 % (simple) → 22 % (improved)
- Ideas: higher resolution, ordinal loss on the angle, pretrained RGB encoder

**Speaker:** Đỗ Đăng Khoa.

---

### Slide 14 — Compute Cost
- Fusion: **2× parameters** (0.46 M → 0.96–1.14 M), **3× inference time** (1.8 → 4.8–5.5 ms/pair), ~2× VRAM (0.43 → 0.79 GB)
- Training: 62 s (unimodal) vs 99–123 s (fusion) on an RTX 3050 Laptop
- Trade-off: the extra cost buys **robustness to missing / sparse LiDAR**, not a higher overall score

**Speaker:** Đỗ Đăng Khoa.

---

### Slide 15 — Conclusion & Limitations
- **Depth alone is very strong** (90.8 %) because the labels are geometric; **naive fusion is worse** (71.3 %)
- Fusion works only with **per-modality supervision + modality dropout** (87–91 %): better on sparse-LiDAR outdoor classes, resolves most conflicts, survives missing LiDAR
- Cross-attention and the validity gate **did not help** → we would choose the simpler A1 model
- Limitations: 1 indoor + 1 outdoor scene in val/test; one seed; small from-scratch models at 72 × 96
- Future work: multi-seed + scene cross-validation, pretrained RGB encoder, ordinal loss, drop RGB too during training
- Links: GitHub Pages assignment page · source code · report PDF · `AI_USAGE.md` (AI use disclosed per Handbook §5)

**Speaker:** Đỗ Đăng Khoa, then all three for Q&A. **Notes:** Kết thúc bằng câu trả lời cho câu hỏi nghiên cứu ở slide 2.

---
---

# Presentation Script

> Simple English, short sentences. About 40–60 seconds per slide. **Bold** = key point you must say.
> **[Action]** lines tell you what to do on screen (point the mouse, zoom, switch window, run a command). They are not spoken.
> Do not read the slide word by word; say it in your own words.

## Part 1 — Trần Hoàng Vỹ Khang (Slides 1–4, ~3 min)

**Slide 1 — Title**
> **[Action]** Camera on (all three members visible if possible). Title slide on screen.

> Hello everyone. We are group CR7. Our Assignment 3 topic is **multimodal classification: we combine a normal photo and a laser depth scan** of the same place. I am Khang, and I will talk about the problem and the data. Then Dương Đăng Khoa will explain our models and main results, and Đỗ Đăng Khoa will show how the two modalities help or fight each other, a short demo, the error analysis and our conclusion.

**Slide 2 — Problem**
> **[Action]** Point at Modality A, then Modality B, then the 6 classes. End by pointing at the research question.

> For each sample we have **two inputs taken from the same scanner position**: an RGB photo, and a LiDAR depth scan. From the depth we build three channels: the distance, a mask that says where the laser came back, and how the depth changes from top to bottom.
> The model must answer two things at once: **is it indoor or outdoor, and is the camera level, tilted a bit, or tilted a lot?** That gives six classes.
> This is hard for three reasons. **Neighbouring tilt classes differ by only 10 degrees.** Outdoors, **about 38 percent of the laser points are lost to the sky.** And buildings look very different from each other.
> Our question is: **is combining the two modalities better than using one, and which part of the fusion really matters?**

**Slide 3 — Dataset & EDA**
> **[Action]** On `eda_paired_modalities.png`: point at one RGB image, then its depth, mask and gradient channels. On `eda_class_and_validity.png`: point at the class bars, then the low boxes for Outdoor-Mid and Outdoor-High.

> We use the DIODE dataset, MIT license. We have **7,195 pairs from 15 scenes and 6 classes**, which meets the handbook size rule.
> The pairs are **truly aligned, because the photo and the scan come from the same scanner position.** We checked that no file is missing. The labels come from the scanner information in the file names, so nobody labelled them by hand.
> The most important finding: **indoors almost all laser points are valid, but for outdoor tilted views only about 62 percent are valid.** So the depth is missing exactly where there is sky.

**Slide 4 — Split & Preprocessing**
> **[Action]** Point at the split line (scene IDs). Then point at the three depth channels and the flip line.

> **We split the data by scene, not by image**, so the same building never appears in both train and test. We checked: zero shared scenes.
> We resize both inputs to 72 by 96. For the depth gradient, **we only use pixels where both neighbours are valid**, so missing laser points do not create fake edges.
> For augmentation we **flip the photo and the scan together, left to right.** We do not flip up and down, because that would change the camera tilt, which is our label. Now Dương Đăng Khoa will explain the models.

## Part 2 — Dương Đăng Khoa (Slides 5–10, ~5 min)

**Slide 5 — Pipeline**
> **[Action]** Move the mouse along the pipeline line from left to right. Stop on "fusion".

> This is our pipeline. The paired data goes through preprocessing and the data loader, then **each modality has its own encoder, and a fusion step combines them.** Then we compute the loss, train, predict and evaluate.
> Our main metric is **Macro-F1**, which treats all six classes equally. We also report accuracy, and accuracy for the indoor/outdoor part and the tilt part separately.

**Slide 6 — Models**
> **[Action]** Point at rows 1–4 of the table, then at A1 and A2.

> The handbook asks for four models. **Model 1 uses only RGB. Model 2 uses only depth.** Both use the same small ConvNet, so the comparison is fair. **Model 3 is simple fusion**: we join the two feature vectors and classify.
> **Model 4 is our improved fusion.** It has four parts: **cross-attention** between the two modalities, a **gate** that looks at how much LiDAR is valid, **extra loss heads** for each modality, and **modality dropout**, where we hide the LiDAR input 15 percent of the time during training.
> To see which parts matter, we have two ablations. **A1 removes the attention and the gate. A2 removes the extra losses and the dropout.**

**Slide 7 — Training Setup**
> **[Action]** Point at "Same settings for all 6 runs" and "test evaluated once".

> All six runs use exactly the same settings: AdamW, a cosine schedule, 12 epochs, batch size 64. **Only the thing we study changes.**
> **We pick the best epoch on validation, and we run the test set only once.** Each run takes one to two minutes on a small 4 GB laptop GPU.

**Slide 8 — Experiments**
> **[Action]** Point at each row E1 → E5, stay on E3 and E4, then the decision rule.

> We have five experiments. E1 compares one modality against simple fusion. E2 checks if our improved design is better than simple fusion. **E3 and E4 are the ablations**: each one removes one group of parts. E5 tests what happens when one modality is missing at test time.
> **Our rule: a part is useful only if removing it makes the validation score worse.**

**Slide 9 — Training Behaviour**
> **[Action]** On `curves_all_models.png`: point at the RGB-only and simple-fusion validation loss staying flat, then at a big jump in the depth-only curve.

> For RGB-only and simple fusion, **training loss keeps going down, but validation stops improving after about epoch 6 to 8. They memorise the training buildings.**
> The validation curves also jump a lot, because **validation has only two scenes.** So we should not trust very small differences.

**Slide 10 — Main Results**
> **[Action]** Point at RGB-only (65.6), then depth-only (90.8), then simple fusion (71.3), then improved fusion (87.1).

> Here are the test results. **Depth alone is very strong: 90.8 percent, 25 points better than RGB.** This makes sense, because camera tilt is a geometry question, and depth measures geometry directly.
> The surprise: **simple fusion is worse than depth alone**, only 71 percent. It mostly listens to RGB and ignores the depth.
> **Our improved fusion fixes this and gains almost 16 points**, to 87 percent. But to be honest, **fusion does not beat depth alone on the whole test set.** The handbook says this is allowed if we explain why, and Đỗ Đăng Khoa will show where fusion does help.

## Part 3 — Đỗ Đăng Khoa (Slides 11–15, ~4 min, includes the live demo)

**Slide 11 — Support vs Conflict + short demo**
> **[Action]** In the table, point at each row. Then on `support_conflict_examples.png`, point at one example per row.

> We split the test images into four groups, by whether the RGB-only and depth-only models are right.
> **When both are right, they support each other**, and improved fusion is right 96 percent of the time.
> **When they conflict**, simple fusion mostly follows RGB, so when RGB is wrong it fails 60 percent of the time. **Improved fusion picks the right side 78 percent of the time.**
> And in 37 images where **both single models are wrong, improved fusion still gets 19 right.** So the two modalities together contain information that neither has alone.
> RGB helps most on **outdoor images looking up at the sky**, where the laser misses many points.

> **[Action — demo, ~30 s]** Switch to a terminal in `assignment3/` and run:
> `python evaluate.py --config configs/improved_fusion.yaml --split test`
> When it finishes, point at `MacroF1=0.8712` in the printed line. Then switch back to the slides.

> *(while it runs)* This is our real evaluation script. It loads our saved improved-fusion model, runs it on all 1,100 test pairs, and also runs the missing-modality test. … And the result is Macro-F1 0.871, the same as in our results table.

**Slide 12 — Robustness & Ablation**
> **[Action]** Point at simple fusion "No LiDAR" (3.41), then improved fusion (59.36). Then the A2 row, then the A1 row.

> First, robustness. **If we remove the LiDAR at test time, simple fusion falls to 3 percent — it completely breaks.** Our improved models still get about 60 percent.
> Now the ablations. **When we remove the extra losses and modality dropout, the score drops by 12 points.** So **this is the part that really matters.**
> But **when we remove the attention and the gate, the score actually goes up by 3.5 points.** So on this data, those two parts do not help. We also checked the gate: it gives *less* weight to RGB when LiDAR is sparse, which is the opposite of what we designed.

**Slide 13 — Error Analysis**
> **[Action]** On `confusion_matrices.png`, point at the cells next to the diagonal (adjacent tilt), then at the indoor/outdoor off-diagonal blocks.

> We grouped the errors. **The biggest group, about two thirds, is mixing up neighbouring tilt classes**, for example high and mid outdoors. A 10-degree change moves the horizon only a few pixels in our small images.
> The second group is **indoor versus outdoor mistakes**, like big halls or views very close to a building wall.
> Third, **mixing level and high**: models that use depth almost never do this, but RGB-only and simple fusion do it often, which again shows **they ignore the geometry.**

**Slide 14 — Compute Cost**
> **[Action]** Point at the "2× parameters" and "3× inference time" numbers.

> Fusion is more expensive: **two times the parameters and three times the inference time**, but still only about 5 milliseconds per pair. **The extra cost does not buy a higher overall score; it buys robustness** when LiDAR is sparse or missing.

**Slide 15 — Conclusion**
> **[Action]** Point at the first three bullets while answering the question. At the end, point at the links line. Camera on all three members for the closing.

> Back to our question. **Depth alone is already very strong, because our labels are about geometry, and simple fusion is worse than depth alone.** Fusion only works when **each modality also gets its own loss and we train with modality dropout.** Then it is better on outdoor sky views, it solves most conflicts, and it still works without LiDAR. **Cross-attention and the gate did not help**, so we would choose the simpler model.
> Our limits: only one indoor and one outdoor scene for validation and test, one seed, and small models. Next, we would like more seeds, a pretrained RGB encoder, and a loss that knows the tilt classes are ordered.
> Our code, report and AI usage disclosure are on our GitHub page. Thank you for listening.

## Before recording — checklist
- [ ] Test the demo once on the laptop you record with. It needs `outputs/improved_fusion/best.pth` and the DIODE subset in `assignment2/data/diode_subset/` (the first run builds the 72 × 96 cache):
  - Demo (slide 11): `python evaluate.py --config configs/improved_fusion.yaml --split test` → prints `MacroF1=0.8712`
  - Note: this rewrites `outputs/improved_fusion/eval_test.json`; check with `git diff` afterwards that the numbers did not change.
- [ ] Open a terminal in `assignment3/` before recording, so you only switch windows during the video.
- [ ] Open all figures from `assets/` at full size so you can zoom in if needed.
- [ ] Every member speaks (Handbook §2.3); slide 11 covers the required support vs. conflict discussion.
- [ ] YouTube title: **CO3133-Semester-261 – Group CR7 – Assignment 3**, visibility Public or Unlisted; check the link before submitting.
