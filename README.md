# RetinaScan — Diabetic Retinopathy Screening App

**Pratik Sonkusare** · B.Tech CSE (AI & ML) final year project

An end-to-end deep learning project that grades diabetic retinopathy (DR)
severity from retinal fundus photographs into the standard 5-stage clinical
scale (No DR, Mild, Moderate, Severe, Proliferative), served behind a Flask
web app with Grad-CAM explainability.

## Methodology

**Baseline.** A single fine-tuned EfficientNetB0 (ImageNet-pretrained,
partial fine-tuning of the last 30 layers, class-balanced loss weighting,
AdamW optimizer) reached **81% test accuracy** on a held-out APTOS split —
the best of ten single-architecture notebooks compared in this repo
(EfficientNetB0/B2/B3/B4, EfficientNetV2S, ConvNeXtTiny), each trained and
evaluated identically. See `Efficientnet_B0_weightdata+adamW_final.ipynb`.

The baseline's biggest limitation isn't the architecture or preprocessing —
it's the data. APTOS 2019 alone is 3,662 images, badly imbalanced (1805 No
DR vs. 193 Severe), and the training pipeline closed that gap by
*augmenting the same ~150-300 real photos per minority class* up to 800
copies each rather than sourcing new ones. That's the most likely reason
Severe is the weakest predicted class (0.36 precision / 0.26 recall).

**Dataset expansion (`00_expand_dataset.ipynb`).** Rebuilds the training set
by supplementing the weak classes with real images pulled from EyePACS (the
~35k-image Kaggle Diabetic Retinopathy Detection dataset, same 0-4 grading
scale), run through the identical `circle_crop` preprocessing — real
additional examples instead of synthetic duplicates. The val/test split is
reconstructed with the exact same `random_state=1337` stratified split used
for the 81% baseline and is never touched by EyePACS data, so retraining on
the expanded set (`class_split3`) and comparing against the original
(`class_split2`) is a fair, apples-to-apples before/after comparison.

**Ensemble (`03_ensemble_training.ipynb`).** To push past a single model's
ceiling, three architecturally diverse backbones — EfficientNetB0,
EfficientNetB3, and ConvNeXtTiny — are each fine-tuned with the same winning
recipe, then combined. Architectural diversity (MBConv vs. ConvNeXt blocks)
matters more than training three copies of the same network, because it's
what actually decorrelates their errors. On top of that:

- **Test-time augmentation (TTA):** predictions are averaged over each image
  and its horizontal flip.
- **Quadratic Weighted Kappa (QWK)**, not just accuracy, is reported as the
  primary metric. DR grading is ordinal — mistaking "No DR" for
  "Proliferative" is a far more serious error than mistaking "Moderate" for
  "Severe," and QWK (the actual metric the APTOS Kaggle competition judged
  submissions on) captures that; plain accuracy doesn't.
- **Three ensembling strategies are compared empirically** rather than
  assumed: unweighted averaging, a per-model weighted average whose weights
  are optimized (via `scipy.optimize`) to maximize validation QWK, and a
  stacked logistic-regression meta-learner trained on the concatenated
  per-model probability vectors.

Optionally run `00_expand_dataset.ipynb` first to produce `class_split3.zip`
(APTOS + real EyePACS supplementation); otherwise `03_ensemble_training.ipynb`
defaults to the original `class_split2.zip`. Either way, run it in Colab
(GPU runtime) to reproduce and fill in the results table below.

| Approach | Dataset |
|---|---|---|---|
| EfficientNetB0 (single, baseline) | class_split2 (APTOS only) |
| EfficientNetB3 (single, TTA) | class_split2 |
| ConvNeXtTiny (single, TTA) | class_split2 |
| Simple average ensemble | class_split2 |
| QWK-optimized weighted ensemble | class_split2 |
| Stacked meta-learner ensemble | class_split2 | 
| Best single model (retrained) | class_split3 (+ EyePACS) | 
| Best ensemble strategy (retrained) | class_split3 (+ EyePACS) | 

| Backbone | Best val accuracy | Test accuracy | Test QWK |
|---|---|---|---|
| **EfficientNetB0 + class weights + AdamW** | **0.795** | **0.815** | **0.890** |
| EfficientNetB3 | 0.792 | 0.804 | 0.704 |
| EfficientNetB0 + AdamW | 0.792 | — | — |
| EfficientNetB0 (baseline) | 0.781 | — | — |
| EfficientNetB0 (tuned) | 0.781 | — | — |
| EfficientNetB0 + class weights | 0.771 | — | — |
| EfficientNetB4 | 0.738 | — | — |
| EfficientNetB2 | 0.697 | — | — |
| ConvNeXtTiny | 0.686 | — | — |
| EfficientNetV2S | 0.675 | — | — |

All runs on `class_split2` (APTOS 2019), identical stratified split
(`random_state=1337`) and evaluation protocol.

### Baseline results (EfficientNetB0, 367 test images)

| Metric | Value |
|---|---|
| Five-class accuracy | 0.815 |
| Quadratic weighted kappa | 0.890 |
| Any-DR accuracy (0 vs 1–4) | 0.973 (sensitivity 0.973) |
| Referable-DR accuracy (0–1 vs 2–4) | 0.943 (sensitivity 0.906, specificity 0.968) |

Per-class F1: No DR 0.97 · Mild 0.69 · Moderate 0.76 · Severe 0.28 ·
Proliferative 0.49. Severe is the clear failure mode — see the data
discussion above.

## App setup

1. **Download the trained baseline weights** from
   [Releases](../../releases) — `model2_final_81percent.keras` and
   `model2_weights.weights.h5` — and place both in `app_/`. These are hosted
   as release assets rather than committed, since they're 32 MB each.

2. *(Optional — for the ensemble)* Run `03_ensemble_training.ipynb`, download
   the artifacts it produces (`b0_weights.weights.h5`,
   `b3_weights.weights.h5`, `convnext_weights.weights.h5`,
   `ensemble_config.json`, and `stacker.joblib` if the winning strategy was
   stacking), create `app_/models/` and place them there. Without these files
   the app automatically falls back to the single EfficientNetB0 model from
   step 1.

   ```
   mkdir app_/models
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

4. Run the app:
   ```
   cd app_
   python app.py
   ```

5. Open `http://127.0.0.1:5000` in your browser.

## Folder structure

**Architecture comparison** — ten single-model runs, trained and evaluated
under an identical protocol:
```
Efficientnet_B0.ipynb                       Baseline B0
Efficientnet_B0_tuned.ipynb                 B0 + hyperparameter tuning
Efficientnet_B0_weightdata.ipynb            B0 + class-weighted loss
Efficientnet_B0_adamW.ipynb                 B0 + AdamW
Efficientnet_B0_weightdata+adamW_final.ipynb   Winning run — 81% test accuracy
Efficientnet_B2.ipynb                       B2 backbone
EfficientNet_B3 (1).ipynb                   B3 backbone
EfficientNetB4.ipynb                        B4 backbone
Efficientnet_V2S.ipynb                      EfficientNetV2S backbone
ConvNeXtTiny.ipynb                          Non-EfficientNet comparison backbone
```

**Data and pipeline:**
```
Data_preprocessing/DR.py                    circle_crop + contrast enhancement
Data_preprocessing/APTOS_ Dataset Preprocessing.ipynb
Data_preprocessing/data_preparation.ipynb
01_build_prototype_dataset.ipynb            Initial dataset assembly
02_model_building.ipynb                     Early modelling experiments
full_dataset_pipeline.ipynb                 Full-dataset preprocessing pipeline
00_expand_dataset.ipynb                     Builds class_split3: APTOS + real EyePACS images for the weak classes, same frozen val/test
03_ensemble_training.ipynb                  Trains B0 + B3 + ConvNeXtTiny and combines them (3 strategies + TTA + QWK)
```

**Web app:**
```
app_/app.py                  Flask backend (routes + prediction API)
app_/label_image.py          Preprocessing (circle_crop) + single-model loading/inference
app_/ensemble_infer.py       Loads all 3 ensemble models + combines predictions per ensemble_config.json
app_/gradcam.py              Grad-CAM heatmap; uses the ensemble when available, else falls back to single-model
app_/models/                 Create this and drop ensemble weights + ensemble_config.json here (see App setup)
app_/templates/index.html    Page markup
app_/static/css/style.css    Design system
app_/static/js/app.js        Upload handling, drag & drop, result + model-consensus rendering
```

## Notes
- Uploaded images are preprocessed with the exact same `circle_crop` function
  used during training, then deleted from disk immediately after prediction —
  nothing is stored.
- Grad-CAM heatmaps are computed on the EfficientNetB0 model specifically
  (it's the one with layer-name-specific heatmap logic wired up); the
  displayed diagnosis and confidence come from the full ensemble when it's
  available. The UI's "model consensus" panel shows each backbone's
  individual vote alongside the combined result so this distinction is
  visible rather than hidden.
- This is a portfolio/research prototype and is explicitly labeled as such in
  the UI. It has not been validated for clinical use.
