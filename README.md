<div align="center">

# Beyond Disease-Only Classification: Combining EfficientNet-B3 and SigLIP 2 to Recognise Healthy Gingiva and Six Oral Conditions

*Seven-class exploratory follow-up (preprint `.0350.v1`) and earlier six-class EfficientNet-B0 baseline codebase (preprint `.1172.v1`).*

[![7-Class Preprint (.0350.v1)](https://img.shields.io/badge/7--Class%20Preprint-10.20944%2Fpreprints202612.0350.v1-1b5e57?style=flat-square)](https://doi.org/10.20944/preprints202612.0350.v1)
[![6-Class Preprint (.1172.v1)](https://img.shields.io/badge/6--Class%20Preprint-10.20944%2Fpreprints202611.1172.v1-2b547e?style=flat-square)](https://doi.org/10.20944/preprints202611.1172.v1)
[![MIO v2 Dataset (Zenodo)](https://img.shields.io/badge/MIO%20v2%20Dataset-10.5281%2Fzenodo.22047269-8a6220?style=flat-square)](https://doi.org/10.5281/zenodo.22047269)
[![Code Archive (Zenodo)](https://img.shields.io/badge/Code%20DOI-10.5281%2Fzenodo.25653686-2b547e?style=flat-square)](https://doi.org/10.5281/zenodo.25653686)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--7176--9114-52524e?style=flat-square)](https://orcid.org/0009-0000-7176-9114)
[![Portfolio](https://img.shields.io/badge/Portfolio-shambasha.netlify.app-171614?style=flat-square)](https://shambasha.netlify.app/)

[7-Class Preprint (DOI)](https://doi.org/10.20944/preprints202612.0350.v1) · [6-Class Preprint (DOI)](https://doi.org/10.20944/preprints202611.1172.v1) · [MIO v2 Dataset](https://doi.org/10.5281/zenodo.22047269) · [Zenodo Code DOI](https://doi.org/10.5281/zenodo.25653686) · [Portfolio](https://shambasha.netlify.app/) · [ORCID](https://orcid.org/0009-0000-7176-9114)

</div>

> [!NOTE]
> **Repository Scope & Data Availability:** The runnable code (`train.py`) and artefacts (`results/`) in this repository belong to the earlier **six-class `EfficientNet-B0` baseline** ([doi:10.20944/preprints202611.1172.v1](https://doi.org/10.20944/preprints202611.1172.v1)). Per the Declarations of the **seven-class follow-up** ([doi:10.20944/preprints202612.0350.v1](https://doi.org/10.20944/preprints202612.0350.v1)), the seven-class split manifest, excluded-record list, predictions, complete code, and model weights remain stored privately and are not publicly deposited here. Both preprints remain separate, citable records.

| Dimension | Verified Seven-Class Follow-Up Result (`.0350.v1`) |
|---|---|
| **Cohort & grouping** | 16,947 records assembled (2 Kaggle oral sets + 538 MIO); 2,289 images in 393 mixed-label groups excluded via SHA-256 hash & leading numeric MIO filename prefix; 14,658 retained (11,730 train / 1,470 val / 1,458 test) |
| **Aggregate vs. macro F1** | EfficientNet-B3 ensemble: `97.53%` test accuracy (`1,422/1,458`), macro F1 `0.8796` → Fixed 50:50 B3 + frozen SigLIP 2: `97.81%` (`1,426/1,458`), macro F1 `0.9406` (`+0.28 pp`, `+0.0610` F1) |
| **Healthy gingiva (`n = 22`)** | B3 ensemble correct: `4/22` (`18` predicted gingivitis; F1 `0.2857`) → Combined correct: `16/22` (`6` predicted gingivitis; precision `16/23 = 0.6957`, F1 `0.7111`) |
| **MIO gingivitis (`n = 24`)** | Combined model predicted gingivitis for `17/24` and healthy gingiva for `7/24` — residual boundary error concealed by `97.81%` aggregate accuracy |

<p align="center">
  <img src="assets/fig1_7class_ablation_overview.svg" alt="Fig. 1 — Seven-class ablation overview comparing EfficientNet-B3 ensemble and fixed 50:50 B3 plus frozen SigLIP 2 across aggregate accuracy, macro F1, per-class test F1, and MIO subgroup errors" width="100%">
</p>

> [!IMPORTANT]
> **Limitations & Status:** Both studies are exploratory, single-author **preprints (not peer-reviewed)** making **no clinical-readiness claim**. In the seven-class study, exact-copy (SHA-256) and leading numeric MIO filename-prefix grouping prevented identical files and matching prefixes from crossing partitions, **but edited-copy and patient independence remain unverified**. All 22 test healthy-gingiva images originated from MIO only; the study was developed after prior analyses of these collections and is not a preregistered or external clinical validation.

---

## 1. Seven-Class Follow-Up Results (`doi:10.20944/preprints202612.0350.v1`)

### Partition Composition (Table 3.1)

| Label | Training Images | Validation Images | Test Images | Source Notes |
|---|---:|---:|---:|---|
| Calculus | 918 | 106 | 106 | Kaggle oral collections |
| Caries | 2,230 | 285 | 277 | Harmonised `data_caries` + `caries` |
| Discoloration | 2,451 | 305 | 311 | Harmonised `tooth discoloration` + `discoloration` |
| Gingivitis | 1,550 | 192 | 185 | Includes 256 / 32 / 24 MIO gingivitis |
| **Healthy gingiva** | **178** | **23** | **22** | **MIO only (`1.51%` of test split)** |
| Hypodontia | 1,958 | 246 | 244 | Kaggle oral collections |
| Mouth ulcer | 2,445 | 313 | 313 | Kaggle oral collections |
| **Total** | **11,730** | **1,470** | **1,458** | **10,774 groups (8,619 / 1,077 / 1,078)** |

### Aggregate & Per-Class Test Performance (Tables 3.2 & 3.3)

- **Test set (`n = 1,458`):** B3 ensemble `97.53%` (`1,422/1,458`), macro F1 `0.8796` → Combined `50:50` B3 + frozen SigLIP 2 `97.81%` (`1,426/1,458`), macro F1 `0.9406`.
- **Validation set (`n = 1,470`, used to select B3 checkpoints — not independent):** B3 `95.92%`, macro F1 `0.8687` → Combined `97.62%`, macro F1 `0.9448`.

| Reference Class | Test `n` | B3 Prec | B3 Recall | B3 F1 | Combined Prec | Combined Recall | Combined F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Calculus | 106 | 0.9903 | 0.9623 | 0.9761 | 0.9381 | 1.0000 | 0.9680 |
| Caries | 277 | 0.9820 | 0.9856 | 0.9838 | 0.9852 | 0.9639 | 0.9745 |
| Discoloration | 311 | 0.9904 | 0.9904 | 0.9904 | 0.9872 | 0.9904 | 0.9888 |
| Gingivitis | 185 | 0.8786 | 0.9784 | 0.9258 | 0.9560 | 0.9405 | 0.9482 |
| **Healthy gingiva** | **22** | **0.6667** | **0.1818** | **0.2857** | **0.6957** | **0.7273** | **0.7111** |
| Hypodontia | 244 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Mouth ulcer | 313 | 1.0000 | 0.9904 | 0.9952 | 0.9936 | 0.9936 | 0.9936 |

*A value of `1.0000` on this exploratory test split does not establish perfect population performance; the `0.27`-percentage-point accuracy delta is descriptive only.*

<p align="center">
  <img src="assets/fig2_7class_confusion_matrix.svg" alt="Fig. 2 — Exact 7x7 combined-model confusion matrix on 1,458 test images, SHA-256 and MIO prefix curation funnel, and non-comparable 6-class to 7-class preprint lineage" width="100%">
</p>

### MIO Test Subgroup (§3.5)

- **MIO healthy gingiva (`n = 22`):** Combined model predicted `16` healthy gingiva and `6` gingivitis (vs `4` healthy and `18` gingivitis for B3 alone).
- **MIO gingivitis (`n = 24`):** Combined model predicted `17` gingivitis and `7` healthy gingiva.
- **Interpretation:** This is a descriptive subgroup of the same seven-class test, not a separately acquired validation cohort or clinically validated binary test.

---

## 2. Seven-Class Methodology & Exact-Copy Grouping

<p align="center">
  <img src="assets/fig3_dental_pipeline.svg" alt="Fig. 3 — Four-stage seven-class methodology covering multi-source assembly, SHA-256 and MIO prefix grouping, fixed 50:50 EfficientNet-B3 plus frozen SigLIP 2 fusion, and class-level audit" width="100%">
</p>

- **Data sources (§2.1):** Kaggle `miraosama/oral-diseases-dataset` and `jhirshaikh/oral-image-dataset` (excluding `yolo_annotated`, separate `normal` folder, and unknown labels), plus `313` MIO gingivitis and `225` MIO healthy-gingiva images (MIO periodontitis excluded). Collections overlap and are not treated as independent cohorts.
- **Grouping & partitioning (§2.2):** Every file was hashed (`SHA-256`); MIO records sharing a leading numeric filename prefix were linked transitively across both MIO categories. All `393` mixed-label groups (`2,289` images) were excluded in full. Retained `14,658` images (`10,774` groups) were split ~80/10/10 by group (seeds `202612`, `202613`). Zero shared SHA-256 hashes or matching MIO prefixes crossed partitions; patient-disjointness and edited-copy independence remain unverified.
- **EfficientNet-B3 ensemble (§2.3):** Three ImageNet-initialised `torchvision` EfficientNet-B3 models (seeds `42`, `7`, `2026`; dropout `0.4`, 7-output head), trained 16 epochs each (batch size `96`, `AdamW`, `OneCycleLR` max `0.001`, label smoothing `0.1`, **no rotation augmentation**, best val-acc epochs `11`, `10`, `11`). Deterministic 4-view inference (short side `291`/`332` px, `256` px centre crop, ± horizontal flip) averaged across views and seeds.
- **Frozen SigLIP 2 head & fixed fusion (§2.4):** Frozen `google/siglip2-base-patch16-224` vision tower (no text prompts), L2-normalised pooled image outputs (`10,264` reused SHA-matched hashes + `510` newly computed), fitted with train-only logistic regression (`C = 1.0`, balanced class weights, `max_iter = 3,000`). Combined prediction = fixed `50:50` arithmetic mean of B3 ensemble and SigLIP linear-head probability vectors (no test-set weight search).
- **Caution from earlier exploration (§4):** On a separate earlier 6-class split, an exploratory similarity-plus-geometry screen flagged `1,037/1,394` test images as having a candidate training match; those unconfirmed flags motivated caution about residual near-duplicate overlap (not numerically transferable to the 7-class split).

---

## 3. Earlier Six-Class Baseline (`doi:10.20944/preprints202611.1172.v1` — Code in This Repo)

The runnable script (`train.py`) and artefacts (`results/`) in this repository document the separate earlier six-class preprint (*Overall Accuracy Hides Class-Level Errors: A Six-Class EfficientNet-B0 Classifier for Intraoral Photographs*):

- **Model & split:** `EfficientNet-B0` (ImageNet weights), `12,320` images from `miraosama/oral-diseases-dataset`, stratified **image-level** split (`9,856` train / `1,848` val / `616` test) **without duplicate detection** and **without a healthy-gingiva class**.
- **Aggregate results:** Best val accuracy `93.56%`; test accuracy **`92.37%`** (`569/616`); macro F1 **`0.910`**.
- **Core finding:** `40` of `47` test errors (`85.1%`) were mutual **calculus ↔ gingivitis** confusions (calculus precision `0.631`; gingivitis recall `0.746`). Because no duplicate grouping was performed and no healthy class was included, its metrics are **not directly comparable** to the seven-class follow-up above.

| Class (`results/metrics.json`) | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Calculus | 0.631 | 0.815 | 0.711 | 65 |
| Caries | 1.000 | 0.985 | 0.992 | 130 |
| Gingivitis | 0.871 | 0.746 | 0.804 | 118 |
| Hypodontia | 0.967 | 0.952 | 0.959 | 62 |
| Mouth Ulcer | 1.000 | 1.000 | 1.000 | 140 |
| Tooth Discoloration | 0.990 | 1.000 | 0.995 | 101 |

<details>
<summary>View archived 6-class plots (<code>results/confusion_matrix.png</code> &amp; <code>results/training_curves.png</code>)</summary>

<p align="center">
  <img src="results/confusion_matrix.png" alt="Six-class EfficientNet-B0 raw confusion matrix (n = 616 test)" width="48%">
  <img src="results/confusion_matrix_normalized.png" alt="Six-class EfficientNet-B0 normalized recall confusion matrix" width="48%">
</p>
<p align="center">
  <img src="results/training_curves.png" alt="Six-class EfficientNet-B0 training and validation curves" width="82%">
</p>

</details>

---

## 4. Repository Contents & Running the Six-Class Baseline

```text
train.py                               6-class EfficientNet-B0 baseline script (.1172.v1)
requirements.txt                       Python dependencies imported by train.py
results/
  classes.json                         6-class label mapping
  metrics.json                         6-class held-out metrics (92.37% acc, 0.910 macro F1)
  confusion_matrix.png                 6-class raw confusion matrix
  confusion_matrix_normalized.png      6-class per-class recall matrix
  training_curves.png                  6-class training loss & accuracy curves
assets/
  fig1_7class_ablation_overview.svg    7-class ablation, per-class F1 & MIO subgroup (light & dark safe)
  fig2_7class_confusion_matrix.svg     exact 7x7 confusion matrix, curation funnel & lineage
  fig3_dental_pipeline.svg             7-class methodology & fixed 50:50 fusion schematic
CITATION.cff                           machine-readable citation metadata (.0350.v1 & .1172.v1)
.gitignore                             excludes caches, secrets, checkpoints & raw image datasets
```

To reproduce the **six-class baseline** (point `DATA_DIR` in `train.py` to your local copy of the cleaned Kaggle images):

```bash
pip install -r requirements.txt
python train.py
```

---

## 5. Ethics, AI Assistance & Data Availability

- **Author:** Shaik Amanath Basha (published on preprints as **Amanath Basha Shaik**) · Hyderabad, India · ORCID [`0009-0000-7176-9114`](https://orcid.org/0009-0000-7176-9114) · Correspondence: `shaikamanath7@gmail.com`.
- **Ethics & consent:** Secondary analysis of existing public datasets (`miraosama/oral-diseases-dataset`, `jhirshaikh/oral-image-dataset`, and MIO v2). No new participants were recruited and no separate ethics approval or written exemption was obtained for this secondary analysis.
- **Funding & competing interests:** No external research funding; no competing interests.
- **AI assistance:** Per the manuscript Declarations, Arena.ai Agent Mode assisted with analysis code, interpretation, and manuscript drafting/editing; the author is responsible for verifying the work and its final content.
- **Data & code availability:** Seven-class split manifest, excluded-record list, predictions, complete code, and weights are stored privately by the author and are not publicly deposited at the time of writing. Six-class baseline code and metrics remain archived in this repository.

---

## 6. References & Cite

Key sources: Shaik (2026) six-class preprint [`10.20944/preprints202611.1172.v1`](https://doi.org/10.20944/preprints202611.1172.v1); Izquierdo Vega et al. MIO v2 [`10.5281/zenodo.22047269`](https://doi.org/10.5281/zenodo.22047269); Pintado-Brito et al. (*BioMedInformatics* 2026;6(4):43); Tan & Le (2019, EfficientNet); Tschannen et al. (2025, SigLIP 2); Kaggle `miraosama/oral-diseases-dataset` and `jhirshaikh/oral-image-dataset`.

See [`CITATION.cff`](CITATION.cff) or use the GitHub **Cite this repository** sidebar widget. Software archive DOI: [`10.5281/zenodo.25653686`](https://doi.org/10.5281/zenodo.25653686).

<details>
<summary>BibTeX — Both Preprints (Not Peer-Reviewed; Separate Records)</summary>

```bibtex
@misc{shaik2026dental_7class,
  author       = {Shaik, Amanath Basha},
  title        = {Beyond Disease-Only Classification: Combining EfficientNet-B3 and SigLIP 2 to Recognise Healthy Gingiva and Six Oral Conditions},
  year         = {2026},
  month        = dec,
  howpublished = {Preprints.org (preprint, not peer-reviewed)},
  doi          = {10.20944/preprints202612.0350.v1},
  url          = {https://doi.org/10.20944/preprints202612.0350.v1}
}

@misc{shaik2026dental_6class,
  author       = {Shaik, Amanath Basha},
  title        = {Overall Accuracy Hides Class-Level Errors: A Six-Class EfficientNet-B0 Classifier for Intraoral Photographs},
  year         = {2026},
  month        = nov,
  howpublished = {Preprints.org (preprint, not peer-reviewed)},
  doi          = {10.20944/preprints202611.1172.v1},
  url          = {https://doi.org/10.20944/preprints202611.1172.v1}
}
```

</details>
