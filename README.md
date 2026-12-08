# Lip Movement Detection

**Bachelor's thesis in Computer Engineering | Computer Vision & Machine Learning**

This repository preserves the practical case study from my Bachelor's thesis at the University of Naples Federico II. The original Google Colab notebook is no longer available; its source code has been reconstructed from the thesis and screenshots, retaining the original experimental methodology and reported results.

## Objective
Detect whether a person is speaking or silent by analyzing the movement of the lips in video frames, without using audio as a classification feature. The study explores two approaches: supervised XGBoost classification and rule-based classification using a statistical threshold.

## Original thesis case study

**[Open the complete case study notebook](notebooks/case_study.ipynb)** — the single archival reconstruction of the original Google Colab study, following Chapter 3 of the thesis.

The notebook contains the shared feature extraction and video analysis (Figures 20–24), dataset preparation and XGBoost comparison (Figures 25–29), and the author's rule-based method (Figures 31–36), including mouth masking, Otsu thresholding, morphological closing, contour visualization and the original evaluation. The visible original code and Italian comments are retained. Historical results are documented separately from execution outputs.

## Methodology
```mermaid
flowchart TD
    A[Video frames] --> B[Resize and grayscale]
    B --> C[dlib facial landmarks]
    C --> D[Inner lip distances and Gaussian smoothing]
    D --> E[33rd percentile threshold]
    F[Original labeled sequence dataset] --> G[XGBoost: 100 trees]
    E --> H[Speaking / Silence]
    G --> I[Classification report and confusion matrix]
```

The feature calculation uses the Euclidean distances of landmark pairs (61, 67), (62, 66), and (63, 65), face-area normalization and Gaussian smoothing (sigma = 1). The rule-based experiment also visualizes lip contours using a mouth mask, Otsu thresholding and morphological closing.

## Original experimental results
The original dataset contains 1,437 samples (746 Silence and 691 Speaking). XGBoost uses a stratified 70/30 split (1,005 training and 432 test samples), with 100 trees.

| Historical metric | XGBoost | Rule-based |
|---|---:|---:|
| Speaking precision | 80.0% | 93.81% |
| Speaking recall | 71.15% | 97.85% |
| Speaking F1 | 75.32% | 95.79% |
| Silence precision | 75.71% | 95.45% |
| Silence recall | 83.48% | 87.50% |
| Silence F1 | 79.41% | 91.30% |
| XGBoost accuracy | 77.55% | — |

![Historical confusion matrices](docs/historical_confusion_matrices.png)

These are the thesis results, not newly generated measurements. XGBoost was evaluated on 432 held-out samples; the rule-based metrics use manually entered counts for 141 frames of a five-second clip. The original notebook additionally reports 149 classified frames. The two experiments are not a controlled head-to-head comparison. See [reconstruction notes](docs/reconstruction.md).

## Repository structure
```text
notebooks/    case_study.ipynb — complete reconstructed thesis notebook
data/         Original clip (local only) and dataset instructions
models/       Original dlib predictor instructions
docs/         Historical results and reconstruction notes
```

## Notebook and original inputs

Open [case_study.ipynb](notebooks/case_study.ipynb) in GitHub or Jupyter to inspect the original methodology. The notebook preserves the original Colab-specific code, paths and diagnostic statements; it is an archival reconstruction, not a fully portable execution environment.

For a local environment, the available dependencies are listed in `requirements.txt`. The original [dlib landmark predictor](models/README.md) and trusted `dataset.pkl` are not bundled. The author's available five-second clip is already trimmed and must not be trimmed again; it is kept local pending redistribution permission. The original notebook also references unavailable intermediate variables and the full recording. These limitations are documented in the notebook and [reconstruction notes](docs/reconstruction.md).

The historical experiments have not been rerun. No replacement dataset, new classifier or new results have been introduced.

## Technologies
Python · OpenCV · dlib · MoviePy · NumPy · SciPy · scikit-learn · XGBoost · Matplotlib · Jupyter

## Academic context
This repository documents the original thesis study rather than a new implementation or a production system. It detects visual speech activity, not words or identity.
