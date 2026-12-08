# Lip Movement Detection

**Bachelor's thesis in Computer Engineering | Computer Vision & Machine Learning**

This repository preserves the practical case study from my Bachelor's thesis at the University of Naples Federico II. The original Google Colab notebook is no longer available; its source code has been reconstructed from the thesis and screenshots, retaining the original experimental methodology and reported results.

## Objective
Detect whether a person is speaking or silent by analyzing the movement of the lips in video frames, without using audio as a classification feature. The study explores two approaches: supervised XGBoost classification and rule-based classification using a statistical threshold.

## Original rule-based thesis code

**[Read the full original rule-based notebook](notebooks/rule_based_original.ipynb)** — the author's implementation transcribed from the original screenshots, including Italian comments, feature extraction, frame-by-frame mouth masking, Otsu thresholding, morphological closing, contour visualization, statistical classification and the original manual evaluation. This archival notebook preserves the visible source rather than hiding it behind helper functions. For local execution with the supplied excerpt, use the adapted `src/rule_based.py` module. The archival notebook has not been rerun and retains references to unavailable original Colab variables and paths.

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
src/          Original feature extraction and both approaches
notebooks/    Reconstructed case study walkthrough
data/         Original clip (local only) and dataset instructions
models/       Original dlib predictor instructions
docs/         Historical results and reconstruction notes
```

## Local execution
Install the minimal dependencies (Python 3.10 or 3.11 suggested; dlib may require CMake and a C++ compiler). This is not the original environment lock.
```bash
python -m pip install -r requirements.txt
```
Add the [landmark predictor](models/README.md) and use the supplied original five-second clip (already trimmed):
```bash
python -m src.rule_based --no-display
python -m src.historical_results
```
If the original trusted labeled dataset is recovered:
```bash
python -m src.machine_learning --dataset data/dataset.pkl
```
The original video is included in the private local archive; it is ignored by Git pending redistribution permission. The original dataset and predictor are not bundled. The reconstructed source has been syntax-checked but not rerun against the original experiment.

## Technologies
Python · OpenCV · dlib · MoviePy · NumPy · SciPy · scikit-learn · XGBoost · Matplotlib · Jupyter

## Academic context
This repository documents the original thesis study rather than a new implementation or a production system. It detects visual speech activity, not words or identity.
