# Health Care Classification

Machine learning pipeline for classifying surgical patient vital signs into clinical risk levels. Built for healthcare embedded systems and real-time patient monitoring applications.

## Overview

This project uses the [VitalDB](https://vitaldb.net/) dataset (PhysioNet) to train and evaluate multi-class classifiers that detect abnormal vital sign patterns during surgery. The champion model is a **Gradient Boosting** classifier, selected after rigorous cross-validation, leakage-safe preprocessing, and comparative benchmarking against five baseline algorithms.

## Risk Classes

| Class | Label | Description |
|-------|-------|-------------|
| Normal | 0 | All vitals within healthy clinical range |
| Critical | 1 | One or more vitals approaching dangerous thresholds |
| Dangerous | 2 | Immediate medical attention required |

## Key Results

| Metric | Gradient Boosting (Champion) |
|--------|------------------------------|
| Cross-validated F1-macro | 0.980 ± 0.004 |
| Test accuracy | 0.97 |
| Test F1-macro | Best among all evaluated models |

Models compared: Logistic Regression, Random Forest, Gradient Boosting, SVM (RBF), and KNN.

## Project Structure

```
health-care-classification/
├── notebooks/
│   └── vital_signs_classifier.ipynb   # Full ML pipeline
├── models/
│   └── gradient_boosting_champion.pkl # Trained champion model
├── results/                           # Evaluation plots and figures
├── data/                              # Local dataset directory (not tracked)
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- [VitalDB](https://pypi.org/project/vitaldb/) access for downloading case data at runtime

### Installation

```bash
git clone https://github.com/Kirollos-Samuel/health-care-classification.git
cd health-care-classification
pip install -r requirements.txt
```

### Run the Pipeline

```bash
jupyter notebook notebooks/vital_signs_classifier.ipynb
```

The notebook covers the complete workflow:

1. Data discovery and vital sign extraction
2. Clinical label engineering
3. Exploratory data analysis (EDA)
4. Leakage-safe preprocessing and SMOTE balancing
5. Model training, hyperparameter tuning, and cross-validation
6. Evaluation (ROC, PR curves, calibration, confusion matrix)
7. Explainability (permutation importance, SHAP, decision boundaries)
8. Model export to `models/`

## Sample Outputs

| EDA | Confusion Matrix | ROC Curves |
|-----|------------------|------------|
| ![EDA](results/eda.png) | ![Confusion Matrix](results/confusion_matrix.png) | ![ROC Curves](results/roc_curves.png) |

## Vital Signs Monitored

- Heart rate (HR)
- Non-invasive blood pressure (NIBP)
- Oxygen saturation (SpO₂)
- Respiratory rate
- Body temperature

## Tech Stack

- **Python** — NumPy, Pandas, SciPy
- **ML** — scikit-learn, imbalanced-learn (SMOTE)
- **Explainability** — SHAP, permutation importance
- **Visualization** — Matplotlib, Seaborn
- **Data source** — VitalDB

## Disclaimer

This project is for research and educational purposes. It is not a certified medical device and must not be used as the sole basis for clinical decisions.

## License

This project is provided for academic and research use. See repository terms for redistribution of VitalDB-derived data.
