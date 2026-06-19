# Credit Card Fraud Detector

A machine learning system that detects fraudulent credit card transactions on a highly imbalanced dataset (0.33% fraud rate), using Random Forest with SMOTE oversampling.

🔴 **[Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/azizrayyan/fraud-detector)**

## Results
| Metric | Value |
|--------|-------|
| AUC-ROC | 0.997 |
| PR-AUC | 0.870 |
| Precision (fraud) | 0.88 |
| Recall (fraud) | 0.79 |

## Problem & Approach
With only 0.33% fraud rate, accuracy is meaningless — a model predicting "not fraud" for everything gets 99.67% accuracy while being completely useless. This project optimizes for **PR-AUC (Precision-Recall AUC)**, which is the correct metric at extreme class imbalance.

## Key Decisions

**Why PR-AUC over AUC-ROC** — AUC-ROC was 0.997, which looks impressive but is inflated when the negative class dominates. PR-AUC at 0.87 tells the honest story: how well does the model balance catching fraud (recall) vs avoiding false alarms (precision)?

**Why Random Forest over Logistic Regression** — tested both with SMOTE. Logistic Regression achieved PR-AUC 0.49; Random Forest achieved 0.87. The PCA-transformed features (V1-V28) have non-linear relationships that tree-based models capture better than linear decision boundaries.

**Why SMOTE over class_weight='balanced'** — SMOTE (Synthetic Minority Oversampling Technique) creates synthetic fraud examples in the training set, giving the model more fraud patterns to learn from. Compared to class weighting alone (PR-AUC 0.47), SMOTE improved results meaningfully before Random Forest pushed them further.

**Feature anonymization caveat** — unlike typical tabular ML projects, this dataset's features (V1-V28) are PCA-transformed for privacy. SHAP analysis identifies V14, V4, V12 as the strongest fraud predictors, but these cannot be mapped to real-world transaction attributes without access to the original data. Statistical importance ≠ business interpretability here.

## What I Would Improve in Production
- Retrain on full dataset (284,807 transactions vs 27,818 used here)
- Add real-time transaction streaming (Kafka or AWS Kinesis)
- Lower decision threshold below 0.5 to catch more fraud at cost of more false positives — tune based on business cost of missed fraud vs investigation cost
- Add per-prediction SHAP explanations in the UI
- Monitor for concept drift — fraud patterns change over time as fraudsters adapt

## Tech Stack
- Python, scikit-learn, imbalanced-learn (SMOTE), pandas, SHAP
- Gradio for the demo interface
- Hugging Face Spaces for deployment

## Dataset
[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 492 fraud cases (0.17% fraud rate), features anonymized via PCA for confidentiality.

## Related Project
[Credit Risk Predictor](https://github.com/mdazizrayyan/credit-risk-predictor) — companion project using Logistic Regression on the UCI German Credit dataset (30% imbalance vs 0.33% here), showing how modeling approach changes with imbalance severity.
