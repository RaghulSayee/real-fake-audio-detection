# Real vs Fake Audio Detection

Course project on detecting whether a speech clip is real or AI-generated.

## Team
- Santhosh Velayutham Venugopal
- Raghul Sayee Kuppa Anandhachary Dhinakaran

## Project Goal
Build and compare:
- Classical baselines on handcrafted acoustic features
- CNN baseline on log-mel spectrograms
- Hybrid dual-branch model combining both feature types

## Planned Datasets
- ASVspoof 2021 DF
- Deepfake-Eval-2024 audio

## Repository Structure
real_fake_audio_detection/
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── notebooks/
├── src/
│   ├── preprocess.py
│   ├── features.py
│   ├── data_loader.py
│   ├── train_baselines.py
│   ├── train_cnn.py
│   ├── train_hybrid.py
│   ├── evaluate.py
│   └── utils.py
├── outputs/
│   ├── tables/
│   ├── figures/
│   └── predictions/
├── models/
├── report/
├── requirements.txt
└── README.md

## Setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## First Milestone
- Load ASVspoof data
- Extract handcrafted features
- Train Logistic Regression, SVM, and XGBoost baselines
- Report Accuracy, Precision, Recall, F1, ROC-AUC, and confusion matrix
