# Breast Cancer Diagnosis — Decision Tree (Model A) & LSTM (Model B)

Machine Learning and Deep Learning pipelines predicting whether a breast tumor is **malignant (M)** or **benign (B)** on the [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic) dataset from the UCI Machine Learning Repository.

## Project Structure

```text
breast-cancer-diagnosis/
├── notebooks/
│   ├── model_a_decision_tree.ipynb     # Assignment Model A (Scikit-learn Decision Tree)
│   └── model_b_lstm.ipynb              # Assignment Model B (PyTorch LSTM)
├── data/
│   ├── raw/                            # Original UCI files (wdbc.data, wdbc.names, wdbc_raw.csv)
│   └── processed/                      # Cleaned & split CSVs for Decision Tree and LSTM
├── outputs/
│   ├── model_a_decision_tree/          # Decision Tree plots, saved model (.joblib), metrics JSON
│   └── model_b_lstm/                   # LSTM loss/tuning/CM plots, weights (.pt), scaler, metrics JSON
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

### Run on Google Colab
Upload either `notebooks/model_a_decision_tree.ipynb` or `notebooks/model_b_lstm.ipynb` to Google Colab and click **Run all**. Each notebook is self-contained and automatically downloads the UCI dataset if it is not already present locally.

### Run Locally
Create and activate a virtual environment, install dependencies, and launch Jupyter:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Or execute both notebooks headlessly in-place:

```bash
jupyter execute --inplace notebooks/model_a_decision_tree.ipynb
jupyter execute --inplace notebooks/model_b_lstm.ipynb
```

## Results Comparison

| Model | Best Hyperparameters | Validation / CV Accuracy | Test Accuracy |
| :--- | :--- | :---: | :---: |
| **Model A — Decision Tree** | `criterion='entropy'`, `max_depth=4`, `min_samples_leaf=2`, `min_samples_split=2` | 94.07% (5-Fold CV) | 92.98% |
| **Model B — LSTM (PyTorch)** | `lstm_units=64`, `epochs=80`, `lr=0.005` | 96.70% (Val split) | 95.61% |
