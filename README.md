# Machine Learning Pipelines: Polish, Analysis & Interactive Dashboard

This repository contains a clean, professional, and end-to-end Machine Learning pipeline prototype containing both **classification** (Breast Cancer detection) and **regression** (Diabetes progression prediction) tasks. It includes:
1. A fully polished, programmatically executed Jupyter Notebook (`notebook.ipynb`).
2. Serialized scikit-learn models saved in a unified `models/` folder.
3. A premium, dark-themed **Streamlit** dashboard app (`app.py`) for visual diagnostics and real-time interactive predictions.
4. An analytical summary report of modeling insights (`REPORT.md`).

---

## 📂 Repository Structure

- `notebook.ipynb` — The polished, fully pre-run notebook containing mathematical breakdowns, step-by-step code execution, evaluation metrics, and diagnostic plots.
- `app.py` — Streamlit interactive web application with custom CSS, visual metrics, preset profiles, and real-time predictor forms.
- `train_and_generate.py` — Automation script that builds, trains, serializes models, and programmatically executes the notebook.
- `REPORT.md` — Detailed 300+ word analytical insights report on model behavior and coefficient interpretations.
- `requirements.txt` — Dependencies list.
- `models/` — Directory housing serialized scikit-learn pipelines.
  - `clf_pipeline.joblib` — Trained classification pipeline.
  - `reg_pipeline.joblib` — Trained regression pipeline.

---

## 🚀 Setup & Execution Instructions

Follow these steps to run the pipeline execution and launch the web dashboard locally.

### Prerequisites
- Python 3.10 or higher installed.

### 1. Create a Virtual Environment & Install Dependencies
Run the following commands in your terminal to set up a virtual environment and install all packages:
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip and install packages
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Model Training & Notebook Compilation
To train the models and generate the pre-run, fully executed `notebook.ipynb` file:
```bash
python3 train_and_generate.py
```
This script will:
1. Train the baseline classification and regression pipelines.
2. Serialize the models into the `models/` directory.
3. Build the raw notebook layout and run all cells programmatically using `nbconvert`, saving figures and metrics inside the notebook file.

### 3. Launch the Streamlit Dashboard
To run the interactive Streamlit dashboard locally:
```bash
streamlit run app.py
```
After running, Streamlit will open the application in your browser (usually at `http://localhost:8501`).

---

## 🔮 Interactive Dashboard Highlights

The **Streamlit Dashboard** contains:
1. **Analytics Dashboard**: 
   - **Metrics Cards**: Displays accuracy, precision, recall, F1, RMSE, MAE, and $R^2$.
   - **Plots**: Real-time rendering of Confusion Matrices, Residual Plots, and Feature Coefficients.
   - **Insights**: An embedded version of the analytical report.
2. **Breast Cancer Classifier**: 
   - Supports selecting from **Malignant** or **Benign** templates to instantly load sample patient measurements.
   - Allows users to customize inputs via sliders grouped into organized expanders (Mean, Error, Extreme Cell Attributes).
   - Predicts and outputs the probability of Benign vs. Malignant with live progress indicators.
3. **Diabetes Predictor**:
   - Takes standardized inputs representing patient health indicators.
   - Computes real-time progression index and shows a relative cohort standing (comparing the patient's predicted severity against the database average).
