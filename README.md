# ☄️ Near-Earth Object (NEO) Hazard Prediction System

## 📌 Project Overview

The Near-Earth Object (NEO) Hazard Prediction System is a machine learning project that predicts whether an asteroid is potentially hazardous to Earth using its physical and orbital characteristics.

The project uses an Artificial Neural Network (ANN) to classify Near-Earth Objects based on selected numerical features and provides an interactive web application built with Streamlit.

## 🎯 Objectives

- Analyze Near-Earth Object data.
- Perform data preprocessing and feature scaling.
- Train and evaluate machine learning classification models.
- Build an Artificial Neural Network for hazard prediction.
- Develop an interactive web application for predictions and model performance visualization.

## 📂 Dataset

- **Dataset:** Near-Earth Object (NEO) dataset
- **Records:** 90,836
- **Features used:** 5
- **Target variable:** `hazardous`

### Input Features

1. Estimated minimum diameter
2. Estimated maximum diameter
3. Relative velocity
4. Miss distance
5. Absolute magnitude

## 🤖 Models Implemented

The following models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Artificial Neural Network (ANN)

### ANN Architecture

- Input layer: 5 features
- Hidden layer 1: 64 neurons (ReLU)
- Dropout: 0.3
- Hidden layer 2: 32 neurons (ReLU)
- Dropout: 0.2
- Output layer: 1 neuron (Sigmoid)

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 78.44% | 29.86% | 93.95% | 45.32% | 87.96% |
| Decision Tree | 79.14% | 30.89% | 96.57% | 46.81% | 89.49% |
| Random Forest | 80.74% | 31.99% | 91.15% | 47.36% | 90.00% |
| ANN | 78.56% | 30.63% | 99.24% | 46.81% | 91.01% |

*ANN metrics above use the default classification threshold of 0.50.*

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Jupyter Notebook
- Streamlit
- Joblib

## 🚀 Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/vaishnavi-564/NEO-Hazard-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd NEO-Hazard-Prediction
```

### 3. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 📁 Project Structure

```text
NEO-Hazard-Prediction/
│
├── app.py
├── NEO_Hazard_Prediction_ANN.ipynb
├── neo.csv
├── neo_hazard_ann.keras
├── neo_scaler.pkl
├── neo_threshold.json
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚠️ Important Note

This project is developed for educational and research purposes. Its predictions are based on the supplied dataset and trained model and should not be treated as official asteroid-risk assessments.

## 👩‍💻 Author

**Vaishnavi**

GitHub: [vaishnavi-564](https://github.com/vaishnavi-564)
