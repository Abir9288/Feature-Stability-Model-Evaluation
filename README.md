# 🔍 Feature Stability & Model Evaluation Framework

Most machine learning projects stop at accuracy.  
This project takes a step further.

It introduces a framework to evaluate models based on:

- 📊 **Performance** (AUC)
- 🔁 **Feature Stability** across training folds
- 🌍 **Robustness** under real-world data shifts

> The goal is simple:  
> **Identify models that are not just accurate, but reliable and trustworthy.**

---

## 🚀 Why This Project?

In real-world applications, models don’t operate in controlled environments.

Over time:
- Data distributions change  
- Models behave inconsistently  
- Important features may shift  

Yet, most evaluations ignore these factors.

This project addresses a key question:

> ❓ *Which model can we actually trust in production?*

---

## 🧠 Core Concepts

### 🔁 Feature Stability
Measures whether a model consistently identifies the same important features across different training folds.

👉 Stable models are more interpretable and reliable.

---

### 🌍 Distribution Shift Testing
Simulates real-world changes such as:
- Income variation  
- Age distribution changes  
- Missing values  
- Noise injection  

👉 Evaluates how much performance degrades under changing conditions.

---

### ⚖️ Beyond Accuracy
A high-performing model can still:
- Be unstable  
- Fail under distribution shifts  

This framework evaluates models in a **multi-dimensional way**, not just by AUC.

---

## ⚙️ Project Structure
├── config/
│ ├── default.yaml # General settings
│ ├── models.yaml # Model configurations
│ └── shifts.yaml # Data shift definitions
│
├── src/
│ ├── datasets/ # Dataset loading
│ ├── preprocessing/ # Pipelines
│ ├── models/ # Model builders
│ ├── importance/ # Feature importance extraction
│ ├── stability/ # Stability metrics (Spearman, FSI)
│ ├── evaluation/ # Evaluation metrics (AUC)
│ └── shift/ # Data shift simulation
│
├── results/
│ ├── model_summary.csv
│ ├── shift_results.csv
│ ├── feature_names.csv
│ └── *_importance.csv
│
└── run_experiment.py # Main pipeline

<img width="1536" height="1024" alt="Feature Stability   Model Evaluation" src="https://github.com/user-attachments/assets/999eba82-72ec-409d-9eec-1b9c763d9432" />

---

## 🔄 Pipeline Overview

1. Load configuration (YAML-based setup)  
2. Load dataset (Home Credit dataset)  
3. Train models using Stratified K-Fold  
4. Extract feature importance per fold  
5. Compute stability metrics  
6. Apply distribution shifts  
7. Measure performance degradation  
8. Save results for analysis  

---

## 📊 Models Evaluated

- Logistic Regression  
- Random Forest  
- XGBoost  
- Multi-Layer Perceptron (MLP)  

---

## 📈 Key Findings

### 🥇 Logistic Regression
- High feature stability  
- Minimal performance drop  
✅ **Most reliable overall**

---

### ⚖️ XGBoost
- Best AUC performance  
- Moderate robustness  
✔ Strong but slightly sensitive to shifts  

---

### ⚠️ Random Forest
- Extremely stable features  
- Significant performance drop  
❗ **Stability does not guarantee robustness**

---

### 🤖 MLP
- Low feature stability  
- Surprisingly robust  
🔍 Interesting trade-off between interpretability and resilience  

<img width="2400" height="1500" alt="model_performance" src="https://github.com/user-attachments/assets/50d0a931-0aa4-4f10-8737-180773582913" />

---

## 💡 Main Insight

> The most accurate model is not always the best model.

A truly reliable model should be:
- Accurate  
- Stable  
- Robust to real-world changes  

---

## ▶️ How to Run

### 1. Install dependencies

pip install -r requirements.txt

### 2. Run the experiment

 python run_experiment.py

### 3. View results

All outputs will be saved in the results/ directory.

### 📁 Output Files
model_summary.csv → Overall performance & stability
shift_results.csv → Robustness under shifts
*_importance.csv → Feature importance per model
feature_names.csv → Processed feature names

### 🧪 Evaluation Metrics
AUC (Area Under Curve)
Spearman Correlation (Feature Stability)
Feature Stability Index (FSI)
AUC Drop under Distribution Shift


### 🔮 Future Work
Integrate SHAP-based stability analysis
Add time-based drift evaluation
Implement real-time model monitoring (MLOps)
Extend to advanced deep learning models


### 👨‍💻 Author

Md Abir Hossain
Aspiring Data Scientist & Machine Learning Engineer
