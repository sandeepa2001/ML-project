# 🇱🇰 Sri Lanka Household Poverty Predictor
**University of Moratuwa | Machine Learning Assignment**

A complete ML pipeline predicting household poverty status in Sri Lanka using Random Forest + SHAP explainability, served via a Streamlit dashboard.

---

## 🚀 Quick Start (3 steps)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset & Train Model
```bash
python generate_dataset.py   # Creates data/srilanka_poverty.csv (~3000 rows)
python train_model.py        # Trains model, saves plots + artefacts
```

### 3. Launch Streamlit App
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

---

## 📁 Project Structure
```
poverty_prediction/
├── app.py                  # Streamlit dashboard (5 pages)
├── generate_dataset.py     # Synthetic dataset generation (HIES-inspired)
├── train_model.py          # Model training, evaluation, plot generation
├── requirements.txt
├── data/
│   └── srilanka_poverty.csv
├── models/
│   ├── random_forest.pkl   # Trained RF model
│   ├── scaler.pkl          # StandardScaler
│   ├── encoders.pkl        # LabelEncoders for categoricals
│   ├── feature_names.json
│   ├── metrics.json        # Train/Val/Test metrics
│   ├── X_test.csv          # Test features (for SHAP)
│   └── y_test.csv
└── plots/
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── feature_importance.png
    ├── metrics_comparison.png
    └── class_distribution.png
```

---

## 📊 App Pages

| Page | Content |
|------|---------|
| 🏠 Predict Poverty | Input household details → get poverty prediction with confidence |
| 📊 Model Performance | Metrics table, confusion matrix, ROC curve, comparison bar chart |
| 🔍 SHAP Explainability | Global + local SHAP explanations, beeswarm plot, waterfall plot |
| 📋 Dataset Overview | Data table, feature descriptions, distribution plots |
| ℹ️ About | Problem definition, algorithm justification, ethics |

---

## 🤖 Algorithm: Random Forest Classifier

| Hyperparameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 12 |
| min_samples_split | 5 |
| min_samples_leaf | 2 |
| class_weight | balanced |
| random_state | 42 |

**Why Random Forest?**
- Handles mixed feature types (categorical + numeric)
- Captures nonlinear relationships (unlike Logistic Regression)
- Built-in feature importance for explainability
- Robust to imbalanced classes with `class_weight='balanced'`

---

## 📋 Features

| Feature | Type | Description |
|---|---|---|
| district | Categorical | 25 districts of Sri Lanka |
| household_size | Numeric | Number of household members |
| monthly_income | Numeric | Total monthly income (LKR) |
| education_level | Categorical | None / Primary / Secondary / A/L / Degree+ |
| employment_status | Categorical | Employed / Self-Employed / Unemployed / Not in Labour Force |
| housing_type | Categorical | Permanent / Semi-Permanent / Temporary |
| has_electricity | Binary | Electricity access |
| has_safe_water | Binary | Safe water access |
| has_internet | Binary | Internet access |
| **poverty_status** | **Target** | **1 = Below Poverty Line, 0 = Above** |

---

## 📚 Data Source
Dataset inspired by:
- **Household Income and Expenditure Survey (HIES) 2019**
- Department of Census and Statistics Sri Lanka
- Poverty line: LKR 8,688 per person/month (HIES 2019)

---

## ⚠️ Ethical Considerations
- Model must NOT replace human decisions in welfare allocation
- Regional bias risk if training data is skewed
- All data is anonymized (no personal identifiers)
- SHAP explanations ensure transparency in every prediction
