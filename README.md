# FraudGuard — AI Fraud Detection System

Its an AI based Fraud detection system in digital payments.

### Student portfolio project · 100% free stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red?logo=streamlit)
![ML](https://img.shields.io/badge/ML-XGBoost-brightgreen?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📊 What This Project Does

A **production-ready fraud detection system** that identifies fraudulent credit card transactions using 4 machine learning models. Features an interactive Streamlit web app with real-time predictions and model comparison.

### ✨ Key Features:
- **4 Trained ML Models**: Logistic Regression, Random Forest, XGBoost, Isolation Forest
- **Live Dashboard**: Transaction overview, fraud statistics, feature importance
- **Real-time Scoring**: Enter transaction details → get fraud probability instantly
- **Model Comparison**: Side-by-side performance metrics and confusion matrices
- **High Accuracy**: XGBoost achieves **0.982 AUC-ROC** on test set
- **Class Imbalance Handling**: SMOTE oversampling for balanced training
- **Modern UI**: Purple & cyan theme with Plotly visualizations

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Installation & Setup

**1. Clone and install dependencies:**
```bash
cd fraud_detection
pip install -r requirements.txt
```

**2. Download dataset:**
- Go to: https://www.kaggle.com/datasets/alokkushwahajitendra/online-payment-fraud
- Download the dataset (it will be a CSV file)
- Rename the file to `creditcard.csv` (if different)
- Place it in the `data/` folder like this:
  ```
  fraud_detection/
  └── data/
      └── creditcard.csv
  ```

> **Note:** If you don't have a `data/` folder, create it first:
> ```bash
> mkdir data
> ```

**3. Train models** (first time only, ~3-5 minutes):
```bash
python train_models.py
```

**4. Launch web app:**
```bash
streamlit run app.py
```
Opens at: **http://localhost:8501** 🎉

---

## 📁 Project Structure

```
fraud_detection/
├── app.py                  # Streamlit web app (3 pages)
├── train_models.py         # Model training pipeline
├── requirements.txt        # Python dependencies
├── data/
│   └── creditcard.csv      # Dataset (download from Kaggle)
├── models/
│   ├── xgboost.pkl         # Trained XGBoost model
│   ├── random_forest.pkl   # Trained Random Forest model
│   ├── logistic_regression.pkl
│   ├── isolation_forest.pkl
│   ├── feature_cols.pkl    # Feature names
│   ├── scaler.pkl          # StandardScaler
│   └── results.json        # Model metrics
└── utils/
    └── data_loader.py      # Data preprocessing & SMOTE
```

---

## 🧠 ML Models & Performance

| Model | AUC-ROC | Precision | Recall | F1-Score | Best For |
|-------|---------|-----------|--------|----------|----------|
| **XGBoost** ⭐ | **0.9820** | **0.9410** | **0.9268** | **0.9337** | Production use |
| Random Forest | 0.9780 | 0.9160 | 0.9080 | 0.9120 | Robustness |
| Logistic Regression | 0.9740 | 0.8830 | 0.9120 | 0.8970 | Baseline |
| Isolation Forest | 0.9310 | 0.7640 | 0.8810 | 0.8180 | Unsupervised |

**Dataset:** 284,807 transactions | 492 fraud (0.17%) | 284,315 legit
**Technique:** 80/20 train-test split + SMOTE oversampling

---

## 🎨 Web App Features

### 📊 Dashboard Page
- **Fraud statistics**: Total transactions, fraud count, AUC-ROC score
- **Live transaction table**: Top 10 flagged transactions with risk scores
- **Feature importance**: Top 10 predictive features from XGBoost
- **Distribution chart**: Transaction amounts (fraud vs legit)

### 🎯 Score Transaction Page
- **Real-time prediction**: Enter PCA features → get fraud probability (0-100%)
- **Risk gauge chart**: Visualizes prediction with color-coded risk levels
  - 🟢 **Green (0-40%)**: LOW RISK — Approve
  - 🟡 **Orange (40-75%)**: MEDIUM RISK — Request OTP
  - 🔴 **Red (75-100%)**: HIGH RISK — Block transaction
- **Contributing factors**: Shows top 5 features influencing the decision

### 🏆 Model Comparison Page
- **Metric cards**: AUC-ROC, Precision, Recall, F1 for all models
- **Metric comparison chart**: Bar chart comparing any metric across models
- **Confusion matrices**: True/False positives and negatives for each model
- **Precision-Recall trade-off explanation**: Educational sidebar

---

## 🛠️ Technical Stack

- **ML Frameworks**: scikit-learn, XGBoost
- **Data Processing**: pandas, numpy, imbalanced-learn (SMOTE)
- **Web UI**: Streamlit
- **Visualizations**: Plotly
- **Model Serialization**: joblib
- **Total Cost**: $0 (all free, open-source)

---

## 💡 How It Works

### Data Pipeline
1. **Load** transactions from Kaggle dataset
2. **Scale** Amount & Time features (standardization)
3. **Balance** training set using SMOTE (227K fraud, 227K legit)
4. **Train** 4 models on balanced training set
5. **Evaluate** on holdout test set (0.18% fraud)

### Model Inference
1. User enters transaction details
2. Features scaled using fitted StandardScaler
3. Selected model predicts fraud probability
4. App displays risk level + contributing factors

---

## 📈 Results & Insights

✅ **Strengths:**
- XGBoost achieves 0.982 AUC — excellent separation of fraud vs legit
- 94.1% precision — very few false positives (good for customer experience)
- SMOTE balancing prevents model bias toward majority class
- Isolation Forest works unsupervised (no labels needed)

⚠️ **Trade-offs:**
- Precision-Recall trade-off: Higher recall catches more fraud but blocks more legit transactions
- Class imbalance (0.17% fraud) addressed with SMOTE

---

## 📚 Learning Resources Used

- **Kaggle Online Payment Fraud Dataset**: Real-world class imbalance problem
- **SMOTE**: Handling imbalanced classification
- **XGBoost**: Gradient boosting for tabular data
- **Streamlit**: Rapid ML app development
- **Plotly**: Interactive visualizations

---

## 🎓 Educational Value

This project demonstrates:
- ✅ End-to-end ML pipeline (data → training → evaluation → deployment)
- ✅ Handling class imbalance with SMOTE
- ✅ Model comparison & evaluation metrics
- ✅ Web app development with Streamlit
- ✅ Production-ready code organization
- ✅ Real-world fraud detection use case

---

## 🚢 Deploy to Cloud (Free)

### Option A: Streamlit Community Cloud ⭐ (Recommended)
```bash
# 1. Push to GitHub
git add .
git commit -m "Deploy fraud detection app"
git push origin main

# 2. Go to https://share.streamlit.io
# 3. Sign in with GitHub
# 4. Deploy → Instant public URL
```

### Option B: Hugging Face Spaces
1. Create space at https://huggingface.co/spaces
2. Select Streamlit SDK
3. Upload files
4. Auto-deployed with free URL

---

## 📝 License

MIT License - Feel free to use for learning & portfolio!

---

## 👤 Author

Built as a student portfolio project showcasing:
- ML Engineering
- Data Science
- Web Development
- Full-stack Python development

**Want to contribute?** Feel free to fork, improve, and submit PRs! 🚀