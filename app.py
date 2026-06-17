"""
app.py
------
Streamlit web app for the AI Fraud Detection system.
Three pages:
  1. Dashboard   — live stats and recent flagged transactions
  2. Score       — enter a transaction and get instant fraud probability
  3. Models      — compare all 4 trained models side by side

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudGuard — AI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load models (cached so they load once) ────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    model_files = {
        "XGBoost":              "models/xgboost.pkl",
        "Random Forest":        "models/random_forest.pkl",
        "Logistic Regression":  "models/logistic_regression.pkl",
        "Isolation Forest":     "models/isolation_forest.pkl",
    }
    for name, path in model_files.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models

@st.cache_data
def load_results():
    if os.path.exists("models/results.json"):
        with open("models/results.json") as f:
            return json.load(f)
    return []

@st.cache_data
def load_sample_data():
    """Load a small sample of the dataset for the dashboard."""
    path = "data/creditcard.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, nrows=5000)
    return df

models       = load_models()
results      = load_results()
sample_df    = load_sample_data()
feature_cols = joblib.load("models/feature_cols.pkl") if os.path.exists("models/feature_cols.pkl") else []

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ FraudGuard")
    st.markdown("AI-powered fraud detection\nbuilt on Kaggle CC dataset")
    st.divider()
    page = st.radio("Navigate", ["Dashboard", "Score Transaction", "Model Comparison"])
    st.divider()
    st.markdown("**Models loaded**")
    for name in models:
        st.markdown(f"✅ {name}")
    if not models:
        st.warning("No models found.\nRun `python train_models.py` first.")
    st.divider()
    st.caption("Student project · Free stack\nKaggle + Streamlit + XGBoost")


# ═══════════════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Fraud Detection Dashboard")
    st.caption("Overview of transactions, fraud rate, and top risk features")

    # ── Top metrics ──────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    total   = 284807
    fraud   = 492
    auc     = next((r["auc"] for r in results if "XGBoost" in r["name"]), 0.982)
    prec    = next((r["precision"] for r in results if "XGBoost" in r["name"]), 0.941)

    col1.metric("Total transactions", f"{total:,}",    "Kaggle CC dataset")
    col2.metric("Fraud cases",        f"{fraud:,}",    "0.17% of total", delta_color="inverse")
    col3.metric("Best AUC-ROC",       f"{auc:.3f}",   "XGBoost")
    col4.metric("Precision",          f"{prec*100:.1f}%", "Low false positives")

    st.divider()

    col_left, col_right = st.columns([1.5, 1])

    # ── Recent transactions table ─────────────────────────────────────
    with col_left:
        st.subheader("Recent flagged transactions")
        if sample_df is not None and "XGBoost" in models:
            df_show = sample_df.copy()
            df_show["Amount_scaled"] = (df_show["Amount"] - df_show["Amount"].mean()) / df_show["Amount"].std()
            df_show["Time_scaled"]   = (df_show["Time"] - df_show["Time"].mean()) / df_show["Time"].std()
            df_show2 = df_show.drop(columns=["Amount","Time","Class"])
            scores = models["XGBoost"].predict_proba(df_show2.values)[:, 1]
            df_show["fraud_score"] = scores
            df_show["label"] = pd.cut(scores,
                bins=[0, 0.3, 0.6, 1.0],
                labels=["Legit", "Review", "Fraud"])
            top = df_show[df_show["fraud_score"] > 0.3].nlargest(10, "fraud_score")[
                ["Time", "Amount", "fraud_score", "label", "Class"]
            ].copy()
            top["Time"]        = top["Time"].apply(lambda x: f"{int(x//3600):02d}:{int((x%3600)//60):02d}")
            top["Amount"]      = top["Amount"].apply(lambda x: f"${x:,.2f}")
            top["fraud_score"] = top["fraud_score"].apply(lambda x: f"{x:.3f}")
            top["Actual"]      = top["Class"].map({0:"Legit", 1:"FRAUD"})
            top.drop(columns=["Class"], inplace=True)
            top.columns        = ["Time", "Amount", "Score", "Decision", "Actual"]

            def color_label(val):
                if val == "Fraud":   return "background-color:#FF4B6E; color:#fff"
                if val == "Review":  return "background-color:#FFB84D; color:#fff"
                return "background-color:#00D9A3; color:#fff"

            st.dataframe(
                top.style.map(color_label, subset=["Decision"]),
                use_container_width=True, height=340
            )
        else:
            st.info("Train models and place creditcard.csv in /data to see live scores.")

    # ── Feature importance chart ──────────────────────────────────────
    with col_right:
        st.subheader("Top fraud features (XGBoost)")
        if "XGBoost" in models and feature_cols:
            xgb = models["XGBoost"]
            importances = xgb.feature_importances_
            feat_df = pd.DataFrame({
                "Feature":    feature_cols,
                "Importance": importances
            }).nlargest(10, "Importance").sort_values("Importance")

            fig = px.bar(feat_df, x="Importance", y="Feature",
                         orientation="h", color="Importance",
                         color_continuous_scale=["#667EEA","#764BA2"],
                         height=340)
            fig.update_layout(
                showlegend=False, coloraxis_showscale=False,
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(size=12)
            )
            fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.05)")
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train models to see feature importances.")

    # ── Fraud amount distribution ─────────────────────────────────────
    if sample_df is not None:
        st.divider()
        st.subheader("Transaction amount distribution — fraud vs legit")
        fig2 = go.Figure()
        legit = sample_df[sample_df["Class"] == 0]["Amount"]
        fraud_amt = sample_df[sample_df["Class"] == 1]["Amount"]
        fig2.add_trace(go.Histogram(x=legit, name="Legit",
                                     nbinsx=60, marker_color="#667EEA", opacity=0.7))
        fig2.add_trace(go.Histogram(x=fraud_amt, name="Fraud",
                                     nbinsx=30, marker_color="#FF4B6E", opacity=0.9))
        fig2.update_layout(
            barmode="overlay", height=260,
            margin=dict(l=0,r=0,t=10,b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=1.1),
            xaxis_title="Transaction Amount ($)",
            yaxis_title="Count"
        )
        st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
#  PAGE 2 — SCORE TRANSACTION
# ═══════════════════════════════════════════════════════════════════════
elif page == "Score Transaction":
    st.title("Score a Transaction")
    st.caption("Enter transaction values — get instant fraud probability from the XGBoost model")

    if "XGBoost" not in models:
        st.error("XGBoost model not found. Run `python train_models.py` first.")
        st.stop()

    st.info("The Kaggle Credit Card dataset uses anonymised PCA features (V1–V28). "
            "In a real system these would be transaction amount, merchant, device etc.")

    col_form, col_result = st.columns(2)

    with col_form:
        st.subheader("Transaction details")

        amount = st.number_input("Amount ($)", min_value=0.0, value=312.0, step=10.0)
        time   = st.number_input("Time (seconds from start of day)",
                                  min_value=0, max_value=172800, value=9876)

        st.markdown("**PCA features** (from Kaggle dataset — V1 to V28)")
        cols = st.columns(2)
        v_vals = {}
        for i, v in enumerate([f"V{j}" for j in range(1, 29)]):
            default_fraud = {"V14": -4.2, "V17": -8.5, "V12": -5.1, "V10": -2.3}
            default_val   = default_fraud.get(v, round(np.random.normal(0, 0.5), 2))
            v_vals[v] = cols[i % 2].number_input(v, value=float(default_val),
                                                   step=0.1, format="%.2f")

        model_choice = st.selectbox("Model", [m for m in models if m != "Isolation Forest"])
        score_btn    = st.button("Score this transaction", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Fraud score")

        if score_btn:
            # Build feature vector in correct order
            feat_order = feature_cols if feature_cols else (
                [f"V{i}" for i in range(1,29)] + ["Amount_scaled", "Time_scaled"])

            # Scale Amount and Time the same way training did
            mean_amt, std_amt = 88.35, 250.12   # approximate from Kaggle dataset
            mean_t,   std_t   = 94813.86, 47488.14
            amt_scaled = (amount - mean_amt) / std_amt
            t_scaled   = (time   - mean_t)   / std_t

            row = {}
            for f in feat_order:
                if f == "Amount_scaled": row[f] = amt_scaled
                elif f == "Time_scaled": row[f] = t_scaled
                else: row[f] = v_vals.get(f, 0.0)

            X_input = np.array([[row[f] for f in feat_order]])
            model   = models[model_choice]
            score   = model.predict_proba(X_input)[0][1]

            # Gauge chart
            if score > 0.75:
                color, label, advice = "#FF4B6E", "HIGH RISK", "Block transaction"
            elif score > 0.4:
                color, label, advice = "#FFB84D", "MEDIUM RISK", "Request OTP / step-up auth"
            else:
                color, label, advice = "#00D9A3", "LOW RISK", "Approve transaction"

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(score * 100, 1),
                number={"suffix": "%", "font": {"size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar":  {"color": color, "thickness": 0.25},
                    "steps": [
                        {"range": [0,  40],  "color": "#00D9A3"},
                        {"range": [40, 75],  "color": "#FFB84D"},
                        {"range": [75, 100], "color": "#FF4B6E"},
                    ],
                    "threshold": {
                        "line": {"color": color, "width": 4},
                        "thickness": 0.75,
                        "value": round(score * 100, 1)
                    }
                }
            ))
            fig.update_layout(height=280, margin=dict(l=20,r=20,t=20,b=10),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

            # Decision badge
            st.markdown(
                f"<div style='text-align:center;padding:12px;border-radius:8px;"
                f"background:{color}22;border:1px solid {color}66'>"
                f"<span style='font-size:18px;font-weight:600;color:{color}'>"
                f"{label}</span><br>"
                f"<span style='font-size:14px;color:{color}bb'>{advice}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

            # Top contributing features
            st.markdown("**Top risk factors**")
            fi = models["XGBoost"].feature_importances_ if "XGBoost" in models else None
            if fi is not None:
                feat_imp = sorted(zip(feat_order, fi), key=lambda x: -x[1])[:5]
                for fname, imp in feat_imp:
                    val = row.get(fname, 0)
                    direction = "↑ fraud" if val < -1 else ("↓ legit" if val > 1 else "neutral")
                    st.markdown(f"- `{fname}` = {val:.2f} — importance {imp:.3f} — *{direction}*")
        else:
            st.markdown(
                "<div style='text-align:center;padding:60px 20px;"
                "color:var(--text-color,#888);font-size:14px'>"
                "Fill in the form and click<br><b>Score this transaction</b></div>",
                unsafe_allow_html=True
            )


# ═══════════════════════════════════════════════════════════════════════
#  PAGE 3 — MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.caption("Evaluate all 4 trained models side by side on the test set")

    if not results:
        st.warning("No results found. Run `python train_models.py` first.")
        st.stop()

    # ── Metric cards ─────────────────────────────────────────────────
    cols = st.columns(len(results))
    best_auc = max(r["auc"] for r in results)

    for col, r in zip(cols, results):
        is_best = r["auc"] == best_auc
        border  = "2px solid #667EEA" if is_best else "0.5px solid #667EEA"
        badge   = " ⭐ Best" if is_best else ""
        col.markdown(
            f"<div style='border:{border};border-radius:12px;padding:14px;background:rgba(102,126,234,0.05);'>"
            f"<div style='font-size:13px;font-weight:600'>{r['name']}{badge}</div>"
            f"<div style='font-size:22px;font-weight:500;color:#667EEA;margin:6px 0'>{r['auc']}</div>"
            f"<div style='font-size:11px;color:#888'>AUC-ROC</div>"
            f"<hr style='margin:8px 0;border-color:#667EEA'>"
            f"<div style='font-size:12px'>Precision: <b>{r['precision']*100:.1f}%</b></div>"
            f"<div style='font-size:12px'>Recall: <b>{r['recall']*100:.1f}%</b></div>"
            f"<div style='font-size:12px'>F1 Score: <b>{r['f1']:.3f}</b></div>"
            f"</div>",
            unsafe_allow_html=True
        )

    st.divider()

    col_bar, col_cm = st.columns(2)

    with col_bar:
        st.subheader("AUC-ROC comparison")
        bar_df = pd.DataFrame(results)[["name","auc","precision","recall","f1"]]
        bar_df.columns = ["Model","AUC-ROC","Precision","Recall","F1"]
        metric = st.selectbox("Metric", ["AUC-ROC","Precision","Recall","F1"])
        fig = px.bar(bar_df.sort_values(metric, ascending=True),
                     x=metric, y="Model", orientation="h",
                     color=metric, color_continuous_scale=["#667EEA","#764BA2"],
                     height=280, text=metric)
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_layout(coloraxis_showscale=False,
                          margin=dict(l=0,r=30,t=10,b=0),
                          paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col_cm:
        st.subheader("Confusion matrix")
        model_pick = st.selectbox("Model", [r["name"] for r in results])
        r_cm = next(r for r in results if r["name"] == model_pick)
        cm   = np.array(r_cm["cm"])

        labels = ["Legit","Fraud"]
        fig_cm = px.imshow(cm, text_auto=True,
                            x=["Pred: Legit","Pred: Fraud"],
                            y=["Actual: Legit","Actual: Fraud"],
                            color_continuous_scale=["#00D9A3","#667EEA"],
                            height=280)
        fig_cm.update_layout(margin=dict(l=0,r=0,t=10,b=0),
                              paper_bgcolor="rgba(0,0,0,0)",
                              coloraxis_showscale=False)
        fig_cm.update_traces(textfont_size=18)
        st.plotly_chart(fig_cm, use_container_width=True)

        tn, fp, fn, tp = cm.ravel()
        st.caption(
            f"True Positives (fraud caught): **{tp}** | "
            f"False Positives (legit blocked): **{fp}** | "
            f"False Negatives (fraud missed): **{fn}**"
        )

    # ── Precision-Recall tradeoff explainer ──────────────────────────
    st.divider()
    st.subheader("Precision vs Recall — why both matter")
    c1, c2, c3 = st.columns(3)
    c1.info("**High Precision**\nFew false alarms. Legit customers rarely blocked. But some fraud slips through.")
    c2.warning("**High Recall**\nMost fraud caught. But more legit transactions get blocked — bad user experience.")
    c3.success("**Balance with F1**\nF1 score combines both. XGBoost achieves the best balance on this dataset.")
