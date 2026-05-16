import streamlit as st
import pandas as pd
import numpy as np
import joblib
import scipy.sparse as sp
from textblob import TextBlob
import matplotlib.pyplot as plt
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from app import load_data

st.set_page_config(page_title="Predictor", page_icon="🤖", layout="wide")
st.title("🤖 Rating Predictor")
st.caption("Random Forest + TF-IDF — predicts 1–5 star rating from review text and restaurant features")

meta, reviews, merged = load_data()

PURPLE = "#7F77DD"
TEAL   = "#1D9E75"
CORAL  = "#D85A30"
AMBER  = "#BA7517"

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = "model/model.pkl"
TFIDF_PATH = "model/tfidf.pkl"
COLS_PATH  = "model/tabular_cols.pkl"

if not (os.path.exists(MODEL_PATH) and os.path.exists(TFIDF_PATH)):
    st.error("Model not found. Run `python model/train_model.py` first.")
    st.code("python model/train_model.py")
    st.stop()

@st.cache_resource
def load_model():
    model       = joblib.load(MODEL_PATH)
    tfidf       = joblib.load(TFIDF_PATH)
    tabular_cols = joblib.load(COLS_PATH)
    return model, tfidf, tabular_cols

model, tfidf, tabular_cols = load_model()

# ── Input form ────────────────────────────────────────────────────────────────
col_form, col_info = st.columns([1, 1])

with col_form:
    st.subheader("Enter details")

    review_text = st.text_area(
        "Write a review",
        placeholder="e.g. Amazing food and great ambience. The biryani was outstanding...",
        height=130
    )

    cuisine = st.selectbox(
        "Cuisine type",
        sorted(meta["Cuisines"].dropna().str.split(",").explode().str.strip().unique())
    )

    cost = st.slider("Cost for two (₹)", 150, 2800, 800, step=50)

    in_collection = st.checkbox("Restaurant is in a Zomato collection?", value=False)

    pictures = st.number_input("Number of photos attached", min_value=0, max_value=50, value=0)

    predict_btn = st.button("Predict rating", use_container_width=True, type="primary")

with col_info:
    st.subheader("How the model works")
    st.markdown("""
**Text features** (TF-IDF, 5,000 tokens + bigrams)
- Captures words like *"amazing"*, *"cold"*, *"slow service"*
- Bigrams catch phrases like *"not good"*, *"very tasty"*

**Tabular features**
- Review length, photo count, cost, cuisine count, collection membership, TextBlob polarity

**Model: Random Forest (200 trees)**
- `class_weight='balanced'` to handle 5★ dominance (38% of data)
- Trained on 80% / tested on 20%

**Feature importance order** (approximate)
1. Polarity score (TextBlob)
2. Review text TF-IDF
3. Review length
4. Cost
5. Collection membership
    """)

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn:
    if not review_text.strip():
        st.warning("Please write a review first.")
    else:
        with st.spinner("Predicting..."):
            polarity   = TextBlob(review_text).sentiment.polarity
            review_len = len(review_text)
            cost_num   = float(cost)

            # Cuisine count from selected cuisine (proxy: how many cuisines does the avg restaurant with this cuisine have)
            cuisine_count_proxy = meta[meta["Cuisines"].str.contains(cuisine, na=False)]["cuisine_count"].mean()
            cuisine_count_proxy = cuisine_count_proxy if pd.notna(cuisine_count_proxy) else 3.0

            coll_count = int(in_collection) * 2   # proxy: in_collection → avg 2 collections

            tab_values = {
                "review_len":       review_len,
                "pic_count":        float(pictures),
                "Cost_num":         cost_num,
                "cuisine_count":    cuisine_count_proxy,
                "collection_count": float(coll_count),
                "in_collection":    float(in_collection),
                "polarity":         polarity,
            }

            X_text = tfidf.transform([review_text])
            X_tab  = sp.csr_matrix([[tab_values[c] for c in tabular_cols]])
            X      = sp.hstack([X_text, X_tab])

            pred   = model.predict(X)[0]
            proba  = model.predict_proba(X)[0]
            classes = model.classes_

        # ── Result display ────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Prediction result")

        label_map = {
            1: ("Poor experience",     CORAL),
            2: ("Below average",       AMBER),
            3: ("Average",             "#888780"),
            4: ("Good experience",     TEAL),
            5: ("Excellent!",          PURPLE),
        }
        label_text, label_color = label_map.get(int(pred), ("Unknown", "#888"))

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.markdown(
                f"<div style='text-align:center;padding:1.5rem;background:#EEEDFE;"
                f"border-radius:12px;border:0.5px solid #AFA9EC'>"
                f"<div style='font-size:3rem;font-weight:500;color:#3C3489'>{int(pred)} ★</div>"
                f"<div style='font-size:14px;color:#534AB7;margin-top:4px'>{label_text}</div>"
                f"<div style='font-size:12px;color:#888780;margin-top:8px'>Polarity: {polarity:.2f}</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        with res_col2:
            st.markdown("**Confidence per class**")
            fig, ax = plt.subplots(figsize=(5, 2.5))
            colors = [CORAL, AMBER, "#888780", TEAL, PURPLE]
            ax.barh([f"{int(c)}★" for c in classes], proba,
                    color=colors, edgecolor="none", height=0.55)
            for i, (c, p) in enumerate(zip(classes, proba)):
                ax.text(p + 0.005, i, f"{p*100:.1f}%", va="center", fontsize=9)
            ax.set_xlim(0, 1.1)
            ax.set_xlabel("Probability")
            ax.xaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            st.pyplot(fig); plt.close()
