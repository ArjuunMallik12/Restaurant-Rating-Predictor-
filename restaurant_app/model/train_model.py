"""
train_model.py
==============
Run once before launching the Streamlit app:
    python model/train_model.py

Trains a Random Forest classifier on TF-IDF review text + tabular features.
Saves model.pkl and tfidf.pkl to the model/ folder.
"""

import pandas as pd
import numpy as np
import joblib
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from textblob import TextBlob
import os

print("Loading data...")
meta    = pd.read_csv(r"C:\Users\yadav\OneDrive\Desktop\EDA Zomato\Data\Restaurant names and Metadata.csv")
reviews = pd.read_csv(r"C:\Users\yadav\OneDrive\Desktop\EDA Zomato\Data\Restaurant reviews.csv")

reviews["Rating_num"] = pd.to_numeric(reviews["Rating"], errors="coerce")
meta["Cost_num"]      = pd.to_numeric(meta["Cost"].str.replace(",", ""), errors="coerce")

# ── Feature engineering ───────────────────────────────────────────────────────
print("Engineering features...")
reviews["review_len"]  = reviews["Review"].fillna("").apply(len)
reviews["pic_count"]   = reviews["Pictures"].fillna(0)

# Merge meta features
meta["cuisine_count"]    = meta["Cuisines"].str.split(",").apply(len)
meta["collection_count"] = meta["Collections"].apply(
    lambda x: len(str(x).split(",")) if pd.notna(x) else 0)
meta["in_collection"]    = meta["Collections"].notna().astype(int)

merged = reviews.merge(
    meta[["Name", "Cost_num", "cuisine_count", "collection_count", "in_collection"]],
    left_on="Restaurant", right_on="Name", how="left"
)

# Sentiment polarity from TextBlob
print("Computing sentiment polarity (this takes ~1 min)...")
merged["polarity"] = merged["Review"].fillna("").apply(
    lambda x: TextBlob(str(x)).sentiment.polarity)

# ── Clean target ──────────────────────────────────────────────────────────────
df = merged.dropna(subset=["Rating_num", "Review"]).copy()
df = df[df["Rating_num"] % 1 == 0]          # whole stars only
df["Rating_num"] = df["Rating_num"].astype(int)

print(f"Training samples: {len(df)}")
print("Rating distribution:\n", df["Rating_num"].value_counts().sort_index())

# ── TF-IDF on review text ─────────────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3)
X_text = tfidf.fit_transform(df["Review"].fillna(""))

# ── Tabular features ──────────────────────────────────────────────────────────
tabular_cols = ["review_len", "pic_count", "Cost_num",
                "cuisine_count", "collection_count", "in_collection", "polarity"]
X_tab = df[tabular_cols].fillna(0).values
X_tab_sparse = sp.csr_matrix(X_tab)

# ── Combine text + tabular ────────────────────────────────────────────────────
X = sp.hstack([X_text, X_tab_sparse])
y = df["Rating_num"].values

# ── Train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ── Model ─────────────────────────────────────────────────────────────────────
print("Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["1★","2★","3★","4★","5★"]))

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")
joblib.dump(tfidf, "model/tfidf.pkl")
joblib.dump(tabular_cols, "model/tabular_cols.pkl")
print("\nSaved: model/model.pkl, model/tfidf.pkl, model/tabular_cols.pkl")
