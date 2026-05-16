import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from wordcloud import WordCloud
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from app import load_data

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")
st.title("📊 EDA Dashboard")
st.caption("Exploratory analysis of cuisines, ratings, cost, trends and correlations")

meta, reviews, merged = load_data()

PURPLE = "#7F77DD"
TEAL   = "#1D9E75"
CORAL  = "#D85A30"
AMBER  = "#BA7517"
BLUE   = "#378ADD"
GRAY   = "#888780"

sns.set_theme(style="whitegrid")

# ── 1. Rating distribution ────────────────────────────────────────────────────
st.subheader("1. Rating distribution")
rating_counts = reviews["Rating_num"].dropna().value_counts().sort_index()
whole = rating_counts[rating_counts.index % 1 == 0]
color_map = {1.0: CORAL, 2.0: AMBER, 3.0: GRAY, 4.0: TEAL, 5.0: PURPLE}

fig, ax = plt.subplots(figsize=(8, 3.5))
bars = ax.bar([f"{int(r)}★" for r in whole.index], whole.values,
              color=[color_map.get(r, GRAY) for r in whole.index],
              edgecolor="none", width=0.6)
for bar, val in zip(bars, whole.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
            f"{int(val):,}", ha="center", va="bottom", fontsize=9)
ax.set_xlabel("Rating"); ax.set_ylabel("Number of reviews")
ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
pct_good = (reviews["Rating_num"].dropna() >= 4).mean() * 100
st.pyplot(fig); plt.close()
st.caption(f"**Insight:** {pct_good:.0f}% of reviews are 4★ or above. Distribution is bimodal — "
        f"people either love or hate these restaurants.")

st.markdown("---")

# ── 2. Top cuisines (correctly exploded) ─────────────────────────────────────
st.subheader("2. Most popular cuisines")
cuisines    = meta["Cuisines"].dropna().str.split(",").explode().str.strip()
top_cuisines = cuisines.value_counts().head(12)

fig, ax = plt.subplots(figsize=(8, 4))
top_cuisines[::-1].plot(kind="barh", ax=ax, color=PURPLE, edgecolor="none")
ax.set_xlabel("Number of restaurants"); ax.set_ylabel("")
ax.xaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
st.pyplot(fig); plt.close()
st.caption("**Insight:** North Indian and Chinese dominate. Most restaurants offer 3–5 cuisine types.")

st.markdown("---")

# ── 3. Cost distribution ─────────────────────────────────────────────────────
st.subheader("3. Cost distribution (₹ for two)")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(meta["Cost_num"].dropna(), bins=20, color=AMBER, edgecolor="none", alpha=0.85)
ax.axvline(meta["Cost_num"].mean(), color=CORAL, lw=1.8, ls="--",
           label=f"Mean ₹{int(meta['Cost_num'].mean())}")
ax.axvline(meta["Cost_num"].median(), color=TEAL, lw=1.8, ls="--",
           label=f"Median ₹{int(meta['Cost_num'].median())}")
ax.set_xlabel("Cost for two (₹)"); ax.set_ylabel("Restaurants")
ax.legend(fontsize=9)
ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
st.pyplot(fig); plt.close()
st.caption(f"**Insight:** Median cost is ₹{int(meta['Cost_num'].median())}. "
           f"Range is ₹{int(meta['Cost_num'].min())} – ₹{int(meta['Cost_num'].max())}.")

st.markdown("---")

# ── 4. Cost vs Rating scatter ─────────────────────────────────────────────────
st.subheader("4. Cost vs average rating")
avg_r = reviews.groupby("Restaurant")["Rating_num"].mean().reset_index()
avg_r.columns = ["Name", "avg_rating"]
plot_df = meta.merge(avg_r, on="Name", how="inner")

fig, ax = plt.subplots(figsize=(8, 4))
sc = ax.scatter(plot_df["Cost_num"], plot_df["avg_rating"],
                c=plot_df["collection_count"], cmap="YlOrRd",
                alpha=0.8, s=60, edgecolors="#ccc", linewidths=0.4)
plt.colorbar(sc, ax=ax, label="Collections count")
m, b = np.polyfit(plot_df["Cost_num"].fillna(0), plot_df["avg_rating"], 1)
x_line = np.linspace(plot_df["Cost_num"].min(), plot_df["Cost_num"].max(), 100)
ax.plot(x_line, m*x_line+b, color=PURPLE, lw=1.8, ls="--", alpha=0.7, label="Trend")
ax.set_xlabel("Cost for two (₹)"); ax.set_ylabel("Avg rating")
ax.legend(fontsize=9)
ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
st.pyplot(fig); plt.close()
st.caption("**Insight:** Mild positive trend — pricier restaurants tend to rate slightly higher. "
           "Collection restaurants (darker dots) cluster toward the top.")

st.markdown("---")

# ── 5. Monthly review trend ───────────────────────────────────────────────────
st.subheader("5. Review volume over time")
monthly = reviews.groupby(reviews["Time"].dt.to_period("M")).size()
monthly.index = monthly.index.to_timestamp()

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.fill_between(monthly.index, monthly.values, color=TEAL, alpha=0.2)
ax.plot(monthly.index, monthly.values, color=TEAL, lw=2)
ax.set_xlabel(""); ax.set_ylabel("Reviews per month")
ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
st.pyplot(fig); plt.close()
st.caption("**Insight:** Almost all reviews come from 2018–2019. "
           "Tiny trickle in 2016–2017. Dataset is effectively a 2-year snapshot.")

st.markdown("---")

# ── 6. Correlation heatmap ────────────────────────────────────────────────────
st.subheader("6. Feature correlation heatmap")
avg_r2 = reviews.groupby("Restaurant")["Rating_num"].mean()
corr_df = meta.copy()
corr_df["avg_rating"] = corr_df["Name"].map(avg_r2)
corr_cols = ["Cost_num", "cuisine_count", "collection_count", "avg_rating"]
corr_labels = ["Cost", "Cuisine count", "Collection count", "Avg rating"]
corr = corr_df[corr_cols].corr()
corr.columns = corr_labels; corr.index = corr_labels

fig, ax = plt.subplots(figsize=(6, 4))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, ax=ax, mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            linewidths=0.5, linecolor="#eee",
            annot_kws={"size": 10},
            cbar_kws={"shrink": 0.7})
ax.tick_params(axis="x", rotation=20)
ax.tick_params(axis="y", rotation=0)
st.pyplot(fig); plt.close()
st.caption("**Insight:** Collection count and cost both positively correlate with rating. "
           "Cuisine count has weaker correlation.")

st.markdown("---")

# ── 7. Word cloud ─────────────────────────────────────────────────────────────
st.subheader("7. Word cloud of review text")
text = " ".join(reviews["Review"].dropna().astype(str).tolist())
wc = WordCloud(
    width=900, height=350,
    background_color="white",
    colormap="Purples",
    max_words=150,
    stopwords={"the","a","an","and","is","was","were","to","of","for",
               "in","on","at","it","with","this","that","are","be","as",
               "we","i","my","our","have","had","but","not","they","so",
               "very","too","also","got","get","food","place","restaurant"}
).generate(text)

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
st.pyplot(fig); plt.close()
st.caption("**Insight:** 'ambience', 'service', 'taste', 'staff', 'biryani' are the most frequent review themes.")
