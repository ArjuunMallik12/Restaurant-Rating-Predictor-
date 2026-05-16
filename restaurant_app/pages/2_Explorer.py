import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from app import load_data

st.set_page_config(page_title="Explorer", page_icon="🏪", layout="wide")
st.title("🏪 Restaurant Explorer")
st.caption("Select any restaurant to explore its reviews, ratings and sentiment")

meta, reviews, merged = load_data()

PURPLE = "#7F77DD"
TEAL   = "#1D9E75"
CORAL  = "#D85A30"
AMBER  = "#BA7517"

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    cuisine_filter = st.multiselect(
        "Cuisine type",
        options=sorted(meta["Cuisines"].dropna().str.split(",").explode().str.strip().unique()),
        default=[]
    )
    cost_range = st.slider("Max cost for two (₹)", 150, 2800, 2800, step=50)

# Filter restaurant list
filtered_meta = meta[meta["Cost_num"] <= cost_range]
if cuisine_filter:
    mask = filtered_meta["Cuisines"].apply(
        lambda x: any(c.strip() in str(x) for c in cuisine_filter) if pd.notna(x) else False)
    filtered_meta = filtered_meta[mask]

# ── Restaurant selector ───────────────────────────────────────────────────────
restaurant_names = sorted(filtered_meta["Name"].dropna().unique())
if not restaurant_names:
    st.warning("No restaurants match the current filters.")
    st.stop()

selected = st.selectbox("Choose a restaurant", restaurant_names)
meta_row  = meta[meta["Name"] == selected].iloc[0]
rev_df    = reviews[reviews["Restaurant"] == selected].copy()

# ── Metrics ───────────────────────────────────────────────────────────────────
avg_rating = rev_df["Rating_num"].mean()
total_revs = len(rev_df)
avg_pics   = rev_df["Pictures"].mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg rating",    f"{avg_rating:.2f} ★")
col2.metric("Total reviews", total_revs)
col3.metric("Cost for two",  f"₹{int(meta_row['Cost_num'])}" if pd.notna(meta_row["Cost_num"]) else "N/A")
col4.metric("Avg photos/review", f"{avg_pics:.1f}")

st.markdown("---")

# ── Details row ───────────────────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Restaurant info")
    st.markdown(f"**Cuisines:** {meta_row['Cuisines']}")
    st.markdown(f"**Timings:** {meta_row['Timings'] if pd.notna(meta_row['Timings']) else 'Not listed'}")
    coll = meta_row["Collections"]
    if pd.notna(coll):
        st.markdown("**Collections:**")
        for c in str(coll).split(","):
            st.markdown(f"- {c.strip()}")
    else:
        st.markdown("**Collections:** Not featured")

with col_b:
    st.subheader("Rating breakdown")
    rating_breakdown = rev_df["Rating_num"].dropna()
    rating_counts = rating_breakdown.value_counts().sort_index()
    whole = rating_counts[rating_counts.index % 1 == 0]
    color_map = {1.0: CORAL, 2.0: AMBER, 3.0: "#888780", 4.0: TEAL, 5.0: PURPLE}

    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.bar([f"{int(r)}★" for r in whole.index], whole.values,
           color=[color_map.get(r, "#888780") for r in whole.index],
           edgecolor="none", width=0.6)
    ax.set_ylabel("Reviews")
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st.pyplot(fig); plt.close()

st.markdown("---")

# ── Sentiment analysis ────────────────────────────────────────────────────────
st.subheader("Sentiment analysis")

@st.cache_data
def compute_sentiment(restaurant_name):
    rev = reviews[reviews["Restaurant"] == restaurant_name]["Review"].dropna()
    blobs = [TextBlob(str(r)).sentiment for r in rev]
    polarities = [b.polarity for b in blobs]
    return polarities

polarities = compute_sentiment(selected)
pos = sum(1 for p in polarities if p > 0.1)
neu = sum(1 for p in polarities if -0.1 <= p <= 0.1)
neg = sum(1 for p in polarities if p < -0.1)
total = len(polarities)

col1, col2, col3 = st.columns(3)
col1.metric("Positive reviews", f"{pos} ({pos/total*100:.0f}%)")
col2.metric("Neutral reviews",  f"{neu} ({neu/total*100:.0f}%)")
col3.metric("Negative reviews", f"{neg} ({neg/total*100:.0f}%)")

fig, ax = plt.subplots(figsize=(8, 2.5))
ax.hist(polarities, bins=30, color=PURPLE, edgecolor="none", alpha=0.8)
ax.axvline(0, color=CORAL, lw=1.5, ls="--", label="Neutral (0)")
ax.set_xlabel("Polarity score"); ax.set_ylabel("Reviews")
ax.legend(fontsize=9)
ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
st.pyplot(fig); plt.close()

st.markdown("---")

# ── Review feed ───────────────────────────────────────────────────────────────
st.subheader("Review feed")

col_filter, col_sort = st.columns(2)
with col_filter:
    rating_filter = st.multiselect("Filter by rating", [1,2,3,4,5], default=[1,2,3,4,5])
with col_sort:
    sort_by = st.selectbox("Sort by", ["Newest first", "Oldest first", "Highest rating", "Lowest rating"])

feed = rev_df[rev_df["Rating_num"].isin(rating_filter)].copy()
sort_map = {
    "Newest first":   ("Time", False),
    "Oldest first":   ("Time", True),
    "Highest rating": ("Rating_num", False),
    "Lowest rating":  ("Rating_num", True),
}
scol, sasc = sort_map[sort_by]
feed = feed.sort_values(scol, ascending=sasc)

for _, row in feed.head(20).iterrows():
    rating = int(row["Rating_num"]) if pd.notna(row["Rating_num"]) else "?"
    stars  = "★" * rating + "☆" * (5 - rating) if isinstance(rating, int) else "?"
    polarity = TextBlob(str(row["Review"])).sentiment.polarity if pd.notna(row["Review"]) else 0
    sentiment_label = "Positive" if polarity > 0.1 else "Negative" if polarity < -0.1 else "Neutral"
    sentiment_color = TEAL if polarity > 0.1 else CORAL if polarity < -0.1 else "#888780"

    with st.expander(f"{stars}  |  {row['Reviewer']}  |  {str(row['Time'])[:10]}  |  :{sentiment_label}"):
        st.write(row["Review"] if pd.notna(row["Review"]) else "_No review text_")
        cols = st.columns(3)
        cols[0].caption(f"Polarity: {polarity:.2f}")
        cols[1].caption(f"Photos: {int(row['Pictures'])}")
        cols[2].caption(f"Reviewer info: {row['Metadata']}")
