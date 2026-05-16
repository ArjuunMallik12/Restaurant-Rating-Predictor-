import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from app import load_data

st.set_page_config(page_title="Sentiment", page_icon="😊", layout="wide")
st.title("😊 Sentiment Analyzer")
st.caption("TextBlob polarity + subjectivity — analyze any review instantly")

meta, reviews, merged = load_data()

PURPLE = "#7F77DD"
TEAL   = "#1D9E75"
CORAL  = "#D85A30"
GRAY   = "#888780"

col_left, col_right = st.columns([1, 1])

# ── Live analyzer ─────────────────────────────────────────────────────────────
with col_left:
    st.subheader("Analyze a review")
    review_input = st.text_area(
        "Paste any review text",
        placeholder="e.g. The food was absolutely delicious but the service was disappointingly slow...",
        height=150
    )
    analyze_btn = st.button("Analyze sentiment", use_container_width=True, type="primary")

    if analyze_btn and review_input.strip():
        blob       = TextBlob(review_input)
        polarity   = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        if polarity > 0.1:
            label, color, bg = "Positive", TEAL, "#E1F5EE"
            border = "#5DCAA5"
        elif polarity < -0.1:
            label, color, bg = "Negative", CORAL, "#FAECE7"
            border = "#F0997B"
        else:
            label, color, bg = "Neutral", GRAY, "#F1EFE8"
            border = "#B4B2A9"

        st.markdown(
            f"<div style='padding:1rem;background:{bg};border-radius:10px;"
            f"border:0.5px solid {border};margin-top:0.5rem'>"
            f"<div style='font-size:1.4rem;font-weight:500;color:{color}'>{label}</div>"
            f"<div style='font-size:12px;color:{color};opacity:0.8;margin-top:2px'>"
            f"Polarity: {polarity:.2f} · Subjectivity: {subjectivity:.2f}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

        st.markdown("**Polarity score** (−1 = very negative → +1 = very positive)")
        bar_pct = (polarity + 1) / 2
        st.progress(bar_pct)

        st.markdown("**Subjectivity score** (0 = objective → 1 = very opinionated)")
        st.progress(float(subjectivity))

        # Sentence-level breakdown
        st.markdown("**Sentence-level breakdown**")
        sentences = blob.sentences
        for sent in sentences:
            p = sent.sentiment.polarity
            icon = "🟢" if p > 0.1 else "🔴" if p < -0.1 else "⚪"
            st.caption(f"{icon} `{p:+.2f}` — {str(sent)}")

    elif analyze_btn:
        st.warning("Please enter some review text first.")

# ── Dataset overview ──────────────────────────────────────────────────────────
with col_right:
    st.subheader("Dataset sentiment overview")

    @st.cache_data
    def get_dataset_sentiment():
        sample = reviews["Review"].dropna().sample(min(2000, len(reviews)), random_state=42)
        pols = sample.apply(lambda x: TextBlob(str(x)).sentiment.polarity)
        subs = sample.apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)
        return pols, subs

    with st.spinner("Computing sentiment for 2,000 reviews (cached after first run)..."):
        polarities, subjectivities = get_dataset_sentiment()

    pos_pct = (polarities > 0.1).mean() * 100
    neu_pct = ((polarities >= -0.1) & (polarities <= 0.1)).mean() * 100
    neg_pct = (polarities < -0.1).mean() * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Positive reviews", f"{pos_pct:.0f}%")
    m2.metric("Neutral reviews",  f"{neu_pct:.0f}%")
    m3.metric("Negative reviews", f"{neg_pct:.0f}%")

    # Polarity distribution
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(polarities, bins=40, color=PURPLE, edgecolor="none", alpha=0.8)
    ax.axvline(0,   color=GRAY,  lw=1.5, ls="--", label="Neutral")
    ax.axvline(0.1, color=TEAL,  lw=1.2, ls=":",  label="Positive threshold")
    ax.axvline(-0.1,color=CORAL, lw=1.2, ls=":",  label="Negative threshold")
    ax.set_xlabel("Polarity"); ax.set_ylabel("Reviews (sample of 2,000)")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st.pyplot(fig); plt.close()
    st.caption("Distribution of polarity scores across 2,000 sampled reviews")

    st.markdown("---")

    # Polarity vs Rating
    st.markdown("**Avg polarity by star rating**")

    @st.cache_data
    def polarity_by_rating():
        sample = reviews[["Rating_num","Review"]].dropna(subset=["Review","Rating_num"])
        sample = sample[sample["Rating_num"] % 1 == 0].copy()
        sample["polarity"] = sample["Review"].apply(
            lambda x: TextBlob(str(x)).sentiment.polarity)
        return sample.groupby("Rating_num")["polarity"].mean()

    with st.spinner("Computing polarity by rating..."):
        pol_rating = polarity_by_rating()

    fig, ax = plt.subplots(figsize=(6, 2.8))
    colors = [CORAL, "#D85A50", GRAY, TEAL, PURPLE]
    ax.bar([f"{int(r)}★" for r in pol_rating.index], pol_rating.values,
           color=colors, edgecolor="none", width=0.6)
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.set_ylabel("Avg polarity"); ax.set_ylim(-0.1, 0.5)
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st.pyplot(fig); plt.close()
    st.caption("Higher star ratings align with higher TextBlob polarity — "
               "this validates polarity as a useful ML feature.")
