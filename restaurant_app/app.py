import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Hyderabad Restaurant Analytics",
    page_icon="🍽️",
    layout="wide",
)

@st.cache_data
def load_data():
    meta    = pd.read_csv(r"C:\Users\yadav\OneDrive\Desktop\EDA Zomato\Data\Restaurant names and Metadata.csv")
    reviews = pd.read_csv(r"C:\Users\yadav\OneDrive\Desktop\EDA Zomato\Data\Restaurant reviews.csv")

    reviews["Rating_num"] = pd.to_numeric(reviews["Rating"], errors="coerce")
    meta["Cost_num"]      = pd.to_numeric(meta["Cost"].str.replace(",", ""), errors="coerce")

    reviews["review_len"]       = reviews["Review"].fillna("").apply(len)
    reviews["reviewer_reviews"] = reviews["Metadata"].str.extract(r"(\d+)\s+Review").astype(float)
    reviews["reviewer_followers"]= reviews["Metadata"].str.extract(r"(\d+)\s+Follower").astype(float)
    reviews["Time"]             = pd.to_datetime(reviews["Time"])

    meta["cuisine_count"]   = meta["Cuisines"].str.split(",").apply(
        lambda x: len(x) if isinstance(x, list) else 0)
    meta["collection_count"]= meta["Collections"].apply(
        lambda x: len(str(x).split(",")) if pd.notna(x) else 0)
    meta["in_collection"]   = meta["Collections"].notna()

    merged = reviews.merge(meta, left_on="Restaurant", right_on="Name", how="left")
    return meta, reviews, merged


meta, reviews, merged = load_data()

st.title("🍽️ Hyderabad Restaurant Analytics")
st.caption("Zomato · Gachibowli area · 105 restaurants · 10,000 reviews")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Restaurants",   105)
col2.metric("Total reviews", "10,000")
col3.metric("Avg rating",    f"{reviews['Rating_num'].mean():.2f} ★")
col4.metric("Avg cost for two", f"₹{int(meta['Cost_num'].mean())}")

st.markdown("---")
st.markdown("""
| Page | What it shows |
|---|---|
| 📊 **EDA** | 7 charts — cuisines, ratings, cost, trends, heatmap, wordcloud |
| 🏪 **Explorer** | Browse any restaurant — reviews, ratings, sentiment breakdown |
| 🤖 **Predictor** | ML model predicts 1–5 star rating from review text + features |
| 😊 **Sentiment** | TextBlob polarity + subjectivity on any review |
""")
