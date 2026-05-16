# 🍽️ Restaurant Rating Predictor

> End-to-end ML project — EDA, NLP feature engineering and Random Forest rating prediction deployed via Streamlit on 10,000 real-world Zomato restaurant reviews.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Overview

This project analyzes **10,000 Zomato reviews** across **105 restaurants** in Gachibowli, Hyderabad.
It covers the full ML pipeline — from raw data exploration to a deployed interactive web app.

| Stage | What was done |
|---|---|
| **EDA** | 7 visualizations — cuisines, ratings, cost, trends, heatmap, wordcloud |
| **NLP** | TextBlob sentiment polarity + TF-IDF bigram vectorization |
| **ML** | Random Forest classifier predicting 1–5 star ratings |
| **Deployment** | Multi-page Streamlit app with live predictor and sentiment analyzer |

---

## 🖥️ App Pages

| Page | Description |
|---|---|
| 🏠 **Home** | Key metrics and dataset overview |
| 📊 **EDA** | Interactive charts — cuisines, cost, ratings, monthly trends |
| 🏪 **Explorer** | Browse any restaurant — reviews, breakdown, sentiment |
| 🤖 **Predictor** | Enter a review → get predicted star rating + confidence |
| 😊 **Sentiment** | Paste any review → instant polarity and subjectivity score |

---

## 🤖 ML Model

- **Algorithm:** Random Forest Classifier (200 trees)
- **Text features:** TF-IDF vectorizer — 5,000 tokens, unigrams + bigrams
- **Tabular features:** cost, cuisine count, collection membership, review length, photo count, sentiment polarity
- **Imbalance handling:** `class_weight='balanced'` — 38% of reviews are 5★
- **Target:** 1–5 star rating (whole stars only, ~9,900 samples)

**Feature importance order (approximate)**
1. TextBlob polarity score
2. TF-IDF review text
3. Review length
4. Cost for two
5. Collection membership

---

## 📂 Project Structure

```
restaurant-rating-predictor/
│
├── app.py                  # Main Streamlit app (all pages + sidebar nav)
│
├── model/
│   └── train_model.py      # Feature engineering + model training script
│
├── data/                   # CSVs go here (not tracked in git)
│   ├── Restaurant_names_and_Metadata.csv
│   └── Restaurant_reviews.csv
│
├── EDA.ipynb               # Exploratory analysis notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/ArjuunMallik12/restaurant-rating-predictor.git
cd restaurant-rating-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
python -m textblob.download_corpora
```

### 3. Add the data files
Download the dataset from [Kaggle](https://www.kaggle.com/datasets/batjoker/zomato-restaurants-hyderabad/code) and place both CSVs inside the `data/` folder:
```
data/Restaurant_names_and_Metadata.csv
data/Restaurant_reviews.csv
```

### 4. Train the model (run once — takes ~2 mins)
```bash
python model/train_model.py
```

### 5. Launch the app
```bash
streamlit run app.py
```

---

## 📊 Key Insights from EDA

- **62.6%** of reviews are 4★ or above — Gachibowli restaurants skew positive
- **Bimodal rating distribution** — people tend to give 1★ or 5★, rarely 3★
- **North Indian** (61 restaurants) and **Chinese** (43) are the most common cuisines
- Restaurants in **Zomato curated collections** rate **0.4★ higher** on average
- **First-time reviewers** rate 0.2★ higher than power users — classic positivity bias
- Pricier restaurants (₹1200+) average **3.97★** vs budget restaurants at **3.31★**

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.9+ |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, WordCloud |
| NLP | TextBlob, Scikit-learn TF-IDF |
| ML | Scikit-learn Random Forest, SciPy sparse matrices |
| App | Streamlit |
| Notebook | Jupyter |

---

## 📁 Dataset

- **Source:** Zomato Restaurant Reviews — Kaggle
- **Coverage:** Gachibowli, Hyderabad
- **Size:** 105 restaurants · 10,000 reviews · 2016–2019
- **Files:** `Restaurant_names_and_Metadata.csv` + `Restaurant_reviews.csv`

> The `data/` folder is in `.gitignore`. Download the dataset from Kaggle and add it locally.

---

## 📬 Contact

Made by **[G Mallikarjuun]**
- GitHub: [@ArjuunMallik12](https://github.com/ArjuunMallik12)
- LinkedIn: [Mallikarjuun Ganganaboina](https://www.linkedin.com/in/mallikarjuun-ganganaboina)




---

*Built as part of an ML portfolio project.*