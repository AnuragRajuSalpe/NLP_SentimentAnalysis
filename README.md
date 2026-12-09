# 🎬 Movie Review Sentiment Analysis

A Streamlit web app that classifies movie reviews as **Positive** or **Negative**. Upload a labeled CSV (for example the IMDB 50K reviews dataset), train a model once, and then analyze any review you type in, with a confidence score.

**Pipeline:** Text cleaning → CountVectorizer (bag of words) → Logistic Regression

---

## Features

- **Upload your own dataset** from the sidebar (CSV with `review` and `sentiment` columns).
- **One-time training with caching.** The model is trained once per dataset and test-split setting. Re-running the app with the same file is instant.
- **Live prediction.** Type or paste a review and get the sentiment, a confidence score, and the cleaned text the model actually saw.
- **Model performance tab.** Test accuracy, train/test sample counts, vocabulary size, a classification report, and a confusion matrix.
- **Dataset preview tab.** The first 20 usable rows and the total row count.
- **Adjustable test split** from 10% to 40% (default 20%).

---

## Project Structure

```
.
├── sentimentAnalysis.py   # The Streamlit app
├── IMDB Dataset.csv       # Your dataset (uploaded through the app, can live anywhere)
└── README.md
```

---

## Requirements

- Python 3.9 or newer (developed and run on Python 3.13)
- Packages: `streamlit`, `pandas`, `numpy`, `matplotlib`, `nltk`, `scikit-learn`

Install everything with:

```bash
pip install streamlit pandas numpy matplotlib nltk scikit-learn
```

NLTK's English stopword list is downloaded automatically the first time you run the app. No other NLTK data (such as `punkt`) is needed.

---

## Run the App

From the folder containing the script:

```bash
streamlit run sentimentAnalysis.py
```

Streamlit opens the app in your browser (usually at `http://localhost:8501`).

1. In the sidebar, upload your CSV file.
2. Optionally adjust the **Test Set Size** slider.
3. Wait for the first training run to finish (a spinner is shown).
4. Use the tabs to analyze reviews, check model performance, or preview the data.

---

## Dataset Format

The CSV must contain these two columns:

| Column      | Description                                  |
|-------------|----------------------------------------------|
| `review`    | The review text (HTML tags are allowed)      |
| `sentiment` | The label: `positive` or `negative`          |

Rows with missing values in either column are dropped. Any label other than `positive` is treated as Negative (0), and the app shows a warning if it doesn't find both `positive` and `negative` labels.

---

## How It Works

### 1. Text preprocessing

Each review goes through these steps:

1. Convert to lowercase.
2. Remove HTML tags such as `<br />` (replaced with a space so neighboring words don't get glued together).
3. Remove numbers, punctuation, emojis, and any other non-letter characters.
4. Split on whitespace and remove English stopwords (`the`, `is`, `and`, ...).

The stopword list is loaded once as a Python `set` for fast lookups, and the regular expressions are compiled once up front. This keeps preprocessing fast on 50,000 reviews.

### 2. Feature extraction

`CountVectorizer(min_df=2)` turns each cleaned review into word counts. Words that appear in fewer than 2 training reviews (mostly typos and rare tokens) are ignored, which keeps the vocabulary smaller and training faster.

### 3. Training

- Labels are encoded as `positive → 1` and `negative → 0`.
- The data is split into train and test sets **before** the vectorizer is fitted, so no information from the test set leaks into the vocabulary. The split is stratified and uses `random_state=42`.
- The classifier is `LogisticRegression(solver="liblinear", max_iter=1000)`.

### 4. Prediction

A new review is cleaned the same way, converted with the already-fitted vectorizer, and passed to the model. The confidence score is the model's predicted probability for the class it chose.

---

## Typical Results

On the IMDB 50K dataset this kind of model usually reaches about **88–90% test accuracy**. The exact figure depends on the test-split size and the random split, and the app shows the real number on the **Model Performance** tab.

---

## Notes and Limitations

- **Caching is in memory only.** The trained model is cached while the Streamlit server is running. If you restart the server, the first upload trains again. The cache is keyed by the file contents and the test-split value, so changing either one triggers a retrain.
- **Bag-of-words ignores word order.** Negation ("not good"), sarcasm, and mixed reviews can be misclassified.
- **English only.** The stopword list and training data assume English text.
- **Binary classification only.** There is no neutral class.
- Reviews with no usable words after cleaning (for example, only numbers or emojis) produce an empty model input, and the prediction is not meaningful. The expander on the Predict tab shows when this happens.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `CSV must contain 'review' and 'sentiment' columns` | Rename your columns to exactly `review` and `sentiment`. |
| NLTK stopwords download fails | Check your internet connection, or run `python -c "import nltk; nltk.download('stopwords')"` once manually. |
| First run takes a while | Training on 50,000 reviews takes some time on slower machines. After that, results come from the cache. |
| `use_container_width` or `width` argument errors | Your Streamlit version differs from the one the code was written for. Update with `pip install --upgrade streamlit`, or remove the argument from the `st.dataframe(...)` calls. |

---

## Possible Improvements

- Try `TfidfVectorizer` or add bigrams with `ngram_range=(1, 2)` to capture phrases like "not good".
- Save the trained model and vectorizer with `joblib` so restarts don't retrain.
- Compare other classifiers such as Naive Bayes or a linear SVM.
