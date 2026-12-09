import re
import hashlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
)

# -----------------------------------------------------------------------------
# Pre-compiled Regex Patterns (Much faster than compiling on every row)
# -----------------------------------------------------------------------------
HTML_TAG_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")


@st.cache_resource(show_spinner=False)
def get_stopwords():
    """Load NLTK English stopwords once and cache them across reruns."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def preprocess_text(text: str, stop_words: set) -> str:
    """
    Fast, clean version of the notebook's preprocess_text function:
    1. Lowercase
    2. Strip HTML tags (replaced with space to avoid merging words like 'methe')
    3. Remove special characters, emojis, and numbers
    4. Tokenize via fast whitespace split and remove English stopwords
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = HTML_TAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = [word for word in text.split() if word not in stop_words]
    return " ".join(tokens)


def predict_sentiment(review_text: str, vectorizer, model, stop_words: set):
    """Preprocess a review, vectorize it, and return sentiment + confidence."""
    cleaned = preprocess_text(review_text, stop_words)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    confidence = float(probabilities[prediction]) * 100.0
    sentiment = "Positive" if prediction == 1 else "Negative"
    return sentiment, confidence, cleaned


@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Cache CSV parsing so reruns don't re-read large files."""
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


@st.cache_resource(show_spinner=False)
def train_sentiment_model(
    file_hash: str,
    reviews: tuple,
    sentiments: tuple,
    test_size: float = 0.2,
):
    """
    Preprocess dataset, vectorize with CountVectorizer, split train/test,
    and train LogisticRegression. Cached by file_hash so it only runs ONCE
    per uploaded dataset.
    """
    stop_words = get_stopwords()

    # Fast batch preprocessing
    cleaned_reviews = [preprocess_text(r, stop_words) for r in reviews]

    # Encode labels: positive -> 1, negative -> 0
    y = np.array([1 if str(s).strip().lower() == "positive" else 0 for s in sentiments])

    # Split BEFORE fitting vectorizer to prevent data leakage
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        cleaned_reviews,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if len(np.unique(y)) == 2 else None,
    )

    # CountVectorizer (min_df=2 cuts rare noise/typos and speeds up training)
    vectorizer = CountVectorizer(min_df=2)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # Logistic Regression with max_iter=1000 & liblinear (fast & converges cleanly)
    model = LogisticRegression(max_iter=1000, solver="liblinear", random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on test split
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100.0
    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        output_dict=True,
    )

    return {
        "vectorizer": vectorizer,
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "vocab_size": len(vectorizer.vocabulary_),
        "train_size": X_train.shape[0],
        "test_size": X_test.shape[0],
    }


# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------
st.title("🎬 Movie Review Sentiment Analysis App")
st.markdown(
    "Upload your labeled reviews CSV (e.g., `IMDB Dataset.csv`), train the "
    "**CountVectorizer + Logistic Regression** model once, and instantly analyze any review."
)

# Sidebar for dataset upload & settings
with st.sidebar:
    st.header("1. Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="Expected columns: 'review' and 'sentiment' (positive / negative).",
    )
    test_split = st.slider(
        "Test Set Size",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        step=0.05,
        help="Percentage of data reserved for evaluating model accuracy.",
    )
    st.divider()
    st.caption("Pipeline: Text Cleaning → CountVectorizer → Logistic Regression")

if uploaded_file is None:
    st.info("👈 Upload your CSV dataset from the sidebar to train the model and start predicting.")
    st.stop()

# Read CSV & compute hash for caching
file_bytes = uploaded_file.getvalue()
file_hash = hashlib.md5(file_bytes).hexdigest() + f"_{test_split}"

try:
    df = load_csv(file_bytes)
except Exception as e:
    st.error(f"Could not read CSV file: {e}")
    st.stop()

# Automatically use 'review' and 'sentiment' columns
review_col = "review"
sentiment_col = "sentiment"

if review_col not in df.columns or sentiment_col not in df.columns:
    st.error("CSV must contain 'review' and 'sentiment' columns.")
    st.stop()

# Drop missing rows in selected columns
df_clean = df[[review_col, sentiment_col]].dropna()

# Validate binary labels
unique_labels = set(df_clean[sentiment_col].astype(str).str.strip().str.lower().unique())
if not {"positive", "negative"}.issubset(unique_labels):
    st.warning(
        f"Expected 'positive' and 'negative' labels in `{sentiment_col}`, "
        f"found: {sorted(unique_labels)}. Non-'positive' values will be treated as Negative (0)."
    )

# Train (or fetch from cache instantaneously)
cache_key = f"{file_hash}_{review_col}_{sentiment_col}"
with st.spinner("Preprocessing dataset and training Logistic Regression model (runs once and caches)..."):
    results = train_sentiment_model(
        cache_key,
        tuple(df_clean[review_col].astype(str).tolist()),
        tuple(df_clean[sentiment_col].astype(str).tolist()),
        test_size=test_split,
    )

stop_words = get_stopwords()

# -----------------------------------------------------------------------------
# Tabs: Predict Review | Model Performance | Dataset Preview
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_data = st.tabs(
    ["✍️ Analyze a Review", "📊 Model Performance", "📄 Dataset Preview"]
)

# --- Tab 1: Live Review Sentiment Prediction ---
with tab_predict:
    st.subheader("Write a Movie🎬 Review for Sentiment Analysis (Positive/Negative)")

    user_review = st.text_area(
        "Enter your review here:",
        key="review_input",
        height=150,
        placeholder="Type or paste a movie review...",
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not user_review.strip():
            st.warning("Please enter a review before clicking Analyze.")
        else:
            sentiment, confidence, cleaned_text = predict_sentiment(
                user_review, results["vectorizer"], results["model"], stop_words
            )

            st.divider()
            res_col1, res_col2 = st.columns(2)
            if sentiment == "Positive":
                res_col1.success(f"### 😊 Predicted Sentiment: **{sentiment}**")
            else:
                res_col1.error(f"### 😞 Predicted Sentiment: **{sentiment}**")

            res_col2.metric(label="Confidence Score", value=f"{confidence:.2f}%")

            with st.expander("View Preprocessed Text (model input)"):
                st.code(cleaned_text if cleaned_text else "(empty after cleaning)", language="text")

# --- Tab 2: Model Accuracy & Diagnostics ---
with tab_metrics:
    st.subheader("Model Evaluation Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{results['accuracy']:.2f}%")
    m2.metric("Training Samples", f"{results['train_size']:,}")
    m3.metric("Test Samples", f"{results['test_size']:,}")
    m4.metric("Vocabulary Size", f"{results['vocab_size']:,}")

    st.divider()
    c_left, c_right = st.columns([1.2, 1])

    with c_left:
        st.markdown("**Classification Report**")
        report_df = pd.DataFrame(results["classification_report"]).transpose()
        st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

    with c_right:
        st.markdown("**Confusion Matrix**")
        cm = results["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.tight_layout()
        st.pyplot(fig)

# --- Tab 3: Dataset Preview ---
with tab_data:
    st.subheader("Uploaded Dataset Preview")
    st.write(f"Total usable rows: **{len(df_clean):,}**")
    st.dataframe(df_clean.head(20), use_container_width=True)