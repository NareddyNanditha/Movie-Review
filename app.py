import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# -------------------------------------------------
# Custom CSS
# -------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #101827 0%, #172554 55%, #312e81 100%);
        color: #f8fafc;
    }
    .main .block-container {
        max-width: 850px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3, p, label, .stMarkdown {
        color: #f8fafc;
    }
    .hero {
        padding: 1.7rem 1.8rem;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 22px;
        background: rgba(255,255,255,.08);
        box-shadow: 0 12px 35px rgba(0,0,0,.18);
        margin-bottom: 1.4rem;
    }
    .hero small {
        color: #c7d2fe;
        letter-spacing: 2px;
        font-weight: 700;
    }
    .hero h1 {
        margin: .35rem 0;
        font-size: 2.25rem;
    }
    .hero p {
        color: #dbeafe;
        margin-bottom: 0;
    }
    .stTextArea textarea {
        background: #f8fafc !important;
        color: #111827 !important;
        border-radius: 14px !important;
        border: 1px solid #c7d2fe !important;
    }
    .stButton > button {
        width: 100%;
        border: 0;
        border-radius: 12px;
        padding: .75rem 1rem;
        color: white;
        font-weight: 700;
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        transition: .2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(37,99,235,.35);
    }
    .result-card {
        padding: 1.3rem 1.5rem;
        border-radius: 18px;
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.18);
        margin-top: 1.2rem;
    }
    .positive { color: #86efac !important; }
    .negative { color: #fda4af !important; }
    .muted { color: #cbd5e1 !important; font-size: .92rem; }
    div[data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #8b5cf6, #38bdf8);
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load NLTK resources
# -------------------------------------------------
@st.cache_resource
def load_nltk_resources():
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4"
    }
    for resource_path, package_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)

    return set(stopwords.words("english")), WordNetLemmatizer()


# -------------------------------------------------
# Load the trained model and fitted BoW vectorizer
# -------------------------------------------------
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load("Movie_review_file.pkl")

    required_keys = {"model", "bow", "le"}
    if not isinstance(artifacts, dict) or not required_keys.issubset(artifacts):
        raise ValueError(
            "The pickle must contain a dictionary with: model, bow, and le."
        )

    return artifacts["model"], artifacts["bow"], artifacts["le"]


# -------------------------------------------------
# Text preprocessing
# IMPORTANT: This follows the preprocessing used
# when the supplied model was trained.
# -------------------------------------------------
def preprocess_review(text, stop_words, lemmatizer):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)


# -------------------------------------------------
# App interface
# -------------------------------------------------
st.markdown("""
<div class="hero">
    <small>AI • NLP • MACHINE LEARNING</small>
    <h1>🎬 Movie Review Analyzer</h1>
    <p>Enter a movie review and discover whether its sentiment is positive or negative.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### ✍️ Enter your movie review")
review = st.text_area(
    "Movie review",
    placeholder="Example: The movie was amazing. The acting and story were excellent!",
    height=170,
    label_visibility="collapsed"
)

analyze = st.button("Analyze Sentiment 🚀")

if analyze:
    if not review.strip():
        st.warning("Please enter a movie review before clicking Analyze.")
    else:
        try:
            with st.spinner("Analyzing your review..."):
                model, bow, label_encoder = load_artifacts()
                stop_words, lemmatizer = load_nltk_resources()

                cleaned_review = preprocess_review(
                    review, stop_words, lemmatizer
                )

                # Feature engineering: use the already-fitted
                # CountVectorizer. Never fit it again on user input.
                review_vector = bow.transform([cleaned_review])

                prediction_encoded = model.predict(review_vector)
                prediction = label_encoder.inverse_transform(
                    prediction_encoded.astype(int)
                )[0]

                probabilities = model.predict_proba(review_vector)[0]
                classes = label_encoder.inverse_transform(
                    model.classes_.astype(int)
                )
                confidence = float(max(probabilities)) * 100

            sentiment = str(prediction).lower()
            if sentiment == "positive":
                st.markdown(f"""
                <div class="result-card">
                    <h2 class="positive">😊 Positive Review</h2>
                    <p>Your review expresses a positive sentiment.</p>
                    <h3>Confidence: {confidence:.2f}%</h3>
                </div>
                """, unsafe_allow_html=True)
            elif sentiment == "negative":
                st.markdown(f"""
                <div class="result-card">
                    <h2 class="negative">😞 Negative Review</h2>
                    <p>Your review expresses a negative sentiment.</p>
                    <h3>Confidence: {confidence:.2f}%</h3>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success(f"Predicted sentiment: {prediction}")

            with st.expander("See prediction details"):
                st.write("**Cleaned review:**", cleaned_review)
                st.write("**Model prediction:**", prediction)
                for class_name, probability in zip(classes, probabilities):
                    st.write(f"{class_name.title()}: {probability * 100:.2f}%")

        except FileNotFoundError:
            st.error(
                "Model file not found. Place Movie_review_file.pkl "
                "in the same folder as app.py."
            )
        except LookupError:
            st.error(
                "NLTK language data could not be downloaded. "
                "Check your internet connection and restart the app."
            )
        except Exception as error:
            st.error(f"Something went wrong: {error}")

st.markdown("""
<hr>
<p class="muted" style="text-align:center;">
Built with Python • Scikit-learn • NLTK • Streamlit
</p>
""", unsafe_allow_html=True)
