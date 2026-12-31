import pandas as pd
import numpy as np
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

# Download NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("spotify_millsongdata.csv")

# Sample 10000 songs
df = df.sample(n=10000, random_state=42)

# Remove link column
df = df.drop('link', axis=1).reset_index(drop=True)

# Load stopwords
stop_words = set(stopwords.words('english'))

# Text preprocessing
def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", str(text))
    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)

# Apply preprocessing
df['cleaned_text'] = df['text'].apply(preprocess_text)

# TF-IDF Vectorization
tfidf_vectorizer = TfidfVectorizer(max_features=5000)

tfidf_matrix = tfidf_vectorizer.fit_transform(
    df['cleaned_text']
)

# Save files
joblib.dump(df, 'songs_data.pkl')
joblib.dump(tfidf_matrix, 'tfidf_matrix.pkl')

print("Model training completed successfully!")