# 🎵 Spotify Song Recommendation System

Discover your next favourite song with a content-based music recommendation system!

## 🌟 Project Overview

The Spotify Song Recommendation System recommends songs similar to a user's favourite track by analysing song lyrics.

It uses **TF-IDF Vectorization** to convert lyrics into numerical features and **Cosine Similarity** to identify songs with similar lyrical content.

## ✨ Features

- Search for a song by its title.
- Get 5 similar song recommendations.
- Surprise Me feature to discover random songs.
- Interactive and user-friendly Streamlit interface.
- Dashboard displaying dataset statistics.

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Streamlit
- Joblib

## 📂 Project Structure

```text
Spotify-Song-Recommendation-System/
│
├── app.py
├── train_model.py
├── requirements.txt
├── songs_data.pkl
├── tfidf_matrix.pkl
└── README.md
```

## ⚙️ How It Works

1. Load and preprocess the song lyrics dataset.
2. Convert lyrics into numerical representations using TF-IDF.
3. Calculate cosine similarity between songs.
4. Identify the most similar songs.
5. Display the top 5 recommendations through Streamlit.

## 🚀 Run Locally

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd Spotify-Song-Recommendation-System
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## 📊 Dataset

Spotify Million Song Dataset sample from Kaggle:

[Spotify Million Song Dataset](https://www.kaggle.com/datasets/notshrirang/spotify-million-song-dataset)

The project uses a sample of 10,000 songs.

## 👩‍💻 Author

Created as a Python and Machine Learning project.

---

⭐ If you like this project, consider giving it a star!