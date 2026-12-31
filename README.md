# 🎵 Spotify Song Recommendation System

### Beyond the Playlist. Discover Your Next Hit. ✨

A Machine Learning-based music recommendation system that helps users discover songs similar to their favourite tracks by analysing song lyrics.

<p align="center">
  <a href="https://spotify-song-recommendation-system-pz3hdmpdpq8kfzhauair8z.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?style=for-the-badge" alt="Machine Learning"/>
</p>

## 🌐 Live Demo

Try the deployed application:

🎧 **[Spotify Song Recommendation System – Live App](https://spotify-song-recommendation-system-pz3hdmpdpq8kfzhauair8z.streamlit.app/)**

Explore music recommendations and discover your next favourite song!

## 🖥️ Application Preview

### 🏠 Homepage & Music Dashboard

![Homepage](images/homepage.png)

### 🔍 Song Search

![Song Search](images/song-search.png)

### 🎵 Song Recommendations

![Recommendations](images/recommendations.png)

## 📌 Project Overview

The Spotify Song Recommendation System is a content-based music recommendation application that suggests songs based on the lyrical similarity of tracks.

It uses Natural Language Processing (NLP) techniques and Machine Learning to analyse song lyrics and identify similar songs.

The system uses **TF-IDF Vectorization** to convert lyrics into numerical feature representations and **Cosine Similarity** to find songs with similar lyrical content.

An interactive web application is developed using Streamlit to provide a simple and engaging music discovery experience.

## ✨ Features

- 🎵 **Song Recommendations:** Enter your favourite song title and receive five similar song recommendations.
- 🎲 **Surprise Me:** Discover a randomly selected song along with five similar recommendations.
- 📊 **Music Dashboard:** Displays total songs, unique artists and songs recommended per search.
- 🎧 **Interactive Interface:** User-friendly Streamlit application with a customised visual theme.
- 🤖 **Content-Based Filtering:** Recommends songs based on similarity between their lyrics.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| NLTK | Text preprocessing |
| TF-IDF Vectorization | Text feature extraction |
| Cosine Similarity | Similarity calculation |
| Streamlit | Web application |
| Joblib | Saving and loading model files |

## 📊 Dataset

**Spotify Million Song Dataset**

Dataset source: [Kaggle – Spotify Million Song Dataset](https://www.kaggle.com/datasets/notshrirang/spotify-million-song-dataset)

- Original dataset contains 57,650 song records.
- A sample of 10,000 songs was selected for this project.
- Dataset columns include artist, song, link and lyrics.

## ⚙️ Project Workflow

### 1. Data Collection
- Loaded the Spotify Million Song Dataset.
- Selected a sample of 10,000 songs.
- Removed unnecessary columns.

### 2. Text Preprocessing
- Converted lyrics to lowercase.
- Removed non-alphabetic characters.
- Tokenized the lyrics.
- Removed English stopwords.
- Prepared cleaned lyrics for vectorization.

### 3. Feature Extraction
- Applied TF-IDF Vectorization.
- Used `max_features=5000` to extract numerical text features.

### 4. Similarity Calculation
- Applied Cosine Similarity to calculate similarity between song lyrics.
- Identified the most similar songs.

### 5. Recommendation
- Retrieved the top five similar songs.
- Excluded the selected song from its recommendations.

### 6. Web Application
- Built an interactive interface using Streamlit.
- Integrated the saved TF-IDF matrix and processed dataset.
- Added song search and Surprise Me functionality.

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

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
https://github.com/anushkasingh6261/Spotify-Song-Recommendation-System/tree/main
```

### 2. Navigate to the project directory

```bash
cd Spotify-Song-Recommendation-System
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 📦 Saved Model Files

The application uses two saved files:

- **songs_data.pkl:** Contains the processed song dataset.
- **tfidf_matrix.pkl:** Contains the TF-IDF feature matrix used to calculate song similarity.

These files are loaded using Joblib when the Streamlit application starts.

## 🔮 Future Improvements

- Integrate Spotify API for additional song information.
- Add album artwork and song previews.
- Include artist-based and genre-based recommendations.
- Improve recommendations using additional machine learning techniques.

## 👩‍💻 Author

**Anushka Singh**

GitHub: [anushkasingh6261](https://github.com/anushkasingh6261)

---

⭐ If you like this project, don't forget to star the repository!

🎶 *Keep exploring. Keep discovering. Beyond the Playlist.*
