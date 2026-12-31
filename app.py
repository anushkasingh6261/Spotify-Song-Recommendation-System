import streamlit as st
import pandas as pd
import joblib
import html
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Spotify | Song Recommender",
    page_icon="🎵",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lobster&family=Poppins:wght@400;500;600;700;800&display=swap');

/* Main application background */
.stApp {
    background-color: #171326 !important;
    color: #F7F3FF !important;
    font-family: 'Poppins', sans-serif !important;
}

/* Main and section headings */
h1, h2, h3 {
    font-family: 'Lobster', cursive;
    color: #F7F3FF !important;
    font-weight: 400 !important;
}

/* Normal text */
p, label {
    font-family: 'Poppins', sans-serif !important;
    color: #D5CDE8;
}

/* Dashboard cards */
.stat-card {
    background: linear-gradient(145deg, #302747, #241D38);
    padding: 22px;
    border-radius: 16px;
    text-align: center;
    border: 1px solid #493B65;
    box-shadow: 0 5px 18px rgba(0,0,0,0.2);
}

@import url('https://fonts.googleapis.com/css2?family=Rye&display=swap');

.stat-number {
    color: #F7F3FF !important;
    font-family: 'Rye', cursive !important;
    font-size: 32px;
    font-weight: 400;
    letter-spacing: 1px;
}

.stat-label {
    color: #D5CDE8;
    font-family: 'Poppins', sans-serif;
    font-size: 13px;
}

/* Song recommendation cards */
.song-card {
    background: linear-gradient(145deg, #302747, #241D38);
    padding: 20px;
    margin: 12px 0;
    border-radius: 14px;
    border-left: 4px solid #C4A7FF;
    border-top: 1px solid #493B65;
    border-right: 1px solid #493B65;
    border-bottom: 1px solid #493B65;
}

.song-title {
    color: #F7F3FF;
    font-family: 'Poppins', sans-serif;
    font-size: 17px;
    font-weight: 600;
}

.artist-name {
    color: #BFB3D8;
    font-family: 'Poppins', sans-serif;
    font-size: 13px;
    margin-top: 5px;
}

/* Black buttons with white text */
div.stButton > button {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    border: 2px solid #C4A7FF !important;
    border-radius: 30px !important;
    font-family: 'Poppins', sans-serif !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 12px 20px !important;
    min-height: 48px !important;
    opacity: 1 !important;
    box-shadow: none !important;
}

div.stButton > button p {
    color: #FFFFFF !important;
}

div.stButton > button:hover {
    background-color: #302747 !important;
    color: #FFFFFF !important;
    border-color: #E0D0FF !important;
}

div.stButton > button:focus {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    border-color: #C4A7FF !important;
}

/* Input field */
.stTextInput input {
    background-color: #28213D !important;
    color: #F7F3FF !important;
    border: 1px solid #594A78 !important;
    border-radius: 10px !important;
    font-family: 'Poppins', sans-serif !important;
}

.stTextInput input:focus {
    border-color: #C4A7FF !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #211A32 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #C4A7FF !important;
}

/* Sidebar text */
section[data-testid="stSidebar"] p {
    color: #D5CDE8 !important;
}

/* Divider */
hr {
    border-color: #493B65 !important;
}

/* Success and warning messages */
.stAlert {
    border-radius: 12px;
    font-family: 'Poppins', sans-serif;
}

</style>
""")


# ---------------- LOAD DATA ----------------

@st.cache_resource
def load_data():
    songs = joblib.load("songs_data.pkl")
    tfidf_matrix = joblib.load("tfidf_matrix.pkl")

    return songs, tfidf_matrix


df, tfidf_matrix = load_data()


# ---------------- DATA VALIDATION ----------------

if len(df) != tfidf_matrix.shape[0]:
    st.error("The songs dataset and TF-IDF matrix do not match.")
    st.stop()



# ---------------- MAIN HEADING ----------------

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lobster&family=Poppins:wght@400;500&display=swap');

.music-header {
    padding: 30px 0 25px 0;
}

.music-title {
    font-family: 'Forte', sans-serif;
    font-size: clamp(38px, 5vw, 55px);
    font-weight: 400;
    color: #FFD6E7;
    line-height: 1.3;
    margin: 0;
}

.music-highlight {
    font-family: 'Forte', sans-serif;
    font-size: clamp(38px, 5vw, 55px);
    font-weight: 400;
    color: #FF8FBC;
    line-height: 1.3;
    margin: 5px 0 15px 0;
}

.music-subtitle {
    font-family: 'Poppins', sans-serif;
    font-size: 15px;
    color: #A7B8AC;
    letter-spacing: 0.4px;
}
</style>

<div class="music-header">
    <h1 class="music-title">Beyond the Playlist.</h1>

    <div class="music-highlight">
        Discover Your Next Hit. ✨
    </div>

    <p class="music-subtitle">
        Your personalised music discovery space.
    </p>
</div>
""")



# ---------------- DASHBOARD STATISTICS ----------------

total_songs = len(df)
total_artists = df["artist"].nunique()

st.html("""
<h2 style="
    font-family: 'Forte', cursive;
    font-size: 30px;
    color: #D8C5F5;
    font-weight: 400;
">
    📊 Music Dashboard
</h2>
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-number">{total_songs:,}</div>
        <div class="stat-label">🎵 Total Songs</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-number">{total_artists:,}</div>
        <div class="stat-label">🎤 Unique Artists</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">5</div>
        <div class="stat-label">🎧 Songs per Search</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")


# ---------------- RECOMMENDATION FUNCTION ----------------

def recommend_songs(song_name, top_n=5):

    matching_songs = df[
        df["song"].astype(str).str.strip().str.casefold()
        == song_name.strip().casefold()
    ]

    if matching_songs.empty:
        return None

    song_index = matching_songs.index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[song_index],
        tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[::-1]

    recommendations = []

    for index in similar_indices:

        if index != song_index:
            recommendations.append(index)

        if len(recommendations) == top_n:
            break

    if not recommendations:
        return pd.DataFrame(columns=["artist", "song"])

    return df.iloc[recommendations][["artist", "song"]]


# ---------------- DISPLAY RECOMMENDATIONS ----------------

def display_recommendations(recommendations):

    if recommendations.empty:
        st.warning("No recommendations available.")
        return

    for _, row in recommendations.iterrows():

        song = html.escape(str(row["song"]))
        artist = html.escape(str(row["artist"]))

        st.markdown(f"""
        <div class="song-card">
            <div class="song-title">🎵 {song}</div>
            <div class="artist-name">🎤 {artist}</div>
        </div>
        """, unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

st.sidebar.title("🎧 About")

st.sidebar.write("""
Welcome to the Spotify Song Recommendation System!

Discover songs based on the lyrics of your favourite tracks.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("🛠 Technologies")

st.sidebar.write("""
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Streamlit
""")

st.sidebar.markdown("---")

st.sidebar.subheader("⚙ How it works")

st.sidebar.write("""
1. Enter a song name.
2. The system analyses its lyrics.
3. TF-IDF and cosine similarity find similar songs.
4. Get your top 5 recommendations.
""")


# ---------------- SONG SEARCH ----------------

st.html("""
<h2 style="
    font-family: 'Dancing Script', cursive;
    font-size: 32px;
    color: #D8C5F5;
    font-weight: 700;
">
    🔍 Find Similar Songs
</h2>
""")

song_name = st.text_input(
    "Enter your favourite song:",
    placeholder="e.g. Dance, Dance"
)

col1, col2 = st.columns(2)

with col1:
    recommend_button = st.button(
        "🎧 Recommend Songs",
        use_container_width=True
    )

with col2:
    surprise_button = st.button(
        "🎲 Surprise Me",
        use_container_width=True
    )


# ---------------- MANUAL RECOMMENDATION ----------------

if recommend_button:

    if not song_name.strip():
        st.warning("Please enter a song name first.")

    else:

        recommendations = recommend_songs(song_name)

        if recommendations is None:
            st.error("Song not found. Please try another song.")

        else:
            st.success(f"Recommendations for: {song_name}")

            st.markdown("### 🎶 You Might Also Like")

            display_recommendations(recommendations)


# ---------------- SURPRISE ME ----------------

if surprise_button:

    random_index = df.sample(n=1).index[0]

    selected_song = df.loc[random_index, "song"]
    selected_artist = df.loc[random_index, "artist"]

    st.success(
        f"🎉 Today's surprise song is: "
        f"{selected_song} by {selected_artist}!"
    )

    st.markdown("### 🎵 Your Surprise Song")

    st.markdown(f"""
    <div class="song-card">
        <div class="song-title">
            🎵 {html.escape(str(selected_song))}
        </div>
        <div class="artist-name">
            🎤 {html.escape(str(selected_artist))}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Use the exact randomly selected row for recommendations
    similarity_scores = cosine_similarity(
        tfidf_matrix[random_index],
        tfidf_matrix
    ).flatten()

    similar_indices = similarity_scores.argsort()[::-1]

    recommendation_indices = [
        index for index in similar_indices
        if index != random_index
    ][:5]

    recommendations = df.iloc[recommendation_indices][
        ["artist", "song"]
    ]

    st.markdown("### 🎶 Songs You Might Like")

    display_recommendations(recommendations)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<p style="
    text-align: center;
    color: #B3B3B3;
    font-size: 14px;
">
    Made with ❤️ using Python and Streamlit
</p>
""", unsafe_allow_html=True)