import pickle
import streamlit as st
import requests
import pandas as pd
import gdown
import os

OMDB_API_KEY = "712e1ea9"

st.set_page_config(
    page_title="Bollywood Picks — AI Recommendation",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── UI & CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@400;500&display=swap');

        /* Global Theme */
        html, body, [class*="css"], .stApp {
            background-color: #0a0a0f !important;
            color: #f0f0f0 !important;
            font-family: 'DM Sans', sans-serif !important;
        }

        #MainMenu, footer, header { visibility: hidden !important; }
        .block-container { padding-top: 2rem !important; }

        /* Typography */
        .title {
            font-family: 'Bebas Neue', sans-serif;
            font-size: clamp(3rem, 5vw, 4.5rem);
            letter-spacing: 4px;
            color: #f0f0f0;
            text-align: center;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            text-align: center;
            color: #888;
            font-size: 0.95rem;
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 3.5rem;
        }

        /* FIX: Selectbox Text Collapse & Dropdown Colors */
        div[data-testid="stSelectbox"] label {
            color: #888 !important;
            font-size: 0.85rem !important;
            letter-spacing: 1.5px !important;
            text-transform: uppercase !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #1a1a24 !important;
            border: 1px solid #2e2e3e !important;
            border-radius: 8px !important;
            color: #f0f0f0 !important;
        }
        /* The text that appears when selected */
        div[data-baseweb="select"] > div span {
            color: #f0f0f0 !important;
        }
        /* The text you type while searching */
        input[aria-autocomplete="list"] {
            color: #f0f0f0 !important;
            background-color: transparent !important;
            -webkit-text-fill-color: #f0f0f0 !important;
        }
        /* The dropdown menu background and items */
        div[data-baseweb="popover"] ul {
            background-color: #1a1a24 !important;
            border: 1px solid #2e2e3e !important;
            border-radius: 8px !important;
        }
        div[data-baseweb="popover"] li {
            color: #f0f0f0 !important;
        }
        div[data-baseweb="popover"] li:hover,
        div[data-baseweb="popover"] li[aria-selected="true"] {
            background-color: #2e2e3e !important;
            color: #e50914 !important;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #e50914, #b00610) !important;
            color: white !important;
            font-family: 'Bebas Neue', sans-serif !important;
            font-size: 1.3rem !important;
            letter-spacing: 3px !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.6rem 2.5rem !important;
            width: 100% !important;
            transition: all 0.2s ease !important;
            margin-top: 15px !important;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, #ff1a24, #e50914) !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 20px rgba(229, 9, 20, 0.4) !important;
            color: white !important;
        }

        /* Movie Cards */
        .movie-card {
            background: #13131d;
            border: 1px solid #1e1e2e;
            border-radius: 12px;
            overflow: hidden;
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.2s ease;
            height: 100%;
        }
        .movie-card:hover {
            transform: translateY(-6px);
            box-shadow: 0 12px 32px rgba(229, 9, 20, 0.25);
            border-color: #e50914;
        }
        .movie-poster {
            width: 100%;
            aspect-ratio: 2/3;
            object-fit: cover;
            display: block;
        }
        .movie-poster-placeholder {
            width: 100%;
            aspect-ratio: 2/3;
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.5rem;
        }
        .movie-info {
            padding: 1rem;
        }
        .movie-title {
            font-family: 'DM Sans', sans-serif;
            font-weight: 500;
            font-size: 1rem;
            color: #f0f0f0;
            line-height: 1.3;
            text-align: center;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .divider {
            border: none;
            border-top: 1px solid #1e1e2e;
            margin: 3rem 0;
        }
    </style>
""", unsafe_allow_html=True)


# ─── LOGIC & HELPERS ──────────────────────────────────────────────────────────

def fetch_poster(title: str):
    try:
        url = f"http://www.omdbapi.com/?t={requests.utils.quote(title)}&apikey={OMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        data = response.json()
        poster = data.get("Poster")
        if poster and poster != "N/A":
            return poster
    except Exception:
        pass
    return None

def recommend(movie: str, df: pd.DataFrame, sim):
    movie_index = df[df['title'] == movie].index[0]
    distances = sim[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:7]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:
        title = df.iloc[i[0]].title
        recommended_movies.append(title)
        recommended_posters.append(fetch_poster(title))

    return recommended_movies, recommended_posters

# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def download_models():
    files = {
        "bollywood_movie_dict.pkl": "146P7FIiIGMS9N3xNdNypXyV37Kx92DTI",
        "bollywood_similarity.pkl": "1ozsx2lvS1LPEY1r2DVgz-AdPk7o0Lr3g"
    }
    for filename, file_id in files.items():
        if not os.path.exists(filename):
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, filename, quiet=False)

@st.cache_resource
def load_data():
    download_models()  # Triggers Google Drive download if files are missing
    
    df_dict = pickle.load(open("bollywood_movie_dict.pkl", "rb"))
    sim     = pickle.load(open("bollywood_similarity.pkl",  "rb"))
    
    df = pd.DataFrame(df_dict)
    
    keys = ["title","Title","movie_name","movie_title","Movie_Title","movie","Movie","name","Name","film"]
    col = next((c for c in keys if c in df.columns), None)
    
    if not col:
        raise ValueError(f"No title column found. Got: {list(df.columns)}")
    if col != "title":
        df = df.rename(columns={col: "title"})
        
    return df, sim

try:
    movies, similarity = load_data()
    data_ok = True
except Exception as e:
    data_ok = False
    st.error(f"Error loading models: {e}")
    st.stop()


# ─── MAIN APP UI ──────────────────────────────────────────────────────────────

st.markdown('<div class="title">BOLLYWOOD PICKS</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI · Movie Recommendation System</div>', unsafe_allow_html=True)

# Search UI
col_left, col_center, col_right = st.columns([1, 2, 1])
with col_center:
    selected_movie_name = st.selectbox("Pick a movie you love", movies['title'].values)
    recommend_btn = st.button("FIND SIMILAR MOVIES")

# Results UI
if recommend_btn:
    with st.spinner("Fetching recommendations..."):
        names, posters = recommend(selected_movie_name, movies, similarity)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Row 1 (Movies 1-3)
    row1 = st.columns(3)
    for idx in range(3):
        with row1[idx]:
            safe_title = names[idx].replace('"', '&quot;')
            poster_html = (
                f'<img src="{posters[idx]}" class="movie-poster" alt="{safe_title}" />'
                if posters[idx]
                else '<div class="movie-poster-placeholder">🎬</div>'
            )
            st.markdown(f"""
                <div class="movie-card">
                    {poster_html}
                    <div class="movie-info">
                        <div class="movie-title" title="{safe_title}">{names[idx]}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2 (Movies 4-6)
    row2 = st.columns(3)
    for idx in range(3, 6):
        with row2[idx - 3]:
            safe_title = names[idx].replace('"', '&quot;')
            poster_html = (
                f'<img src="{posters[idx]}" class="movie-poster" alt="{safe_title}" />'
                if posters[idx]
                else '<div class="movie-poster-placeholder">🎬</div>'
            )
            st.markdown(f"""
                <div class="movie-card">
                    {poster_html}
                    <div class="movie-info">
                        <div class="movie-title" title="{safe_title}">{names[idx]}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)