# ────────────────────────────────────────────────────────────────────────
# 1. Imports & settings
# ────────────────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import umap
import plotly.express as px

# Make the sidebar appear on the left and give a nice title
st.set_page_config(page_title="Film Editing Dashboard",
                    layout="wide",
                    initial_sidebar_state="expanded")

st.title("🎬 Film Editing Analysis Dashboard")
st.markdown(
    """
    Explore the framing dynamics of our film collection.  
    Use the sidebar to filter by **film**, **clip** or **shot length** – the plots will update automatically.
    """
)

# ────────────────────────────────────────────────────────────────────────
# 2. Load & cache the raw data
# ────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_frames(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, dtype=str)          # keep everything as strings for consistency

@st.cache_resource(show_spinner=False)
def load_features(csv_path: str) -> tuple:
    """
    Returns:
        df          – raw frame table (sorted)
        X           – 25‑dim transition matrix
        shot_meta   – DataFrame with one row per shot (film_id, clip_id, shot_n, length, PCA1, PCA2, etc.)
        pca         – fitted PCA object (for reference)
    """
    df = load_frames(csv_path)

    # Sort by the natural ordering inside a shot
    df = (
        df.sort_values(
            by=['collection_id', 'film_id', 'clip_id', 'shot_n', 'frame_n'],
            kind='mergesort'
        )
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # Build the 25‑dim feature matrix
    # ------------------------------------------------------------------
    SIZE_LABELS = ['ECS', 'CS', 'MS', 'FS', 'LS']
    N = len(SIZE_LABELS)

    def vec_to_matrix(vec: np.ndarray) -> np.ndarray:
        return vec.reshape(N, N)

    # Helper to get the index of a frame‑size label
    def idx(label: str) -> int:
        return SIZE_LABELS.index(label)

    # Compute per‑shot counts
    X_list = []
    shot_ids = []               # keeps the mapping to the original frame table
    for _, grp in df.groupby(
        ['collection_id', 'film_id', 'clip_id', 'shot_n'], sort=False
    ):
        sizes = grp['frame_size_c'].values
        mat = np.zeros((N, N), dtype=np.float64)
        for i in range(len(sizes) - 1):
            a, b = idx(sizes[i]), idx(sizes[i + 1])
            mat[a, b] += 1.0
        # Laplace smoothing
        mat += 1.0
        probs = mat / mat.sum(axis=1, keepdims=True)
        X_list.append(probs.ravel())
        shot_ids.append({
            'collection_id': grp['collection_id'].iloc[0],
            'film_id': grp['film_id'].iloc[0],
            'clip_id': grp['clip_id'].iloc[0],
            'shot_n': grp['shot_n'].iloc[0],
            'length_s': len(grp)          # 1 fps → length in seconds
        })

    X = np.vstack(X_list)                     # shape (n_shots, 25)
    shot_meta = pd.DataFrame(shot_ids)

    # ------------------------------------------------------------------
    # 2‑D PCA embedding (quick, enough for the UI)
    # ------------------------------------------------------------------
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(X)

    shot_meta['PC1'] = pca_xy[:, 0]
    shot_meta['PC2'] = pca_xy[:, 1]

    return df, X, shot_meta, pca

# Load once – cached
CSV_PATH = "data/frames.csv"          # <‑‑ change to your file
df_raw, X_all, shot_meta, pca_obj = load_features(CSV_PATH)

# ----------------------------------------------------------------------
# 3. Sidebar – filtering widgets
# ----------------------------------------------------------------------
st.sidebar.header("Filter")
film_options = sorted(shot_meta['film_id'].unique())
film_selected = st.sidebar.multiselect("Film", film_options, default=film_options)

clip_options = sorted(shot_meta['clip_id'].unique())
clip_selected = st.sidebar.multiselect("Clip", clip_options, default=clip_options)

# Shot‑length filter (seconds)
min_len, max_len = int(shot_meta['length_s'].min()), int(shot_meta['length_s'].max())
len_min, len_max = st.sidebar.slider(
    "Shot length (s)",
    min_value=min_len,
    max_value=max_len,
    value=(min_len, max_len),
    step=1
)

# ----------------------------------------------------------------------
# 4. Apply the filters
# ----------------------------------------------------------------------
filtered = shot_meta[
    (shot_meta['film_id'].isin(film_selected)) &
    (shot_meta['clip_id'].isin(clip_selected)) &
    (shot_meta['length_s'] >= len_min) &
    (shot_meta['length_s'] <= len_max)
].copy()

# Keep the corresponding feature rows
X_filtered = X_all[shot_meta.index.isin(filtered.index)]

# ----------------------------------------------------------------------
# 5. Main panel – PCA scatter
# ----------------------------------------------------------------------
st.subheader("PCA of shot‑level transition features")
fig_pca = px.scatter(
    filtered,
    x="PC1",
    y="PC2",
    color="film_id",
    hover_data=[
        "film_id",
        "clip_id",
        "shot_n",
        "length_s",
        "PC1",
        "PC2"
    ],
    title="PCA (colour by film)",
    width=800,
    height=600
)
fig_pca.update_traces(marker=dict(size=8, line=dict(width=0.5, color='DarkSlateGrey')))
st.plotly_chart(fig_pca, use_container_width=True)

# ----------------------------------------------------------------------
# 6. Heat‑map of average transition matrix for the filtered set
# ----------------------------------------------------------------------
st.subheader("Average transition matrix (filtered set)")
# Compute the mean over the filtered shots
if len(X_filtered) > 0:
    mean_vec = X_filtered.mean(axis=0)
    mean_mat = mean_vec.reshape(5,5)
    heat_fig = px.imshow(
        mean_mat,
        text_auto=True,
        labels=dict(x="Next size", y="Current size"),
        title="Mean transition probabilities",
        color_continuous_scale="Blues",
        aspect="auto",
        width=500,
        height=500
    )
    heat_fig.update_xaxes(side="top")   # put X‑axis on top for readability
    st.plotly_chart(heat_fig, use_container_width=True)
else:
    st.info("No shots match the current filters – adjust the sliders / selections.")

# ----------------------------------------------------------------------
# 7. Optional: bar‑plot of a single transition
# ----------------------------------------------------------------------
st.subheader("Single transition probability (filtered set)")
trans_options = [
    f"{c1}->{c2}" for c1 in ['ECS','CS','MS','FS','LS']
    for c2 in ['ECS','CS','MS','FS','LS']
]
trans_selected = st.selectbox("Select transition", trans_options, index=0)

# Find the column index
SIZE_LABELS = ['ECS', 'CS', 'MS', 'FS', 'LS']
src, dst = trans_selected.split("->")
col_idx = SIZE_LABELS.index(src) * len(SIZE_LABELS) + SIZE_LABELS.index(dst)

if len(X_filtered) > 0:
    prob_series = X_filtered[:, col_idx]
    bar_fig = px.bar(
        x=filtered['film_id'],
        y=prob_series,
        color='film_id',
        labels={'x': 'Film', 'y': f'Probability of {trans_selected}'},
        title=f"Distribution of {trans_selected} across films",
        width=800,
        height=400,
        barmode='group',
        text_auto=True
    )
    st.plotly_chart(bar_fig, use_container_width=True)
else:
    st.info("No data to plot – filter again.")

# ----------------------------------------------------------------------
# 8. Footer
# ----------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Built with **Streamlit**, **pandas**, **scikit‑learn**, **UMAP**, and **Plotly**. "
    "Data: your film frames. © 2025"
)