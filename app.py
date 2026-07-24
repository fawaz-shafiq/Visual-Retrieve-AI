import streamlit as st
import faiss
import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
import os
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CoverMatch — Find Books by Cover",
    page_icon="📚",
    layout="wide",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=Inter:wght@300;400;500&display=swap');
  .stApp { background-color: #0F0D0A; color: #E8E0D0; }
  section[data-testid="stSidebar"] { background-color: #1A1610; border-right: 1px solid #2E2820; }
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding: 2rem 3rem; max-width: 1200px; }
  .hero-title { font-family: 'Playfair Display', serif; font-size: 3.2rem; font-weight: 900; color: #E8E0D0; letter-spacing: -0.02em; line-height: 1.1; margin-bottom: 0.2rem; }
  .hero-accent { color: #C9963A; }
  .hero-sub { font-family: 'Inter', sans-serif; font-size: 0.95rem; font-weight: 300; color: #7A6F60; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 2.5rem; }
  .rule { border: none; border-top: 1px solid #2E2820; margin: 1.5rem 0; }
  .result-card { background: #1A1610; border: 1px solid #2E2820; border-radius: 4px; padding: 0.6rem; text-align: center; }
  .score-badge { font-family: 'Inter', sans-serif; font-size: 0.7rem; font-weight: 500; color: #C9963A; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 0.5rem; display: block; }
  .result-label { font-family: 'Inter', sans-serif; font-size: 0.68rem; color: #7A6F60; margin-top: 0.15rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .result-title { font-family: 'Inter', sans-serif; font-size: 0.72rem; color: #C8BFB0; margin-top: 0.3rem; font-weight: 500; }
  .section-eyebrow { font-family: 'Inter', sans-serif; font-size: 0.7rem; letter-spacing: 0.15em; text-transform: uppercase; color: #C9963A; margin-bottom: 0.8rem; }
  .query-frame { border: 2px solid #C9963A; border-radius: 4px; padding: 0.4rem; background: #1A1610; }
  .meta-box { background: #1A1610; border: 1px solid #2E2820; border-radius: 4px; padding: 0.7rem; margin-top: 0.6rem; font-family: 'Inter', sans-serif; font-size: 0.75rem; color: #7A6F60; }
  .meta-box b { color: #C8BFB0; }
  .info-box { background: #1A1610; border-left: 2px solid #C9963A; padding: 0.8rem 1rem; font-family: 'Inter', sans-serif; font-size: 0.82rem; color: #7A6F60; margin-top: 1rem; }
  .tag { display: inline-block; background: #2E2820; color: #C9963A; font-family: 'Inter', sans-serif; font-size: 0.65rem; letter-spacing: 0.1em; text-transform: uppercase; padding: 0.15rem 0.5rem; border-radius: 2px; margin: 0.1rem; }
  .not-found-box { background: #1A1610; border: 1px dashed #C9963A44; border-radius: 4px; padding: 1rem; font-family: 'Inter', sans-serif; font-size: 0.82rem; color: #7A6F60; text-align: center; margin-top: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    return model, processor, device


# ── Load index ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_index():
    embeddings = np.load("embeddings.npy").astype("float32")
    all_paths = open("paths.txt").read().splitlines()
    seen, unique_idx = set(), []
    for i, p in enumerate(all_paths):
        if os.path.basename(p) not in seen:
            seen.add(os.path.basename(p))
            unique_idx.append(i)
    u_emb = embeddings[unique_idx].copy()
    u_paths = [all_paths[i] for i in unique_idx]
    faiss.normalize_L2(u_emb)
    idx = faiss.IndexFlatIP(u_emb.shape[1])
    idx.add(u_emb)
    return idx, u_paths


# ── Load CSV metadata + build lookup ─────────────────────────────────────────
@st.cache_resource
def load_metadata():
    df = pd.read_csv("main_dataset.csv")

    # Build normalized key: "Category/0000001.jpg"
    def norm_key(p):
        p = p.replace("\\", "/")
        parts = p.split("/")
        return f"{parts[-2]}/{parts[-1]}"

    df["_key"] = df["img_paths"].apply(
        lambda p: norm_key(p.replace("dataset/", "book-covers/"))
    )
    lookup = df.set_index("_key").to_dict("index")
    return df, lookup


# ── Category map ─────────────────────────────────────────────────────────────
def get_category_map():
    all_paths = open("paths.txt").read().splitlines()
    cat_map = {}
    for p in all_paths:
        cat = os.path.basename(os.path.dirname(p))
        cat_map.setdefault(cat, []).append(p)
    return dict(sorted(cat_map.items()))


# ── CLIP region detection using text prompts ──────────────────────────────────
REGION_PROMPTS = {
    "Western":  ["a Western book cover", "an English book cover", "a European book cover", "an American book cover"],
    "Japanese": ["a Japanese book cover", "a manga cover", "a Japanese manga", "anime style book cover"],
    "Arabic":   ["an Arabic book cover", "an Islamic book cover", "Arabic calligraphy book", "Middle Eastern book cover"],
    "Korean":   ["a Korean book cover", "a manhwa cover", "Korean style book", "K-drama novel cover"],
    "Chinese":  ["a Chinese book cover", "a traditional Chinese book", "Chinese calligraphy book cover"],
}


@st.cache_resource
def load_text_embeddings(_model, _processor, _device):
    text_embs = {}
    for region, prompts in REGION_PROMPTS.items():
        inputs = _processor(text=prompts, return_tensors="pt",
                            padding=True).to(_device)
        with torch.no_grad():
            result = _model.get_text_features(**inputs)
            emb = result.pooler_output
        text_embs[region] = emb.cpu().numpy().mean(axis=0)
        text_embs[region] /= np.linalg.norm(text_embs[region])
    return text_embs


def detect_region(img_emb, text_embs):
    scores = {}
    for region, temb in text_embs.items():
        scores[region] = float(np.dot(img_emb, temb))
    return max(scores, key=scores.get), scores


def get_embedding(image, model, processor, device):
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        result = model.get_image_features(**inputs)
        emb = result.pooler_output
    arr = emb.cpu().numpy().flatten().astype("float32")
    arr /= np.linalg.norm(arr)
    return arr


def path_to_key(p):
    p = p.replace("\\", "/")
    parts = p.split("/")
    return f"{parts[-2]}/{parts[-1]}"


def search(query_emb, top_k, index, paths, lookup,
           author_filter=None, region_filter=None, text_embs=None, fetch_extra=80):
    q = query_emb.reshape(1, -1).astype("float32").copy()
    faiss.normalize_L2(q)
    scores, indices = index.search(q, min(fetch_extra, index.ntotal))

    results = []
    for j, idx in enumerate(indices[0]):
        path = paths[idx]
        score = float(scores[0][j])
        key = path_to_key(path)
        meta = lookup.get(key, {})

        # Author filter
        if author_filter:
            book_author = str(meta.get("author", "")).strip().lower()
            if author_filter.lower() not in book_author:
                continue

        # Region filter using CLIP text embeddings
        if region_filter and region_filter != "Any" and text_embs:
            # Get embedding for this result image
            if os.path.exists(path):
                try:
                    img = Image.open(path)
                    img_emb = get_embedding(img, model, processor, device)
                    detected, _ = detect_region(img_emb, text_embs)
                    if detected != region_filter:
                        continue
                except:
                    continue

        results.append((path, score, meta))
        if len(results) == top_k:
            break

    return results


# ── Load everything ───────────────────────────────────────────────────────────
model, processor, device = load_model()
index, paths = load_index()
df, lookup = load_metadata()
cat_map = get_category_map()
category_names = list(cat_map.keys())
text_embs = load_text_embeddings(model, processor, device)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-title">Cover<span class="hero-accent">Match</span></div>
<div class="hero-sub">Visual book similarity search · 32 k covers · powered by CLIP</div>
<hr class="rule">
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-eyebrow">Search settings</div>',
                unsafe_allow_html=True)
    top_k = st.slider("Results to show", min_value=3, max_value=12, value=5)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # ── Filter: Author ────────────────────────────────────────────────────────
    st.markdown('<div class="section-eyebrow">Filter by author</div>',
                unsafe_allow_html=True)
    author_filter = st.text_input(
        "Author name (or leave blank)", value="", placeholder="e.g. J.K. Rowling")

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # ── Filter: Region / Culture ──────────────────────────────────────────────
    st.markdown('<div class="section-eyebrow">Filter by cover style / region</div>',
                unsafe_allow_html=True)
    region_options = ["Any"] + list(REGION_PROMPTS.keys())
    region_filter = st.selectbox("Region", options=region_options, index=0)
    if region_filter != "Any":
        st.markdown(
            f'<div class="info-box">CLIP will check each result and only show covers that look like <b>{region_filter}</b> style books.</div>',
            unsafe_allow_html=True
        )

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # ── Browse by category ────────────────────────────────────────────────────
    st.markdown('<div class="section-eyebrow">Browse by category</div>',
                unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-label">{len(category_names)} categories available</div>', unsafe_allow_html=True)

    selected_cat = st.selectbox(
        "Pick a category", options=category_names, index=0)
    cat_images = cat_map[selected_cat]
    max_idx = len(cat_images) - 1
    st.markdown(
        f'<div class="result-label">{len(cat_images)} covers · choose 0 to {max_idx}</div>', unsafe_allow_html=True)

    image_idx = st.number_input(
        "Image number", min_value=0, max_value=max_idx, value=0, step=1)
    preview_path = cat_images[int(image_idx)]
    if os.path.exists(preview_path):
        st.image(Image.open(preview_path), width=140)

    if st.button("🔍  Search this cover", use_container_width=True):
        st.session_state["query_path"] = preview_path
        st.session_state.pop("uploaded_img", None)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    st.markdown('<div class="section-eyebrow">Or try a random cover</div>',
                unsafe_allow_html=True)
    if st.button("🎲  Pick random cover", use_container_width=True):
        st.session_state["query_path"] = paths[np.random.randint(
            0, len(paths))]
        st.session_state.pop("uploaded_img", None)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Upload any book cover — even one not in the dataset — and CoverMatch will find
    visually similar covers using CLIP's semantic understanding of color, layout,
    typography, and genre aesthetic.
    </div>
    """, unsafe_allow_html=True)

# ── Main layout ───────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 2.8], gap="large")

with left_col:
    st.markdown('<div class="section-eyebrow">Upload a cover</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload cover", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded:
        st.session_state["uploaded_img"] = Image.open(uploaded).copy()
        st.session_state.pop("query_path", None)

    query_image = None
    query_source_path = ""
    query_emb = None

    if "uploaded_img" in st.session_state:
        query_image = st.session_state["uploaded_img"]
    elif "query_path" in st.session_state:
        qp = st.session_state["query_path"]
        if os.path.exists(qp):
            query_image = Image.open(qp)
            query_source_path = qp

    if query_image:
        query_emb = get_embedding(query_image, model, processor, device)

        st.markdown(
            '<div class="section-eyebrow" style="margin-top:1.2rem">Your query</div>', unsafe_allow_html=True)
        st.markdown('<div class="query-frame">', unsafe_allow_html=True)
        st.image(query_image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Show metadata for query if it's from dataset
        if query_source_path:
            key = path_to_key(query_source_path)
            meta = lookup.get(key, {})
            if meta:
                st.markdown(f"""
                <div class="meta-box">
                  <b>{meta.get('name', 'Unknown')}</b><br>
                  ✍️ {meta.get('author', 'Unknown')}<br>
                  ⭐ {meta.get('book_depository_stars', '—')} &nbsp;·&nbsp; 💰 {meta.get('currency', '')}{meta.get('price', '—')}
                </div>
                """, unsafe_allow_html=True)

        # Detect region of query
        detected_region, region_scores = detect_region(query_emb, text_embs)
        st.markdown(f"""
        <div class="meta-box" style="margin-top:0.5rem">
          🌍 Detected style: <b>{detected_region}</b><br>
          <span class="result-label">{' · '.join([f"{r}: {s:.2f}" for r, s in sorted(region_scores.items(), key=lambda x: -x[1])])}</span>
        </div>
        """, unsafe_allow_html=True)


with right_col:
    if query_image is None:
        st.markdown("""
        <div style="height:300px;display:flex;align-items:center;justify-content:center;
                    border:1px dashed #2E2820;border-radius:4px;color:#3A342A;
                    font-family:'Playfair Display',serif;font-size:1.1rem;text-align:center;padding:2rem;">
            Upload a cover on the left<br>or browse by category in the sidebar
        </div>
        """, unsafe_allow_html=True)
    else:
        # Active filters display
        active_filters = []
        if author_filter.strip():
            active_filters.append(f"✍️ Author: {author_filter.strip()}")
        if region_filter != "Any":
            active_filters.append(f"🌍 Region: {region_filter}")
        if active_filters:
            tags = " ".join(
                [f'<span class="tag">{f}</span>' for f in active_filters])
            st.markdown(
                f'<div style="margin-bottom:0.8rem">{tags}</div>', unsafe_allow_html=True)

        spinner_msg = "Searching covers…"
        if region_filter != "Any":
            spinner_msg = f"Searching + filtering for {region_filter} style covers… (may take a moment)"

        with st.spinner(spinner_msg):
            results = search(
                query_emb, top_k, index, paths, lookup,
                author_filter=author_filter.strip() if author_filter.strip() else None,
                region_filter=region_filter,
                text_embs=text_embs
            )

        if not results:
            st.markdown("""
            <div class="not-found-box">
                No results matched your filters.<br>
                Try relaxing the author name or switching region to <b>Any</b>.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="section-eyebrow">Similar covers</div>', unsafe_allow_html=True)
            cols = st.columns(min(top_k, 5))
            for i, (path, score, meta) in enumerate(results):
                with cols[i % len(cols)]:
                    if os.path.exists(path):
                        cat = os.path.basename(os.path.dirname(path))
                        st.markdown('<div class="result-card">',
                                    unsafe_allow_html=True)
                        st.image(Image.open(path), use_container_width=True)
                        st.markdown(
                            f'<span class="score-badge">{score:.2f} match</span>', unsafe_allow_html=True)
                        if meta:
                            name = str(meta.get("name", ""))[
                                :28] + ("…" if len(str(meta.get("name", ""))) > 28 else "")
                            author = str(meta.get("author", ""))[
                                :22] + ("…" if len(str(meta.get("author", ""))) > 22 else "")
                            stars = meta.get("book_depository_stars", "")
                            st.markdown(
                                f'<div class="result-title">{name}</div>', unsafe_allow_html=True)
                            st.markdown(
                                f'<div class="result-label">✍️ {author}</div>', unsafe_allow_html=True)
                            st.markdown(
                                f'<div class="result-label">⭐ {stars} &nbsp;📂 {cat}</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<hr class="rule">', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-eyebrow">Match scores</div>', unsafe_allow_html=True)
            score_data = {f"#{i+1}": s for i, (_, s, _m) in enumerate(results)}
            st.bar_chart(score_data, color="#C9963A", height=120)
