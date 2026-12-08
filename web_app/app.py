# web_app/app.py
"""Streamlit application entry point (Phase 3).

Multi-page navigation: Upload, Wardrobe, Recommend, Feedback.
Communicates with FastAPI backend via ApiClient (REST). No DL models here.
"""

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from web_app.api_client import ApiClient, ApiError

API_BASE = "http://127.0.0.1:8000"
CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]


def _inject_minimal_styles() -> None:
    """Apply a clean, minimal-color editorial theme across the Streamlit UI."""
    st.markdown(
        """
        <style>
        /* Hide placeholder multipage nav; navigation uses the sidebar radio */
        [data-testid="stSidebarNav"] { display: none; }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1160px;
        }

        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }

        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin: 0;
        }

        .pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            background-color: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .pill-ok {
            background-color: #ECFDF5;
            color: #065F46;
            border-color: #A7F3D0;
        }

        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Smart Digital Wardrobe",
        page_icon="👗",
        layout="wide",
    )
    _inject_minimal_styles()

    st.sidebar.markdown("### 👗 Smart Wardrobe")
    st.sidebar.caption("Minimalist Outfit Assistant")
    page = st.sidebar.radio(
        "Navigate",
        ["Home", "Upload Item", "Wardrobe", "Recommendations", "Feedback"],
        label_visibility="collapsed",
    )

    client = ApiClient(API_BASE)

    if page == "Home":
        show_home(client)
    elif page == "Upload Item":
        show_upload(client)
    elif page == "Wardrobe":
        show_wardrobe(client)
    elif page == "Recommendations":
        show_recommendations(client)
    elif page == "Feedback":
        show_feedback(client)


def show_home(client: ApiClient) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Smart Digital Wardrobe</div>
            <p class="hero-subtitle">
                Personalized outfit recommendations generated exclusively from your own wardrobe.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        health = client.health()
        models = health.get("models", {})
        status_text = health.get("status", "ok")
        st.markdown(
            f'<span class="pill pill-ok">Backend: {status_text}</span>'
            f'<span class="pill">Categorizer: {models.get("categorizer", {}).get("backbone", "resnet18")}</span>'
            f'<span class="pill">Embedder: {models.get("embedder", {}).get("model_name", "ViT-B/32")}</span>'
            f'<span class="pill">Compatibility: Transformer</span>',
            unsafe_allow_html=True,
        )
        st.write("")
        items = client.list_items()
        counts = {cat: 0 for cat in CATEGORIES}
        for it in items:
            cat = it.get("category")
            if cat in counts:
                counts[cat] += 1
        cols = st.columns(len(CATEGORIES) + 1)
        cols[0].metric("Total Items", len(items))
        for col, cat in zip(cols[1:], CATEGORIES):
            col.metric(cat, counts[cat])
        if len(items) < 5:
            st.info("Upload at least 5 items (across multiple categories) to get useful recommendations.")
    except ApiError as exc:
        st.error(f"Backend not reachable: {exc.message}")
        st.caption(f"Make sure FastAPI is running at {API_BASE} (run scripts/start.ps1).")


def show_upload(client: ApiClient) -> None:
    st.title("Upload Clothing Item")
    st.caption("Add a garment photo from your wardrobe. Category, color, and CLIP embedding are processed automatically.")
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            uploaded = st.file_uploader("Choose a clothing photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
            c1, c2 = st.columns(2)
            with c1:
                category = st.selectbox("Category", CATEGORIES)
            with c2:
                formality = st.selectbox("Formality tag", ["casual", "formal", "party"])
            season = st.selectbox("Season tag", ["spring", "summer", "autumn", "winter", "all-season"])
            submit = st.button("Upload Item", type="primary", disabled=uploaded is None, use_container_width=True)
    with right:
        with st.container(border=True):
            st.caption("Preview")
            if uploaded is not None:
                st.image(uploaded.getvalue(), caption=uploaded.name, width=280)
            else:
                st.info("Select an image on the left to preview it here.")

    if submit:
        if uploaded is None:
            st.warning("Please select an image first.")
            return
        try:
            result = client.upload_item(
                {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")},
                {"category": category, "formality_tag": formality, "season_tag": season},
            )
            st.success(f"Item added (id={result.get('id')}, category={result.get('category')})")
            with st.expander("Item Details", expanded=False):
                st.json(result)
        except ApiError as exc:
            st.error(f"Upload failed: {exc.message}")


def _render_item_image(item: dict, width) -> None:
    """Prefer local file path so Streamlit streams images to LAN/mobile browsers too."""
    img_path = item.get("image_path")
    img_url = item.get("image_url")
    if img_path and Path(img_path).exists():
        st.image(img_path, width=width)
    elif img_url:
        st.image(f"{API_BASE}{img_url}", width=width)
    else:
        st.caption(f"Image: {img_path}")


def show_wardrobe(client: ApiClient) -> None:
    st.title("Your Wardrobe")
    filter_cat = st.selectbox("Filter by category", ["All"] + CATEGORIES)
    try:
        items = client.list_items(category=None if filter_cat == "All" else filter_cat)
    except ApiError as exc:
        st.error(f"Failed to load wardrobe: {exc.message}")
        return

    if not items:
        st.info("Your wardrobe is empty. Upload some items first.")
        return

    st.caption(f"{len(items)} item(s)")
    cols = st.columns(3)
    for idx, item in enumerate(items):
        col = cols[idx % 3]
        with col:
            with st.container(border=True):
                st.markdown(f"**#{item['id']} — {item['category']}**")
                _render_item_image(item, width="stretch")
                st.markdown(
                    f'<span class="pill">{item.get("formality_tag") or "-"}</span>'
                    f'<span class="pill">{item.get("season_tag") or "-"}</span>',
                    unsafe_allow_html=True,
                )
                new_cat = st.selectbox(
                    "Category",
                    CATEGORIES,
                    index=CATEGORIES.index(item["category"]) if item.get("category") in CATEGORIES else 0,
                    key=f"cat_{item['id']}",
                )
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Save", key=f"save_{item['id']}", use_container_width=True):
                        try:
                            client.update_item(item["id"], {"category": new_cat})
                            st.success("Updated")
                            st.rerun()
                        except ApiError as exc:
                            st.error(exc.message)
                with c2:
                    if st.button("Delete", key=f"del_{item['id']}", use_container_width=True):
                        st.session_state[f"confirm_del_{item['id']}"] = True
                if st.session_state.get(f"confirm_del_{item['id']}"):
                    st.warning("Confirm deletion?")
                    y, n = st.columns(2)
                    with y:
                        if st.button("Yes", key=f"yes_{item['id']}", use_container_width=True):
                            try:
                                client.delete_item(item["id"])
                                st.session_state.pop(f"confirm_del_{item['id']}", None)
                                st.rerun()
                            except ApiError as exc:
                                st.error(exc.message)
                    with n:
                        if st.button("Cancel", key=f"no_{item['id']}", use_container_width=True):
                            st.session_state.pop(f"confirm_del_{item['id']}", None)
                            st.rerun()


def show_recommendations(client: ApiClient) -> None:
    st.title("Outfit Recommendations")
    st.caption("Recommendations are generated exclusively from your own wardrobe.")
    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            occasion = st.selectbox("Occasion", ["Casual", "Formal", "Party"])
            city = st.text_input("City (for live weather, optional)", "")
        with col2:
            manual_temp = st.number_input("Manual temperature (°C, optional)", value=None, step=1.0, format="%0.1f")
            manual_weather = st.selectbox("Manual weather condition", ["", "clear", "cloudy", "rain", "snow"])
        generate = st.button("Generate Recommendations", type="primary", use_container_width=True)

    if generate:
        try:
            res = client.recommendations(
                occasion,
                city=city or None,
                temperature=manual_temp,
                weather_condition=manual_weather or None,
                top_k=5,
            )
            st.info(f"Weather context: {res.get('weather_context', 'not available')}")
            recs = res.get("recommendations", [])
            if not recs:
                st.info("No recommendations available yet. Add more wardrobe items or complete Phase 7.")
                return
            for rank, rec in enumerate(recs, start=1):
                score = float(rec.get("compatibility_score", 0))
                with st.container(border=True):
                    h1, h2 = st.columns([3, 1])
                    with h1:
                        st.markdown(f"#### Outfit #{rec.get('outfit_id')} (Rank {rank})")
                        st.caption(rec.get("explanation", ""))
                    with h2:
                        st.metric("Compatibility", f"{score:.2f}")
                    outfit_items = rec.get("items", [])
                    if outfit_items:
                        item_cols = st.columns(len(outfit_items))
                        for icol, item in zip(item_cols, outfit_items):
                            with icol:
                                st.caption(f"**{item.get('category')}** · #{item.get('item_id')}")
                                _render_item_image(item, width=150)
        except ApiError as exc:
            st.error(f"Recommendations failed: {exc.message}")


def show_feedback(client: ApiClient) -> None:
    st.title("Feedback")
    st.caption("Rate a generated outfit to record your satisfaction.")
    with st.container(border=True):
        outfit_id = st.number_input("Outfit ID", min_value=1, step=1)
        rating = st.slider("Rating (1–5)", 1, 5, 5)
        if st.button("Submit Feedback", type="primary"):
            try:
                client.submit_feedback(int(outfit_id), int(rating))
                st.success("Feedback submitted.")
            except ApiError as exc:
                st.error(f"Feedback failed: {exc.message}")


if __name__ == "__main__":
    main()
