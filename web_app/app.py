# web_app/app.py
"""Streamlit application entry point (Phase 3).

Multi-page navigation: Upload, Wardrobe, Recommend, Feedback.
Communicates with FastAPI backend via ApiClient (REST). No DL models here.
"""

from pathlib import Path

import streamlit as st

from web_app.api_client import ApiClient, ApiError

API_BASE = "http://127.0.0.1:8000"
CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]


def main() -> None:
    st.set_page_config(
        page_title="Smart Digital Wardrobe",
        page_icon="👗",
        layout="wide",
    )

    st.sidebar.title("👗 Smart Wardrobe")
    page = st.sidebar.radio(
        "Navigate",
        ["Home", "Upload Item", "Wardrobe", "Recommendations", "Feedback"],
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
    st.title("Smart Digital Wardrobe")
    st.write(
        "Upload your clothing items and get personalized outfit recommendations "
        "generated exclusively from your own wardrobe."
    )
    try:
        health = client.health()
        st.success(f"Backend: {health.get('status', 'ok')}")
        items = client.list_items()
        counts = {cat: 0 for cat in CATEGORIES}
        for it in items:
            cat = it.get("category")
            if cat in counts:
                counts[cat] += 1
        cols = st.columns(len(CATEGORIES))
        for col, cat in zip(cols, CATEGORIES):
            col.metric(cat, counts[cat])
        st.metric("Total items", len(items))
        if len(items) < 5:
            st.info("Upload at least 5 items (across multiple categories) to get useful recommendations.")
    except ApiError as exc:
        st.error(f"Backend not reachable: {exc.message}")
        st.caption(f"Make sure FastAPI is running at {API_BASE} (run scripts/start.ps1).")


def show_upload(client: ApiClient) -> None:
    st.title("Upload Clothing Item")
    uploaded = st.file_uploader("Choose a clothing photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
    col1, col2 = st.columns(2)
    with col1:
        category = st.selectbox("Category", CATEGORIES)
    with col2:
        formality = st.selectbox("Formality tag", ["casual", "formal", "party"])
    season = st.selectbox("Season tag", ["spring", "summer", "autumn", "winter", "all-season"])

    if uploaded is not None:
        st.image(uploaded.getvalue(), caption=uploaded.name, width=260)

    if st.button("Upload", type="primary", disabled=uploaded is None):
        if uploaded is None:
            st.warning("Please select an image first.")
            return
        try:
            result = client.upload_item(
                {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")},
                {"category": category, "formality_tag": formality, "season_tag": season},
            )
            st.success(f"Item added (id={result.get('id')}, category={result.get('category')})")
            st.json(result)
        except ApiError as exc:
            st.error(f"Upload failed: {exc.message}")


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
            st.markdown(f"**#{item['id']} — {item['category']}**")
            img_url = item.get("image_url")
            img_path = item.get("image_path")
            if img_url:
                st.image(f"{API_BASE}{img_url}", width="stretch")
            elif img_path and Path(img_path).exists():
                st.image(img_path, width="stretch")
            else:
                st.caption(f"Image: {img_path}")
            st.caption(
                f"Formality: {item.get('formality_tag') or '-'} | "
                f"Season: {item.get('season_tag') or '-'}"
            )
            new_cat = st.selectbox(
                "Update category",
                CATEGORIES,
                index=CATEGORIES.index(item["category"]) if item.get("category") in CATEGORIES else 0,
                key=f"cat_{item['id']}",
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Save", key=f"save_{item['id']}"):
                    try:
                        client.update_item(item["id"], {"category": new_cat})
                        st.success("Updated")
                        st.rerun()
                    except ApiError as exc:
                        st.error(exc.message)
            with c2:
                if st.button("Delete", key=f"del_{item['id']}"):
                    st.session_state[f"confirm_del_{item['id']}"] = True
            if st.session_state.get(f"confirm_del_{item['id']}"):
                st.warning("Confirm deletion?")
                y, n = st.columns(2)
                with y:
                    if st.button("Yes, delete", key=f"yes_{item['id']}"):
                        try:
                            client.delete_item(item["id"])
                            st.session_state.pop(f"confirm_del_{item['id']}", None)
                            st.rerun()
                        except ApiError as exc:
                            st.error(exc.message)
                with n:
                    if st.button("Cancel", key=f"no_{item['id']}"):
                        st.session_state.pop(f"confirm_del_{item['id']}", None)
                        st.rerun()


def show_recommendations(client: ApiClient) -> None:
    st.title("Outfit Recommendations")
    st.caption("Recommendations are generated exclusively from your own wardrobe.")
    col1, col2 = st.columns(2)
    with col1:
        occasion = st.selectbox("Occasion", ["Casual", "Formal", "Party"])
        city = st.text_input("City (for live weather, optional)", "")
    with col2:
        manual_temp = st.number_input("Manual temperature (°C, optional)", value=None, step=1.0, format="%0.1f")
        manual_weather = st.selectbox("Manual weather condition", ["", "clear", "cloudy", "rain", "snow"])

    if st.button("Generate Recommendations", type="primary"):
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
            for rec in recs:
                with st.expander(f"Outfit #{rec.get('outfit_id')} — score {rec.get('compatibility_score', 0):.2f}"):
                    st.write(rec.get("explanation", ""))
                    for item in rec.get("items", []):
                        st.write(f"- {item.get('category')}: item #{item.get('item_id')}")
                        img_url = item.get("image_url")
                        if img_url:
                            st.image(f"{API_BASE}{img_url}", width=140)
                        elif item.get("image_path") and Path(item["image_path"]).exists():
                            st.image(item["image_path"], width=140)
        except ApiError as exc:
            st.error(f"Recommendations failed: {exc.message}")


def show_feedback(client: ApiClient) -> None:
    st.title("Feedback")
    outfit_id = st.number_input("Outfit ID", min_value=1, step=1)
    rating = st.slider("Rating (1-5)", 1, 5, 5)
    if st.button("Submit", type="primary"):
        try:
            client.submit_feedback(int(outfit_id), int(rating))
            st.success("Feedback submitted.")
        except ApiError as exc:
            st.error(f"Feedback failed: {exc.message}")


if __name__ == "__main__":
    main()
