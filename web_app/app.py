# web_app/app.py
"""Streamlit application entry point (Phase 3).

Multi-page navigation: Upload, Wardrobe, Recommend, Feedback.
Communicates with FastAPI backend via ApiClient (REST). No DL models here.
"""

import streamlit as st

from web_app.api_client import ApiClient

API_BASE = "http://127.0.0.1:8000"


def main():
    st.set_page_config(
        page_title="Smart Digital Wardrobe",
        page_icon="👗",
        layout="wide",
    )

    st.sidebar.title("👗 Smart Wardrobe")
    page = st.sidebar.radio(
        "Navigate",
        ["Home", "1. Upload Item", "2. Wardrobe", "3. Recommendations", "4. Feedback"],
    )

    client = ApiClient(API_BASE)

    if page == "Home":
        show_home(client)
    elif page == "1. Upload Item":
        show_upload(client)
    elif page == "2. Wardrobe":
        show_wardrobe(client)
    elif page == "3. Recommendations":
        show_recommendations(client)
    elif page == "4. Feedback":
        show_feedback(client)


def show_home(client: ApiClient):
    st.title("Smart Digital Wardrobe")
    st.write("Upload your clothing items and get personalized outfit recommendations from your own wardrobe.")
    try:
        health = client.health()
        st.success(f"Backend: {health.get('status', 'ok')}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Backend not reachable: {exc}")


def show_upload(client: ApiClient):
    st.title("Upload Clothing Item")
    uploaded = st.file_uploader("Choose a clothing photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
    category = st.selectbox("Category (auto-corrected later)", ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"])
    if st.button("Upload") and uploaded is not None:
        try:
            result = client.upload_item(
                {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                {"category": category},
            )
            st.success(f"Item added (id={result.get('id')})")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Upload failed: {exc}")


def show_wardrobe(client: ApiClient):
    st.title("Your Wardrobe")
    try:
        items = client.list_items()
        if not items:
            st.info("Your wardrobe is empty. Upload some items first.")
            return
        for item in items:
            st.write(f"#{item.get('id')} — {item.get('category')} — {item.get('image_path')}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load wardrobe: {exc}")


def show_recommendations(client: ApiClient):
    st.title("Outfit Recommendations")
    occasion = st.selectbox("Occasion", ["Casual", "Formal", "Party"])
    city = st.text_input("City (for live weather)", "")
    if st.button("Generate Recommendations"):
        try:
            res = client.recommendations(occasion, city=city or None, top_k=5)
            recs = res.get("recommendations", [])
            if not recs:
                st.info("No recommendations available yet.")
            for rec in recs:
                st.write(f"Outfit #{rec.get('outfit_id')} — score {rec.get('compatibility_score'):.2f}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Recommendations failed: {exc}")


def show_feedback(client: ApiClient):
    st.title("Feedback")
    outfit_id = st.number_input("Outfit ID", min_value=1, step=1)
    rating = st.slider("Rating (1-5)", 1, 5, 5)
    if st.button("Submit"):
        try:
            client.submit_feedback(int(outfit_id), int(rating))
            st.success("Feedback submitted.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Feedback failed: {exc}")


if __name__ == "__main__":
    main()
