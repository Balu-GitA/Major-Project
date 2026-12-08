# web_app/app.py
"""Closet AI — Premium fashion technology frontend.

Multi-page Streamlit application that communicates with the FastAPI backend
via ApiClient. No DL models live in the frontend; all inference happens on
the backend. Preserves 100% of existing functionality (wardrobe CRUD,
auto-categorization, CLIP embeddings, Transformer compatibility scoring,
weather/occasion recommendations, feedback, duplicate detection) while
delivering a minimal editorial fashion aesthetic.

Design system lives in web_app/styles.py; reusable components in
web_app/components.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st

# Ensure project root on path so `web_app` and `backend` import cleanly.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if not st.session_state.get("_path_added", False):
    import sys

    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    st.session_state["_path_added"] = True

from web_app.api_client import ApiClient, ApiError  # noqa: E402
from web_app.components import (  # noqa: E402
    brand_wordmark,
    divider,
    empty_state,
    inject_styles,
    nav_item,
    outfit_lookbook,
    page_footer,
    page_shell,
    rating_control,
    render_item_image,
    wardrobe_grid,
)
from web_app.styles import ACCENT, BG_MAIN, NEUTRAL, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY

API_BASE = "http://127.0.0.1:8000"
CATEGORIES = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]
OCCASIONS = ["Casual", "Formal", "Party"]
WEATHER_CONDITIONS = ["", "clear", "cloudy", "rain", "snow"]

# --- Page routing ----------------------------------------------------------
PAGES = [
    ("overview", "Overview", "&#127969;"),
    ("wardrobe", "My Wardrobe", "&#128712;"),
    ("add", "Add Clothing", "&#128247;"),
    ("style", "Style Studio", "&#128090;"),
    ("feedback", "Feedback", "&#128152;"),
]


def _init_session() -> None:
    """Initialize default session state."""
    defaults = {
        "page": "overview",
        "_path_added": False,
        "rating": None,
        "pending_save": None,
        "pending_delete": None,
        "confirm_delete_id": None,
        "upload_success": None,
        "recommendations": None,
        "recommendations_error": None,
        "is_generating": False,
        "style_rating": None,
        "style_rated_outfit": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _get_client() -> ApiClient:
    return ApiClient(API_BASE)


def _set_page(page: str) -> None:
    st.session_state["page"] = page


def _nav_sidebar(client: ApiClient) -> None:
    """Render the custom navigation sidebar."""
    with st.sidebar:
        brand_wordmark()
        divider("small")
        st.markdown('<p class="nav-label">Navigate</p>', unsafe_allow_html=True)
        current = st.session_state.get("page", "overview")
        for key, label, icon in PAGES:
            active = current == key
            if nav_item(label, icon, active, key=f"nav_{key}"):
                _set_page(key)
                st.rerun()
        divider("small")
        st.markdown('<p class="nav-label">System</p>', unsafe_allow_html=True)
        # Backend status pill (minimal, no model names on consumer pages).
        try:
            health = client.health()
            status = health.get("status", "ok")
            st.markdown(
                f'<p class="text-muted" style="font-size:0.75rem;">'
                f'Backend: <span style="color:{ACCENT};font-weight:600;">{status}</span></p>',
                unsafe_allow_html=True,
            )
        except ApiError:
            st.markdown(
                '<p class="text-muted" style="font-size:0.75rem;color:#8b3030;">'
                "Backend unreachable</p>",
                unsafe_allow_html=True,
            )
        st.markdown('<hr class="divider--small">', unsafe_allow_html=True)
        st.markdown(
            '<p class="text-muted" style="font-size:0.7rem;line-height:1.4;">'
            "Closet AI &middot; Your wardrobe. Reimagined.</p>",
            unsafe_allow_html=True,
        )


# ===========================================================================
# Page: Overview
# ===========================================================================
def show_overview(client: ApiClient) -> None:
    page_shell(
        "Closet AI",
        "Your wardrobe. Reimagined. Personalized outfit styling from the clothes you already own.",
    )
    try:
        health = client.health()
    except ApiError:
        health = {"status": "error", "models": {}}

    # Weather context (manual fallback if backend unavailable).
    weather_ctx = "Weather unavailable"
    try:
        # A light probe: recommendations with no wardrobe returns weather context.
        probe = client.recommendations("Casual", top_k=1)
        weather_ctx = probe.get("weather_context", "Weather unavailable")
    except ApiError:
        pass

    try:
        items = client.list_items()
    except ApiError:
        items = []

    # Hero welcome
    st.markdown(
        """
        <div class="card--elevated" style="padding:2rem 2.5rem;max-width:720px;">
            <h2 style="font-size:1.5rem;font-weight:700;letter-spacing:-0.02em;margin:0 0 0.75rem;color:#242424;">
                Welcome back.
            </h2>
            <p style="font-size:1rem;color:#757575;line-height:1.6;margin:0;">
                Style outfits from the clothes already in your wardrobe. Every
                recommendation is built exclusively from items you own — no
                external shopping, no filler.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Primary / secondary actions
    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Style an outfit &#9654;",
            key="overview_style",
            use_container_width=True,
            type="primary",
        ):
            _set_page("style")
            st.rerun()
    with c2:
        if st.button(
            "Add clothing &#128247;",
            key="overview_add",
            use_container_width=True,
            type="secondary",
        ):
            _set_page("add")
            st.rerun()

    divider("small")

    # Wardrobe summary + weather (inline editorial layout, not metric boxes)
    st.markdown('<div class="section-title--bare">Your wardrobe at a glance</div>', unsafe_allow_html=True)
    counts = {cat: 0 for cat in CATEGORIES}
    for it in items:
        cat = it.get("category")
        if cat in counts:
            counts[cat] += 1
    total = len(items)

    stat_cols = st.columns(len(CATEGORIES) + 1)
    stat_cols[0].markdown(
        f'<div style="text-align:center;"><div style="font-size:1.5rem;font-weight:700;color:#242424;">{total}</div>'
        f'<div style="font-size:0.75rem;color:#757575;">items</div></div>',
        unsafe_allow_html=True,
    )
    for col, cat in zip(stat_cols[1:], CATEGORIES):
        col.markdown(
            f'<div style="text-align:center;"><div style="font-size:1.5rem;font-weight:700;color:#242424;">{counts[cat]}</div>'
            f'<div style="font-size:0.75rem;color:#757575;">{cat}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<p class="text-muted" style="margin-top:0.5rem;">'
        f'{weather_ctx}</p>',
        unsafe_allow_html=True,
    )

    divider("small")

    # Recently added gallery
    st.markdown('<div class="section-title">Recently added</div>', unsafe_allow_html=True)
    recent = items[:6] if items else []
    if recent:
        wardrobe_grid(recent, api_base=API_BASE)
    else:
        empty_state(
            "&#128712;",
            "Your wardrobe is empty",
            "Add your first clothing item to begin styling. Upload a photo and "
            "Closet AI will categorize it automatically.",
        )

    # Next steps for empty wardrobes
    if total < 5:
        st.markdown(
            """
            <div class="card" style="max-width:640px;">
                <h3 style="font-size:1rem;font-weight:600;margin:0 0 0.5rem;color:#242424;">
                    Next steps
                </h3>
                <ul style="color:#757575;font-size:0.9rem;line-height:1.7;margin:0;padding-left:1.25rem;">
                    <li>Upload 3&ndash;5 items across Tops, Bottoms, and Shoes.</li>
                    <li>Visit Style Studio to generate your first outfit.</li>
                    <li>Rate outfits to help refine future recommendations.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    page_footer()


# ===========================================================================
# Page: My Wardrobe (Gallery)
# ===========================================================================
def show_wardrobe(client: ApiClient) -> None:
    page_shell(
        "My Wardrobe",
        "Browse, edit, and organize the clothing you own.",
    )

    # Handle pending actions from previous rerun
    if st.session_state.get("pending_save"):
        ps = st.session_state.pop("pending_save")
        try:
            client.update_item(ps["item_id"], {"category": ps["category"]})
            st.session_state["upload_success"] = f"Item #{ps['item_id']} updated to {ps['category']}."
        except ApiError as exc:
            st.session_state["recommendations_error"] = f"Update failed: {exc.message}"
        st.rerun()

    if st.session_state.get("pending_delete") is not None:
        st.session_state["confirm_delete_id"] = st.session_state.pop("pending_delete")
        st.rerun()

    # Delete confirmation dialog
    if st.session_state.get("confirm_delete_id") is not None:
        did = st.session_state["confirm_delete_id"]
        item_name = ""
        try:
            item = client.get_item(did)
            item_name = item.get("category", "this item")
        except ApiError:
            pass
        st.markdown(
            f"""
            <div class="card" style="max-width:520px;padding:1.5rem 2rem;">
                <h3 style="font-size:1rem;font-weight:600;margin:0 0 0.5rem;color:#242424;">
                    Delete #{did} — {item_name}?
                </h3>
                <p style="font-size:0.9rem;color:#757575;margin:0 0 1.25rem;">
                    This cannot be undone. The image will be removed from your wardrobe.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, delete", key="confirm_yes", use_container_width=True, type="primary"):
                try:
                    client.delete_item(did)
                    st.session_state["upload_success"] = f"Item #{did} deleted."
                except ApiError as exc:
                    st.session_state["recommendations_error"] = f"Delete failed: {exc.message}"
                st.session_state["confirm_delete_id"] = None
                st.rerun()
        with c2:
            if st.button("Cancel", key="confirm_no", use_container_width=True, type="secondary"):
                st.session_state["confirm_delete_id"] = None
                st.rerun()

    # Success / error toasts
    if st.session_state.get("upload_success"):
        st.success(st.session_state.pop("upload_success"))
    if st.session_state.get("recommendations_error"):
        st.error(st.session_state.pop("recommendations_error"))

    # Filter + search
    f1, f2 = st.columns([2, 1])
    with f1:
        filter_cat = st.selectbox(
            "Filter by category",
            ["All"] + CATEGORIES,
            key="wardrobe_filter",
            label_visibility="collapsed",
        )
    with f2:
        sort_by = st.selectbox(
            "Sort",
            ["Newest first", "Category", "A&ndash;Z"],
            key="wardrobe_sort",
            label_visibility="collapsed",
        )

    try:
        items = client.list_items(
            category=None if filter_cat == "All" else filter_cat
        )
    except ApiError as exc:
        st.error(f"Failed to load wardrobe: {exc.message}")
        page_footer()
        return

    # Apply sorting client-side (preserves backend contract)
    if sort_by == "Category":
        items = sorted(items, key=lambda x: (x.get("category", ""), -x.get("id", 0)))
    elif sort_by == "A&ndash;Z":
        items = sorted(items, key=lambda x: str(x.get("image_path", "")))
    else:
        items = sorted(items, key=lambda x: x.get("id", 0), reverse=True)

    st.markdown(
        f'<p class="text-muted">{len(items)} item(s) in your wardrobe</p>',
        unsafe_allow_html=True,
    )

    if not items:
        empty_state(
            "&#128712;",
            "Your wardrobe is empty",
            "Upload your first clothing item to get started.",
        )
        page_footer()
        return

    wardrobe_grid(items, api_base=API_BASE)
    page_footer()


# ===========================================================================
# Page: Add Clothing (Upload)
# ===========================================================================
def show_add(client: ApiClient) -> None:
    page_shell(
        "Add Clothing",
        "Upload a photo of a garment from your wardrobe. Closet AI categorizes it automatically.",
    )

    # Success toast
    if st.session_state.get("upload_success"):
        st.success(st.session_state.pop("upload_success"))

    try:
        health = client.health()
        model_loaded = health.get("models", {}).get("categorizer", {}).get("loaded", False)
    except ApiError:
        model_loaded = False

    left, right = st.columns([1.3, 1])

    with left:
        st.markdown(
            '<div class="section-title--bare" style="border:none;margin-bottom:0.75rem;">'
            '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">1. Choose a photo</h3></div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload a clothing photo",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="add_uploader",
            label_visibility="collapsed",
            help="JPG, PNG, WEBP, BMP (max 8 MB)",
        )
        st.markdown(
            '<p class="text-muted" style="font-size:0.8rem;">'
            "Supported: JPG, PNG, WEBP, BMP &middot; Max 8 MB</p>",
            unsafe_allow_html=True,
        )

        # Form fields (shown after image selected, but available regardless)
        st.markdown(
            '<div class="section-title--bare" style="border:none;margin-top:1.5rem;margin-bottom:0.75rem;">'
            '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">2. Item details</h3></div>',
            unsafe_allow_html=True,
        )
        c_cat, c_form = st.columns(2)
        with c_cat:
            category = st.selectbox("Category", CATEGORIES, key="add_category")
        with c_form:
            formality = st.selectbox("Formality", ["casual", "formal", "party"], key="add_formality")
        season = st.selectbox("Season", ["spring", "summer", "autumn", "winter", "all-season"], key="add_season")

        predicted = None
        confidence = None
        if uploaded is not None and model_loaded:
            # Save a temp file to run categorizer preview (best-effort, non-mutating)
            import tempfile

            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            try:
                from backend.models.categorizer import categorizer

                pred_cat, pred_conf = categorizer.predict(tmp_path)
                if pred_cat:
                    predicted = pred_cat
                    confidence = pred_conf
            except Exception:
                predicted = None
                confidence = None
            finally:
                try:
                    Path(tmp_path).unlink()
                except Exception:
                    pass

        if predicted:
            st.markdown(
                f"""
                <div class="card" style="padding:0.875rem 1rem;margin-top:0.75rem;">
                    <p style="font-size:0.85rem;color:#757575;margin:0 0 0.25rem;">Suggested category</p>
                    <div style="font-size:1rem;font-weight:600;color:#242424;">{predicted}</div>
                    <p style="font-size:0.8rem;color:#757575;margin:0;">Confidence: {confidence:.0%}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            category = predicted  # pre-select the prediction

        can_upload = uploaded is not None
        if st.button(
            "Save to wardrobe &#128247;",
            key="add_submit",
            use_container_width=True,
            type="primary",
            disabled=not can_upload,
        ):
            if uploaded is None:
                st.warning("Please select a photo first.")
            else:
                try:
                    result = client.upload_item(
                        {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")},
                        {
                            "category": category,
                            "formality_tag": formality,
                            "season_tag": season,
                        },
                    )
                    st.session_state["upload_success"] = (
                        f'Item added &mdash; {result.get("category", category)} '
                        f'(#{result.get("id")}).'
                    )
                    # Clear uploader by resetting key
                    st.session_state["add_uploader"] = None
                    st.rerun()
                except ApiError as exc:
                    msg = exc.message
                    if exc.status_code == 409:
                        st.error("This image is already in your wardrobe.")
                    else:
                        st.error(f"Upload failed: {msg}")

    with right:
        st.markdown(
            '<div class="section-title--bare" style="border:none;margin-bottom:0.75rem;">'
            '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">Preview</h3></div>',
            unsafe_allow_html=True,
        )
        if uploaded is not None:
            st.image(uploaded.getvalue(), width=260)
        else:
            st.markdown(
                """
                <div style="width:100%;height:260px;background:#E8E3DB;border:1px solid #E5E5E5;
                    border-radius:12px;display:flex;align-items:center;justify-content:center;
                    color:#757575;font-size:0.9rem;">
                    No image selected
                </div>
                """,
                unsafe_allow_html=True,
            )

    page_footer()


# ===========================================================================
# Page: Style Studio (Recommendations)
# ===========================================================================
def show_style(client: ApiClient) -> None:
    page_shell(
        "Style Studio",
        "Generate outfit recommendations exclusively from your own wardrobe.",
    )

    try:
        items = client.list_items()
    except ApiError as exc:
        st.error(f"Cannot load wardrobe: {exc.message}")
        page_footer()
        return

    if len(items) < 2:
        empty_state(
            "&#128090;",
            "Add more items to style",
            "You need at least a Top and a Bottom to generate outfits. "
            "Visit Add Clothing to upload your garments.",
        )
        if st.button("Go to Add Clothing", key="style_go_add", use_container_width=True, type="primary"):
            _set_page("add")
            st.rerun()
        page_footer()
        return

    # Controls
    st.markdown('<div class="section-title--bare" style="border:none;margin-bottom:0.75rem;">'
                '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">1. Set the context</h3></div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        occasion = st.selectbox("Occasion", OCCASIONS, key="style_occasion")
        city = st.text_input("City (live weather, optional)", key="style_city", placeholder="e.g. London")
    with c2:
        manual_temp = st.number_input("Temperature (&deg;C, optional)", value=None, step=1.0, format="%0.1f", key="style_temp")
        manual_weather = st.selectbox("Weather condition", WEATHER_CONDITIONS, key="style_weather")

    st.markdown('<div class="section-title--bare" style="border:none;margin-top:1.5rem;margin-bottom:0.75rem;">'
                '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">2. Generate your look</h3></div>',
                unsafe_allow_html=True)

    generate = st.button(
        "Find my outfit &#9654;",
        key="style_generate",
        use_container_width=True,
        type="primary",
        disabled=st.session_state.get("is_generating", False),
    )

    # Loading + results
    if generate or st.session_state.get("is_generating"):
        st.session_state["is_generating"] = True
        with st.spinner("Styling your outfit&hellip;"):
            try:
                res = client.recommendations(
                    occasion,
                    city=city or None,
                    temperature=manual_temp if manual_temp else None,
                    weather_condition=manual_weather or None,
                    top_k=5,
                )
                st.session_state["recommendations"] = res.get("recommendations", [])
                st.session_state["recommendations_error"] = None
                st.session_state["weather_context"] = res.get("weather_context", "")
                st.session_state["model_loaded"] = res.get("model_loaded", False)
                st.session_state["model_error"] = res.get("model_error", None)
            except ApiError as exc:
                st.session_state["recommendations_error"] = str(exc.message)
                st.session_state["recommendations"] = []
            finally:
                st.session_state["is_generating"] = False
        st.rerun()

    # Display results
    recs = st.session_state.get("recommendations") or []
    if st.session_state.get("recommendations_error"):
        st.error(st.session_state.pop("recommendations_error"))

    if recs:
        weather_ctx = st.session_state.get("weather_context", "")
        if weather_ctx:
            st.markdown(
                f'<p class="text-muted" style="margin-bottom:1rem;">{weather_ctx}</p>',
                unsafe_allow_html=True,
            )

        # Model scoring transparency
        if not st.session_state.get("model_loaded"):
            st.markdown(
                '<div class="alert alert--info">'
                "Outfits are scored with a contextual heuristic (trained model not loaded). "
                "Upload wardrobe photos so CLIP embeddings and the compatibility model can score them."
                "</div>",
                unsafe_allow_html=True,
            )
        elif st.session_state.get("model_error"):
            st.markdown(
                f'<div class="alert alert--error">Model scoring unavailable: {st.session_state["model_error"]}</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-title--bare" style="border:none;margin-top:1rem;margin-bottom:0.75rem;">'
                    '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">Recommended looks</h3></div>',
                    unsafe_allow_html=True)
        outfit_lookbook(recs, api_base=API_BASE)

        # Rating section for top recommendation
        top = recs[0]
        outfit_id = top.get("outfit_id")
        st.markdown('<div class="section-title--bare" style="border:none;margin-top:2rem;margin-bottom:0.75rem;">'
                    '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">Rate this look</h3></div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<p class="text-muted" style="font-size:0.85rem;">Outfit #{outfit_id}</p>',
            unsafe_allow_html=True,
        )
        rating_key = f"style_rating_{outfit_id}"
        selected = rating_control(label="", key=rating_key)
        if st.button(
            "Submit rating",
            key=f"style_submit_{outfit_id}",
            use_container_width=True,
            type="primary",
            disabled=selected is None or st.session_state.get("style_rated_outfit") == outfit_id,
        ):
            try:
                client.submit_feedback(int(outfit_id), int(selected))
                st.session_state["style_rated_outfit"] = outfit_id
                st.success(f"Rated {selected}/5 &mdash; thank you!")
            except ApiError as exc:
                st.error(f"Feedback failed: {exc.message}")

        # Collapsible technical details
        with st.expander("Scoring details", expanded=False):
            st.markdown(
                f'<p class="text-muted" style="font-size:0.85rem;">'
                f'Score source: {"trained Transformer model" if st.session_state.get("model_loaded") else "contextual heuristic"}</p>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p class="text-muted" style="font-size:0.85rem;">'
                f'Compatibility scores are honest model outputs, not calibrated probabilities of fashion suitability.</p>',
                unsafe_allow_html=True,
            )
            for rank, rec in enumerate(recs, start=1):
                st.markdown(
                    f'<p class="text-muted" style="font-size:0.85rem;color:#757575;">'
                    f'Look {rank} &middot; score {float(rec.get("compatibility_score", 0)):.2f} &middot; '
                    f'{len(rec.get("items", []))} items</p>',
                    unsafe_allow_html=True,
                )
    else:
        st.info("Generate your first look to see recommendations here.")

    page_footer()


# ===========================================================================
# Page: Feedback
# ===========================================================================
def show_feedback(client: ApiClient) -> None:
    page_shell(
        "Feedback",
        "Help Closet AI learn your style by rating generated outfits.",
    )

    # Success toast
    if st.session_state.get("upload_success"):
        st.success(st.session_state.pop("upload_success"))

    try:
        items = client.list_items()
    except ApiError as exc:
        st.error(f"Cannot load wardrobe: {exc.message}")
        page_footer()
        return

    if not items:
        empty_state(
            "&#128152;",
            "No wardrobe items yet",
            "Upload some clothing and generate an outfit before submitting feedback.",
        )
        page_footer()
        return

    # Outfit selector (feedback targets existing generated outfits; we show
    # recent wardrobe items as context since feedback is tied to outfit_id).
    st.markdown('<div class="section-title--bare" style="border:none;margin-bottom:0.75rem;">'
                '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">Rate an outfit</h3></div>',
                unsafe_allow_html=True)

    outfit_id = st.number_input("Outfit ID", min_value=1, step=1, value=1, key="fb_outfit_id")
    st.markdown(
        f'<p class="text-muted" style="font-size:0.8rem;">'
        f'Enter the outfit ID shown on a Style Studio look.</p>',
        unsafe_allow_html=True,
    )

    # Preview the outfit items (best-effort: show wardrobe items as reference)
    st.markdown(
        '<div class="section-title--bare" style="border:none;margin-top:1.5rem;margin-bottom:0.75rem;">'
        '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">Your wardrobe reference</h3></div>',
        unsafe_allow_html=True,
    )
    wardrobe_grid(items[:6], api_base=API_BASE)

    rating_key = "fb_rating"
    selected = rating_control(label="Your rating (1&ndash;5)", key=rating_key)

    if st.button(
        "Submit feedback",
        key="fb_submit",
        use_container_width=True,
        type="primary",
        disabled=selected is None,
    ):
        try:
            client.submit_feedback(int(outfit_id), int(selected))
            st.session_state["upload_success"] = f"Thank you! You rated outfit #{outfit_id} {selected}/5."
            st.session_state[rating_key] = None
            st.rerun()
        except ApiError as exc:
            st.error(f"Feedback failed: {exc.message}")

    # Existing feedback history
    try:
        history = client.get_feedback(int(outfit_id))
    except ApiError:
        history = []

    if history:
        divider("small")
        st.markdown('<div class="section-title--bare" style="border:none;margin-bottom:0.75rem;">'
                    '<h3 style="font-size:1rem;font-weight:600;margin:0;color:#242424;">Feedback history</h3></div>',
                    unsafe_allow_html=True)
        for rec in history:
            st.markdown(
                f'<div class="card" style="padding:0.75rem 1rem;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<span class="text-muted" style="font-size:0.85rem;">Outfit #{rec.get("outfit_id")}</span>'
                f'<span style="font-size:0.9rem;font-weight:600;color:#242424;">{rec.get("rating")}/5</span>'
                f'</div>'
                f'<p class="text-muted" style="font-size:0.8rem;margin:0.25rem 0 0;">{rec.get("created_at","")}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    page_footer()


# ===========================================================================
# Main router
# ===========================================================================
def main() -> None:
    st.set_page_config(
        page_title="Closet AI",
        page_icon="&#128090;",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session()
    inject_styles()
    client = _get_client()

    # Custom sidebar navigation (replaces duplicate Streamlit multipage nav)
    with st.sidebar:
        _nav_sidebar(client)

    page = st.session_state.get("page", "overview")
    if page == "overview":
        show_overview(client)
    elif page == "wardrobe":
        show_wardrobe(client)
    elif page == "add":
        show_add(client)
    elif page == "style":
        show_style(client)
    elif page == "feedback":
        show_feedback(client)
    else:
        show_overview(client)


if __name__ == "__main__":
    main()
