# web_app/components.py
"""Reusable UI components for Closet AI.

Editorial fashion components built on Streamlit primitives with scoped
custom CSS from web_app/styles.py. No framework branding, no decorative
containers without purpose.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from web_app.styles import CSS, ACCENT, BG_MAIN, NEUTRAL, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY


def inject_styles() -> None:
    """Inject the centralized design system CSS once per session."""
    if "styles_injected" not in st.session_state:
        st.markdown(CSS, unsafe_allow_html=True)
        st.session_state["styles_injected"] = True


def brand_wordmark() -> None:
    """Render the Closet AI wordmark + icon in the sidebar."""
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">&#128090;</div>
            <div>
                <div style="font-size:1.125rem;font-weight:700;letter-spacing:-0.03em;color:#242424;">
                    Closet AI
                </div>
                <span class="brand-tagline">Your wardrobe. Reimagined.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_shell(page_title: str, page_subtitle: str) -> None:
    """Open the app shell + page header.

    Call this at the top of every page render. The shell `</div>` is closed
    by :func:`page_footer`.
    """
    inject_styles()
    st.markdown('<div class="app-shell">', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{page_title}</h1>
            <p class="page-subtitle">{page_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_footer() -> None:
    """Close the app shell div."""
    st.markdown("</div>", unsafe_allow_html=True)


def nav_item(label: str, icon: str, active: bool, key: str) -> bool:
    """Render a single navigation item. Returns True when selected."""
    cls = "nav-item nav-item--active" if active else "nav-item"
    # Streamlit radio controls selection; we render a styled button whose
    # click toggles session state. The active class reflects current state.
    if st.button(
        f"{icon}  {label}",
        key=key,
        use_container_width=True,
        type="primary" if active else "secondary",
    ):
        return True
    # Visual active state via CSS class injected after the button is not
    # possible directly on st.button; instead we rely on type="primary"
    # accent styling which maps to our accent color.
    return False


def alert(kind: str, message: str) -> None:
    """Render an alert box (info | success | error)."""
    kind_map = {
        "info": "alert--info",
        "success": "alert--success",
        "error": "alert--error",
    }
    cls = kind_map.get(kind, "alert--info")
    st.markdown(
        f'<div class="alert {cls}">{message}</div>',
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, desc: str) -> None:
    """Render a centered empty state."""
    st.markdown(
        f"""
        <div class="empty-state">
            <span class="empty-state__icon">{icon}</span>
            <h2 class="empty-state__title">{title}</h2>
            <p class="empty-state__desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def divider(kind: str = "default") -> None:
    """Render a subtle separator."""
    cls = "divider" if kind == "default" else "divider--small"
    st.markdown(f'<hr class="{cls}">', unsafe_allow_html=True)


def render_item_image(item: dict, width: int, api_base: str = "http://127.0.0.1:8000") -> None:
    """Render a wardrobe item image, preferring the local file path for LAN."""
    from pathlib import Path

    img_path = item.get("image_path")
    img_url = item.get("image_url")
    if img_path and Path(img_path).exists():
        st.image(img_path, width=width)
    elif img_url:
        st.image(f"{api_base}{img_url}", width=width)
    else:
        st.caption("Image unavailable")


def wardrobe_grid(items: list[dict], api_base: str = "http://127.0.0.1:8000") -> None:
    """Render the wardrobe as a responsive clothing gallery."""
    if not items:
        return

    cols = st.columns(3)
    for idx, item in enumerate(items):
        col = cols[idx % 3]
        with col:
            with st.container(border=True):
                cat = item.get("category", "Item")
                st.markdown(f"**{cat}**")
                render_item_image(item, width="stretch", api_base=api_base)
                st.caption(f"Item #{item.get('id')}")
                # Edit category inline
                categories = ["Tops", "Bottoms", "Shoes", "Outerwear", "Accessories"]
                current = item.get("category", "Tops")
                idx_cat = categories.index(current) if current in categories else 0
                new_cat = st.selectbox(
                    "Category",
                    categories,
                    index=idx_cat,
                    key=f"cat_{item['id']}",
                    label_visibility="collapsed",
                )
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Save", key=f"save_{item['id']}", use_container_width=True):
                        st.session_state["_pending_save"] = {
                            "item_id": item["id"],
                            "category": new_cat,
                        }
                with c2:
                    if st.button("Delete", key=f"del_{item['id']}", use_container_width=True):
                        st.session_state["_pending_delete"] = item["id"]


def outfit_lookbook(recs: list[dict], api_base: str = "http://127.0.0.1:8000") -> None:
    """Render recommendations as a lookbook-style layout."""
    if not recs:
        return

    for rank, rec in enumerate(recs, start=1):
        score = float(rec.get("compatibility_score", 0))
        with st.container(border=True):
            h1, h2 = st.columns([4, 1])
            with h1:
                st.markdown(f"#### Look {rank}")
                st.caption(rec.get("explanation", ""))
            with h2:
                st.markdown(
                    f'<div style="text-align:right;">'
                    f'<div style="font-size:1.25rem;font-weight:700;color:{ACCENT};">{score:.2f}</div>'
                    f'<div style="font-size:0.75rem;color:#757575;">compatibility</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            items = rec.get("items", [])
            if items:
                item_cols = st.columns(len(items))
                for icol, item in zip(item_cols, items):
                    with icol:
                        st.caption(item.get("category", "").title())
                        render_item_image(item, width=130, api_base=api_base)
                        st.caption(f"#{item.get('item_id')}")


def rating_control(label: str = "How did this outfit work for you?", key: str = "rating") -> Optional[int]:
    """Accessible 1-5 star rating control. Returns selected value or None."""
    st.markdown(f'<p class="text-muted">{label}</p>', unsafe_allow_html=True)
    cols = st.columns(5)
    selected = None
    for i in range(1, 6):
        with cols[i - 1]:
            star = "★" if (st.session_state.get(key) or 0) >= i else "☆"
            if st.button(star, key=f"{key}_{i}", use_container_width=True):
                selected = i
    if selected is not None:
        st.session_state[key] = selected
    return st.session_state.get(key)
