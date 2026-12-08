# web_app/styles.py
"""Centralized design system for Closet AI.

Editorial fashion aesthetic: minimal neutral palette, clean typography,
clothing photography as the primary visual focus. Approximately 80% neutral
surfaces, 15% typography, 5% accent color.
"""

# --- Design tokens ---------------------------------------------------------
# Color palette
BG_MAIN = "#FAF9F6"        # Main application background
SURFACE = "#FFFFFF"        # Cards, surfaces, modals
TEXT_PRIMARY = "#242424"   # Headings, primary labels
TEXT_SECONDARY = "#757575" # Captions, helper text
ACCENT = "#78866B"         # Primary actions, active states
NEUTRAL = "#E8E3DB"        # Subtle backgrounds, dividers
BORDER = "#E5E5E5"         # Borders, input outlines

# --- Centralized CSS -------------------------------------------------------
CSS = f"""
<style>
/* ========================================================================
   1. Base reset & page shell
   ======================================================================== */
html, body, [data-testid="stAppViewContainer"] {{
    background-color: {BG_MAIN} !important;
    color: {TEXT_PRIMARY} !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter,
                 Roboto, "Helvetica Neue", Arial, sans-serif !important;
}}

[data-testid="stAppViewContainer"] {{
    padding: 0 !important;
    background-color: {BG_MAIN} !important;
}}

[data-testid="stHeader"] {{
    background-color: {BG_MAIN} !important;
    height: 0rem !important;
}}

[data-testid="stToolbar"] {{
    visibility: hidden !important;
    height: 0 !important;
}}

[data-testid="stDecoration"] {{
    display: none !important;
}}

[data-testid="stStatusWidget"] {{
    display: none !important;
}}

/* Hide Streamlit "Made with Streamlit" footer */
footer {{ visibility: hidden !important; }}
#MainMenu {{ visibility: hidden !important; }}

/* ========================================================================
   2. Layout shell
   ======================================================================== */
.app-shell {{
    max-width: 1180px;
    margin: 0 auto;
    padding: 2.5rem 1.5rem 4rem;
    background-color: {BG_MAIN};
    min-height: 100vh;
}}

.page {{
    display: flex;
    flex-direction: column;
    gap: 2.5rem;
}}

.page-header {{
    margin-bottom: 0.25rem;
}}

.page-title {{
    font-size: 1.75rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {TEXT_PRIMARY};
    margin: 0 0 0.5rem 0;
}}

.page-subtitle {{
    font-size: 0.95rem;
    color: {TEXT_SECONDARY};
    margin: 0;
    line-height: 1.5;
}}

.section {{
    margin-bottom: 2rem;
}}

.section-title {{
    font-size: 1.125rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: {TEXT_PRIMARY};
    margin: 0 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {BORDER};
}}

.section-title--bare {{
    border: none;
    padding-bottom: 0;
}}

/* ========================================================================
   3. Typography
   ======================================================================== */
h1, h2, h3, h4, .page-title, .section-title {{
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {TEXT_PRIMARY};
}}

p, .text-body {{
    font-size: 0.95rem;
    color: {TEXT_PRIMARY};
    line-height: 1.6;
    margin: 0 0 1rem 0;
}}

.text-muted, caption, .caption {{
    font-size: 0.875rem;
    color: {TEXT_SECONDARY};
    line-height: 1.5;
}}

.lead {{
    font-size: 1.05rem;
    line-height: 1.6;
    color: {TEXT_PRIMARY};
}}

/* ========================================================================
   4. Brand wordmark (sidebar)
   ======================================================================== */
.brand {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 1.5rem 1rem 1rem;
    font-size: 1.125rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: {TEXT_PRIMARY};
}}

.brand-icon {{
    width: 32px;
    height: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.35rem;
}}

.brand-tagline {{
    font-size: 0.75rem;
    color: {TEXT_SECONDARY};
    font-weight: 400;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    margin-top: 0.15rem;
    display: block;
}}

.nav-divider {{
    height: 1px;
    background: {NEUTRAL};
    margin: 1rem 0;
    border: none;
}}

/* ========================================================================
   5. Sidebar navigation
   ======================================================================== */
[data-testid="stSidebar"] {{
    background-color: {SURFACE} !important;
    border-right: 1px solid {BORDER} !important;
    width: 260px !important;
}}

[data-testid="stSidebarNav"] {{
    display: none !important;
}}

.nav-section {{
    padding: 0 1rem;
}}

.nav-label {{
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {TEXT_SECONDARY};
    font-weight: 600;
    margin: 1.5rem 0 0.75rem;
    display: block;
}}

.nav-item {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    border-radius: 10px;
    color: {TEXT_SECONDARY};
    text-decoration: none;
    font-size: 0.925rem;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
    border: 1px solid transparent;
    margin-bottom: 0.25rem;
}}

.nav-item:hover {{
    background-color: {NEUTRAL};
    color: {TEXT_PRIMARY};
}}

.nav-item--active {{
    background-color: {ACCENT};
    color: {SURFACE};
    border-color: {ACCENT};
}}

.nav-item__icon {{
    font-size: 1.1rem;
    width: 1.1rem;
    text-align: center;
}}

/* ========================================================================
   6. Buttons
   ======================================================================== */
.btn-primary {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    padding: 0.875rem 1.5rem;
    border-radius: 10px;
    border: 1px solid {ACCENT};
    background-color: {ACCENT};
    color: {SURFACE};
    font-size: 0.925rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    text-decoration: none;
    width: 100%;
}}

.btn-primary:hover {{
    filter: brightness(0.92);
}}

.btn-secondary {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    padding: 0.875rem 1.5rem;
    border-radius: 10px;
    border: 1px solid {BORDER};
    background-color: {SURFACE};
    color: {TEXT_PRIMARY};
    font-size: 0.925rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    text-decoration: none;
    width: 100%;
}}

.btn-secondary:hover {{
    border-color: {TEXT_PRIMARY};
    background-color: {NEUTRAL};
}}

.btn-icon {{
    padding: 0.6rem;
    border-radius: 8px;
    border: 1px solid {BORDER};
    background-color: {SURFACE};
    color: {TEXT_PRIMARY};
    cursor: pointer;
    font-size: 0.95rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}}

.btn-icon:hover {{
    border-color: {ACCENT};
    background-color: {NEUTRAL};
}}

/* ========================================================================
   7. Inputs & selects
   ======================================================================== */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input {{
    background-color: {SURFACE} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    color: {TEXT_PRIMARY} !important;
    font-size: 0.925rem !important;
    padding: 0.75rem 1rem !important;
}}

.stSelectbox > div > div:focus-within,
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {{
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 3px rgba(120, 134, 107, 0.12) !important;
}}

.stSlider > div[data-baseweb="slider"] > div {{
    color: {ACCENT} !important;
}}

/* File uploader */
.stFileUploader > section {{
    border: 2px dashed {BORDER} !important;
    border-radius: 14px !important;
    background-color: {SURFACE} !important;
    padding: 2.5rem 1.5rem !important;
    text-align: center !important;
}}

.stFileUploader > section:hover {{
    border-color: {ACCENT} !important;
    background-color: {NEUTRAL} !important;
}}

.stFileUploader > section > div {{
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    gap: 0.75rem !important;
}}

/* ========================================================================
   8. Cards & surfaces
   ======================================================================== */
.card {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
}}

.card--elevated {{
    border: 1px solid {BORDER};
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}}

.surface {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.5rem;
}}

/* ========================================================================
   9. Dividers
   ======================================================================== */
.divider {{
    height: 1px;
    background: {NEUTRAL};
    border: none;
    margin: 1.5rem 0;
}}

.divider--small {{
    margin: 0.75rem 0;
}}

/* ========================================================================
   10. Status & alerts
   ======================================================================== */
.alert {{
    padding: 1rem 1.25rem;
    border-radius: 10px;
    margin-bottom: 1rem;
    font-size: 0.925rem;
    line-height: 1.5;
}}

.alert--info {{
    background-color: {NEUTRAL};
    color: {TEXT_PRIMARY};
    border-left: 3px solid {ACCENT};
}}

.alert--success {{
    background-color: rgba(120, 134, 107, 0.08);
    color: {TEXT_PRIMARY};
    border-left: 3px solid {ACCENT};
}}

.alert--error {{
    background-color: rgba(136, 48, 48, 0.08);
    color: #8b3030;
    border-left: 3px solid #8b3030;
}}

/* ========================================================================
   11. Empty states
   ======================================================================== */
.empty-state {{
    text-align: center;
    padding: 4rem 1.5rem;
}}

.empty-state__icon {{
    font-size: 3rem;
    margin-bottom: 1rem;
    display: block;
}}

.empty-state__title {{
    font-size: 1.25rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    margin: 0 0 0.5rem 0;
}}

.empty-state__desc {{
    font-size: 0.95rem;
    color: {TEXT_SECONDARY};
    margin: 0 0 1.5rem 0;
    line-height: 1.6;
}}

/* ========================================================================
   12. Wardrobe gallery
   ======================================================================== */
.wardrobe-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 1.25rem;
}}

.wardrobe-item {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    height: 320px;
}}

.wardrobe-item__image {{
    width: 100%;
    height: 200px;
    object-fit: contain;
    background-color: {NEUTRAL};
    display: block;
}}

.wardrobe-item__body {{
    padding: 0.875rem;
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
}}

.wardrobe-item__label {{
    font-size: 0.9rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    display: block;
}}

.wardrobe-item__meta {{
    font-size: 0.8rem;
    color: {TEXT_SECONDARY};
    display: block;
    margin-bottom: 0.5rem;
}}

/* ========================================================================
   13. Outfit lookbook (Style Studio)
   ======================================================================== */
.outfit-lookbook {{
    display: flex;
    flex-direction: column;
    gap: 1.5rem;
}}

.outfit-card {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.5rem;
}}

.outfit-card__header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 1rem;
}}

.outfit-card__title {{
    font-size: 1.1rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    margin: 0;
}}

.outfit-card__score {{
    font-size: 1rem;
    font-weight: 600;
    color: {ACCENT};
    white-space: nowrap;
}}

.outfit-card__explanation {{
    font-size: 0.9rem;
    color: {TEXT_SECONDARY};
    margin: 0 0 1rem 0;
    line-height: 1.5;
}}

.outfit-items {{
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
}}

.outfit-item {{
    width: 110px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
}}

.outfit-item__image {{
    width: 110px;
    height: 150px;
    object-fit: contain;
    background-color: {NEUTRAL};
    border-radius: 8px;
    border: 1px solid {BORDER};
}}

.outfit-item__label {{
    font-size: 0.8rem;
    color: {TEXT_SECONDARY};
    text-align: center;
    line-height: 1.3;
}}

/* ========================================================================
   14. Upload area
   ======================================================================== */
.upload-zone {{
    border: 2px dashed {BORDER};
    border-radius: 16px;
    background-color: {SURFACE};
    padding: 3rem 2rem;
    text-align: center;
    margin-bottom: 1.5rem;
}}

.upload-zone--has-image {{
    border-color: {ACCENT};
    background-color: rgba(120, 134, 107, 0.03);
}}

.upload-zone__icon {{
    font-size: 2.5rem;
    margin-bottom: 1rem;
    display: block;
}}

.upload-zone__title {{
    font-size: 1.125rem;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    margin: 0 0 0.5rem 0;
}}

.upload-zone__desc {{
    font-size: 0.9rem;
    color: {TEXT_SECONDARY};
    margin: 0;
    line-height: 1.5;
}}

.image-preview {{
    width: 100%;
    max-width: 320px;
    height: 320px;
    object-fit: contain;
    background-color: {NEUTRAL};
    border-radius: 12px;
    border: 1px solid {BORDER};
    margin: 0 auto;
    display: block;
}}

/* ========================================================================
   15. Responsive
   ======================================================================== */
@media (max-width: 768px) {{
    .app-shell {{
        padding: 1.5rem 1rem 3rem;
    }}

    .page-title {{
        font-size: 1.5rem;
    }}

    .brand {{
        padding: 1rem;
    }}

    [data-testid="stSidebar"] {{
        width: 220px !important;
    }}

    .wardrobe-item {{
        height: 280px;
    }}

    .wardrobe-item__image {{
        height: 160px;
    }}

    .outfit-items {{
        justify-content: center;
    }}

    .outfit-item {{
        width: 90px;
    }}

    .outfit-item__image {{
        width: 90px;
        height: 120px;
    }}

    .upload-zone {{
        padding: 2rem 1.5rem;
    }}

    .image-preview {{
        max-width: 240px;
        height: 240px;
    }}
}}

@media (max-width: 480px) {{
    .app-shell {{
        padding: 1rem 0.75rem 2.5rem;
    }}

    .page-title {{
        font-size: 1.25rem;
    }}

    .wardrobe-grid {{
        grid-template-columns: repeat(2, 1fr);
        gap: 0.75rem;
    }}

    .wardrobe-item {{
        height: 240px;
    }}

    .wardrobe-item__image {{
        height: 130px;
    }}
}}
</style>
"""
