# UI Redesign Plan — Closet AI

## Executive Summary
Transform the existing Streamlit-based "Smart Digital Wardrobe" into a premium, minimal fashion technology product named **Closet AI** with the tagline "Your wardrobe. Reimagined." The redesign preserves all backend functionality and ML models while completely reimagining the frontend visual experience.

## Design Principles
- **Minimalism**: 80% neutral surfaces, 15% typography/secondary elements, 5% accent colors
- **Visual elegance**: Clean editorial aesthetic, no decorative elements without purpose
- **Ease of use**: Intuitive workflows, clear active states, helpful empty states
- **Consistency**: Centralized design tokens, reusable components, uniform spacing
- **Responsive design**: Works from 360px to 1440px without horizontal overflow
- **Functional completeness**: Every page fully functional, no placeholder buttons

## Color Palette (Design Tokens)
| Token | Value | Usage |
|-------|-------|-------|
| `--bg-main` | `#FAF9F6` | Main application background |
| `--surface` | `#FFFFFF` | Cards, surfaces, modals |
| `--text-primary` | `#242424` | Headings, primary labels |
| `--text-secondary` | `#757575` | Captions, helper text |
| `--accent` | `#78866B` | Primary actions, active states |
| `--neutral` | `#E8E3DB` | Subtle backgrounds, dividers |
| `--border` | `#E5E5E5` | Borders, input outlines |

## Typography System
- **Headings**: Editorial serif or refined sans-serif, letter-spacing -0.02em
- **Body**: Inter (system-ui fallback), comfortable line-height (1.5–1.6)
- **Scale**: H1 2rem, H2 1.5rem, H3 1.125rem, body 1rem, caption 0.875rem

## Visual Rules (Strict)
- ❌ No block-by-block dashboard appearance
- ❌ No unnecessary rectangular containers or nested cards
- ❌ No excessive pills, badges, gradients, or heavy shadows
- ❌ No excessive rounded corners or glassmorphism
- ❌ No excessive emojis or rainbow colors
- ✅ Clothing photographs as primary visual focus
- ✅ Whitespace for content separation
- ✅ Subtle separators only when necessary
- ✅ Clean outline icons

## Application Shell
- **Brand**: Closet AI — minimal wordmark + wardrobe icon
- **Navigation**: Overview, My Wardrobe, Add Clothing, Style Studio, Feedback
- **Layout**: Left sidebar navigation (desktop), bottom/mobile nav or drawer (mobile)
- **Active state**: Clearly indicated via accent color underline or fill
- **Framework branding**: Hidden Streamlit deploy button, menu, and "Made with Streamlit" where supported

## Page Redesigns

### Page 1 — Overview (Landing)
- Minimal welcome heading + short personalized intro
- Primary action: "Style an outfit" → Style Studio
- Secondary action: "Add clothing" → Add Clothing
- Compact wardrobe summary (inline stats, not metric boxes)
- Recently added clothing gallery (image-focused)
- Today's weather (from backend, manual fallback)
- Empty state: helpful next steps for new users

### Page 2 — My Wardrobe (Gallery)
- Responsive image grid (consistent aspect ratios)
- Category filter: All / Tops / Bottoms / Shoes / Outerwear / Accessories
- Search (feasible via client-side filtering)
- Sorting options
- Item count, minimal category navigation
- Clean item detail via expandable section
- Edit + delete with confirmation
- Empty state guidance

### Page 3 — Add Clothing (Upload)
- Large drag-and-drop upload area
- Image preview (right column on desktop, top on mobile)
- Supported file info, automatic categorization
- Predicted category + confidence (if model loaded)
- Editable category, formality, season
- Primary save action, upload progress indicator
- Duplicate handling (409 conflict from backend)
- Two-column desktop / single-column mobile

### Page 4 — Style Studio (Core Feature)
- Occasion selection: Casual / Formal / Party
- Live weather or manual temperature + condition
- Clean weather controls
- Primary action: "Find my outfit"
- Loading state with skeleton placeholders
- Top recommended outfit + alternatives
- Lookbook-style layout (items shown together, neutral backgrounds)
- Compatibility score (honest model score, not probability)
- Short recommendation explanation
- Rating action (1–5)
- Technical scoring in collapsible section
- Owned-wardrobe-only items, no external recommendations

### Page 5 — Feedback
- Selected outfit preview
- Accessible 1–5 rating control
- Optional comments
- Submit action + confirmation
- Feedback history (existing records)
- Simple form, no fake data

### Page 6 — Settings / About
- Weather configuration
- Application info
- Model availability + backend connectivity
- Privacy information
- No API keys or sensitive info exposed

## Responsive Breakpoints
- Desktop: 1440px
- Laptop: 1280px
- Tablet: 768px
- Mobile: 390px
- Small mobile: 360px

## Implementation Approach
- **Framework**: Streamlit (preserve existing, per project constraints)
- **Styling**: Centralized CSS in `web_app/styles.py` + inline scoped CSS
- **Components**: Reusable helpers in `web_app/components.py`
- **Navigation**: Custom sidebar shell replacing duplicate Streamlit nav
- **No React migration** (Streamlit limitations documented if encountered)

## Files to Modify
1. `web_app/app.py` — Complete rewrite with design system, shell, all pages
2. `web_app/components.py` (new) — Reusable UI components
3. `web_app/styles.py` (new) — Centralized CSS design tokens
4. `web_app/api_client.py` — Minor additions (get_feedback, item detail)
5. `web_app/requirements.txt` — No changes
6. `UI_REDESIGN_PLAN.md` (new) — This document
7. `web_app/pages/*.py` — Keep as placeholders or remove

## Files NOT Modified
- `backend/` — All ML models, API routes, database unchanged
- `training/` — Unchanged
- `docs/` — Updated post-implementation
- `PROJECT_PLAN.md` — Immutable, not touched
- `.gitignore` — Checkpoints, datasets, images remain ignored

## Verification Checklist
- [ ] Backend health endpoint reachable
- [ ] All three checkpoints load (categorizer, compatibility, embedder)
- [ ] Wardrobe CRUD operations work
- [ ] Recommendation generation works
- [ ] Feedback submission works
- [ ] Duplicate detection works
- [ ] Mobile navigation functional
- [ ] All 48 existing tests pass
- [ ] LAN mobile access preserved
