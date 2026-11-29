# CHANGELOG.md

## [0.1.0] — 2026-11-29 — Phase 0: Project Setup
### Added
- PROJECT_PLAN.md (immutable project blueprint)
- PROGRESS.md, TASKS.md, CHANGELOG.md, DECISIONS.md, TEST_REPORT.md tracking files
- Complete folder structure: backend, web_app, training, evaluation, tests, scripts, docs
- Git repository initialized (local), remote: https://github.com/Balu-GitA/Major-Project
- Git identity: iamdineshreddy / madduladineshreddy78@gmail.com
- .gitignore, .env.example, README.md
- scripts/setup.ps1, scripts/start.ps1, scripts/stop.ps1
- backend/: main.py, config.py, schemas.py, database/db.py, routes (wardrobe, recommendations, feedback),
  models (categorizer, embedder, compatibility - placeholder stubs), utils (weather, preprocessing,
  occasion_filter, validation), services (wardrobe_service, recommendation_service)
- web_app/: app.py, api_client.py, pages (1_Upload, 2_Wardrobe, 3_Recommend, 4_Feedback)
- training/: dataset, preprocess, train_categorizer, extract_embeddings, train_compatibility (+ notebooks)
- evaluation/: evaluate_fitb, evaluate_cp_auc, ablation_study (+ results/.gitkeep)
- tests/: test_api, test_database, test_models, test_recommendations
- docs/: architecture, api_documentation, literature_review, training_guide, deployment_guide, user_manual

### Verified
- Python 3.15.2
- All backend imports OK (fastapi, uvicorn, pydantic, PIL, requests, numpy, pandas, sklearn, torch 2.15.0+cpu)
- Streamlit 1.67.0 installed
- 10/10 tests passing
