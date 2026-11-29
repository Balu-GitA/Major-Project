# API Documentation

Base URL: `http://127.0.0.1:8000`  
Interactive docs: `http://127.0.0.1:8000/docs` (Swagger, auto-generated)

## Endpoints

| Method | Endpoint | Description | Key params/body |
|---|---|---|---|
| GET | `/health` | Health + model status | — |
| GET | `/wardrobe-images/{file}` | Serve uploaded wardrobe image (static mount) | path: file name |
| POST | `/wardrobe/upload_item` | Upload clothing item | multipart: `file`, `category?`, `formality_tag?`, `season_tag?` |
| GET | `/wardrobe/` | List wardrobe items | query: `category?` |
| GET | `/wardrobe/{item_id}` | Get single item | path: `item_id` |
| PUT | `/wardrobe/{item_id}` | Update item metadata/category | body: `category?`, `formality_tag?`, `season_tag?`, `color_metadata?` |
| DELETE | `/wardrobe/{item_id}` | Delete item + local image file | path: `item_id` |
| GET | `/recommendations` | Generate recommendations | query: `occasion`, `city?`, `temperature?`, `weather_condition?`, `top_k?` |
| POST | `/recommendations` | Generate recommendations (body) | body: `RecommendationRequest` |
| POST | `/feedback` | Submit outfit rating | body: `{outfit_id, rating(1-5)}` |
| GET | `/feedback/{outfit_id}` | List feedback for outfit | path: `outfit_id` |

## Schemas
See `backend/schemas.py`. Key fields:
- `WardrobeItemOut`: `id,image_path,image_url,category,confidence,color_metadata,formality_tag,season_tag,embedding,created_at`
- `RecommendationList`: `recommendations, weather_context, message, model_loaded, model_error`

## Notes
- Images stored locally under `backend/data/wardrobe_images/`; served via `/wardrobe-images/*`.
- Upload validates extension/size/real image; SHA-256 dedupe returns **409**.
- Recommendations are generated **only from user-owned wardrobe items**.
- If weather API unavailable, manual/labeled fallback is used (no fabricated live weather).
