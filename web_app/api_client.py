# web_app/api_client.py
"""HTTP client for the FastAPI backend (Phase 3)."""

from typing import Any, Dict, List, Optional

import requests


class ApiClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def health(self) -> Dict[str, Any]:
        r = requests.get(f"{self.base_url}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    def upload_item(self, files: Dict, data: Dict) -> Dict[str, Any]:
        r = requests.post(f"{self.base_url}/wardrobe/upload_item", files=files, data=data, timeout=30)
        r.raise_for_status()
        return r.json()

    def list_items(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"category": category} if category else {}
        r = requests.get(f"{self.base_url}/wardrobe/", params=params, timeout=10)
        r.raise_for_status()
        return r.json()

    def delete_item(self, item_id: int) -> None:
        r = requests.delete(f"{self.base_url}/wardrobe/{item_id}", timeout=10)
        r.raise_for_status()

    def recommendations(self, occasion: str, city: Optional[str] = None,
                        temperature: Optional[float] = None,
                        weather_condition: Optional[str] = None,
                        top_k: int = 5) -> Dict[str, Any]:
        params = {
            "occasion": occasion,
            "city": city or "",
            "temperature": temperature or "",
            "weather_condition": weather_condition or "",
            "top_k": top_k,
        }
        r = requests.get(f"{self.base_url}/recommendations", params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def submit_feedback(self, outfit_id: int, rating: int) -> Dict[str, Any]:
        r = requests.post(
            f"{self.base_url}/feedback",
            json={"outfit_id": outfit_id, "rating": rating},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
