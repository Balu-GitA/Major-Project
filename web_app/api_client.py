# web_app/api_client.py
"""HTTP client for the FastAPI backend (Phase 3)."""

from typing import Any, Dict, List, Optional

import requests


class ApiError(Exception):
    """Structured error for backend HTTP failures."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ApiClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        try:
            r = requests.request(method, f"{self.base_url}{path}", timeout=kwargs.pop("timeout", 15), **kwargs)
        except requests.RequestException as exc:
            raise ApiError(f"Cannot reach backend at {self.base_url}: {exc}") from exc
        if r.status_code >= 400:
            detail = None
            try:
                body = r.json()
                detail = body.get("detail") or body.get("error") or body
            except Exception:  # noqa: BLE001
                detail = r.text
            raise ApiError(str(detail), status_code=r.status_code)
        return r

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health").json()

    def upload_item(self, files: Dict, data: Dict) -> Dict[str, Any]:
        return self._request("POST", "/wardrobe/upload_item", files=files, data=data, timeout=30).json()

    def list_items(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"category": category} if category else {}
        return self._request("GET", "/wardrobe/", params=params).json()

    def get_item(self, item_id: int) -> Dict[str, Any]:
        return self._request("GET", f"/wardrobe/{item_id}").json()

    def update_item(self, item_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("PUT", f"/wardrobe/{item_id}", json=payload).json()

    def delete_item(self, item_id: int) -> None:
        self._request("DELETE", f"/wardrobe/{item_id}")

    def recommendations(self, occasion: str, city: Optional[str] = None,
                        temperature: Optional[float] = None,
                        weather_condition: Optional[str] = None,
                        top_k: int = 5) -> Dict[str, Any]:
        params = {"occasion": occasion, "top_k": top_k}
        if city:
            params["city"] = city
        if temperature is not None and temperature != "":
            params["temperature"] = temperature
        if weather_condition:
            params["weather_condition"] = weather_condition
        return self._request("GET", "/recommendations", params=params, timeout=30).json()

    def submit_feedback(self, outfit_id: int, rating: int) -> Dict[str, Any]:
        return self._request("POST", "/feedback", json={"outfit_id": outfit_id, "rating": rating}).json()

    def get_feedback(self, outfit_id: int) -> List[Dict[str, Any]]:
        return self._request("GET", f"/feedback/{outfit_id}").json()
