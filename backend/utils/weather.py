# backend/utils/weather.py
"""Weather integration (Phase 7).

Placeholder stub. Real implementation: OpenWeatherMap client for current
temperature/rain/season, with a clearly labeled manual fallback when the API
is unavailable. Never fabricates live weather data.
"""

from typing import Optional, Dict


class WeatherService:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

    def get_weather(self, city: Optional[str] = None) -> Optional[Dict]:
        """Return weather summary dict or None if unavailable."""
        return None

    def is_available(self) -> bool:
        return bool(self.api_key)


weather_service = WeatherService()
