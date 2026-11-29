# backend/utils/weather.py
"""Weather integration (Phase 7).

Uses OpenWeatherMap Current Weather API when OPENWEATHERMAP_API_KEY is set.
If unavailable (no key, network error, invalid city), returns a clearly
labeled manual/fallback context. NEVER fabricates live weather data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import requests

from backend.config import settings


@dataclass
class WeatherContext:
    source: str  # "openweathermap" | "manual" | "unavailable"
    city: Optional[str]
    temperature_c: Optional[float]
    condition: Optional[str]  # clear/cloudy/rain/snow/etc.
    season: str  # spring/summer/autumn/winter/all-season
    summary: str


def _season_from_temp(temp_c: Optional[float]) -> str:
    if temp_c is None:
        return "all-season"
    if temp_c >= 28:
        return "summer"
    if temp_c >= 18:
        return "spring"
    if temp_c >= 8:
        return "autumn"
    return "winter"


def _normalize_condition(desc: str) -> str:
    d = desc.lower()
    if any(k in d for k in ["rain", "drizzle", "thunderstorm"]):
        return "rain"
    if "snow" in d:
        return "snow"
    if any(k in d for k in ["cloud", "overcast", "mist", "fog", "haze"]):
        return "cloudy"
    return "clear"


class WeatherService:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = (api_key if api_key is not None else settings.openweathermap_api_key).strip()

    def get_weather(
        self,
        city: Optional[str] = None,
        manual_temperature: Optional[float] = None,
        manual_condition: Optional[str] = None,
    ) -> WeatherContext:
        """Return weather context. Manual values take precedence if provided."""
        if manual_temperature is not None or manual_condition:
            season = _season_from_temp(manual_temperature)
            cond = (manual_condition or "clear").lower()
            return WeatherContext(
                source="manual",
                city=city,
                temperature_c=manual_temperature,
                condition=cond,
                season=season,
                summary=f"Manual weather: {cond}, {manual_temperature if manual_temperature is not None else 'unknown temp'}C, season={season}",
            )

        if city and self.api_key:
            try:
                resp = requests.get(
                    "https://api.openweathermap.org/data/2.5/weather",
                    params={"q": city, "appid": self.api_key, "units": "metric"},
                    timeout=8,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    temp = float(data.get("main", {}).get("temp"))
                    desc = str((data.get("weather") or [{}])[0].get("description", "clear"))
                    cond = _normalize_condition(desc)
                    season = _season_from_temp(temp)
                    return WeatherContext(
                        source="openweathermap",
                        city=city,
                        temperature_c=temp,
                        condition=cond,
                        season=season,
                        summary=f"Live weather ({city}): {desc}, {temp:.1f}C, season={season}",
                    )
            except Exception:  # noqa: BLE001
                pass

        return WeatherContext(
            source="unavailable",
            city=city,
            temperature_c=None,
            condition=None,
            season="all-season",
            summary=(
                "Weather unavailable (no API key/city or request failed). "
                "Using manual fallback: no weather-based filtering applied unless manual values provided."
            ),
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


weather_service = WeatherService()
