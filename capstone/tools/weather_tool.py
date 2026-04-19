"""
tools/weather_tool.py – Part H: OpenWeatherMap API Integration

Fetches current weather and a 5-day forecast for any city.
The BookingAgent uses this to alert travelers about conditions
at their destination during their travel window.

API: OpenWeatherMap (https://openweathermap.org/api)
Endpoint: /weather (current) and /forecast (5-day / 3-hour)
"""

import requests
from typing import Optional
from config import OPENWEATHER_API_KEY, OPENWEATHER_BASE_URL


class WeatherTool:
    """
    Wraps OpenWeatherMap API calls into clean Python methods.
    Returns structured dicts that agents can read and include in responses.
    """

    def __init__(self):
        if not OPENWEATHER_API_KEY:
            print("[WeatherTool] WARNING: OPENWEATHER_API_KEY not set.")
        self.api_key = OPENWEATHER_API_KEY

    def get_current_weather(self, city: str, units: str = "imperial") -> dict:
        """
        Fetch current weather conditions for a city.

        Args:
            city:  City name, e.g. "Paris" or "New York,US"
            units: "imperial" (°F) or "metric" (°C)

        Returns:
            Dict with temp, feels_like, humidity, description, wind_speed.
        """
        endpoint = f"{OPENWEATHER_BASE_URL}/weather"
        params = {
            "q": city,
            "appid": self.api_key,
            "units": units,
        }

        try:
            response = requests.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            return {
                "city": data["name"],
                "country": data["sys"]["country"],
                "temperature": data["main"]["temp"],
                "feels_like": data["main"]["feels_like"],
                "humidity": data["main"]["humidity"],
                "description": data["weather"][0]["description"].capitalize(),
                "wind_speed": data["wind"]["speed"],
                "units": "°F" if units == "imperial" else "°C",
            }

        except requests.exceptions.HTTPError as e:
            return {"error": f"City not found or API error: {e}"}
        except requests.exceptions.ConnectionError:
            return {"error": "Network error – could not reach OpenWeatherMap."}

    def get_forecast_summary(self, city: str, units: str = "imperial") -> dict:
        """
        Fetch a 5-day forecast and summarize it as daily high/low/conditions.

        Returns:
            Dict with a list of daily summaries.
        """
        endpoint = f"{OPENWEATHER_BASE_URL}/forecast"
        params = {
            "q": city,
            "appid": self.api_key,
            "units": units,
            "cnt": 40,  # 40 × 3-hour intervals = 5 days
        }

        try:
            response = requests.get(endpoint, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            # Group 3-hour intervals by date
            daily: dict = {}
            for item in data["list"]:
                date = item["dt_txt"].split(" ")[0]
                temp = item["main"]["temp"]
                desc = item["weather"][0]["description"]

                if date not in daily:
                    daily[date] = {"temps": [], "descriptions": []}
                daily[date]["temps"].append(temp)
                daily[date]["descriptions"].append(desc)

            unit_symbol = "°F" if units == "imperial" else "°C"
            summary = []
            for date, values in sorted(daily.items())[:5]:
                summary.append({
                    "date": date,
                    "high": round(max(values["temps"]), 1),
                    "low": round(min(values["temps"]), 1),
                    "conditions": max(set(values["descriptions"]), key=values["descriptions"].count),
                    "units": unit_symbol,
                })

            return {"city": city, "forecast": summary}

        except requests.exceptions.HTTPError as e:
            return {"error": f"City not found or API error: {e}"}
        except requests.exceptions.ConnectionError:
            return {"error": "Network error – could not reach OpenWeatherMap."}

    def format_weather_summary(self, city: str) -> str:
        """
        Convenience method: return a human-readable weather paragraph
        that agents can paste directly into their responses.
        """
        current = self.get_current_weather(city)
        forecast = self.get_forecast_summary(city)

        if "error" in current:
            return f"Weather data unavailable for {city}: {current['error']}"

        lines = [
            f"Current weather in {current['city']}, {current['country']}:",
            f"  {current['temperature']}{current['units']}, {current['description']}",
            f"  Feels like {current['feels_like']}{current['units']}, humidity {current['humidity']}%",
            "",
            "5-Day Forecast:",
        ]

        if "forecast" in forecast:
            for day in forecast["forecast"]:
                lines.append(
                    f"  {day['date']}: High {day['high']}{day['units']} / "
                    f"Low {day['low']}{day['units']} – {day['conditions'].capitalize()}"
                )

        return "\n".join(lines)
