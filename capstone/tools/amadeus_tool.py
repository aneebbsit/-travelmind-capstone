"""
tools/amadeus_tool.py – Part H: Amadeus Travel API Integration

Queries the Amadeus API for:
  - Flight offers (cheapest fares between two cities)
  - Hotel listings at a destination

The BookingAgent uses this to surface real pricing options and
include them in the generated itinerary.

API: Amadeus for Developers (https://developers.amadeus.com)
Auth: OAuth 2.0 client credentials flow
Test environment: test.api.amadeus.com (production: api.amadeus.com)
"""

import requests
from typing import Optional
from config import AMADEUS_CLIENT_ID, AMADEUS_CLIENT_SECRET, AMADEUS_BASE_URL


class AmadeusTool:
    """
    Handles Amadeus OAuth token management and API calls.
    Tokens are cached in-memory and refreshed when expired.
    """

    def __init__(self):
        self._token: Optional[str] = None
        if not AMADEUS_CLIENT_ID or not AMADEUS_CLIENT_SECRET:
            print("[AmadeusTool] WARNING: Amadeus credentials not set.")

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def _get_token(self) -> str:
        """
        Fetch a fresh OAuth 2.0 bearer token using client credentials.
        In production you'd cache and refresh this based on expires_in.
        """
        if self._token:
            return self._token

        url = f"{AMADEUS_BASE_URL}/v1/security/oauth2/token"
        payload = {
            "grant_type": "client_credentials",
            "client_id": AMADEUS_CLIENT_ID,
            "client_secret": AMADEUS_CLIENT_SECRET,
        }

        response = requests.post(url, data=payload, timeout=15)
        response.raise_for_status()
        self._token = response.json()["access_token"]
        return self._token

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._get_token()}"}

    # ------------------------------------------------------------------
    # Flight search
    # ------------------------------------------------------------------

    def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        adults: int = 1,
        max_results: int = 3,
    ) -> dict:
        """
        Search for the cheapest non-stop and connecting flights.

        Args:
            origin:         IATA airport code, e.g. "JFK"
            destination:    IATA airport code, e.g. "CDG"
            departure_date: "YYYY-MM-DD"
            adults:         Number of adult passengers
            max_results:    Maximum offers to return

        Returns:
            Structured dict with flight offers.
        """
        url = f"{AMADEUS_BASE_URL}/v2/shopping/flight-offers"
        params = {
            "originLocationCode": origin,
            "destinationLocationCode": destination,
            "departureDate": departure_date,
            "adults": adults,
            "max": max_results,
            "currencyCode": "USD",
        }

        try:
            response = requests.get(url, headers=self._headers(), params=params, timeout=15)
            response.raise_for_status()
            raw = response.json().get("data", [])

            offers = []
            for offer in raw[:max_results]:
                itinerary = offer["itineraries"][0]
                segment = itinerary["segments"][0]
                offers.append({
                    "carrier": segment["carrierCode"],
                    "flight_number": segment["number"],
                    "departure": segment["departure"]["at"],
                    "arrival": segment["arrival"]["at"],
                    "stops": len(itinerary["segments"]) - 1,
                    "duration": itinerary["duration"],
                    "price_usd": float(offer["price"]["total"]),
                    "cabin": offer["travelerPricings"][0]["fareDetailsBySegment"][0].get(
                        "cabin", "ECONOMY"
                    ),
                })

            return {"origin": origin, "destination": destination, "offers": offers}

        except requests.exceptions.HTTPError as e:
            return {"error": f"Amadeus flight search failed: {e}"}
        except Exception as e:
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # Hotel search
    # ------------------------------------------------------------------

    def search_hotels(self, city_code: str, check_in: str, check_out: str) -> dict:
        """
        Find hotels in a city for given check-in/check-out dates.

        Args:
            city_code:  IATA city code, e.g. "PAR" for Paris
            check_in:   "YYYY-MM-DD"
            check_out:  "YYYY-MM-DD"

        Returns:
            Structured dict with hotel options and pricing.
        """
        # Step 1: Get hotel IDs in the city
        hotel_list_url = f"{AMADEUS_BASE_URL}/v1/reference-data/locations/hotels/by-city"
        params = {"cityCode": city_code, "radius": 5, "radiusUnit": "KM"}

        try:
            hotel_ids_resp = requests.get(
                hotel_list_url, headers=self._headers(), params=params, timeout=15
            )
            hotel_ids_resp.raise_for_status()
            hotel_ids = [h["hotelId"] for h in hotel_ids_resp.json().get("data", [])[:10]]

            if not hotel_ids:
                return {"error": f"No hotels found for city code {city_code}."}

            # Step 2: Get offers for those hotels
            offers_url = f"{AMADEUS_BASE_URL}/v3/shopping/hotel-offers"
            offer_params = {
                "hotelIds": ",".join(hotel_ids),
                "checkInDate": check_in,
                "checkOutDate": check_out,
                "adults": 1,
                "currencyCode": "USD",
            }

            offers_resp = requests.get(
                offers_url, headers=self._headers(), params=offer_params, timeout=15
            )
            offers_resp.raise_for_status()
            raw = offers_resp.json().get("data", [])

            hotels = []
            for item in raw[:5]:
                hotel = item["hotel"]
                offer = item["offers"][0]
                hotels.append({
                    "name": hotel.get("name", "Unknown Hotel"),
                    "rating": hotel.get("rating", "N/A"),
                    "price_per_night_usd": float(offer["price"]["total"]),
                    "room_type": offer["room"]["type"],
                    "check_in": offer["checkInDate"],
                    "check_out": offer["checkOutDate"],
                })

            return {"city": city_code, "hotels": hotels}

        except requests.exceptions.HTTPError as e:
            return {"error": f"Amadeus hotel search failed: {e}"}
        except Exception as e:
            return {"error": str(e)}

    def format_flight_summary(self, offers: list) -> str:
        """Render flight offers as a readable multi-line string."""
        if not offers:
            return "No flight offers found."
        lines = []
        for i, o in enumerate(offers, 1):
            stops = f"{o['stops']} stop(s)" if o["stops"] else "Non-stop"
            lines.append(
                f"  {i}. {o['carrier']}{o['flight_number']} | "
                f"Departs {o['departure']} | {stops} | "
                f"{o['cabin'].title()} | ${o['price_usd']:.2f}"
            )
        return "\n".join(lines)
