from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools.weather_tool import WeatherTool
from tools.amadeus_tool import AmadeusTool
from tools.mcp_filesystem import FilesystemMCP
from tools.mcp_drive import GoogleDriveMCP
from config import LLM_MODEL, GROQ_API_KEY

BOOKING_SYSTEM = """You are the itinerary builder for TravelMind.
Write a clear, practical, friendly trip itinerary with these sections:
1. Trip Overview  2. Weather & What to Pack  3. Getting There  4. Where to Stay
5. Daily Highlights  6. Practical Tips  7. Next Steps
Be specific, use only the real data provided."""

BOOKING_HUMAN = """TRIP PLAN:\n{trip_summary}\n\nRESEARCH BRIEF:\n{research_brief}\n\nWEATHER:\n{weather_data}\n\nFLIGHTS:\n{flight_data}\n\nHOTELS:\n{hotel_data}\n\nWrite the complete itinerary."""

IATA_MAP = {
    "new york": "JFK", "los angeles": "LAX", "chicago": "ORD", "miami": "MIA",
    "london": "LHR", "paris": "CDG", "tokyo": "HND", "rome": "FCO",
    "barcelona": "BCN", "amsterdam": "AMS", "dubai": "DXB", "sydney": "SYD",
    "singapore": "SIN", "bangkok": "BKK", "istanbul": "IST", "berlin": "BER",
}
CITY_CODES = {
    "paris": "PAR", "london": "LON", "new york": "NYC", "rome": "ROM",
    "barcelona": "BCN", "amsterdam": "AMS", "tokyo": "TYO", "dubai": "DXB",
    "sydney": "SYD", "singapore": "SIN", "bangkok": "BKK",
}


class BookingAgent:
    def __init__(self):
        self.llm = ChatGroq(model=LLM_MODEL, temperature=0.5, api_key=GROQ_API_KEY)
        self.prompt = ChatPromptTemplate.from_messages([("system", BOOKING_SYSTEM), ("human", BOOKING_HUMAN)])
        self.chain = self.prompt | self.llm | StrOutputParser()
        self.weather = WeatherTool()
        self.amadeus = AmadeusTool()
        self.filesystem = FilesystemMCP()
        self.drive = GoogleDriveMCP()

    def _fetch_weather(self, plan):
        if not plan.get("needs_weather"):
            return "Weather lookup skipped."
        city = plan.get("destination_city", "")
        if not city:
            return "No destination city for weather lookup."
        print(f"[BookingAgent] Fetching weather for {city}...")
        return self.weather.format_weather_summary(city)

    def _fetch_flights(self, plan):
        if not plan.get("needs_flights"):
            return "Flight search skipped."
        origin = plan.get("origin_city", "")
        destination = plan.get("destination_city", "")
        dep_date = plan.get("departure_date", "")
        if not dep_date or not origin:
            return "Flight search skipped: origin or date missing."
        origin_code = IATA_MAP.get(origin.lower(), origin[:3].upper())
        dest_code = IATA_MAP.get(destination.lower(), destination[:3].upper())
        print(f"[BookingAgent] Searching flights {origin_code} -> {dest_code}...")
        result = self.amadeus.search_flights(origin_code, dest_code, dep_date)
        if "error" in result:
            return f"Flight data unavailable: {result['error']}"
        return f"Flights from {origin} to {destination}:\n{self.amadeus.format_flight_summary(result.get('offers',[]))}"

    def _fetch_hotels(self, plan):
        if not plan.get("needs_hotels"):
            return "Hotel search skipped."
        city = plan.get("destination_city", "").lower()
        city_code = CITY_CODES.get(city, city[:3].upper())
        check_in = plan.get("departure_date", "")
        check_out = plan.get("return_date", "")
        if not check_in or not check_out:
            return "Hotel search skipped: dates missing."
        print(f"[BookingAgent] Searching hotels in {city_code}...")
        result = self.amadeus.search_hotels(city_code, check_in, check_out)
        if "error" in result:
            return f"Hotel data unavailable: {result['error']}"
        hotels = result.get("hotels", [])
        if not hotels:
            return "No hotel results returned."
        lines = [f"Hotels in {plan.get('destination_city')}:"]
        for h in hotels:
            lines.append(f"  • {h['name']} ({h['rating']}*) — ${h['price_per_night_usd']:.0f}/night")
        return "\n".join(lines)

    def build_itinerary(self, plan, trip_summary, research_brief) -> dict:
        weather_data = self._fetch_weather(plan)
        flight_data = self._fetch_flights(plan)
        hotel_data = self._fetch_hotels(plan)
        print("[BookingAgent] Generating itinerary...")
        itinerary_text = self.chain.invoke({
            "trip_summary": trip_summary, "research_brief": research_brief,
            "weather_data": weather_data, "flight_data": flight_data, "hotel_data": hotel_data,
        })
        result = {"itinerary_text": itinerary_text, "weather_data": weather_data,
                  "flight_data": flight_data, "hotel_data": hotel_data,
                  "saved_locally": False, "drive_url": None, "local_path": ""}
        trip_name = f"{plan.get('destination_city','Trip')}_{plan.get('departure_date','undated')}"
        save_result = self.filesystem.save_itinerary(trip_name, result)
        result["saved_locally"] = save_result.get("success", False)
        result["local_path"] = save_result.get("path", "")
        self.drive.connect()
        drive_result = self.drive.upload_itinerary(trip_name, result)
        if drive_result.get("success"):
            result["drive_url"] = drive_result.get("url")
        print("[BookingAgent] Itinerary complete.")
        return result
