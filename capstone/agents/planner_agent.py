import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLM_MODEL, LLM_TEMPERATURE, GROQ_API_KEY

PLANNER_SYSTEM = """You are a travel planning assistant. Extract trip details from the user request.
You MUST respond with ONLY a JSON object. No explanation, no markdown, no extra text.
Just the raw JSON object starting with {{ and ending with }}.

Use this exact structure:
{{"destination_city":"Paris","destination_country":"France","origin_city":null,"departure_date":"2025-06-10","return_date":"2025-06-17","trip_duration_days":7,"budget_usd":3000,"travelers":2,"trip_type":"leisure","interests":["food","museums"],"needs_visa_info":true,"needs_packing_advice":true,"needs_budget_tips":true,"needs_weather":true,"needs_flights":false,"needs_hotels":false,"clarification_needed":null}}
"""

PLANNER_HUMAN = "Extract trip details from: {user_input}"


class PlannerAgent:
    def __init__(self):
        self.llm = ChatGroq(model="llama3-8b-8192", temperature=0, api_key=GROQ_API_KEY)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", PLANNER_SYSTEM),
            ("human", PLANNER_HUMAN),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def plan(self, user_input: str, chat_history: str = "") -> dict:
        print(f"[PlannerAgent] Processing request...")
        try:
            raw = self.chain.invoke({"user_input": user_input})
            # Extract JSON from response
            raw = raw.strip()
            # Find the JSON object in the response
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = raw[start:end]
                plan = json.loads(json_str)
                print(f"[PlannerAgent] Destination: {plan.get('destination_city')}")
                return plan
            else:
                raise ValueError("No JSON found in response")
        except Exception as e:
            print(f"[PlannerAgent] Parse failed: {e}, using smart fallback...")
            # Smart fallback - extract info manually from user input
            user_lower = user_input.lower()
            return self._smart_fallback(user_input, user_lower)

    def _smart_fallback(self, user_input: str, user_lower: str) -> dict:
        """Extract trip info directly without LLM if JSON parsing fails."""
        import re

        # Detect destination
        cities = {
            "paris": ("Paris", "France"), "london": ("London", "UK"),
            "tokyo": ("Tokyo", "Japan"), "rome": ("Rome", "Italy"),
            "barcelona": ("Barcelona", "Spain"), "new york": ("New York", "USA"),
            "dubai": ("Dubai", "UAE"), "amsterdam": ("Amsterdam", "Netherlands"),
            "bangkok": ("Bangkok", "Thailand"), "singapore": ("Singapore", "Singapore"),
        }
        destination_city, destination_country = None, None
        for city, (name, country) in cities.items():
            if city in user_lower:
                destination_city, destination_country = name, country
                break

        # Detect budget
        budget_match = re.search(r'\$(\d[\d,]*)', user_input)
        budget = int(budget_match.group(1).replace(",", "")) if budget_match else None

        # Detect travelers
        travelers_match = re.search(r'(\d+)\s*(people|person|traveler|adult)', user_lower)
        travelers = int(travelers_match.group(1)) if travelers_match else 1

        # Detect duration
        duration_match = re.search(r'(\d+)\s*(day|night|week)', user_lower)
        duration = int(duration_match.group(1)) if duration_match else None
        if duration and "week" in user_lower:
            duration *= 7

        clarification = None if destination_city else "What is your destination and travel dates?"

        return {
            "destination_city": destination_city,
            "destination_country": destination_country,
            "origin_city": None,
            "departure_date": None,
            "return_date": None,
            "trip_duration_days": duration,
            "budget_usd": budget,
            "travelers": travelers,
            "trip_type": "leisure",
            "interests": [],
            "needs_visa_info": True,
            "needs_packing_advice": True,
            "needs_budget_tips": True,
            "needs_weather": True,
            "needs_flights": False,
            "needs_hotels": False,
            "clarification_needed": clarification,
        }

    def summarize_plan(self, plan: dict) -> str:
        city = plan.get("destination_city", "Unknown")
        country = plan.get("destination_country", "")
        lines = [f"Destination: {city}{', ' + country if country else ''}"]
        lines.append(f"Dates: {plan.get('departure_date','TBD')} to {plan.get('return_date','TBD')}")
        lines.append(f"Travelers: {plan.get('travelers', 1)}")
        if plan.get("budget_usd"):
            lines.append(f"Budget: ~${plan['budget_usd']:,} USD")
        if plan.get("interests"):
            lines.append(f"Interests: {', '.join(plan['interests'])}")
        return "\n".join(lines)
