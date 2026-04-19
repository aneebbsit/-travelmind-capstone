import os
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
LLM_MODEL: str = "llama-3.3-70b-versatile"
LLM_TEMPERATURE: float = 0.3

OPENWEATHER_API_KEY: str = os.getenv("OPENWEATHER_API_KEY", "")
OPENWEATHER_BASE_URL: str = "https://api.openweathermap.org/data/2.5"

AMADEUS_CLIENT_ID: str = os.getenv("AMADEUS_CLIENT_ID", "")
AMADEUS_CLIENT_SECRET: str = os.getenv("AMADEUS_CLIENT_SECRET", "")
AMADEUS_BASE_URL: str = "https://test.api.amadeus.com"

DATA_DIR: str = os.path.join(os.path.dirname(__file__), "data")
TRAVEL_GUIDES_DIR: str = os.path.join(DATA_DIR, "travel_guides")
ITINERARIES_DIR: str = os.path.join(DATA_DIR, "itineraries")
VECTOR_STORE_PATH: str = os.path.join(DATA_DIR, "faiss_index")

CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 100
TOP_K_RETRIEVAL: int = 4
