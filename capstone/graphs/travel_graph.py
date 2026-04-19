"""
graphs/travel_graph.py – Part F: LangGraph State Machine

Graph topology:
  START -> plan_trip -> [clarify -> END] or [research_trip -> build_itinerary -> END]
"""

from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langchain_community.vectorstores import FAISS
from agents.planner_agent import PlannerAgent
from agents.research_agent import ResearchAgent
from agents.booking_agent import BookingAgent
from memory.memory_manager import MemoryManager


class TravelState(TypedDict):
    user_input: str
    chat_history: str
    trip_plan: Optional[dict]
    trip_summary: str
    clarification_needed: Optional[str]
    research_brief: str
    research_sources: list
    itinerary_text: str
    weather_data: str
    flight_data: str
    hotel_data: str
    drive_url: Optional[str]
    final_response: str
    error: Optional[str]


def make_plan_node(planner: PlannerAgent):
    def plan_trip(state: TravelState) -> dict:
        print("\n── [Node: plan_trip] ──────────────────────")
        try:
            plan = planner.plan(state["user_input"], state.get("chat_history", ""))
            summary = planner.summarize_plan(plan)
            return {
                "trip_plan": plan, "trip_summary": summary,
                "clarification_needed": plan.get("clarification_needed"), "error": None,
            }
        except Exception as e:
            return {"error": str(e), "trip_plan": None, "trip_summary": "",
                    "clarification_needed": "Something went wrong. Please try again."}
    return plan_trip


def make_research_node(researcher: ResearchAgent):
    def research_trip(state: TravelState) -> dict:
        print("\n── [Node: research_trip] ──────────────────")
        try:
            result = researcher.research(state["trip_plan"], state["trip_summary"])
            return {"research_brief": result["brief"], "research_sources": result["sources"], "error": None}
        except Exception as e:
            return {"research_brief": "Research unavailable.", "research_sources": [], "error": str(e)}
    return research_trip


def make_booking_node(booker: BookingAgent):
    def build_itinerary(state: TravelState) -> dict:
        print("\n── [Node: build_itinerary] ─────────────────")
        try:
            result = booker.build_itinerary(
                state["trip_plan"], state["trip_summary"], state.get("research_brief", "")
            )
            return {
                "itinerary_text": result["itinerary_text"],
                "weather_data": result["weather_data"],
                "flight_data": result["flight_data"],
                "hotel_data": result["hotel_data"],
                "drive_url": result.get("drive_url"),
                "final_response": result["itinerary_text"],
                "error": None,
            }
        except Exception as e:
            return {"itinerary_text": "", "final_response": f"Error building itinerary: {e}", "error": str(e)}
    return build_itinerary


def clarify(state: TravelState) -> dict:
    print("\n── [Node: clarify] ─────────────────────────")
    question = state.get("clarification_needed", "Could you provide more details about your trip?")
    return {"final_response": f"I need a bit more info: {question}"}


def should_clarify(state: TravelState) -> str:
    if state.get("error") or state.get("clarification_needed"):
        return "clarify"
    return "research_trip"


def build_travel_graph(vector_store: FAISS):
    planner = PlannerAgent()
    researcher = ResearchAgent(vector_store)
    booker = BookingAgent()

    graph = StateGraph(TravelState)
    graph.add_node("plan_trip", make_plan_node(planner))
    graph.add_node("clarify", clarify)
    graph.add_node("research_trip", make_research_node(researcher))
    graph.add_node("build_itinerary", make_booking_node(booker))

    graph.add_edge(START, "plan_trip")
    graph.add_conditional_edges("plan_trip", should_clarify, {
        "clarify": "clarify", "research_trip": "research_trip"
    })
    graph.add_edge("clarify", END)
    graph.add_edge("research_trip", "build_itinerary")
    graph.add_edge("build_itinerary", END)

    return graph.compile()


def run_graph(app, user_input: str, memory: MemoryManager) -> str:
    initial_state: TravelState = {
        "user_input": user_input,
        "chat_history": memory.get_context_string(),
        "trip_plan": None, "trip_summary": "",
        "clarification_needed": None,
        "research_brief": "", "research_sources": [],
        "itinerary_text": "", "weather_data": "", "flight_data": "", "hotel_data": "",
        "drive_url": None, "final_response": "", "error": None,
    }
    final_state = app.invoke(initial_state)
    response = final_state.get("final_response", "Something went wrong. Please try again.")
    memory.save_interaction(user_input, response)
    if final_state.get("drive_url"):
        response += f"\n\nItinerary saved to Google Drive: {final_state['drive_url']}"
    return response
