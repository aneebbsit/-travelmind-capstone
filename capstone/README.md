# TravelMind – Multi-Agent AI Travel Planning Assistant

## Use Case Overview

**Problem:** Planning a trip involves juggling dozens of variables — weather, budgets, local events, transport logistics, hotel availability, visa rules, and personal preferences. Most travelers piece this together manually across 10+ tabs and hours of research.

**TravelMind** is an agentic AI assistant that handles end-to-end trip planning through specialized agents that collaborate, remember context, and pull live data from multiple sources.

**End User:** Individual travelers (solo, couples, families) planning domestic or international trips.

---

## Architecture Summary

```
User Input
    │
    ▼
LangGraph Workflow (state machine)
    ├── PlannerAgent       → Breaks trip into tasks, routes work
    ├── ResearchAgent      → RAG over travel docs + live web data
    └── BookingAgent       → Compiles itinerary, checks APIs, formats output
         │
         ├── MCP: Filesystem (save/load itineraries)
         ├── MCP: Google Drive (sync travel docs)
         ├── API: OpenWeatherMap (live weather)
         └── API: Amadeus (flight/hotel pricing)
```

---

## Technical Stack

| Component | Implementation |
|---|---|
| LLM | `ChatOpenAI` (gpt-4o-mini) |
| Prompt Templates | `ChatPromptTemplate`, `PromptTemplate` |
| Memory | `ConversationBufferMemory` + `ConversationSummaryMemory` |
| RAG | FAISS + OpenAI Embeddings + RecursiveCharacterTextSplitter |
| Agents | 3 specialized agents (Planner, Research, Booking) |
| Workflow | LangGraph `StateGraph` with conditional branching |
| MCP Servers | Filesystem MCP, Google Drive MCP |
| APIs | OpenWeatherMap API, Amadeus Travel API |
| Data Sources | Local PDFs/Markdown docs + remote REST APIs |

---

## Project Structure

```
capstone/
├── README.md
├── requirements.txt
├── .env.example
├── main.py                  # Entry point
├── config.py                # Configuration and env loading
│
├── agents/
│   ├── __init__.py
│   ├── planner_agent.py     # Part E – decomposes trip goals
│   ├── research_agent.py    # Part E – RAG + web search
│   └── booking_agent.py     # Part E – itinerary + API calls
│
├── memory/
│   ├── __init__.py
│   └── memory_manager.py    # Part C – buffer + summary memory
│
├── retrieval/
│   ├── __init__.py
│   ├── document_loader.py   # Part D – loads local docs
│   ├── embeddings.py        # Part D – embedding pipeline
│   └── rag_chain.py         # Part D – retrieval chain
│
├── graphs/
│   ├── __init__.py
│   └── travel_graph.py      # Part F – LangGraph state machine
│
├── tools/
│   ├── __init__.py
│   ├── weather_tool.py      # Part H – OpenWeatherMap API
│   ├── amadeus_tool.py      # Part H – Amadeus flight/hotel API
│   ├── mcp_filesystem.py    # Part G – Filesystem MCP
│   └── mcp_drive.py         # Part G – Google Drive MCP
│
└── data/
    ├── travel_guides/       # Local PDFs and markdown files
    │   ├── europe_visa_guide.md
    │   ├── packing_checklist.md
    │   └── budget_travel_tips.md
    └── itineraries/         # Saved output itineraries
```
