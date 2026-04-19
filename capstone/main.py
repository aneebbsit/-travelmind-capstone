"""
main.py – TravelMind Entry Point

Part B: Basic Chatbot
Part C: Memory (ConversationBufferMemory + ConversationSummaryMemory)
Part D: RAG over local travel guide documents
Part E: Multi-agent system (Planner, Research, Booking)
Part F: LangGraph state machine
Part G: MCP servers (Filesystem, Google Drive)
Part H: External APIs (OpenWeatherMap, Amadeus)

Run:
    python main.py

Or with summary memory enabled:
    python main.py --memory summary
"""

import argparse
import sys
import os


def check_env():
    """Warn if required environment variables are missing."""
    missing = []
    for var in ["GROQ_API_KEY"]:
        if not os.getenv(var):
            missing.append(var)
    if missing:
        print(f"\n⚠️  Missing environment variables: {', '.join(missing)}")
        print("   Copy .env.example to .env and fill in your keys.\n")
        sys.exit(1)


def build_welcome_banner() -> str:
    return """
╔══════════════════════════════════════════════════════╗
║         ✈  TravelMind – AI Travel Planner  ✈         ║
╚══════════════════════════════════════════════════════╝

 I can help you plan a complete trip — flights, hotels,
 weather, visa info, packing tips, and a day-by-day plan.

 Example: "Plan a 10-day trip to Tokyo in April for 2 people,
           budget around $4,000. We love food and hiking."

 Commands:
   history  – show conversation summary
   clear    – start a new conversation
   trips    – list saved itineraries
   quit     – exit
"""


def main():
    parser = argparse.ArgumentParser(description="TravelMind – AI Travel Planner")
    parser.add_argument(
        "--memory",
        choices=["buffer", "summary"],
        default="buffer",
        help="Memory strategy: 'buffer' (default) or 'summary'",
    )
    args = parser.parse_args()

    # Environment check
    check_env()

    print("🔧 Initializing TravelMind...")

    # ── Part C: Memory ─────────────────────────────────────────────
    from memory.memory_manager import MemoryManager
    memory = MemoryManager(use_summary=(args.memory == "summary"))
    print(f"   ✔ Memory strategy: {args.memory}")

    # ── Part D: RAG pipeline ───────────────────────────────────────
    from retrieval.document_loader import load_local_documents
    from retrieval.embeddings import get_or_build_vector_store
    docs = load_local_documents()
    vector_store = get_or_build_vector_store(docs)
    print(f"   ✔ RAG pipeline ready ({len(docs)} document(s) indexed)")

    # ── Part F: LangGraph workflow ─────────────────────────────────
    from graphs.travel_graph import build_travel_graph, run_graph
    app = build_travel_graph(vector_store)
    print("   ✔ LangGraph workflow compiled")

    # ── MCP: Filesystem (for listing saved trips) ──────────────────
    from tools.mcp_filesystem import FilesystemMCP
    filesystem = FilesystemMCP()

    print(build_welcome_banner())

    # ── Part B: Basic chatbot REPL ─────────────────────────────────
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nSafe travels! ✈")
            break

        if not user_input:
            continue

        # Built-in commands
        if user_input.lower() == "quit":
            print("Safe travels! ✈")
            break

        elif user_input.lower() == "clear":
            memory.clear()
            print("TravelMind: Conversation cleared. Where would you like to go?\n")
            continue

        elif user_input.lower() == "history":
            ctx = memory.get_context_string()
            print(f"\n── Conversation Context ──\n{ctx}\n")
            continue

        elif user_input.lower() == "trips":
            trips = filesystem.list_itineraries()
            if not trips:
                print("TravelMind: No saved itineraries yet.\n")
            else:
                print("\n── Saved Itineraries ──")
                for t in trips:
                    print(f"  • {t['trip_name']} (saved {t['saved_at'][:10]})")
                print()
            continue

        # ── Run the full LangGraph pipeline ────────────────────────
        print("\nTravelMind: ", end="", flush=True)
        try:
            response = run_graph(app, user_input, memory)
            print(response)
        except Exception as e:
            error_msg = f"Something went wrong: {e}\nPlease try rephrasing your request."
            print(error_msg)
            memory.save_interaction(user_input, error_msg)

        print()


if __name__ == "__main__":
    main()
