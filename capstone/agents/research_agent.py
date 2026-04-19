from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from retrieval.rag_chain import build_rag_chain, query_rag
from config import LLM_MODEL, LLM_TEMPERATURE, GROQ_API_KEY

RESEARCH_SYSTEM = """You are a travel research specialist for TravelMind.
Synthesize the research results into a clear, traveler-friendly brief.
Keep tone helpful and direct. Use short paragraphs. Do not invent information."""

RESEARCH_HUMAN = """Trip context:\n{trip_summary}\n\nResearch results:\n{rag_results}\n\nWrite a concise research brief covering visa info, packing tips, and budget advice. Under 400 words."""


class ResearchAgent:
    def __init__(self, vector_store: FAISS):
        self.rag_obj = build_rag_chain(vector_store)
        self.llm = ChatGroq(model=LLM_MODEL, temperature=LLM_TEMPERATURE, api_key=GROQ_API_KEY)
        self.prompt = ChatPromptTemplate.from_messages([("system", RESEARCH_SYSTEM), ("human", RESEARCH_HUMAN)])
        self.synthesis_chain = self.prompt | self.llm | StrOutputParser()

    def _build_queries(self, plan: dict) -> list:
        destination = plan.get("destination_city", "the destination")
        country = plan.get("destination_country", "")
        queries = []
        if plan.get("needs_visa_info"):
            queries.append(f"visa requirements for {country or destination}")
        if plan.get("needs_packing_advice"):
            queries.append(f"packing checklist for {plan.get('trip_type', 'leisure')} travel")
        if plan.get("needs_budget_tips"):
            queries.append("budget travel tips flights accommodation food")
        queries.append(f"travel tips {destination}")
        return queries

    def research(self, plan: dict, trip_summary: str) -> dict:
        queries = self._build_queries(plan)
        print(f"[ResearchAgent] Running {len(queries)} RAG queries...")
        all_results, all_sources = [], set()
        for query in queries:
            result = query_rag(self.rag_obj, query)
            all_results.append(f"Q: {query}\nA: {result['answer']}")
            all_sources.update(result.get("sources", []))
        brief = self.synthesis_chain.invoke({"trip_summary": trip_summary, "rag_results": "\n\n---\n\n".join(all_results)})
        print(f"[ResearchAgent] Brief generated.")
        return {"brief": brief, "sources": list(all_sources)}

    def answer_followup(self, question: str) -> str:
        return query_rag(self.rag_obj, question)["answer"]
