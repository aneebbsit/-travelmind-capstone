from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from config import LLM_MODEL, LLM_TEMPERATURE, GROQ_API_KEY


class MemoryManager:
    def __init__(self, use_summary: bool = False):
        self.use_summary = use_summary
        self.chat_history = InMemoryChatMessageHistory()
        self._summary: str = ""
        self._turn_count: int = 0
        self.llm = ChatGroq(model=LLM_MODEL, temperature=LLM_TEMPERATURE, api_key=GROQ_API_KEY) if use_summary else None

    def save_interaction(self, human_message: str, ai_message: str) -> None:
        self.chat_history.add_user_message(human_message)
        self.chat_history.add_ai_message(ai_message)
        self._turn_count += 1
        if self.use_summary and self._turn_count % 6 == 0:
            self._update_summary()

    def _update_summary(self) -> None:
        if not self.llm:
            return
        messages = self.chat_history.messages
        history_text = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}" for m in messages
        )
        result = self.llm.invoke(f"Summarize this travel planning conversation in 3-4 sentences:\n\n{history_text}")
        self._summary = result.content
        recent = self.chat_history.messages[-2:]
        self.chat_history.clear()
        for msg in recent:
            if isinstance(msg, HumanMessage):
                self.chat_history.add_user_message(msg.content)
            else:
                self.chat_history.add_ai_message(msg.content)

    def load_buffer(self) -> list:
        return self.chat_history.messages

    def load_summary(self) -> str:
        return self._summary

    def clear(self) -> None:
        self.chat_history.clear()
        self._summary = ""
        self._turn_count = 0

    def get_context_string(self) -> str:
        parts = []
        if self._summary:
            parts.append(f"Conversation summary:\n{self._summary}")
        recent = self.chat_history.messages[-6:]
        if recent:
            formatted = "\n".join(
                f"{'User' if isinstance(m, HumanMessage) else 'TravelMind'}: {m.content}" for m in recent
            )
            parts.append(f"Recent messages:\n{formatted}")
        return "\n\n".join(parts) if parts else "No prior conversation."
