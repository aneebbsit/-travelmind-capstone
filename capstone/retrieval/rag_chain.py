from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from config import LLM_MODEL, LLM_TEMPERATURE, TOP_K_RETRIEVAL, GROQ_API_KEY

RAG_PROMPT_TEMPLATE = """You are a knowledgeable travel assistant. Use the provided context
from our travel guides to answer the traveler's question accurately and concisely.
If the answer is not in the context, say so honestly.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_chain(vector_store: FAISS):
    llm = ChatGroq(model=LLM_MODEL, temperature=LLM_TEMPERATURE, api_key=GROQ_API_KEY)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K_RETRIEVAL})
    prompt = PromptTemplate(template=RAG_PROMPT_TEMPLATE, input_variables=["context", "question"])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return {"chain": chain, "retriever": retriever}


def query_rag(rag_obj: dict, question: str) -> dict:
    answer = rag_obj["chain"].invoke(question)
    docs = rag_obj["retriever"].invoke(question)
    sources = list({doc.metadata.get("source", "unknown") for doc in docs})
    return {"answer": answer, "sources": sources}
