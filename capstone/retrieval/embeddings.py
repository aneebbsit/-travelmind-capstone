import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP, VECTOR_STORE_PATH


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[Embeddings] Produced {len(chunks)} chunks from {len(documents)} document(s).")
    return chunks


def build_vector_store(chunks: List[Document]) -> FAISS:
    print("[Embeddings] Loading embedding model (first time may take a minute)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    os.makedirs(os.path.dirname(VECTOR_STORE_PATH) if os.path.dirname(VECTOR_STORE_PATH) else ".", exist_ok=True)
    vector_store.save_local(VECTOR_STORE_PATH)
    print(f"[Embeddings] FAISS index saved.")
    return vector_store


def load_vector_store():
    if os.path.exists(VECTOR_STORE_PATH):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        store = FAISS.load_local(
            VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True,
        )
        print(f"[Embeddings] Loaded existing FAISS index.")
        return store
    return None


def get_or_build_vector_store(documents: List[Document]) -> FAISS:
    store = load_vector_store()
    if store is None:
        chunks = chunk_documents(documents)
        store = build_vector_store(chunks)
    return store
