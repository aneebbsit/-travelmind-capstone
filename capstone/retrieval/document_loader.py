"""
retrieval/document_loader.py – Part D: Document Loading
"""

import os
from typing import List
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from config import TRAVEL_GUIDES_DIR


def load_local_documents() -> List[Document]:
    docs: List[Document] = []
    if not os.path.exists(TRAVEL_GUIDES_DIR):
        print(f"[DocumentLoader] Directory not found: {TRAVEL_GUIDES_DIR}")
        return docs

    for filename in os.listdir(TRAVEL_GUIDES_DIR):
        filepath = os.path.join(TRAVEL_GUIDES_DIR, filename)
        if filename.endswith((".md", ".txt")):
            try:
                loader = TextLoader(filepath, encoding="utf-8")
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["source"] = filename
                    doc.metadata["file_type"] = filename.split(".")[-1]
                docs.extend(loaded)
            except Exception as e:
                print(f"[DocumentLoader] Skipping {filename}: {e}")

    print(f"[DocumentLoader] Loaded {len(docs)} document(s).")
    return docs
