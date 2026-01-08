# ===================================================================
#  SELF REBUILD ENGINE — SMART CHUNKING + FULL FAISS RECONSTRUCTION
# ===================================================================
import os
import json
import time
import logging
from datetime import datetime
from pathlib import Path

import ollama
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# =======================
# CONFIGURATION
# =======================
VECTOR_DIR = Path("vectorstores/master_faiss")
REBUILD_LOG = Path("vectorstores/master_faiss/rebuild.log")
NEW_VECTOR_DIR = Path("vectorstores/rebuild_faiss")

os.makedirs(NEW_VECTOR_DIR, exist_ok=True)

EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
MODEL_BUILDER = "llama3.2:3b"

# Updated system prompt for reconstruction
SYSTEM_PROMPT_REBUILD = """
You are a deep project knowledge consolidator.

Your job:
- Analyze document chunks
- Understand topic boundaries
- Reconstruct missing details through reasoning (NO hallucination)
- Identify service, module, rules, tickets, code-blocks
- Infer relationships only if the chunk implies it
- Clean and simplify meaning
- Output a HIGHLY structured enriched chunk

Output EXACT JSON:
{
  "clean_text": "<rewritten refined chunk>",
  "service": "<inferred or ''>",
  "module": "<inferred or ''>",
  "category": "project | service | rule | ticket | code | transcript | other",
  "importance": 1-10
}

DO NOT output anything else.
"""

# =====================================================
#             SMART CHUNKING ENGINE (UPGRADED)
# =====================================================
def smart_chunk(text: str):
    """
    Rule-based + semantic based chunking
    More accurate than default splitter
    """
    rules = [
        "Service:",
        "Module:",
        "Ticket",
        "CR-",
        "Change Request",
        "API:",
        "Error:",
        "Root Cause",
        "Description:",
        "Implementation:",
        "Promotion Date",
        "Business Rule",
        "Architecture",
        "Workflow",
    ]

    # Step 1: Split by newline groups
    raw_blocks = text.split("\n\n")

    final_blocks = []
    buffer = ""

    for block in raw_blocks:
        if any(r in block for r in rules):
            if buffer.strip():
                final_blocks.append(buffer.strip())
            buffer = block
        else:
            buffer += "\n" + block

    if buffer.strip():
        final_blocks.append(buffer.strip())

    # Step 2: Clean too-small blocks
    clean_blocks = []
    for b in final_blocks:
        if len(b) < 80:
            if clean_blocks:
                clean_blocks[-1] += "\n" + b
            else:
                clean_blocks.append(b)
        else:
            clean_blocks.append(b)

    return clean_blocks


# =====================================================
#       LLM REWRITER — SELF LEARNING OF EACH CHUNK
# =====================================================
def llm_refine_chunk(text: str):
    payload = [
        {"role": "system", "content": SYSTEM_PROMPT_REBUILD},
        {"role": "user", "content": text},
    ]

    resp = ollama.chat(model=MODEL_BUILDER, messages=payload)
    out = resp["message"]["content"].strip()

    try:
        if out.startswith("```"):
            out = out.strip("`")
        return json.loads(out)
    except Exception:
        return {
            "clean_text": text,
            "service": "",
            "module": "",
            "category": "other",
            "importance": 5
        }


# =====================================================
#              FULL REBUILD FUNCTION
# =====================================================
def self_rebuild_faiss():
    logging.basicConfig(filename=REBUILD_LOG, level=logging.INFO)

    print("\n🔵 Starting FAISS self-rebuild...")
    logging.info("Starting FAISS self-rebuild")

    # ----------------------------------------------------
    # Load old FAISS
    # ----------------------------------------------------
    old_index_path = VECTOR_DIR / "index.faiss"
    if not old_index_path.exists():
        print("❌ No existing FAISS found.")
        logging.error("No existing FAISS found")
        return

    print("📥 Loading current FAISS index...")
    logging.info("Loading current FAISS index...")

    old_db = FAISS.load_local(str(VECTOR_DIR),
                              HuggingFaceEmbeddings(model_name=EMBED_MODEL),
                              allow_dangerous_deserialization=True)

    print("✔ Loaded.")
    logging.info("FAISS loaded")

    # ----------------------------------------------------
    # Extract all stored chunks
    # ----------------------------------------------------
    print("📤 Extracting stored documents...")
    logging.info("Extracting stored documents")

    all_docs = old_db.docstore._dict.values()
    total_docs = len(all_docs)

    print(f"📄 Found {total_docs} chunks")
    logging.info(f"Found {total_docs} chunks")

    refined_docs = []

    # ----------------------------------------------------
    # Process each document
    # ----------------------------------------------------
    for i, doc in enumerate(all_docs, start=1):
        print(f"\n🔍 Processing original chunk {i}/{total_docs}")
        logging.info(f"Processing chunk {i}/{total_docs}")

        raw = doc.page_content

        # Smart chunking
        small_chunks = smart_chunk(raw)
        print(f"   ➝ Smart-split into {len(small_chunks)} sub-chunks")
        logging.info(f"Smart-split into {len(small_chunks)} sub-chunks")

        # Refine each chunk by LLM
        for sub in small_chunks:
            refined = llm_refine_chunk(sub)
            
            cleaned_text = refined["clean_text"]
            cleaned_text = cleaned_text.strip()
            new_doc = Document(
                page_content=cleaned_text,
                metadata={
                    "service": refined["service"],
                    "module": refined["module"],
                    "category": refined["category"],
                    "importance": refined["importance"],
                }
            )

            refined_docs.append(new_doc)

            print(f"   ✔ Refined | cat={refined['category']} | imp={refined['importance']}")
            logging.info(f"Refined chunk: {refined}")

    # ----------------------------------------------------
    # BUILD NEW FAISS
    # ----------------------------------------------------
    print("\n🧱 Building NEW FAISS from refined knowledge...")
    logging.info("Building new FAISS...")

    embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    new_db = FAISS.from_documents(refined_docs, embedder)
    new_db.save_local(str(NEW_VECTOR_DIR))

    print("✅ NEW FAISS created successfully.")
    logging.info("New FAISS created successfully")

    print(f"📌 Stored in: {NEW_VECTOR_DIR}")
    print("⚠️ IMPORTANT: Switch your system to use the new FAISS path.")

    logging.info("Rebuild complete.")

if __name__ == "__main__":
    self_rebuild_faiss()
# ===================================================================
# Ready to call the function:
# self_rebuild_faiss()
# ===================================================================
