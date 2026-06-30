"""
query_run.py

RETRIEVAL + GENERATION (full RAG). This is the piece that actually lets
you ask a question and get an answer grounded in your knowledge base.

Pipeline so far:
  loader_run.py / web_loader_run.py  -> documents.json / web_documents.json
  chunk_run.py                        -> nodes.json
  embed_run.py                        -> vectors stored in Supabase
  query_run.py (this file)            -> ask a question, get an answer

How it works:
  1. Take your question.
  2. Embed it using the SAME Gemini embedding model used in embed_run.py
     (this part matters - if the embedding model doesn't match the one
     used to build the index, similarity scores are meaningless).
  3. Search Supabase for the most similar chunks (vector similarity).
  4. Feed those chunks + your question to a Gemini chat model.
  5. Print both the generated answer AND the raw retrieved chunks, so
     you can tell whether a bad answer is a retrieval problem (wrong
     chunks found) or a generation problem (right chunks, bad answer).

Why both retrieval AND generation are shown, not just the final answer:
  An LLM can sound confident even when it's working from irrelevant
  chunks. Seeing the retrieved chunks alongside the answer is the
  cheapest way to sanity-check whether retrieval is actually working.

Why gemini-2.5-flash for generation:
  gemini-2.0-flash (a common example in older tutorials) was shut down
  June 1, 2026. gemini-2.5-flash is the current generally-available,
  free-tier-friendly chat model as of this writing. If you want a
  cheaper/faster option, gemini-2.5-flash-lite is also current.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # reads .env in the current directory, if present

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import make_url

# ---------------------------------------------------------------------------
# Config - reuses the same settings embed_run.py used, since retrieval
# must use the identical embedding model/dimension the index was built with
# ---------------------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
EMBED_MODEL_NAME = os.environ.get("KB_EMBED_MODEL", "gemini-embedding-2-preview")
EMBED_DIM = int(os.environ.get("KB_EMBED_DIM", 3072))

# Chat/generation model - separate from the embedding model above.
# gemini-2.5-flash is current and free-tier friendly as of mid-2026.
CHAT_MODEL_NAME = os.environ.get("KB_CHAT_MODEL", "gemini-2.5-flash")

SUPABASE_CONNECTION_STRING = os.environ.get("SUPABASE_CONNECTION_STRING")
TABLE_NAME = os.environ.get("KB_VECTOR_TABLE", "kb_vectors")

# How many chunks to retrieve per question. More = more context for the
# LLM but also more tokens (cost) and more risk of irrelevant chunks
# diluting the answer. 5 is a reasonable starting point.
TOP_K = int(os.environ.get("KB_RETRIEVAL_TOP_K", 5))


# ---------------------------------------------------------------------------
# Setup (mirrors embed_run.py's setup, since we're querying the same index)
# ---------------------------------------------------------------------------

def build_embed_model() -> GoogleGenAIEmbedding:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file."
        )
    return GoogleGenAIEmbedding(model_name=EMBED_MODEL_NAME, api_key=GEMINI_API_KEY)


def build_chat_model() -> GoogleGenAI:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file."
        )
    return GoogleGenAI(model=CHAT_MODEL_NAME, api_key=GEMINI_API_KEY)


def build_vector_store() -> PGVectorStore:
    if not SUPABASE_CONNECTION_STRING:
        raise RuntimeError(
            "SUPABASE_CONNECTION_STRING is not set. Add it to your .env file."
        )
    url = make_url(SUPABASE_CONNECTION_STRING)
    return PGVectorStore.from_params(
        host=url.host,
        port=url.port,
        database=url.database,
        user=url.username,
        password=url.password,
        table_name=TABLE_NAME,
        embed_dim=EMBED_DIM,
        use_jsonb=True,
    )


# ---------------------------------------------------------------------------
# The actual query
# ---------------------------------------------------------------------------

def ask(question: str) -> None:
    embed_model = build_embed_model()
    llm = build_chat_model()
    vector_store = build_vector_store()

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # from_vector_store (not from_documents/nodes) since we're querying an
    # EXISTING index that embed_run.py already populated - this just
    # connects to it, it doesn't re-embed or re-insert anything.
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
        storage_context=storage_context,
    )

    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=TOP_K,
    )

    print(f"\nSearching for the {TOP_K} most relevant chunk(s) and generating an answer...\n")
    response = query_engine.query(question)

    print("=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(str(response))

    print("\n" + "=" * 70)
    print(f"RETRIEVED CHUNKS (top {TOP_K}, used to generate the answer above)")
    print("=" * 70)
    for i, node_with_score in enumerate(response.source_nodes, start=1):
        node = node_with_score.node
        score = node_with_score.score
        source = node.metadata.get("file_name") or node.metadata.get("url") or "unknown source"
        preview = node.text[:200].replace("\n", " ")
        print(f"\n[{i}] score={score:.3f} | source: {source}")
        print(f"    {preview}...")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask(question)
    else:
        print("Knowledge base Q&A. Type a question, or 'quit' to exit.\n")
        while True:
            question = input("Question: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            ask(question)
            print()