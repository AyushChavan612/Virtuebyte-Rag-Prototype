"""
embed_run.py

EMBEDDING STAGE. Reads the chunks ("nodes") produced by chunk_run.py,
turns each chunk's text into a vector using Google's Gemini embedding
model, and stores the result in your Supabase Postgres database via
the pgvector extension.

Pipeline so far:
  loader_run.py / web_loader_run.py  -> documents.json / web_documents.json
  chunk_run.py                        -> nodes.json
  embed_run.py (this file)            -> writes vectors into Supabase

Why Gemini, not OpenAI:
  You have a Gemini API key, not an OpenAI one. LlamaIndex's current
  package for this is llama-index-embeddings-google-genai (the older
  llama-index-embeddings-gemini package is deprecated). Model used:
  gemini-embedding-2-preview.

IMPORTANT - embedding dimension:
  Gemini's gemini-embedding-2-preview outputs 3072 dimensions by
  default. This is DIFFERENT from OpenAI's commonly-seen 1536 - if
  you've seen tutorials online using embed_dim=1536, that's almost
  always written for OpenAI and will NOT match Gemini's output.
  Getting this number wrong causes a hard failure when inserting into
  Postgres (the vector column has a fixed dimension), not a silent
  bug - so if you ever change embedding models later, this number
  MUST be updated to match, and you'd need a new table (or to wipe
  the existing one) since existing vectors would have the wrong shape.

Why Supabase works here with no extra setup beyond what you already did:
  Supabase IS Postgres, with the pgvector extension enabled via their
  dashboard. PGVectorStore just needs your Supabase connection string -
  it doesn't know or care that it's "Supabase" specifically.
"""

import json
import os
import time
from pathlib import Path
from typing import List, Set

from dotenv import load_dotenv
load_dotenv()  # reads .env in the current directory, if present

from llama_index.core.schema import TextNode
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import make_url

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

NODES_PATH = Path(os.environ.get("KB_NODES_PATH", "./storage/nodes.json"))

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
EMBED_MODEL_NAME = os.environ.get("KB_EMBED_MODEL", "gemini-embedding-2-preview")

# 3072 is gemini-embedding-2-preview's default output size. Do not copy
# 1536 from OpenAI-based tutorials - it will not match.
EMBED_DIM = int(os.environ.get("KB_EMBED_DIM", 3072))

# Read from your Supabase "Session pooler" connection string.
# Expected format:
#   postgresql://postgres.xxxx:[PASSWORD]@aws-0-region.pooler.supabase.com:5432/postgres
SUPABASE_CONNECTION_STRING = os.environ.get("SUPABASE_CONNECTION_STRING")

TABLE_NAME = os.environ.get("KB_VECTOR_TABLE", "kb_vectors")

# How many chunks to embed per API call, and how long to pause between
# calls. Gemini's free tier has a fairly low requests-per-minute limit -
# these defaults are conservative on purpose to avoid hitting it. If you
# have a paid plan with higher limits, you can raise BATCH_SIZE and lower
# DELAY_BETWEEN_BATCHES via the .env file.
BATCH_SIZE = int(os.environ.get("KB_EMBED_BATCH_SIZE", 10))
DELAY_BETWEEN_BATCHES = float(os.environ.get("KB_EMBED_BATCH_DELAY", 2.0))  # seconds


# ---------------------------------------------------------------------------
# Loading nodes back in from chunk_run.py's output
# ---------------------------------------------------------------------------

def load_nodes() -> List[TextNode]:
    if not NODES_PATH.exists():
        raise FileNotFoundError(
            f"{NODES_PATH} not found. Run chunk_run.py first - "
            "embedding needs chunks to embed."
        )

    with open(NODES_PATH, "r") as f:
        raw = json.load(f)

    nodes = []
    for entry in raw:
        node = TextNode(
            text=entry["text"],
            id_=entry["node_id"],
            metadata=entry.get("metadata", {}),
        )
        nodes.append(node)

    print(f"Loaded {len(nodes)} chunk(s) from {NODES_PATH}")
    return nodes


# ---------------------------------------------------------------------------
# Resumability: check what's already in Supabase so re-runs (e.g. after a
# rate-limit crash) don't re-embed and duplicate chunks that already
# succeeded. This is the fix for the exact problem you just hit.
#
# Note: PGVectorStore.get_nodes() is NOT reliable for this across versions
# (some report NotImplementedError, others inconsistent results) - so we
# query the underlying Postgres table directly with plain SQL instead of
# going through LlamaIndex's abstraction for this one check.
# ---------------------------------------------------------------------------

def get_existing_node_ids() -> Set[str]:
    """Returns the set of node_ids already stored in the vector table,
    by querying Postgres directly. If the table doesn't exist yet (first
    run ever), returns an empty set rather than crashing - PGVectorStore
    creates the table automatically on first insert.
    """
    import psycopg2

    url = make_url(SUPABASE_CONNECTION_STRING)
    # PGVectorStore prefixes the table name with "data_" internally.
    actual_table_name = f"data_{TABLE_NAME}"

    try:
        conn = psycopg2.connect(
            host=url.host, port=url.port, dbname=url.database,
            user=url.username, password=url.password,
        )
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
                "WHERE table_name = %s)",
                (actual_table_name,),
            )
            table_exists = cur.fetchone()[0]
            if not table_exists:
                return set()

            # Don't assume the node-id column name - confirm it exists on
            # this table first, so a wrong guess fails loudly and clearly
            # instead of silently returning an empty set.
            cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = %s",
                (actual_table_name,),
            )
            columns = {row[0] for row in cur.fetchall()}

            id_column = "node_id" if "node_id" in columns else None
            if id_column is None:
                print(f"[WARN] Expected a 'node_id' column on {actual_table_name} "
                      f"but found columns: {sorted(columns)}. Skipping the "
                      "duplicate-check - re-running may insert duplicates. "
                      "Tell Claude the actual column list if you see this.")
                return set()

            cur.execute(f'SELECT "{id_column}" FROM "{actual_table_name}"')
            return {row[0] for row in cur.fetchall()}
    except Exception as e:
        print(f"[INFO] Could not check existing rows (treating as first run): {e}")
        return set()


# ---------------------------------------------------------------------------
# Embedding model setup
# ---------------------------------------------------------------------------

def build_embed_model() -> GoogleGenAIEmbedding:
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a key from https://aistudio.google.com/apikey and set it with:\n"
            "  export GEMINI_API_KEY=your_key_here"
        )
    return GoogleGenAIEmbedding(
        model_name=EMBED_MODEL_NAME,
        api_key=GEMINI_API_KEY,
    )


# ---------------------------------------------------------------------------
# Vector store setup (Supabase Postgres + pgvector)
# ---------------------------------------------------------------------------

def build_vector_store() -> PGVectorStore:
    if not SUPABASE_CONNECTION_STRING:
        raise RuntimeError(
            "SUPABASE_CONNECTION_STRING environment variable is not set.\n"
            "Get it from Supabase: Project > Connect > Session pooler.\n"
            "  export SUPABASE_CONNECTION_STRING='postgresql://postgres.xxxx:"
            "yourpassword@aws-0-region.pooler.supabase.com:5432/postgres'"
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
        use_jsonb=True,       # better metadata filtering support than plain json
        hnsw_kwargs={          # standard, reasonable defaults for HNSW indexing
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )


def embed_batch_with_retry(batch: List[TextNode], storage_context: StorageContext,
                            embed_model: GoogleGenAIEmbedding, max_retries: int = 3) -> None:
    """Embeds and inserts one batch, retrying with increasing delays if we
    hit a rate limit mid-batch. Smaller batches make this less likely, but
    don't eliminate it entirely - this is the safety net underneath that.
    """
    for attempt in range(1, max_retries + 1):
        try:
            VectorStoreIndex(
                nodes=batch,
                storage_context=storage_context,
                embed_model=embed_model,
                show_progress=False,
            )
            return
        except Exception as e:
            is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if not is_rate_limit or attempt == max_retries:
                raise
            wait = 15 * attempt  # 15s, 30s, 45s
            print(f"    Rate limited mid-batch (attempt {attempt}/{max_retries}). "
                  f"Waiting {wait}s before retrying...")
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run() -> dict:
    nodes = load_nodes()

    if not nodes:
        print("No chunks to embed. Run chunk_run.py first.")
        return {"chunks_in": 0, "embedded": 0, "skipped": 0}

    print(f"Setting up Gemini embedding model ({EMBED_MODEL_NAME}, dim={EMBED_DIM})...")
    embed_model = build_embed_model()

    print(f"Connecting to Supabase (table: {TABLE_NAME})...")
    vector_store = build_vector_store()

    # Skip chunks that are already embedded and stored - makes re-running
    # after a rate-limit crash (or any interruption) safe and cheap, since
    # it won't re-spend API quota on chunks that already succeeded.
    print("Checking what's already stored in Supabase...")
    existing_ids = get_existing_node_ids()
    nodes_to_embed = [n for n in nodes if n.node_id not in existing_ids]

    already_done = len(nodes) - len(nodes_to_embed)
    if already_done:
        print(f"Skipping {already_done} chunk(s) already embedded in a previous run.")

    if not nodes_to_embed:
        print("Nothing new to embed - all chunks are already stored.")
        return {"chunks_in": len(nodes), "embedded": 0, "skipped": already_done}

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print(f"\nEmbedding {len(nodes_to_embed)} chunk(s) in batches of {BATCH_SIZE} "
          f"with a {DELAY_BETWEEN_BATCHES}s pause between batches "
          "(keeps us under Gemini's rate limit)...")

    embedded_count = 0
    for i in range(0, len(nodes_to_embed), BATCH_SIZE):
        batch = nodes_to_embed[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(nodes_to_embed) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"  Batch {batch_num}/{total_batches} ({len(batch)} chunk(s))...")

        # Each call here embeds + inserts just this one small batch, so if
        # something fails partway through the whole run, everything before
        # this batch is already safely in Supabase - re-running only
        # re-attempts what didn't make it in yet (handled by the
        # existing_ids check above).
        embed_batch_with_retry(batch, storage_context, embed_model)

        embedded_count += len(batch)

        if i + BATCH_SIZE < len(nodes_to_embed):
            time.sleep(DELAY_BETWEEN_BATCHES)

    print(f"\nDone. {embedded_count} chunk(s) embedded and stored in "
          f"Supabase table '{TABLE_NAME}'.")
    if already_done:
        print(f"({already_done} chunk(s) were already there from a previous run.)")

    return {"chunks_in": len(nodes), "embedded": embedded_count, "skipped": already_done}


if __name__ == "__main__":
    stats = run()
    print(f"\nSummary: {stats}")