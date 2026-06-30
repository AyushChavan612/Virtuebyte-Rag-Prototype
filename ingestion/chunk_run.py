"""
chunk_run.py

CHUNKING STAGE ONLY. Takes the Document objects persisted by loader_run.py
and web_loader_run.py and splits them into smaller pieces ("nodes" in
LlamaIndex terminology) sized for embedding later.

This is intentionally a separate script from loading, per your call:
  loader_run.py / web_loader_run.py  -> produces documents.json / web_documents.json
  chunk_run.py (this file)            -> reads those, produces nodes.json
  (next stage, not built yet)         -> will read nodes.json, embed, store

Why a single chunking strategy for now (per your call):
  Using SentenceSplitter with one chunk_size/overlap for everything,
  regardless of source type (PDF, Word, web page, etc). This is the
  standard starting point - tune per-type later only if evaluation
  shows it's actually needed for your data.

Why SentenceSplitter specifically (not SemanticSplitterNodeParser):
  SemanticSplitterNodeParser decides chunk boundaries using embedding
  similarity, which means it needs an embedding model AT CHUNKING TIME -
  extra cost and complexity for a benefit you can't evaluate yet without
  a working baseline. SentenceSplitter is the standard, well-tested
  starting point; we can swap it later if retrieval quality demands it.

Change-detection note:
  This script re-chunks EVERY document in the docstore on every run,
  not just ones that changed since the last chunk_run. That's fine at
  your current scale (small file/page counts - chunking is cheap, it's
  pure text splitting, no API calls). If your corpus grows large enough
  that re-chunking everything becomes slow, the fix is to track a hash
  per doc_id here too (same pattern as the loaders) and only re-chunk
  changed ones - flag it if you want that added now instead of later.
"""

import json
import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
load_dotenv()  # reads .env in the current directory, if present

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FILE_DOCSTORE_PATH = Path(os.environ.get("KB_DOCSTORE_PATH", "./storage/documents.json"))
WEB_DOCSTORE_PATH = Path(os.environ.get("KB_WEB_DOCSTORE_PATH", "./storage/web_documents.json"))
NODES_OUTPUT_PATH = Path(os.environ.get("KB_NODES_PATH", "./storage/nodes.json"))

# Same settings for all document types, per your call. Tune these two
# numbers based on what you see once you inspect actual chunk output below.
CHUNK_SIZE = int(os.environ.get("KB_CHUNK_SIZE", 512))      # max tokens per chunk
CHUNK_OVERLAP = int(os.environ.get("KB_CHUNK_OVERLAP", 50))  # tokens repeated between chunks

# ---------------------------------------------------------------------------
# Loading documents back in from the docstore JSON files
# ---------------------------------------------------------------------------

def load_documents_from_docstore(path: Path, source_label: str) -> List[Document]:
    """Reads a docstore JSON file (written by loader_run.py or
    web_loader_run.py) and reconstructs LlamaIndex Document objects from it."""
    if not path.exists():
        print(f"[INFO] {path} doesn't exist yet - skipping {source_label} source.")
        return []

    with open(path, "r") as f:
        raw = json.load(f)

    documents = []
    for doc_id, entry in raw.items():
        documents.append(
            Document(
                text=entry["text"],
                doc_id=doc_id,
                metadata=entry.get("metadata", {}),
            )
        )

    print(f"Loaded {len(documents)} document(s) from {source_label} ({path})")
    return documents


def load_all_documents() -> List[Document]:
    file_docs = load_documents_from_docstore(FILE_DOCSTORE_PATH, "local files")
    web_docs = load_documents_from_docstore(WEB_DOCSTORE_PATH, "website")
    return file_docs + web_docs


# ---------------------------------------------------------------------------
# Metadata sanitizing - some readers (notably the .ppt path's PptxReader,
# observed on real data) dump heavy structural data into metadata instead
# of text: full table contents, chart series data, per-run formatting info.
# This must be fixed BEFORE chunking, not at the splitter level, because
# the bloat lives on the Document object itself.
# ---------------------------------------------------------------------------

# Metadata keys observed to carry large structural payloads rather than
# small descriptive tags. If you hit the same ValueError again with a
# different reader/format, the fix is almost always: add the offending
# key here, OR add a fold-into-text rule above for it if it's real content
# you don't want to lose (like we did for tables/charts).
HEAVY_METADATA_KEYS = {
    "text_sections", "tables", "charts", "structure", "runs",
    "extraction_errors", "extraction_warnings", "notes", "images",
}


def sanitize_document_metadata(doc: Document) -> Document:
    """Strips oversized structural fields out of metadata. Where the field
    contains real content (table rows, chart data) rather than noise, folds
    a readable version into the document's TEXT instead of discarding it -
    so chunking/embedding can actually see and search that content.
    """
    metadata = doc.metadata
    extra_text_parts = []

    # Tables: keep the actual data, just move it into text as a simple
    # readable layout instead of nested JSON sitting in metadata.
    for table in metadata.get("tables", []):
        rows = table.get("data", [])
        if rows:
            extra_text_parts.append(
                "\n".join(" | ".join(str(c) for c in row) for row in rows)
            )

    # Charts: keep the title and series labels/values as readable text;
    # drop the deeply nested formatting structure.
    for chart in metadata.get("charts", []):
        title = chart.get("title", "")
        series_info = chart.get("series_info", [])
        if title or series_info:
            extra_text_parts.append(f"[Chart: {title}] {json.dumps(series_info)}")

    if extra_text_parts:
        new_text = doc.text.rstrip() + "\n\n" + "\n\n".join(extra_text_parts)
        doc.set_content(new_text)  # Document.text is read-only in current
                                     # LlamaIndex - set_content() is the
                                     # correct way to update it.

    # Drop the heavy keys now that anything useful has been folded into text.
    # Mutating in place (rather than doc.metadata = {...}) is defensive:
    # if a future LlamaIndex version also guards metadata the way it now
    # guards .text, in-place mutation still works since it doesn't trigger
    # the attribute setter at all.
    for key in HEAVY_METADATA_KEYS:
        doc.metadata.pop(key, None)

    return doc


def sanitize_all_documents(documents: List[Document]) -> List[Document]:
    return [sanitize_document_metadata(doc) for doc in documents]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_documents(documents: List[Document]) -> List[TextNode]:
    """Splits documents into smaller nodes using SentenceSplitter.

    filename_as_id was already used at load time, so each Document's
    doc_id is stable (file path or URL). SentenceSplitter automatically
    carries that through to each resulting node's metadata via the
    SOURCE relationship, so you can always trace a chunk back to which
    file or page it came from.
    """
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
    return nodes


# ---------------------------------------------------------------------------
# Persisting nodes for the next stage (embedding - not built yet)
# ---------------------------------------------------------------------------

def save_nodes(nodes: List[TextNode]) -> None:
    """Writes nodes out as plain JSON, including which source document
    each node came from (for traceability back to the original file/page)."""
    serializable = []
    for node in nodes:
        source_doc_id = None
        if node.source_node is not None:
            source_doc_id = node.source_node.node_id

        serializable.append({
            "node_id": node.node_id,
            "text": node.text,
            "metadata": node.metadata,
            "source_doc_id": source_doc_id,
        })

    NODES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NODES_OUTPUT_PATH, "w") as f:
        json.dump(serializable, f, indent=2)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run() -> dict:
    documents = load_all_documents()

    if not documents:
        print("\nNo documents found. Run loader_run.py and/or web_loader_run.py first.")
        return {"documents_in": 0, "nodes_out": 0}

    print(f"Loaded {len(documents)} document(s) total. Sanitizing metadata...")
    documents = sanitize_all_documents(documents)

    print(f"\nChunking {len(documents)} document(s) "
          f"(chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP})...")

    nodes = chunk_documents(documents)

    print(f"\nProduced {len(nodes)} chunk(s) from {len(documents)} document(s) "
          f"({len(nodes) / len(documents):.1f} chunks/doc on average).")

    print("\nSample chunks:")
    for node in nodes[:5]:
        preview = node.text[:120].replace("\n", " ")
        source = node.metadata.get("file_name") or node.metadata.get("url") or "unknown source"
        print(f"  - [{source}] ({len(node.text)} chars) {preview}...")

    save_nodes(nodes)
    print(f"\nSaved all chunks to {NODES_OUTPUT_PATH}")

    return {"documents_in": len(documents), "nodes_out": len(nodes)}


if __name__ == "__main__":
    stats = run()
    print(f"\nSummary: {stats}")