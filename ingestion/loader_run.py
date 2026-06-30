"""
loader_run.py

LOADING STAGE ONLY. This does NOT chunk, embed, or write to any vector
database - that's intentionally left for later.

What this DOES do:
  1. Scans the data/ directory for all supported file types.
  2. Tracks a content hash for every file in a simple local JSON file
     (manifest.json) so it knows, on the next run, which files are:
       - NEW       (never seen before)
       - CHANGED   (content hash differs from last run)
       - UNCHANGED (skip - don't even bother re-parsing it)
       - DELETED   (was in the manifest, no longer on disk)
  3. Loads (parses) only the NEW and CHANGED files into Document objects.
  4. Prints a summary and saves the updated manifest for next time.

This manifest-based approach is a deliberately simple stand-in for what
LlamaIndex's IngestionPipeline docstore will do automatically once we
add chunking/embedding later. Building it this way now means you can
actually see and verify the change-detection logic working, in isolation,
before more moving parts get added.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
load_dotenv()  # reads .env in the current directory, if present

from llama_index.core import SimpleDirectoryReader, Document

from ingestion.loader import build_file_extractor_map

DATA_DIR = Path(os.environ.get("KB_DATA_DIR", "./data"))
MANIFEST_PATH = Path(os.environ.get("KB_MANIFEST_PATH", "./storage/manifest.json"))

# Where loaded Document objects get persisted so the chunking script
# (a separate process, run later) can read them back in. Without this,
# every Document only ever existed in memory for the lifetime of this
# script - chunking would have nothing to read.
DOCSTORE_PATH = Path(os.environ.get("KB_DOCSTORE_PATH", "./storage/documents.json"))

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv", ".pptx", ".ppt",
    ".txt", ".md", ".rtf", ".json", ".yaml", ".yml", ".xml", ".html", ".htm",
}


# ---------------------------------------------------------------------------
# Manifest handling (our simple "what have I seen before" tracker)
# ---------------------------------------------------------------------------

def load_manifest() -> Dict[str, str]:
    """Returns {file_path_str: content_hash} from the last run, or {} if
    this is the first run ever."""
    if not MANIFEST_PATH.exists():
        return {}
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)


def save_manifest(manifest: Dict[str, str]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


def hash_file(path: Path) -> str:
    """SHA-256 of file contents. Cheap, and means we only call this on
    files we're already touching - not a meaningful cost vs. parsing."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_data_dir() -> Dict[str, str]:
    """Returns {file_path_str: content_hash} for every supported file
    currently on disk, right now."""
    current = {}
    for path in DATA_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            current[str(path)] = hash_file(path)
    return current


def diff_against_manifest(
    current: Dict[str, str], previous: Dict[str, str]
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Compares current disk state against last run's manifest.
    Returns (new_files, changed_files, unchanged_files, deleted_files)."""
    new_files, changed_files, unchanged_files = [], [], []

    for path, current_hash in current.items():
        if path not in previous:
            new_files.append(path)
        elif previous[path] != current_hash:
            changed_files.append(path)
        else:
            unchanged_files.append(path)

    deleted_files = [path for path in previous if path not in current]

    return new_files, changed_files, unchanged_files, deleted_files


# ---------------------------------------------------------------------------
# Document persistence (this is the new piece - makes Documents survive
# between separate script runs, e.g. loader_run.py now, chunk_run.py later)
# ---------------------------------------------------------------------------

def load_existing_documents() -> Dict[str, dict]:
    """Returns {doc_id: {text, metadata}} for everything persisted by
    previous runs. Used so we can merge in new/changed docs without
    losing documents from files that didn't change this run."""
    if not DOCSTORE_PATH.exists():
        return {}
    with open(DOCSTORE_PATH, "r") as f:
        return json.load(f)


def save_documents(existing: Dict[str, dict], new_documents: List[Document],
                    deleted_paths: List[str]) -> None:
    """Merges newly-loaded documents into the persisted store, removes
    documents belonging to deleted files, and writes the result back out.

    Stored as plain JSON (doc_id -> {text, metadata}) rather than pickling
    LlamaIndex Document objects directly - keeps this human-inspectable
    and not tied to a specific LlamaIndex version being able to unpickle it.
    """
    # Remove entries for files that no longer exist on disk.
    # doc_id is the file path (filename_as_id=True), so this is a direct match.
    for path in deleted_paths:
        existing.pop(path, None)

    # Upsert: new/changed documents overwrite any prior entry with the same doc_id.
    for doc in new_documents:
        existing[doc.doc_id] = {
            "text": doc.text,
            "metadata": doc.metadata,
        }

    DOCSTORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCSTORE_PATH, "w") as f:
        json.dump(existing, f, indent=2)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_documents(file_paths: List[str]) -> List[Document]:
    """Parses only the given files (not the whole directory) using the
    extension->reader map. Returns one or more Document objects per file
    (some formats, like xlsx with multiple sheets, produce several)."""
    if not file_paths:
        return []

    reader = SimpleDirectoryReader(
        input_files=file_paths,
        file_extractor=build_file_extractor_map(),
        filename_as_id=True,
        raise_on_error=False,  # log + skip a bad file, don't kill the whole run
    )
    return reader.load_data(show_progress=True)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run() -> dict:
    previous_manifest = load_manifest()
    current_manifest = scan_data_dir()

    new_files, changed_files, unchanged_files, deleted_files = diff_against_manifest(
        current_manifest, previous_manifest
    )

    print(f"New:       {len(new_files)}")
    print(f"Changed:   {len(changed_files)}")
    print(f"Unchanged: {len(unchanged_files)} (skipped)")
    print(f"Deleted:   {len(deleted_files)}")

    files_to_load = new_files + changed_files
    documents = load_documents(files_to_load)

    print(f"\nLoaded {len(documents)} Document object(s) from {len(files_to_load)} file(s).")
    for doc in documents[:5]:  # just a peek, not the whole corpus
        preview = doc.text[:120].replace("\n", " ")
        print(f"  - [{doc.metadata.get('file_name', doc.doc_id)}] {preview}...")

    if deleted_files:
        print("\nDeleted since last run (you'll need to remove these from")
        print("the index yourself once we add a vector store):")
        for path in deleted_files:
            print(f"  - {path}")

    # Persist documents so chunk_run.py (a separate script, run later)
    # can read them back in. We merge into whatever was saved by prior
    # runs, so unchanged files' documents aren't lost just because they
    # weren't reloaded this time.
    existing_documents = load_existing_documents()
    save_documents(existing_documents, documents, deleted_files)

    # Update manifest: drop deleted files, keep current hashes for everything else
    save_manifest(current_manifest)

    return {
        "new": len(new_files),
        "changed": len(changed_files),
        "unchanged": len(unchanged_files),
        "deleted": len(deleted_files),
        "documents_loaded": len(documents),
    }


if __name__ == "__main__":
    stats = run()
    print(f"\nSummary: {stats}")