"""
web_loader_run.py

Pulls text content from a company website and tracks changes over time,
using the same "new / changed / unchanged" logic as the local file loader
(ingestion/loader_run.py) - just with a different source.

Confirmed assumptions for this implementation (per your answers):
  - The site is plain HTML (no JavaScript rendering needed) - so a plain
    HTTP request gets the real content, no headless browser required.
  - Under 50 pages - so a single sitemap-based run, no pagination/batching
    needed.

How it works:
  1. Fetch the site's sitemap.xml to discover all page URLs.
     (Falls back to crawling internal links from the homepage if no
     sitemap exists - see discover_urls_by_crawling().)
  2. Fetch each page's HTML.
  3. Extract clean main-content text using trafilatura (strips nav bars,
     footers, cookie banners, ads - keeps the actual article/page content).
  4. Hash the extracted text and compare against last run's manifest,
     same as the local file loader: new / changed / unchanged.
  5. Build Document objects for new/changed pages only.

This is a separate script from loader_run.py on purpose - local files and
web pages are different sources with different fetch mechanics, but they
can both feed into the same downstream chunking/embedding step later.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Set
from urllib.parse import urljoin, urlparse

from dotenv import load_dotenv
load_dotenv()  # reads .env in the current directory, if present

import requests
import trafilatura
from llama_index.core import Document

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_URL = os.environ.get("KB_WEBSITE_URL", "https://virtuebytech.com/")
MANIFEST_PATH = Path(os.environ.get("KB_WEB_MANIFEST_PATH", "./storage/web_manifest.json"))

# Where loaded web Document objects get persisted so the chunking script
# can read them back in later, same reasoning as the file loader.
DOCSTORE_PATH = Path(os.environ.get("KB_WEB_DOCSTORE_PATH", "./storage/web_documents.json"))

# Be a polite, identifiable crawler - some servers block default
# python-requests user agents outright.
HEADERS = {"User-Agent": "KnowledgeBaseBot/1.0 (+internal company tool)"}
REQUEST_TIMEOUT = 15        # seconds per page
DELAY_BETWEEN_REQUESTS = 1  # seconds - don't hammer their server


# ---------------------------------------------------------------------------
# Step 1: discover URLs
# ---------------------------------------------------------------------------

def discover_urls_via_sitemap(base_url: str) -> List[str]:
    """Tries the standard sitemap.xml location. Returns [] if not found,
    so the caller can fall back to crawling."""
    sitemap_url = urljoin(base_url, "/sitemap.xml")
    try:
        resp = requests.get(sitemap_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return []
    except requests.RequestException:
        return []

    # Minimal XML parsing - sitemap.xml is a flat list of <loc> tags.
    # Using a real XML parser rather than regex to handle namespaces correctly.
    from xml.etree import ElementTree
    try:
        root = ElementTree.fromstring(resp.content)
    except ElementTree.ParseError:
        return []

    urls = []
    for elem in root.iter():
        if elem.tag.endswith("loc") and elem.text:
            urls.append(elem.text.strip())

    return urls


def discover_urls_by_crawling(base_url: str, max_pages: int = 50) -> List[str]:
    """Fallback for sites with no sitemap.xml: starts at the homepage and
    follows internal links (same domain only) up to max_pages.

    This is intentionally a simple breadth-first crawl with no JS
    rendering, matching the 'plain HTML, under 50 pages' case. If the
    site later turns out to need JS rendering, this function is the one
    that would need a headless-browser swap - the rest of the pipeline
    doesn't change.
    """
    from bs4 import BeautifulSoup

    domain = urlparse(base_url).netloc
    seen: Set[str] = set()
    to_visit = [base_url]
    discovered = []

    # tech href

    while to_visit and len(discovered) < max_pages:
        url = to_visit.pop(0)
        if url in seen:
            continue
        seen.add(url)

        try:
            resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            time.sleep(DELAY_BETWEEN_REQUESTS)
            if resp.status_code != 200:
                continue
        except requests.RequestException:
            continue

        discovered.append(url)

        soup = BeautifulSoup(resp.text, "html.parser")
        for link in soup.find_all("a", href=True):
            next_url = urljoin(url, link["href"])
            next_url = next_url.split("#")[0]  # strip fragment identifiers
            if urlparse(next_url).netloc == domain and next_url not in seen:
                to_visit.append(next_url)

    return discovered


def discover_urls(base_url: str) -> List[str]:
    urls = discover_urls_via_sitemap(base_url)
    if urls:
        print(f"Found {len(urls)} URL(s) via sitemap.xml")
        return urls

    print("No sitemap.xml found - falling back to crawling internal links")
    urls = discover_urls_by_crawling(base_url)
    print(f"Found {len(urls)} URL(s) via crawling")
    return urls


# ---------------------------------------------------------------------------
# Step 2 + 3: fetch and extract clean text
# ---------------------------------------------------------------------------

def fetch_and_extract(url: str) -> Document | None:
    """Fetches one page and extracts its main content text, stripping
    navigation/footer/ads noise. Returns None if the fetch or extraction
    fails (logged, not raised - one bad page shouldn't kill the whole run)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            print(f"  [SKIP] {url} -> HTTP {resp.status_code}")
            return None
    except requests.RequestException as e:
        print(f"  [SKIP] {url} -> {e}")
        return None

    text = trafilatura.extract(resp.text, include_tables=True, include_links=False)
    if not text or not text.strip():
        print(f"  [SKIP] {url} -> no extractable content (likely a non-content page)")
        return None

    metadata = trafilatura.extract_metadata(resp.text)
    title = metadata.title if metadata and metadata.title else url

    return Document(
        text=text,
        doc_id=url,  # the URL itself is our stable, deterministic ID
        metadata={
            "source": "website",
            "url": url,
            "title": title,
        },
    )


# ---------------------------------------------------------------------------
# Change tracking (same pattern as the local file loader)
# ---------------------------------------------------------------------------

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_manifest() -> Dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)


def save_manifest(manifest: Dict[str, str]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


def load_existing_documents() -> Dict[str, dict]:
    """Returns {url: {text, metadata}} persisted by previous runs."""
    if not DOCSTORE_PATH.exists():
        return {}
    with open(DOCSTORE_PATH, "r") as f:
        return json.load(f)


def save_documents(existing: Dict[str, dict], new_documents: List[Document],
                    deleted_urls: List[str]) -> None:
    """Merges new/changed page documents into the persisted store and
    removes entries for pages no longer found on the site."""
    for url in deleted_urls:
        existing.pop(url, None)

    for doc in new_documents:
        existing[doc.doc_id] = {
            "text": doc.text,
            "metadata": doc.metadata,
        }

    DOCSTORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DOCSTORE_PATH, "w") as f:
        json.dump(existing, f, indent=2)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run() -> dict:
    previous_manifest = load_manifest()
    urls = discover_urls(BASE_URL)

    new_count = changed_count = unchanged_count = 0
    documents: List[Document] = []
    current_manifest: Dict[str, str] = {}

    print(f"\nFetching {len(urls)} page(s)...")
    for url in urls:
        doc = fetch_and_extract(url)
        time.sleep(DELAY_BETWEEN_REQUESTS)

        if doc is None:
            continue

        content_hash = hash_text(doc.text)
        current_manifest[url] = content_hash

        if url not in previous_manifest:
            new_count += 1
            documents.append(doc)
        elif previous_manifest[url] != content_hash:
            changed_count += 1
            documents.append(doc)
        else:
            unchanged_count += 1
            # unchanged - don't add to documents, nothing to re-process

    deleted_urls = [u for u in previous_manifest if u not in current_manifest]

    print(f"\nNew:       {new_count}")
    print(f"Changed:   {changed_count}")
    print(f"Unchanged: {unchanged_count} (skipped)")
    print(f"Deleted:   {len(deleted_urls)} (no longer found on site)")
    print(f"\nLoaded {len(documents)} Document object(s).")

    for doc in documents[:5]:
        preview = doc.text[:120].replace("\n", " ")
        print(f"  - [{doc.metadata['title']}] {preview}...")

    if deleted_urls:
        print("\nPages no longer found (removed from tracking; you'll")
        print("need to remove these from the index once a vector store exists):")
        for url in deleted_urls:
            print(f"  - {url}")

    existing_documents = load_existing_documents()
    save_documents(existing_documents, documents, deleted_urls)

    save_manifest(current_manifest)

    return {
        "new": new_count,
        "changed": changed_count,
        "unchanged": unchanged_count,
        "deleted": len(deleted_urls),
        "documents_loaded": len(documents),
    }


if __name__ == "__main__":
    stats = run()
    print(f"\nSummary: {stats}")