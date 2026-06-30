# Knowledge Base — Document Loading Stage

**Scope of this stage: loading ONLY.** No chunking, no embedding, no
vector database. We're adding those one at a time, later, on purpose.

This stage answers one question: *"Can I reliably read every file type
I have, and know which ones are new/changed/deleted since last time?"*

---

## 1. What you need installed

**Python 3.10 or newer.** Check with:
```bash
python3 --version
```

**LibreOffice** — only required if you have legacy `.doc` or `.ppt` files
(the old pre-2007 binary Office formats, not `.docx`/`.pptx`). It's used
to convert them before parsing, since no pure-Python library reads them
reliably.

```bash
sudo apt-get install libreoffice      # Ubuntu / Debian / WSL
brew install libreoffice               # macOS
```

If you don't have any `.doc`/`.ppt` files, skip this — the code will
just print a warning and continue without breaking.

That's it for system-level installs. No database, no API keys needed
for this stage.

---

## 2. Step-by-step setup

```bash
# 1. Go into the project folder
cd kb_project

# 2. Create an isolated Python environment for this project
python3 -m venv venv

# 3. Activate it — you must do this every time you open a new terminal
#    and want to work on this project
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 4. Install the Python packages this project needs
pip install -r requirements.txt

# 5. Create your .env file from the template, then fill in your real
#    values (API keys, Supabase connection string, website URL, etc.)
cp .env.example .env
# now open .env in any text editor and fill in the blank values

# 6. Put your real documents into the data/ folder
cp /path/to/your/files/* data/
```

**Important:** `.env` holds real secrets (your Gemini API key, your
Supabase password). It's already excluded via `.gitignore` so it won't
get committed if you put this in git — never share its contents or
paste it into a chat.

Every script (`loader_run.py`, `web_loader_run.py`, `chunk_run.py`,
`embed_run.py`) automatically reads `.env` on startup via
`python-dotenv` — you don't need to `export` anything manually or
re-run any command before running the scripts below.

You should now have a folder structure like:

```
kb_project/
├── data/                  ← your actual documents go here
├── ingestion/
│   ├── loaders.py         ← maps each file extension to its parser
│   └── loader_run.py      ← the script you actually run
├── requirements.txt
└── README.md
```

---

## 3. How to run it

```bash
python -m ingestion.loader_run
```

That's the whole command. Run it again any time you add, edit, or
remove files in `data/`.

### What you'll see on first run (everything is "new"):

```
New:       8
Changed:   0
Unchanged: 0 (skipped)
Deleted:   0

Loaded 8 Document object(s) from 8 file(s).
  - [report.pdf] Q3 revenue grew 12% driven primarily by...
  - [policy.docx] Company remote work policy effective...
  ...

Summary: {'new': 8, 'changed': 0, 'unchanged': 0, 'deleted': 0, 'documents_loaded': 8}
```

### What you'll see if you run it again with no changes:

```
New:       0
Changed:   0
Unchanged: 8 (skipped)
Deleted:   0

Loaded 0 Document object(s) from 0 file(s).
```

Nothing gets re-parsed. That's the point — once chunking/embedding get
added later, this is what saves you from re-processing your whole corpus
every single run.

### What happens if you edit a file and add a new one:

```
New:       1
Changed:   1
Unchanged: 7 (skipped)
Deleted:   0

Loaded 2 Document object(s) from 2 file(s).
```

Only the new + changed files get parsed. The other 7 are skipped entirely.

### What happens if you delete a file:

```
New:       0
Changed:   0
Unchanged: 7 (skipped)
Deleted:   1

Deleted since last run (you'll need to remove these from
the index yourself once we add a vector store):
  - data/old_policy.pdf
```

Right now there's no vector store, so "deleted" just means: noted, and
removed from the tracking manifest. Once we add the vector store stage,
this is the list we'll use to remove those vectors too.

---

## 4. What this handles, concretely

| File type | Extension(s) | How it's parsed |
|---|---|---|
| PDF | `.pdf` | LlamaIndex's `PDFReader` |
| Word | `.docx` | `DocxReader` (python-docx under the hood) |
| Word (legacy) | `.doc` | Converted to `.docx` via LibreOffice, then parsed |
| Excel | `.xlsx`, `.xls` | Custom reader (openpyxl) — each sheet becomes its own document, formatted as a table |
| CSV | `.csv` | `CSVReader` |
| PowerPoint | `.pptx` | `PptxReader` |
| PowerPoint (legacy) | `.ppt` | Converted to `.pptx` via LibreOffice, then parsed |
| Plain text | `.txt` | Read as-is |
| Markdown | `.md` | `MarkdownReader` |
| Rich Text | `.rtf` | `RTFReader` |
| JSON | `.json` | Currently read as raw text (see note below) |
| YAML | `.yaml`, `.yml` | Custom reader — parsed then re-formatted as clean text |
| XML | `.xml` | `XMLReader` |
| HTML | `.html`, `.htm` | `HTMLTagReader` (strips tags, keeps text) |

**On every run, for every file in `data/`, it decides:**
- **New** → never seen this file path before → parse it
- **Changed** → file content's hash differs from last run → re-parse it
- **Unchanged** → hash matches last run exactly → skip, don't even open the file
- **Deleted** → was tracked before, isn't on disk anymore → flagged, removed from tracking

Change detection is based on a SHA-256 hash of file *content*, not the
filename or modified-date — so renaming a file's timestamp without
changing its content won't trigger a false "changed."

---

## 5b. Source 2: the company website

A separate script, `ingestion/web_loader_run.py`, pulls text content
from the company's public website. This is a different source from
local files, so it has its own script and its own manifest file — but
uses the exact same new/changed/unchanged/deleted logic.

**How it works:**
1. Tries `https://yoursite.com/sitemap.xml` first to get a list of every
   page. Most sites have one.
2. If there's no sitemap, falls back to crawling: starts at the homepage
   and follows internal links (same domain only), up to 50 pages.
3. Fetches each page's HTML and extracts just the main content text
   (via `trafilatura`) — stripping navigation bars, footers, cookie
   banners, and ads.
4. Hashes the extracted text and compares to last run, same as local files.
5. Only new/changed pages get turned into Document objects.

**Set the website URL in your `.env` file:**
```
KB_WEBSITE_URL=https://www.thecompany.com
```

**Run it:**
```bash
python -m ingestion.web_loader_run
```

You'll see the same kind of output as the file loader — counts of
new/changed/unchanged/deleted pages, plus a preview of what got loaded.

**Important assumption baked into this script** (confirmed with you):
the site renders plain HTML — no JavaScript framework needed to see the
real content. If that ever turns out to be wrong for some pages (text
looks garbled, mostly empty, or missing things you can see in a browser),
say so — that would mean switching the fetch step to a headless browser
for those pages, which is a bigger change than just a config tweak.

**Run it on a schedule** the same way as the file loader (cron / Airflow /
etc.) — e.g. once a day, since website content usually doesn't change
as often as your internal documents.

---

## 5. What this does NOT do (on purpose, for now)

- No chunking (splitting documents into smaller pieces)
- No embeddings (turning text into vectors)
- No vector database / storage of any kind beyond the lightweight
  `storage/manifest.json` change-tracking file
- No retrieval or search — there's nothing to search yet, just loading

We'll tackle chunking next, once you're happy this loading stage is
solid.

---

## 6. Things I haven't been able to test myself

I don't have the ability to run `pip install` or execute this code in
my own environment, so I'm flagging what to double-check on your end
before trusting it on your real files:

1. **The legacy `.doc`/`.ppt` → LibreOffice conversion path** — test it
   on one real `.doc` file first, not your whole archive.
2. **`.xls` handling** — the `XLSXReader` uses `openpyxl`, which can
   only read **modern** `.xlsx`-format files, even if they happen to
   have an `.xls` extension. If you have *true* legacy binary `.xls`
   files, this will fail on them — tell me if that applies to you and
   I'll add a separate `xlrd`-based path.
3. **`.json` handling** — right now it's just read as raw text. If your
   JSON files are structured data (not prose) — e.g. nested records —
   you'll probably want a smarter JSON reader that flattens the
   structure. Flag this if it matters and we can swap it in.
4. **The website crawl fallback (`discover_urls_by_crawling`)** — only
   exercised if the site has no `sitemap.xml`. I haven't run this against
   a real site. If it's used, sanity-check the discovered URL list before
   trusting it (it could pick up things like a blog's tag pages or paginated
   archives you didn't actually want included).
5. **`trafilatura`'s extraction quality** — it's a well-regarded library
   for stripping nav/ads/footers, but extraction quality varies per site
   design. Spot-check 2-3 pages' extracted text against what you see in
   a browser before trusting the full run.

---

## 7. Chunking stage (new)

A separate script, `ingestion/chunk_run.py`, picks up where loading
leaves off. It reads the documents persisted by `loader_run.py` and
`web_loader_run.py`, and splits them into smaller pieces ("nodes")
sized for embedding later.

**Why a separate persistence step had to be added to loading first:**
previously, `Document` objects only existed in memory for the lifetime
of `loader_run.py`'s execution — once it finished, they were gone.
Since chunking is now its own script, run separately, loading had to
start *saving* its output somewhere chunking can read it back from.
That's what `storage/documents.json` (from local files) and
`storage/web_documents.json` (from the website) are — plain JSON,
human-readable, containing every loaded document's text + metadata.

**Run order matters:**
```bash
python -m ingestion.loader_run       # loads files, writes documents.json
python -m ingestion.web_loader_run   # loads website, writes web_documents.json
python -m ingestion.chunk_run        # reads both, writes nodes.json
```

**What chunking does:**
- Reads every document from both docstore files
- Splits each one into chunks using `SentenceSplitter` (chunk_size=512,
  chunk_overlap=50 by default — same settings for every document type,
  per your call to keep this simple to start)
- Each chunk keeps a link back to which original file/page it came from
- Saves all chunks to `storage/nodes.json`

**Why these specific defaults:** 512 tokens is a commonly-used starting
chunk size — large enough to hold a meaningful unit of context, small
enough to stay precise for retrieval. 50 tokens of overlap means
consecutive chunks share a bit of text, so an idea that spans a chunk
boundary doesn't get cut off and lost entirely. These aren't tuned to
your specific data yet — they're a reasonable starting point you can
adjust once you see real retrieval results.

**Why chunking re-processes everything each run, not just changes:**
unlike loading (which skips unchanged files), chunking currently
re-chunks every document every time you run it. At your scale this is
fine — chunking is just text-splitting, it's fast and free (no API
calls). If your corpus grows large enough that this becomes slow, the
fix is the same hash-tracking pattern used in loading — say so if you
want that added now instead of waiting.

**What's intentionally not done yet:** embedding (turning chunks into
vectors) and storing them in a vector database. `nodes.json` is the
final output of this stage — the next stage will read it, embed each
chunk's text using Gemini, and write the results into a vector store.

---

## 8. Embedding stage (new) — Gemini + Supabase

A new script, `ingestion/embed_run.py`, reads `storage/nodes.json` (the
chunks from the previous stage), turns each chunk's text into a vector
using Google's Gemini embedding model, and stores the result in your
Supabase database.

### Setup — two things to configure in your `.env` file

**1. Gemini API key.** Get one at https://aistudio.google.com/apikey
if you don't have one already, then set it in `.env`:
```
GEMINI_API_KEY=your_key_here
```

**2. Supabase connection string.** From your Supabase project:
**Connect → Session pooler**. It looks like:
```
postgresql://postgres.xxxxxxxxxxxx:[YOUR-PASSWORD]@aws-0-region.pooler.supabase.com:5432/postgres
```
Replace `[YOUR-PASSWORD]` with your actual database password (not your
Supabase login — this is the database password you set when creating
the project, resettable from the same Database settings page if
forgotten). Then set it in `.env`:
```
SUPABASE_CONNECTION_STRING=postgresql://postgres.xxxx:yourpassword@aws-0-region.pooler.supabase.com:5432/postgres
```

**Before running this for the first time**, double check the `vector`
extension is enabled in your Supabase project: **Database → Extensions
→ search "vector" → enable.**

### Run it

```bash
pip install -r requirements.txt   # picks up the new Gemini/Postgres packages
python -m ingestion.embed_run
```

This will:
1. Read every chunk from `storage/nodes.json`
2. Call the Gemini API to embed each chunk's text into a 3072-dimension vector
3. Create a table in your Supabase database (default name `kb_vectors`)
   if it doesn't exist yet, with an HNSW index for fast similarity search
4. Insert each chunk's text, metadata, and embedding vector as a row

### Why 3072 dimensions, not 1536

If you've seen RAG tutorials online using `embed_dim=1536`, that number
is almost always written for **OpenAI's** embedding model. Gemini's
`gemini-embedding-2-preview` (what we're using, since you have a Gemini
key) outputs **3072** dimensions by default — a different number
entirely. This isn't a tunable preference; it has to exactly match
whatever your embedding model actually outputs, or inserting into
Postgres will fail outright (the vector column has a fixed size).

**If you ever switch embedding models later**, this number must be
updated to match the new model's output size, and your existing table
would need to be recreated (a vector store can't hold vectors of two
different sizes in the same column) — so picking an embedding model is
a more "sticky" decision than picking a chunking strategy.

### A cost/quota note, and what happens if you hit a rate limit

Calling Gemini's embedding API costs you API quota for every chunk —
unlike loading and chunking (free, local computation), this stage
makes real network calls that count against your usage.

**This script is rate-limit aware and resumable.** It:
- Embeds chunks in small batches (10 at a time by default) with a pause
  between batches, instead of firing everything at once
- Automatically retries with backoff if it hits a `429` rate-limit
  error mid-batch
- **Checks Supabase first** and skips any chunk that's already been
  embedded and stored — so if a run gets interrupted (rate limit,
  network issue, you pressing Ctrl+C), just run it again. It will only
  process what's still missing, not start over and burn quota
  re-embedding everything.

If you hit persistent `429` errors even with retries, lower
`KB_EMBED_BATCH_SIZE` and/or raise `KB_EMBED_BATCH_DELAY` in your
`.env` file — this usually means your account's free-tier
requests-per-minute limit is lower than the defaults assume.

### What's intentionally not done yet

- No retrieval/query script yet — this stage only builds the index;
  actually searching it is the next piece
- The table name in Supabase will actually be `data_kb_vectors`, not
  `kb_vectors` — `PGVectorStore` silently adds a `data_` prefix
  internally. Look for the prefixed name in Table Editor.

---

## 9. Querying stage (new) — full RAG: retrieval + Gemini-generated answers

A new script, `ingestion/query_run.py`, is what actually lets you ask
a question and get an answer grounded in your knowledge base. It:

1. Embeds your question using the **same** Gemini embedding model used
   in `embed_run.py` (this has to match — retrieval would be meaningless
   otherwise)
2. Searches Supabase for the most similar chunks
3. Feeds those chunks + your question to a Gemini **chat** model
   (separate from the embedding model — this one generates the answer)
4. Prints both the generated answer **and** the raw retrieved chunks

**Why both are shown:** an LLM can sound confident even when it's
working from irrelevant chunks. Seeing the retrieved chunks (with their
similarity scores and source file/page) next to the answer is the
cheapest way to tell whether a bad answer is a retrieval problem (wrong
chunks found) or a generation problem (right chunks, bad answer).

### Run it

One-off question:
```bash
python -m ingestion.query_run "What does our remote work policy say about core hours?"
```

Or interactive mode (keeps asking until you type `quit`):
```bash
python -m ingestion.query_run
```

### A model-naming pitfall worth knowing about

If you see tutorials online using `gemini-2.0-flash`, skip them —
that model **was shut down June 1, 2026**. The chat model used here,
`gemini-2.5-flash`, is current and on the free tier as of this writing.
Model names in this space change fairly often; if `query_run.py` ever
errors with something like "model not found," that's the first thing
to check — search for "current Gemini API models" to see what's live,
and update `KB_CHAT_MODEL` in your `.env` accordingly.

### What's intentionally not done yet

- No conversation memory — every question is independent, there's no
  "what did I just ask" follow-up context yet
- No answer quality evaluation — you can see the retrieved chunks, but
  there's no automated check for whether the chunks/answer were
  actually *correct*. Worth doing once you've tried a handful of real
  questions and have a feel for where it's working or not.
- No citations in the generated answer text itself — the retrieved
  chunks are shown separately below the answer, but the answer doesn't
  inline-cite which chunk supported which claim