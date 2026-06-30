"""
loaders.py

Maps every file extension to a concrete reader that knows how to parse it.
This file does ONLY loading/parsing. No chunking, no embedding, no vector
database - that all comes later.

Why custom readers for some formats:
  - SimpleDirectoryReader's auto-detection doesn't have a built-in handler
    for .yaml.
  - Legacy .doc / .ppt (pre-2007 binary Office formats) have no reliable
    pure-Python parser. python-docx/python-pptx only read the newer
    .docx/.pptx (OOXML) format. The standard fix is converting via
    LibreOffice headless mode first, then parsing the result normally.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from llama_index.readers.file import (
    PDFReader,
    DocxReader,
    PptxReader,
    CSVReader,
    MarkdownReader,
    HTMLTagReader,
    XMLReader,
    RTFReader,
    FlatReader,  # plain .txt
)


# ---------------------------------------------------------------------------
# Custom readers for formats LlamaIndex doesn't ship a reader for
# ---------------------------------------------------------------------------

class YAMLReader(BaseReader):
    """No built-in YAML reader exists. We parse it and re-dump it as clean
    text, which keeps it human/LLM-readable while preserving structure."""

    def load_data(self, file: Path, extra_info: Optional[dict] = None) -> List[Document]:
        with open(file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        text = yaml.dump(data, default_flow_style=False, sort_keys=False)
        metadata = dict(extra_info or {})
        metadata["source_format"] = "yaml"
        return [Document(text=text, metadata=metadata)]


class XLSXReader(BaseReader):
    """openpyxl-based reader. Each sheet becomes its own Document, formatted
    as a simple markdown table so row/column structure isn't lost."""

    def load_data(self, file: Path, extra_info: Optional[dict] = None) -> List[Document]:
        from openpyxl import load_workbook

        wb = load_workbook(file, data_only=True, read_only=True)
        documents = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            header = [str(c) if c is not None else "" for c in rows[0]]
            lines = [" | ".join(header), " | ".join(["---"] * len(header))]
            for row in rows[1:]:
                lines.append(" | ".join(str(c) if c is not None else "" for c in row))

            text = f"Sheet: {sheet_name}\n\n" + "\n".join(lines)
            metadata = dict(extra_info or {})
            metadata["sheet_name"] = sheet_name
            metadata["source_format"] = "xlsx"
            documents.append(Document(text=text, metadata=metadata))

        return documents


class LegacyOfficeReader(BaseReader):
    """Handles .doc and .ppt by converting to .docx/.pptx via LibreOffice
    headless mode first, then parsing the result normally.

    REQUIRES LibreOffice installed on the host:
      Ubuntu/Debian:  sudo apt-get install libreoffice
      macOS:          brew install libreoffice
    """

    def __init__(self):
        if shutil.which("libreoffice") is None and shutil.which("soffice") is None:
            raise RuntimeError(
                "LibreOffice not found on PATH. Required for .doc/.ppt support. "
                "Install with: sudo apt-get install libreoffice"
            )
        self._docx_reader = DocxReader()
        self._pptx_reader = PptxReader()

    def load_data(self, file: Path, extra_info: Optional[dict] = None) -> List[Document]:
        binary = shutil.which("libreoffice") or shutil.which("soffice")
        target_ext = "docx" if file.suffix.lower() == ".doc" else "pptx"

        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [binary, "--headless", "--convert-to", target_ext,
                 "--outdir", tmpdir, str(file)],
                capture_output=True, text=True, timeout=120,
            )
            if result.returncode != 0:
                raise RuntimeError(f"LibreOffice conversion failed for {file}: {result.stderr}")

            converted = Path(tmpdir) / f"{file.stem}.{target_ext}"
            if not converted.exists():
                raise RuntimeError(f"Expected converted file not found: {converted}")

            reader = self._docx_reader if target_ext == "docx" else self._pptx_reader
            docs = reader.load_data(converted, extra_info=extra_info)

            for d in docs:
                d.metadata["source_format"] = f"legacy_{file.suffix.lstrip('.')}"
                d.metadata["converted_via"] = "libreoffice"
            return docs


# ---------------------------------------------------------------------------
# The full extension -> reader map
# ---------------------------------------------------------------------------

def build_file_extractor_map() -> Dict[str, BaseReader]:
    """Returns extension->reader mapping for all 12 required formats.
    Pass this into SimpleDirectoryReader(file_extractor=...).
    """
    legacy_reader = None
    try:
        legacy_reader = LegacyOfficeReader()
    except RuntimeError as e:
        print(f"[WARN] {e}\n.doc and .ppt files will be SKIPPED until LibreOffice is installed.")

    mapping = {
        ".pdf": PDFReader(),
        ".docx": DocxReader(),
        ".xlsx": XLSXReader(),
        ".xls": XLSXReader(),   # see README note: only works if these are actually
                                   # xlsx files with an .xls extension, not true legacy binary
        ".csv": CSVReader(),
        ".pptx": PptxReader(),
        ".txt": FlatReader(),
        ".md": MarkdownReader(),
        ".rtf": RTFReader(),
        ".json": FlatReader(),   # raw text for now - see README note
        ".yaml": YAMLReader(),
        ".yml": YAMLReader(),
        ".xml": XMLReader(),
        ".html": HTMLTagReader(),
        ".htm": HTMLTagReader(),
    }

    if legacy_reader is not None:
        mapping[".doc"] = legacy_reader
        mapping[".ppt"] = legacy_reader

    return mapping