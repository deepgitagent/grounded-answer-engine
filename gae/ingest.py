"""
gae/ingest.py — load a document corpus and split it into semantically-bounded chunks.

CHUNKING STRATEGY (structure-aware / "semantic boundary" packing):
  1. Read each file (.md / .txt / .docx / .pdf), walking subfolders.
  2. Split each doc into structural BLOCKS — headings and blank-line paragraphs.
     (For .docx we detect headings from the paragraph STYLE; for .md from the '#'.)
  3. Greedily PACK consecutive paragraphs into a chunk until adding the next one
     would exceed TARGET_CHARS, then start a new chunk. We never split in the middle
     of a paragraph if we can avoid it; an oversized paragraph is split on SENTENCE
     boundaries, never mid-sentence.
  4. Add OVERLAP between consecutive chunks (carry the trailing sentence(s) of the
     previous chunk) so meaning isn't lost at the seam.
  5. Attach the current heading/section to each chunk as metadata (and prepend it to
     the chunk text) so a retrieved chunk knows which section it came from.

WHY this over fixed-size character windows: retrieval is better when a chunk is a
coherent unit of meaning (a section/paragraph) than an arbitrary 1,000-char slice that
starts mid-sentence. The trade-off is slightly variable chunk sizes.

AREAS TO SOLVE FOR (tune these, then MEASURE in later phases — write your reasoning in
DECISIONS.md; don't just accept the defaults):
  - TARGET_CHARS / OVERLAP_CHARS: too big => noisy retrieval; too small => lost context.
    (Rough token math: ~4 chars/token, so TARGET_CHARS=2400 ≈ 600 tokens per chunk.)
  - Should the heading really travel into the chunk, or only live in metadata?
  - The sentence splitter here is a simple regex — good enough to start. When would it
    fail (abbreviations, code, bullet lists), and does that matter for your corpus?
  - STRETCH: true embedding-based semantic chunking (split where adjacent-sentence
    similarity drops). Add it later and compare retrieval quality against this.

RUN:
  python -m gae.ingest --raw data/raw --out data/chunks.json --inspect
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path

# ---- tunable knobs (your "areas to solve for") --------------------------------------
TARGET_CHARS = 1800     # aim for ~this many chars per chunk (~600 tokens)
OVERLAP_CHARS = 300     # carry ~this many trailing chars (whole sentences) into the next chunk
MIN_CHUNK_CHARS = 120   # drop trailing scraps smaller than this (tune for your corpus)

SUPPORTED = {".md", ".txt", ".markdown", ".docx", ".pdf"}

# naive sentence splitter: break after . ! ? followed by whitespace.
# Good enough to start — note where it would mis-split (abbreviations, "e.g.", code).
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")


# ========================= loading: file -> list of blocks ===========================
# A "block" is {"kind": "heading"|"para", "text": str}. The chunker consumes these.

def _blocks_from_text(text: str) -> list[dict]:
    """Plain text / PDF: no reliable headings, so split on blank lines into paragraphs."""
    blocks = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if para:
            blocks.append({"kind": "para", "text": para})
    return blocks


def _blocks_from_markdown(text: str) -> list[dict]:
    blocks, buf = [], []

    def flush():
        if buf:
            para = "\n".join(buf).strip()
            if para:
                blocks.append({"kind": "para", "text": para})
            buf.clear()

    for line in text.splitlines():
        m = _MD_HEADING_RE.match(line.strip())
        if m:
            flush()
            blocks.append({"kind": "heading", "text": m.group(1).strip()})
        elif line.strip() == "":
            flush()
        else:
            buf.append(line)
    flush()
    return blocks


def _blocks_from_docx(path: Path) -> list[dict]:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise RuntimeError("Install python-docx to read .docx files: uv pip install python-docx") from e
    doc = docx.Document(str(path))
    blocks = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style = (p.style.name or "").lower() if p.style else ""
        if style.startswith("heading") or style == "title":
            blocks.append({"kind": "heading", "text": txt})
        else:
            blocks.append({"kind": "para", "text": txt})
    return blocks


def _blocks_from_pdf(path: Path) -> list[dict]:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("Install pypdf to read .pdf files: uv pip install pypdf") from e
    reader = PdfReader(str(path))
    text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return _blocks_from_text(text)


def load_document(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext in (".md", ".markdown"):
        return _blocks_from_markdown(path.read_text(encoding="utf-8", errors="ignore"))
    if ext == ".txt":
        return _blocks_from_text(path.read_text(encoding="utf-8", errors="ignore"))
    if ext == ".docx":
        return _blocks_from_docx(path)
    if ext == ".pdf":
        return _blocks_from_pdf(path)
    return []


# ============================ chunking: blocks -> chunks =============================

def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def _overlap_tail(text: str, max_chars: int) -> str:
    """Return the trailing whole sentences of `text`, up to ~max_chars, for overlap."""
    if max_chars <= 0:
        return ""
    sents = _split_sentences(text)
    tail, total = [], 0
    for s in reversed(sents):
        if total + len(s) > max_chars and tail:
            break
        tail.insert(0, s)
        total += len(s) + 1
    return " ".join(tail)


def chunk_blocks(blocks: list[dict], target=TARGET_CHARS, overlap=OVERLAP_CHARS) -> list[dict]:
    """Pack paragraph blocks into chunks on boundaries; returns list of {text, section}."""
    chunks: list[dict] = []
    current: list[str] = []          # paragraphs in the chunk being built
    current_len = 0
    section = None                   # most recent heading

    def flush():
        nonlocal current, current_len
        if not current:
            return
        body = "\n\n".join(current).strip()
        if len(body) >= MIN_CHUNK_CHARS or not chunks:
            text = f"{section}\n\n{body}" if section else body
            chunks.append({"text": text, "section": section})
        # seed the next chunk with an overlap tail (whole sentences from the end)
        tail = _overlap_tail(body, overlap)
        current = [tail] if tail else []
        current_len = len(tail)

    # expand any paragraph that's bigger than target into sentence-packed pieces
    def add_para(para: str):
        nonlocal current, current_len
        if len(para) <= target:
            units = [para]
        else:
            # oversized paragraph: pack its sentences into target-sized pieces
            units, buf, blen = [], [], 0
            for s in _split_sentences(para):
                if blen + len(s) > target and buf:
                    units.append(" ".join(buf)); buf, blen = [], 0
                buf.append(s); blen += len(s) + 1
            if buf:
                units.append(" ".join(buf))
        for u in units:
            if current_len + len(u) > target and current:
                flush()
            current.append(u)
            current_len += len(u) + 2

    for b in blocks:
        if b["kind"] == "heading":
            section = b["text"]           # headings steer metadata, not chunk size
        else:
            add_para(b["text"])
    flush()
    return chunks


# ============================== corpus -> chunk records =============================

def build_chunks(raw_dir: str, target=TARGET_CHARS, overlap=OVERLAP_CHARS) -> list[dict]:
    raw = Path(raw_dir)
    records: list[dict] = []
    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in SUPPORTED)
    for path in files:
        try:
            blocks = load_document(path)
        except RuntimeError as e:
            print(f"  ! skipping {path.name}: {e}")
            continue
        rel = str(path.relative_to(raw))
        for i, ch in enumerate(chunk_blocks(blocks, target, overlap)):
            records.append({
                "id": str(uuid.uuid4()),
                "text": ch["text"],
                "source": rel,                 # for citations
                "title": path.stem,            # for citations
                "section": ch["section"],      # which heading it came from
                "position": i,                 # chunk index within the doc
                "n_chars": len(ch["text"]),
            })
    return records


def main():
    ap = argparse.ArgumentParser(description="Ingest a corpus into semantically-bounded chunks.")
    ap.add_argument("--raw", default="data/raw", help="folder of source docs (walks subfolders)")
    ap.add_argument("--out", default="data/chunks.json", help="where to write the chunks")
    ap.add_argument("--target", type=int, default=TARGET_CHARS)
    ap.add_argument("--overlap", type=int, default=OVERLAP_CHARS)
    ap.add_argument("--inspect", action="store_true", help="print stats + a sample chunk")
    args = ap.parse_args()

    chunks = build_chunks(args.raw, args.target, args.overlap)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(chunks)} chunks -> {args.out}")
    if args.inspect and chunks:
        sizes = [c["n_chars"] for c in chunks]
        n_docs = len({c["source"] for c in chunks})
        print(f"  docs: {n_docs} | chunks: {len(chunks)} | "
              f"chars min/avg/max: {min(sizes)}/{sum(sizes)//len(sizes)}/{max(sizes)}")
        print("\n--- sample chunk (middle of corpus) ---")
        s = chunks[len(chunks) // 2]
        print(f"[{s['source']} · section={s['section']} · pos={s['position']} · {s['n_chars']} chars]")
        print(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))


if __name__ == "__main__":
    main()
