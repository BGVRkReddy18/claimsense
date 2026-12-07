"""Parse the knowledge base into section-aware chunks.

Sources: CMS Medicare manual chapters (PDF, data/docs/cms), the payer policy handbook
(markdown) and the denial-code reference. Chunks keep document, section and page so
answers can cite them.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from claims_intel.api.reasons import FIXES
from claims_intel.config import DATA_DIR
from claims_intel.data.reference import DENIAL_CODES

DOCS_DIR = DATA_DIR / "docs" / "cms"
CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
CHUNKS_PATH = DATA_DIR / "rag" / "chunks.jsonl"

CMS_TITLES = {
    "clm104c01": "Medicare Claims Processing Manual, Ch. 1: General Billing Requirements",
    "clm104c05": "Medicare Claims Processing Manual, Ch. 5: Part B Outpatient Rehabilitation",
    "clm104c12": "Medicare Claims Processing Manual, Ch. 12: Physicians/Nonphysician Practitioners",
    "clm104c22": "Medicare Claims Processing Manual, Ch. 22: Remittance Advice",
    "clm104c26": "Medicare Claims Processing Manual, Ch. 26: Form CMS-1500 Data Set",
    "clm104c29": "Medicare Claims Processing Manual, Ch. 29: Appeals of Claims Decisions",
    "pim83c03": "Medicare Program Integrity Manual, Ch. 3: Verifying Potential Errors",
}

# Section headings look like "70.1 - Time Limitations for Filing" at the start of a line.
HEADING = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,4})\s*[-–]\s+([A-Z(][^\n]{3,160})$", re.M)
TARGET_WORDS, OVERLAP_WORDS, MIN_WORDS = 320, 60, 40


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    section_title: str
    page: int | None
    text: str
    source: str


def _clean(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join hyphenated words
    return text


def _windows(words: list[str]) -> list[str]:
    if len(words) <= TARGET_WORDS:
        return [" ".join(words)]
    step = TARGET_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + TARGET_WORDS]) for i in range(0, max(1, len(words) - OVERLAP_WORDS), step)]


def _page_of(offset: int, page_starts: list[int]) -> int:
    page = 1
    for i, start in enumerate(page_starts, 1):
        if start > offset:
            break
        page = i
    return page


def chunk_pdf(path: Path) -> list[Chunk]:
    from pypdf import PdfReader

    doc_id = path.stem
    pages = [_clean(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    full, starts = "", []
    for p in pages:
        starts.append(len(full))
        full += p + "\n"

    headings = list(HEADING.finditer(full))
    chunks: list[Chunk] = []
    for i, h in enumerate(headings):
        body_end = headings[i + 1].start() if i + 1 < len(headings) else len(full)
        body = full[h.end():body_end]
        words = body.split()
        if len(words) < MIN_WORDS:  # table-of-contents entries and empty headings
            continue
        section, title = h.group(1), h.group(2).strip()
        for j, piece in enumerate(_windows(words)):
            chunks.append(Chunk(
                chunk_id=f"{doc_id}:{section}:{j}",
                doc_id=doc_id,
                doc_title=CMS_TITLES.get(doc_id, doc_id),
                section=section,
                section_title=title,
                page=_page_of(h.start(), starts),
                text=f"{title}\n{piece}",
                source=f"https://www.cms.gov/Regulations-and-Guidance/Guidance/Manuals/Downloads/{doc_id}.pdf",
            ))
    return chunks


def chunk_markdown(path: Path, doc_title: str) -> list[Chunk]:
    chunks = []
    parts = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]
    for i, part in enumerate(parts):
        title, _, body = part.partition("\n")
        chunks.append(Chunk(
            chunk_id=f"{path.stem}:{i}:0", doc_id=path.stem, doc_title=doc_title,
            section=str(i), section_title=title.strip(), page=None,
            text=f"{title.strip()}\n{' '.join(body.split())}", source=f"corpus/{path.name}",
        ))
    return chunks


def denial_code_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"denial_codes:{code}:0", doc_id="denial_codes",
            doc_title="Claim Adjustment Reason Code (CARC) reference", section=code,
            section_title=f"{code}: {desc}", page=None,
            text=(f"Denial code {code}: {desc}\nMeaning: the payer denied the claim or service because: {desc.lower()}.\n"
                  f"How to prevent or fix: {FIXES.get(code, '')}"),
            source="https://x12.org/codes/claim-adjustment-reason-codes",
        )
        for code, desc in DENIAL_CODES.items()
    ]


def build_chunks(out: Path = CHUNKS_PATH) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        chunks += chunk_pdf(pdf)
    chunks += chunk_markdown(CORPUS_DIR / "payer_policies.md", "Payer Policy Handbook (fictional payers)")
    chunks += denial_code_chunks()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    return chunks


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    from collections import Counter

    cs = build_chunks()
    print(f"{len(cs)} chunks")
    for doc, n in Counter(c.doc_id for c in cs).items():
        print(f"  {doc:16s} {n}")
