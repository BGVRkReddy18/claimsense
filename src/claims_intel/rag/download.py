"""Download the public CMS manual chapters used as the knowledge base."""
from __future__ import annotations

import httpx

from claims_intel.rag.ingest import CMS_TITLES, DOCS_DIR

BASE_URL = "https://www.cms.gov/Regulations-and-Guidance/Guidance/Manuals/Downloads/{}.pdf"


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120, headers={"User-Agent": "claims-intel-docs/0.1"}) as client:
        for doc_id in CMS_TITLES:
            path = DOCS_DIR / f"{doc_id}.pdf"
            if path.exists() and path.stat().st_size > 0:
                print(f"have {path.name}")
                continue
            r = client.get(BASE_URL.format(doc_id))
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise RuntimeError(f"{doc_id}: response is not a PDF")
            path.write_bytes(r.content)
            print(f"downloaded {path.name} ({len(r.content) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
