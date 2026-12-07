"""Pack code + knowledge base into one zip to upload to Google Colab or Kaggle for GPU fine-tuning."""
import zipfile

from claims_intel.config import ARTIFACTS_DIR, DATA_DIR, ROOT


def main() -> None:
    out = ARTIFACTS_DIR / "colab_bundle.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [ROOT / "pyproject.toml", DATA_DIR / "rag" / "chunks.jsonl", DATA_DIR / "rag" / "dense.faiss"]
    files += [p for p in (ROOT / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts
              and ".egg-info" not in str(p)]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}; run `python -m claims_intel.rag.build` first")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
