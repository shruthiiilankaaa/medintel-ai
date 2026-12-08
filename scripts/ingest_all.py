"""
scripts/ingest_all.py
Batch-ingest every PDF in data/ using the shared ingestion pipeline.
Safe to run multiple times: deletes existing chunks for each filename before inserting.
Run with: python scripts/ingest_all.py
"""
import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.ingestion import ingest_pdf
from app.core.vectorstore import add_documents, delete_by_source, source_exists


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDFs from data/ into pgvector.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a PDF if rows with that source already exist.",
    )
    parser.add_argument(
        "--only",
        metavar="NAME",
        default=None,
        help="Index only the specified PDF filename.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = ROOT_DIR / "data"
    pdf_files = sorted(data_dir.glob("*.pdf"))

    if args.only:
        pdf_files = [p for p in pdf_files if p.name == args.only]

    if not pdf_files:
        msg = (
            f"PDF '{args.only}' not found in {data_dir}"
            if args.only
            else f"No PDF files found in {data_dir}"
        )
        print(msg)
        return 1 if args.only else 0

    total_pages = 0
    total_chunks = 0
    total_seconds = 0.0

    succeeded: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for pdf_path in pdf_files:
        if args.skip_existing and source_exists(pdf_path.name):
            print(f"{pdf_path.name} | skipped (already indexed)")
            skipped.append(pdf_path.name)
            continue

        start = time.perf_counter()
        chunks = ingest_pdf(str(pdf_path))
        pages = chunks[0].metadata.get("total_pages", 0) if chunks else 0

        replaced = delete_by_source(pdf_path.name)

        try:
            added = add_documents(chunks) if chunks else 0
        except Exception as exc:
            elapsed = time.perf_counter() - start
            try:
                delete_by_source(pdf_path.name)
            except Exception as cleanup_exc:
                print(
                    f"FAILED | {pdf_path.name} | cleanup error: {cleanup_exc}"
                )
            print(f"FAILED | {pdf_path.name} | time: {elapsed:.2f}s | error: {exc}")
            failed.append(pdf_path.name)
            continue

        elapsed = time.perf_counter() - start
        total_pages += pages
        total_chunks += added
        total_seconds += elapsed
        succeeded.append(pdf_path.name)

        print(
            f"{pdf_path.name} | pages: {pages} | chunks: {added} "
            f"(replaced: {replaced}) | time: {elapsed:.2f}s"
        )

    print(
        f"\nTotal: {len(succeeded)} succeeded | {total_pages} pages | "
        f"{total_chunks} chunks | {total_seconds:.2f}s"
    )
    print(f"Succeeded ({len(succeeded)}): {', '.join(succeeded) if succeeded else 'none'}")
    print(f"Skipped   ({len(skipped)}): {', '.join(skipped) if skipped else 'none'}")
    print(f"Failed    ({len(failed)}): {', '.join(failed) if failed else 'none'}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
