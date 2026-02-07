from pathlib import Path
import argparse
import time

from dotenv import load_dotenv

from .config import load_settings
from .chunker import chunk_text
from .loaders import load_documents
from .embeddings import build_embedding_client
from .supabase_io import get_client, upsert_embeddings


def _flush_batch(embedder, client, batch_rows, batch_texts, vector_dim: int) -> int:
    if not batch_texts:
        return 0
    embeddings = embedder.embed_batch(batch_texts)
    if embeddings and len(embeddings[0]) != vector_dim:
        raise RuntimeError(
            f"Embedding dim {len(embeddings[0])} does not match VECTOR_DIM={vector_dim}"
        )
    payload = []
    for row, emb in zip(batch_rows, embeddings):
        row["embedding"] = emb
        payload.append(row)
    upsert_embeddings(client, payload)
    return len(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into Supabase.")
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR")
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of files")
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()
    if args.data_dir:
        settings.data_dir = Path(args.data_dir)
    if args.max_files is not None:
        settings.max_files = args.max_files

    embedder = build_embedding_client(settings)
    client = get_client(settings)

    start = time.time()
    doc_count = 0
    chunk_count = 0
    batch_rows = []
    batch_texts = []

    for doc in load_documents(settings.data_dir, settings.max_files):
        doc_count += 1
        chunks = chunk_text(
            doc.text,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            min_chars=settings.min_chunk_chars,
        )
        total_chunks = len(chunks)
        if total_chunks == 0:
            continue
        for idx, chunk in enumerate(chunks):
            metadata = dict(doc.metadata)
            metadata.update(
                {
                    "source_id": doc.source_id,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                }
            )
            row = {
                "source_id": doc.source_id,
                "chunk_index": idx,
                "content": chunk,
                "metadata": metadata,
            }
            batch_rows.append(row)
            batch_texts.append(chunk)

            if len(batch_texts) >= settings.batch_size:
                chunk_count += _flush_batch(
                    embedder, client, batch_rows, batch_texts, settings.vector_dim
                )
                batch_rows = []
                batch_texts = []

    if batch_texts:
        chunk_count += _flush_batch(
            embedder, client, batch_rows, batch_texts, settings.vector_dim
        )

    elapsed = time.time() - start
    print(f"Ingested {doc_count} documents and {chunk_count} chunks in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
