import argparse
import json

from dotenv import load_dotenv

from .config import load_settings
from .embeddings import build_embedding_client
from .supabase_io import get_client, match_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search in Supabase.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--filter", type=str, default=None, help="JSON filter on metadata")
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()
    embedder = build_embedding_client(settings)
    client = get_client(settings)

    query_embedding = embedder.embed_batch([args.question])[0]
    filter_obj = json.loads(args.filter) if args.filter else None

    matches = match_documents(client, query_embedding, args.top_k, filter_obj)
    if not matches:
        print("No matches.")
        return

    for i, row in enumerate(matches, 1):
        meta = row.get("metadata") or {}
        source = meta.get("source", "unknown")
        score = row.get("similarity", 0.0)
        content = row.get("content", "")
        snippet = content[:400].replace("
", " ")
        print(f"[{i}] score={score:.3f} source={source}")
        print(snippet)
        print()


if __name__ == "__main__":
    main()
