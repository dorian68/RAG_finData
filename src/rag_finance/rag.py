import argparse
import json

from dotenv import load_dotenv
from openai import OpenAI

from .config import load_settings
from .embeddings import build_embedding_client
from .supabase_io import get_client, match_documents

SYSTEM_PROMPT = (
    "You are a quantitative finance research assistant. "
    "Answer using the provided context only. "
    "If the context is insufficient, say so. "
    "Cite sources by file path."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG answer using Supabase vectors.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--filter", type=str, default=None)
    parser.add_argument("--max-context-chars", type=int, default=6000)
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

    context_blocks = []
    total_chars = 0
    sources = []
    for row in matches:
        meta = row.get("metadata") or {}
        source = meta.get("source", "unknown")
        sources.append(source)
        block = f"Source: {source}
{row.get('content','')}"
        if total_chars + len(block) > args.max_context_chars:
            break
        context_blocks.append(block)
        total_chars += len(block)

    context = "

---

".join(context_blocks)

    if not settings.openai_api_key:
        print("OPENAI_API_KEY is not set. Showing retrieved context only.")
        print()
        print(context)
        print()
        print("Sources:")
        for s in sorted(set(sources)):
            print(f"- {s}")
        return

    client_openai = OpenAI(api_key=settings.openai_api_key)
    prompt = (
        f"Question: {args.question}

"
        f"Context:
{context}

"
        "Answer clearly and cite sources inline like [source]."
    )

    response = client_openai.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content
    print(answer)
    print()
    print("Sources:")
    for s in sorted(set(sources)):
        print(f"- {s}")


if __name__ == "__main__":
    main()
