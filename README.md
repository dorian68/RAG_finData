# Quant Finance RAG (Supabase)

A compact RAG pipeline that:
- loads quant finance documents (PDF, TXT, MD, CSV, IPYNB)
- chunks them with overlap
- embeds them locally with SentenceTransformers (default)
- stores vectors in Supabase (pgvector)
- retrieves and answers questions

## Architecture
data/ -> loader -> chunker -> embedder -> Supabase (pgvector) -> query/rag

## Setup
1. Create a Supabase project.
2. In the SQL editor, run `supabase/setup.sql` (edit the vector dimension if you change embedding models).
3. Copy `.env.example` to `.env` and fill the keys.

## Install (Windows)
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -e .[local]
```

## Ingest
```bash
python -m rag_finance.ingest --data-dir data
```

## Query
```bash
python -m rag_finance.query --question "Explain mean reversion in pairs trading" --top-k 5
```

## RAG answer
```bash
python -m rag_finance.rag --question "What is the intuition behind the Hurst exponent?"
```

## OpenAI embeddings (optional)
```bash
pip install -e .
```

Then update `.env`:
```
EMBEDDINGS_PROVIDER=openai
OPENAI_API_KEY=...your_key...
OPENAI_EMBED_MODEL=text-embedding-3-small
VECTOR_DIM=1536
```

Re-run `supabase/setup.sql` after changing `VECTOR_DIM`.

## Project layout
- `src/rag_finance/` pipeline code
- `supabase/setup.sql` database schema and match function
- `data/` place your documents here
