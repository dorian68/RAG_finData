-- Enable required extensions
create extension if not exists pgcrypto;
create extension if not exists vector;

-- NOTE: Update the vector dimension if you change embedding models.
-- Default assumes SentenceTransformers bge-small (384 dims).
create table if not exists documents (
  id uuid primary key default gen_random_uuid(),
  source_id text not null,
  chunk_index int not null,
  content text not null,
  metadata jsonb,
  embedding vector(384) not null,
  created_at timestamptz default now(),
  unique (source_id, chunk_index)
);

create index if not exists documents_embedding_idx
  on documents using ivfflat (embedding vector_cosine_ops) with (lists = 100);

create index if not exists documents_source_id_idx
  on documents (source_id);

create or replace function match_documents(
  query_embedding vector(384),
  match_count int,
  filter jsonb default '{}'::jsonb
)
returns table (
  id uuid,
  content text,
  metadata jsonb,
  similarity float
) language plpgsql as $$
begin
  return query
  select d.id,
         d.content,
         d.metadata,
         1 - (d.embedding <=> query_embedding) as similarity
  from documents d
  where (filter = '{}'::jsonb or d.metadata @> filter)
  order by d.embedding <=> query_embedding
  limit match_count;
end;
$$;
