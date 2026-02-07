from typing import Any, Dict, List, Optional
from supabase import create_client, Client

from .config import Settings


def get_client(settings: Settings) -> Client:
    return create_client(settings.supabase_url, settings.supabase_key)


def upsert_embeddings(client: Client, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    client.table("documents").upsert(rows, on_conflict="source_id,chunk_index").execute()


def match_documents(
    client: Client,
    embedding: List[float],
    top_k: int,
    filter_obj: Optional[Dict[str, Any]] = None,
):
    payload: Dict[str, Any] = {
        "query_embedding": embedding,
        "match_count": top_k,
    }
    if filter_obj:
        payload["filter"] = filter_obj
    result = client.rpc("match_documents", payload).execute()
    return result.data or []
