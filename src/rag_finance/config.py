from dataclasses import dataclass
from pathlib import Path
import os


def _get_env(name: str, default: str | None = None, required: bool = False) -> str | None:
    value = os.getenv(name, default)
    if required and (value is None or value == ""):
        raise RuntimeError(f"Missing required env var: {name}")
    return value


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        raise RuntimeError(f"Invalid integer for {name}: {value}")


def _get_int_optional(name: str) -> int | None:
    value = os.getenv(name)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        raise RuntimeError(f"Invalid integer for {name}: {value}")


@dataclass
class Settings:
    supabase_url: str
    supabase_key: str
    embeddings_provider: str
    openai_api_key: str | None
    openai_chat_model: str
    st_model: str
    vector_dim: int
    chunk_size: int
    chunk_overlap: int
    min_chunk_chars: int
    batch_size: int
    data_dir: Path
    max_files: int | None


def load_settings() -> Settings:
    supabase_url = _get_env("SUPABASE_URL", required=True)
    supabase_key = _get_env("SUPABASE_SERVICE_ROLE_KEY", required=True)
    embeddings_provider = _get_env("EMBEDDINGS_PROVIDER", "sentence_transformers").lower().strip()
    openai_api_key = _get_env("OPENAI_API_KEY", None)
    openai_chat_model = _get_env("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
    st_model = _get_env("ST_MODEL", "BAAI/bge-small-en-v1.5")
    vector_dim = _get_int("VECTOR_DIM", 384)
    chunk_size = _get_int("CHUNK_SIZE", 500)
    chunk_overlap = _get_int("CHUNK_OVERLAP", 100)
    min_chunk_chars = _get_int("MIN_CHUNK_CHARS", 200)
    batch_size = _get_int("BATCH_SIZE", 64)
    data_dir = Path(_get_env("DATA_DIR", "./data"))
    max_files = _get_int_optional("MAX_FILES")

    if embeddings_provider == "openai" and not openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when EMBEDDINGS_PROVIDER=openai")

    return Settings(
        supabase_url=supabase_url,
        supabase_key=supabase_key,
        embeddings_provider=embeddings_provider,
        openai_api_key=openai_api_key,
        openai_chat_model=openai_chat_model,
        st_model=st_model,
        vector_dim=vector_dim,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=min_chunk_chars,
        batch_size=batch_size,
        data_dir=data_dir,
        max_files=max_files,
    )
