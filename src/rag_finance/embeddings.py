from typing import List, Optional
from openai import OpenAI

from .config import Settings

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


class OpenAIEmbeddings:
    def __init__(self, api_key: str, model: str, dimensions: Optional[int], batch_size: int):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        params = {"model": self.model, "input": texts}
        if self.dimensions:
            params["dimensions"] = self.dimensions
        resp = self.client.embeddings.create(**params)
        data = sorted(resp.data, key=lambda d: d.index)
        return [d.embedding for d in data]


class SentenceTransformerEmbeddings:
    def __init__(self, model_name: str, batch_size: int):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed. Run: pip install -e .[local]")
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True)
        return embeddings.tolist()


def build_embedding_client(settings: Settings):
    provider = settings.embeddings_provider.lower().strip()
    if provider == "openai":
        return OpenAIEmbeddings(
            api_key=settings.openai_api_key,
            model="text-embedding-3-small",
            dimensions=settings.vector_dim,
            batch_size=settings.batch_size,
        )
    if provider in ("sentence_transformers", "sentence-transformer", "local"):
        return SentenceTransformerEmbeddings(
            model_name=settings.st_model,
            batch_size=settings.batch_size,
        )
    raise RuntimeError(f"Unsupported EMBEDDINGS_PROVIDER: {settings.embeddings_provider}")
