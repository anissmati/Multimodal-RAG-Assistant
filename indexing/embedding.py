from __future__ import annotations

from typing import Iterable
from google import genai
from google.genai import types

from config.settings import settings


class GeminiEmbedder:
    """Generates text embeddings via the Google GenAI SDK."""

    def __init__(
        self,
        model_name: str | None = None,
        output_dimensionality: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.output_dimensionality = output_dimensionality
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY or None)

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []

        config_kwargs: dict[str, object] = {}
        # gemini-embedding-001 supports task_type; gemini-embedding-2 does not
        if self.model_name.startswith("gemini-embedding-001"):
            config_kwargs["task_type"] = task_type
        if self.output_dimensionality is not None:
            config_kwargs["output_dimensionality"] = self.output_dimensionality

        config = types.EmbedContentConfig(**config_kwargs) if config_kwargs else None

        response = self.client.models.embed_content(
            model=self.model_name,
            contents=texts,
            config=config,
        )
        return [list(emb.values) for emb in (response.embeddings or [])]

    def embed_documents(self, texts: Iterable[str], batch_size: int = 64) -> list[list[float]]:
        """Embed chunk texts for indexing/retrieval."""
        text_list = list(texts)
        vectors: list[list[float]] = []
        for i in range(0, len(text_list), batch_size):
            batch = text_list[i : i + batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query."""
        vectors = self._embed_batch([query], task_type="RETRIEVAL_QUERY")
        return vectors[0] if vectors else []