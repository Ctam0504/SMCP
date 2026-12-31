from typing import Any

import httpx

from memory_mcp.config import Settings


class EmbeddingClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def embed(self, text: str) -> list[float]:
        if self._settings.embedding_provider == "ollama":
            response = httpx.post(
                f"{self._settings.ollama_base_url}/api/embed",
                json={"model": self._settings.embedding_model, "input": text},
                timeout=self._settings.embedding_timeout_seconds,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            vectors = payload.get("embeddings")
            if not isinstance(vectors, list) or not vectors:
                raise ValueError("Ollama embedding response did not contain embeddings")
            vector = vectors[0]
        else:
            response = httpx.post(
                f"{self._openai_base_url()}/embeddings",
                headers=self._openai_headers(),
                json={"model": self._settings.embedding_model, "input": text},
                timeout=self._settings.embedding_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            vector = payload["data"][0]["embedding"]

        if not isinstance(vector, list) or len(vector) != self._settings.embedding_dimensions:
            actual = len(vector) if isinstance(vector, list) else "invalid"
            raise ValueError(
                f"Embedding dimension mismatch: expected "
                f"{self._settings.embedding_dimensions}, got {actual}"
            )
        if not all(isinstance(value, (int, float)) for value in vector):
            raise ValueError("Embedding response contains a non-numeric value")
        return [float(value) for value in vector]

    def _openai_base_url(self) -> str:
        base = self._settings.openai_base_url
        return base if base.endswith("/v1") else f"{base}/v1"

    def _openai_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if (
            self._settings.openai_api_key is not None
            and self._settings.openai_api_key.get_secret_value()
        ):
            headers["Authorization"] = (
                f"Bearer {self._settings.openai_api_key.get_secret_value()}"
            )
        return headers
