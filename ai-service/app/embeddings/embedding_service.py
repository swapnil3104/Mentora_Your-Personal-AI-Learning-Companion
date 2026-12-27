from typing import List
import requests
import time
from app.core.config import settings
from app.core.logging import logger
from app.core.observability import start_span, set_attr

EXPECTED_DIMENSION = 1024

class EmbeddingService:
    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.EMBEDDING_MODEL
        self._session = requests.Session()

    def generate_single(self, text: str, retries: int = 3) -> List[float]:
        """
        Generates a 1024-dimensional embedding vector for a single text using Ollama BGE-M3.
        """
        if not text or not text.strip():
            # Return zero vector if text is empty
            return [0.0] * EXPECTED_DIMENSION

        endpoint = f"{self.base_url}/api/embeddings"
        payload = {
            "model": self.model,
            "prompt": text,
        }

        last_err = None
        with start_span(
            "embedding.generate",
            span_kind="EMBEDDING",
            attributes={
                "embedding.model_name": self.model,
                "embedding.text_length": len(text),
            },
        ) as span:
            for attempt in range(1, retries + 1):
                try:
                    response = self._session.post(endpoint, json=payload, timeout=30)
                    if response.status_code == 200:
                        data = response.json()
                        embedding = data.get("embedding", [])
                        if len(embedding) != EXPECTED_DIMENSION:
                            logger.warning(
                                f"Unexpected embedding dimension {len(embedding)} (expected {EXPECTED_DIMENSION})"
                            )
                        set_attr(span, "embedding.dimension", len(embedding))
                        set_attr(span, "embedding.attempts", attempt)
                        return embedding
                    last_err = f"Ollama error {response.status_code}: {response.text}"
                except Exception as e:
                    last_err = str(e)

                time.sleep(0.5 * attempt)

            logger.error(f"Embedding generation failed after {retries} attempts: {last_err}")
            raise RuntimeError(f"Failed to generate embedding with Ollama ({self.model}): {last_err}")

    def generate_batch(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        """
        Generates embeddings for a list of texts using the persistent HTTP session.
        """
        return [self.generate_single(text) for text in texts]

embedding_service = EmbeddingService()
