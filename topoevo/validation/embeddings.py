"""Semantic embedding provider for validation retrieval."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from dotenv import load_dotenv


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class EmbeddingProvider:
    """Embedding wrapper with OpenAI and local Hugging Face backends."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        cache_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        load_dotenv()
        self.model = model
        self.device = device
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: Dict[str, List[float]] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self._local_model = None
        self._local_tokenizer = None
        self._local_device: Optional[str] = None
        if _is_local_model(model):
            return
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY for embedding model text-embedding-3-small.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Embedding requires openai>=1.0.0. Please install the project requirements.") from exc
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def embed(self, text: str) -> List[float]:
        key = f"{self.model}::{text}"
        if key in self.cache:
            return self.cache[key]
        if _is_local_model(self.model):
            vector = self._embed_local(text)
        else:
            response = self.client.embeddings.create(model=self.model, input=text)
            vector = [float(x) for x in response.data[0].embedding]
        self.cache[key] = vector
        self.flush()
        return vector

    def evict(self, text: str) -> None:
        """Remove one text embedding from the in-memory/on-disk cache."""
        key = f"{self.model}::{text}"
        if key in self.cache:
            del self.cache[key]
            self.flush()

    def embed_many(self, texts: Iterable[str]) -> List[List[float]]:
        return [self.embed(text) for text in texts]

    def flush(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")

    def _embed_local(self, text: str) -> List[float]:
        """Embed with local Qwen-style causal model using last-token pooling."""
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        if self._local_model is None or self._local_tokenizer is None:
            model_path = self.model.removeprefix("local:")
            self._local_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self._local_device = _resolve_device(self.device)
            self._local_model = AutoModel.from_pretrained(
                model_path,
                torch_dtype="auto",
                local_files_only=True,
            ).to(self._local_device)
            self._local_model.eval()
        tokenizer = self._local_tokenizer
        model = self._local_model
        batch = tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        batch = {key: value.to(self._local_device) for key, value in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
            embeddings = _last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
            embeddings = F.normalize(embeddings, p=2, dim=1)
        return [float(x) for x in embeddings[0].detach().cpu().tolist()]


def _is_local_model(model: str) -> bool:
    return model.startswith("local:") or Path(model).exists()


def _resolve_device(device: str) -> str:
    import torch

    normalized = "cuda:1" if device == "cuda1" else device
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"embedding_device={device} was requested, but torch.cuda.is_available() is False.")
    if normalized.startswith("cuda:"):
        try:
            index = int(normalized.split(":", 1)[1])
        except ValueError as exc:
            raise RuntimeError(f"Invalid CUDA device: {device}") from exc
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"embedding_device={device} was requested, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are visible."
            )
    return normalized


def _last_token_pool(last_hidden_states, attention_mask):
    import torch

    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
