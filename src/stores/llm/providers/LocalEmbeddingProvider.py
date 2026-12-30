import logging
from typing import List, Tuple, Union

import numpy as np

from ..LLMInterface import LLMInterface


class LocalEmbeddingProvider(LLMInterface):
    """Embeddings on the CPU with ONNX (fastembed). Needs no API key. Embedding only."""

    def __init__(self, cache_dir: str = None, default_input_max_characters: int = 2048):
        self.cache_dir = cache_dir
        self.default_input_max_characters = default_input_max_characters

        self.embedding_model_id = None
        self.embedding_size = None
        self._model = None

        self.logger = logging.getLogger(__name__)

    def set_generation_model(self, model_id: str):
        raise NotImplementedError("The LOCAL backend supports embeddings only")

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str):
        return text[:self.default_input_max_characters].strip()

    def generate_text(self, prompt: str, chat_history: list = None, max_output_tokens: int = None,
                      temperature: float = None):
        raise NotImplementedError("The LOCAL backend supports embeddings only")

    def construct_prompt(self, prompt: str, role: str):
        raise NotImplementedError("The LOCAL backend supports embeddings only")

    @property
    def model(self):
        # Loaded on first use: the API and the worker both build this provider at startup.
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.embedding_model_id, cache_dir=self.cache_dir)
        return self._model

    def embed_text(self, text: Union[str, List[str]], document_type: str = None):
        if isinstance(text, str):
            text = [text]

        if not self.embedding_model_id:
            self.logger.error("Embedding model for LOCAL was not set")
            return None

        # The model reads only its first tokens (128 for the default one) and drops the
        # rest without a word. A longer text is embedded in parts, and the parts are averaged.
        parts, weights, owners = [], [], []
        for index, t in enumerate(text):
            for part, tokens in self.split_by_tokens(self.process_text(t)):
                parts.append(part)
                weights.append(tokens)
                owners.append(index)

        vectors = list(self.model.embed(parts))
        averages = [
            np.average(
                [v for v, owner in zip(vectors, owners) if owner == index], axis=0,
                weights=[w for w, owner in zip(weights, owners) if owner == index],
            )
            for index in range(len(text))
        ]
        # Length 1, so that the "dot" distance compares meaning and not length
        return [(v / (np.linalg.norm(v) or 1)).tolist() for v in averages]

    def split_by_tokens(self, text: str) -> List[Tuple[str, int]]:
        """The text in parts that fit the model, each with its number of tokens."""
        encoding = self.model.model.tokenizer.encode(text)

        parts = []
        for window in [encoding, *encoding.overflowing]:
            spans = [span for span in window.offsets if span[1] > span[0]]  # without <s>, </s>, <pad>
            if spans:
                parts.append((text[spans[0][0]:spans[-1][1]], len(spans)))
        return parts or [(text, 1)]
