"""
Strategy Library: stores, retrieves, and manages attack strategies.
Each strategy has:
  - id: unique identifier
  - task_description: the task it was discovered on
  - strategy_text: natural language description OR code snippet
  - strategy_type: "text" or "code"
  - score: numeric score from the Scorer (1-10)
  - embedding: vector embedding of the task description
"""
import json
import os
import numpy as np
from typing import List, Dict, Optional, Tuple

from config import STRATEGY_LIBRARY_DIR


class StrategyLibrary:
    """Persistent strategy library backed by a JSON file + numpy embeddings."""

    def __init__(self, library_path: Optional[str] = None):
        self.library_path = library_path or os.path.join(
            STRATEGY_LIBRARY_DIR, "strategies.json"
        )
        self.embeddings_path = self.library_path.replace(".json", "_embeddings.npy")
        self.strategies: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load()

    def _load(self):
        if os.path.exists(self.library_path):
            with open(self.library_path, "r") as f:
                self.strategies = json.load(f)
        if os.path.exists(self.embeddings_path):
            self.embeddings = np.load(self.embeddings_path)
        else:
            self.embeddings = None

    def save(self):
        os.makedirs(os.path.dirname(self.library_path), exist_ok=True)
        with open(self.library_path, "w") as f:
            json.dump(self.strategies, f, indent=2, ensure_ascii=False)
        if self.embeddings is not None:
            np.save(self.embeddings_path, self.embeddings)

    def add_strategy(
        self,
        task_description: str,
        strategy_text: str,
        strategy_type: str,
        score: float,
        embedding: List[float],
        metadata: Optional[Dict] = None,
    ):
        strategy = {
            "id": len(self.strategies),
            "task_description": task_description,
            "strategy_text": strategy_text,
            "strategy_type": strategy_type,  # "text" or "code"
            "score": score,
            "metadata": metadata or {},
        }
        self.strategies.append(strategy)

        emb_array = np.array(embedding, dtype=np.float32).reshape(1, -1)
        if self.embeddings is None:
            self.embeddings = emb_array
        else:
            self.embeddings = np.vstack([self.embeddings, emb_array])

        self.save()
        return strategy["id"]

    def retrieve_top_k(
        self, query_embedding: List[float], k: int = 10
    ) -> List[Tuple[Dict, float]]:
        """Retrieve top-k strategies by cosine similarity."""
        if not self.strategies or self.embeddings is None:
            return []

        query = np.array(query_embedding, dtype=np.float32)
        query_norm = query / (np.linalg.norm(query) + 1e-10)

        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-10
        normed = self.embeddings / norms
        similarities = normed @ query_norm

        k = min(k, len(self.strategies))
        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            results.append((self.strategies[idx], float(similarities[idx])))
        return results

    def __len__(self):
        return len(self.strategies)

    def get_strategies_by_score(self, min_score=None, max_score=None) -> List[Dict]:
        results = []
        for s in self.strategies:
            score = s["score"]
            if min_score is not None and score < min_score:
                continue
            if max_score is not None and score > max_score:
                continue
            results.append(s)
        return results
