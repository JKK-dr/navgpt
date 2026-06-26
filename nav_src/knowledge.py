import hashlib
import json
import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


class HybridKnowledgeLibrary:
    """A lightweight Vector-BM25 knowledge library for KM-Nav.

    Each entry follows the paper's <item, knowledge> structure. The retrieval
    score combines BM25 lexical matching with a deterministic hashed term-vector
    cosine score, avoiding extra embedding dependencies.
    """

    def __init__(
        self,
        path: str,
        top_k: int = 5,
        alpha: float = 0.55,
        vector_dim: int = 256,
    ):
        self.path = path
        self.top_k = top_k
        self.alpha = alpha
        self.vector_dim = vector_dim
        self.entries: List[Dict] = []
        self._doc_tokens: List[List[str]] = []
        self._doc_freq: Counter = Counter()
        self._avg_doc_len = 0.0
        self.load()

    def load(self):
        if not self.path or not os.path.exists(self.path):
            self.entries = []
            self._rebuild_index()
            return

        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("entries", [])
        self.entries = [
            {
                "item": str(entry.get("item", "")).strip(),
                "knowledge": str(entry.get("knowledge", "")).strip(),
                "metadata": entry.get("metadata", {}),
            }
            for entry in data
            if entry.get("item") and entry.get("knowledge")
        ]
        self._rebuild_index()

    def save(self):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"entries": self.entries}, f, indent=2, ensure_ascii=False)

    def add_entry(self, item: str, knowledge: str, metadata: Optional[Dict] = None) -> bool:
        item = (item or "").strip()
        knowledge = (knowledge or "").strip()
        if not item or not knowledge:
            return False

        normalized = (item + "\n" + knowledge).lower()
        for entry in self.entries:
            old = (entry["item"] + "\n" + entry["knowledge"]).lower()
            if old == normalized:
                return False

        self.entries.append(
            {
                "item": item,
                "knowledge": knowledge,
                "metadata": metadata or {},
            }
        )
        self._rebuild_index()
        return True

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: float = 0.0,
    ) -> List[Dict]:
        if not self.entries:
            return []

        top_k = self.top_k if top_k is None else top_k
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        bm25_scores = self._bm25_scores(query_tokens)
        vector_scores = [
            self._cosine(self._hash_vector(query_tokens), self._hash_vector(tokens))
            for tokens in self._doc_tokens
        ]

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        scored = []
        for entry, bm25, vector in zip(self.entries, bm25_scores, vector_scores):
            bm25_norm = bm25 / max_bm25 if max_bm25 > 0 else 0.0
            score = self.alpha * bm25_norm + (1.0 - self.alpha) * vector
            if score >= min_score:
                item = dict(entry)
                item["score"] = score
                scored.append(item)

        scored.sort(key=lambda entry: entry["score"], reverse=True)
        return scored[:top_k]

    @staticmethod
    def format_entries(entries: List[Dict]) -> str:
        if not entries:
            return "No relevant navigation knowledge has been retrieved."
        lines = []
        for idx, entry in enumerate(entries, 1):
            lines.append(
                f"{idx}. <{entry['item']}>: {entry['knowledge']}"
            )
        return "\n".join(lines)

    def _rebuild_index(self):
        self._doc_tokens = [
            _tokenize(entry["item"] + " " + entry["knowledge"])
            for entry in self.entries
        ]
        self._doc_freq = Counter()
        for tokens in self._doc_tokens:
            self._doc_freq.update(set(tokens))
        total_len = sum(len(tokens) for tokens in self._doc_tokens)
        self._avg_doc_len = total_len / len(self._doc_tokens) if self._doc_tokens else 0.0

    def _bm25_scores(self, query_tokens: List[str]) -> List[float]:
        k1 = 1.5
        b = 0.75
        doc_count = len(self._doc_tokens)
        scores = []
        for tokens in self._doc_tokens:
            term_freq = Counter(tokens)
            doc_len = len(tokens)
            score = 0.0
            for term in query_tokens:
                freq = term_freq.get(term, 0)
                if freq == 0:
                    continue
                doc_freq = self._doc_freq.get(term, 0)
                idf = math.log(1 + (doc_count - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = freq + k1 * (1 - b + b * doc_len / max(self._avg_doc_len, 1e-8))
                score += idf * freq * (k1 + 1) / denom
            scores.append(score)
        return scores

    def _hash_vector(self, tokens: List[str]) -> List[float]:
        vector = [0.0] * self.vector_dim
        counts = Counter(tokens)
        for token, count in counts.items():
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % self.vector_dim
            vector[index] += float(count)
        return vector

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)
