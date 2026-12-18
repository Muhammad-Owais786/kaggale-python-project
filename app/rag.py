from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class LegalRAG:
    def __init__(self, docs_dir: str = "data/legal_docs"):
        self.chunks: list[dict[str, str]] = []
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = None
        self._load_docs(docs_dir)

    def _load_docs(self, docs_dir: str) -> None:
        base = Path(docs_dir)
        if not base.exists():
            return
        for path in base.rglob("*"):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for block in text.split("\n# "):
                cleaned = block.strip().lstrip("#").strip()
                if len(cleaned) < 20:
                    continue
                lines = cleaned.splitlines()
                title = lines[0].strip()
                body = "\n".join(lines[1:]).strip() or title
                self.chunks.append({"source": path.name, "title": title, "content": body})

        if self.chunks:
            corpus = [f"{c['title']} {c['content']}" for c in self.chunks]
            self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, category: str | None = None, top_k: int = 3) -> list[dict]:
        if not self.chunks or self.matrix is None:
            return []
        search_text = f"{category} {query}".strip() if category else query
        q_vec = self.vectorizer.transform([search_text])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] <= 0.0:
                continue
            item = self.chunks[idx]
            results.append({
                "source": item["source"],
                "title": item["title"],
                "content": item["content"],
                "score": round(float(scores[idx]), 4),
            })
        return results
