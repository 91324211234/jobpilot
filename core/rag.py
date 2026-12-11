from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source: str
    category: str
    title: str
    content: str


@dataclass
class RetrievedChunk:
    chunk: KnowledgeChunk
    score: float


def _zh_en_tokenizer(text: str) -> List[str]:
    """中英文混合分词器（英文词 + 中文单字/二元组），适配 scikit-learn 向量化。"""
    text = text.lower()
    en_tokens = re.findall(r"[a-z0-9_+#.-]{2,}", text)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


CATEGORY_MAP = {
    "star_resume_guide.md": "简历优化规范",
    "ats_screening_rules.md": "ATS 初筛机制",
    "interview_questions.md": "技术与 AI 面试题库",
    "pm_ops_interview.md": "产品与通用面试题库",
    "career_risk_guide.md": "劳动法与避雷指南",
    "salary_negotiation.md": "谈薪与反问策略",
}


class LocalKnowledgeBase:
    """
    本地向量知识库（RAG 检索引擎）：
    使用 scikit-learn TfidfVectorizer 构建高维稀疏向量空间，支持动态增量文档入库与余弦相似度 Top-K 召回。
    """

    def __init__(self, kb_dir: str | Path) -> None:
        self.kb_dir = Path(kb_dir)
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.chunks: List[KnowledgeChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self.reload()

    def reload(self) -> None:
        self.chunks = []
        idx = 1
        for file_path in sorted(self.kb_dir.glob("*")):
            if file_path.suffix.lower() not in {".md", ".txt"}:
                continue
            raw = file_path.read_text(encoding="utf-8", errors="ignore")
            category = CATEGORY_MAP.get(file_path.name, "自定义扩展知识")
            for title, content in self._split_markdown(file_path.name, raw):
                self.chunks.append(
                    KnowledgeChunk(
                        chunk_id=f"KB-{idx:03d}",
                        source=file_path.name,
                        category=category,
                        title=title,
                        content=content,
                    )
                )
                idx += 1

        if not self.chunks:
            self._vectorizer = None
            self._matrix = None
            return

        corpus = [f"{c.category} {c.title} {c.content}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(
            tokenizer=_zh_en_tokenizer,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(corpus)

    def add_document(self, filename: str, content: str) -> int:
        """动态向本地知识库写入新文档并立即重建向量索引。"""
        safe_name = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff.-]", "_", filename)
        if not safe_name.lower().endswith((".md", ".txt")):
            safe_name += ".md"
        target = self.kb_dir / safe_name
        target.write_text(content, encoding="utf-8")
        self.reload()
        return len(self.chunks)

    @staticmethod
    def _split_markdown(source: str, text: str) -> List[tuple[str, str]]:
        sections = re.split(r"\n(?=#{1,3}\s+)", text.strip())
        result: List[tuple[str, str]] = []
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            lines = sec.splitlines()
            title = lines[0].lstrip("#").strip() if lines[0].startswith("#") else source
            body = "\n".join(lines[1:]).strip() if len(lines) > 1 else sec
            if len(body) < 18:
                continue
            result.append((title, sec))
        return result

    def retrieve(
        self, query: str, top_k: int = 3, source_filter: str | None = None
    ) -> List[RetrievedChunk]:
        if not self.chunks or self._vectorizer is None or self._matrix is None or not query.strip():
            return []

        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]

        ranked: List[RetrievedChunk] = []
        for idx, score in enumerate(sims):
            chunk = self.chunks[idx]
            if source_filter and source_filter not in chunk.source:
                continue
            ranked.append(RetrievedChunk(chunk=chunk, score=round(float(score), 4)))

        ranked.sort(key=lambda x: x.score, reverse=True)
        positive = [r for r in ranked[:top_k] if r.score > 0.01]
        return positive if positive else ranked[:top_k]

    def list_documents(self) -> List[Dict[str, object]]:
        stats: Dict[str, int] = Counter(c.source for c in self.chunks)
        return [
            {
                "file": name,
                "category": CATEGORY_MAP.get(name, "自定义扩展知识"),
                "chunks": count,
            }
            for name, count in stats.items()
        ]
