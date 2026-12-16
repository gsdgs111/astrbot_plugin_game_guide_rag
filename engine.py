"""
Generic Game Guide Hybrid RAG Engine (Open-Source Edition)
- BM25 + Optional Embedding (BAAI/bge-m3) with RRF (k=10)
- Rerank-to-Edges (mitigates Lost-in-the-Middle attention decay)
- Entity-level Spoiler Gate (S0-S3) + 7-day veteran unlock + instant reset
- 5-minute short follow-up context augmentation for retrieval
- 0-Token SQLite read-only exact lookup (quotes / console commands / stats)
- 0-Token missed_queries.jsonl self-improvement log
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests

try:
    import jieba  # type: ignore
except Exception:
    jieba = None


EXPLICIT_UNLOCK_RE = re.compile(r"^(?:剧透|spoiler)[\s:：]", re.I)
VETERAN_UNLOCK_RE = re.compile(r"(已通关|通关了|不怕剧透|解锁全部剧透|解锁剧透|全剧透)")
RESET_SPOILER_RE = re.compile(r"(关闭剧透|恢复防剧透|重置剧透|开启防剧透)")
FOLLOWUP_SHORT_RE = re.compile(r"(然后呢|后来呢|那他呢|那她呢|还有呢|为什么|怎么说|详细说说|展开讲讲|具体呢)")
QUOTE_CUE_RE = re.compile(r"(原话|台词|原文|说过什么|怎么说的|哪句)")


STOPWORDS = frozenset({"怎么", "怎么办", "什么", "如何", "为什么", "的", "了", "吗", "呢", "啊", "吧", "是", "在", "和", "与", "就", "都", "也", "把", "被", "这", "那"})


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese/English text with jieba when available, else CJK bigrams + words."""
    s = (text or "").lower().strip()
    if not s:
        return []
    if jieba is not None:
        toks = [t.strip() for t in jieba.lcut(s) if t.strip() and t.strip() not in STOPWORDS and not re.fullmatch(r"[\W_]+", t)]
        if toks:
            return toks
    # Zero-dependency fallback: alphanumeric words + CJK unigrams & bigrams
    tokens = re.findall(r"[a-z0-9_]+", s)
    cjk = re.findall(r"[\u4e00-\u9fff]+", s)
    for seg in cjk:
        for ch in seg:
            tokens.append(ch)
        for i in range(len(seg) - 1):
            tokens.append(seg[i : i + 2])
    return tokens


def rerank_to_edges(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Place highest-ranked documents at the beginning and very end to reduce middle attention decay."""
    if len(docs) <= 2:
        return list(docs)
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs):
        if idx % 2 == 0:
            left.append(doc)
        else:
            right.append(doc)
    right.reverse()
    return left + right


@dataclass
class TurnPlan:
    mode: str  # "guide" | "chat"
    max_spoiler: int
    explicit_unlock: bool
    fact_hits: list[dict[str, Any]] = field(default_factory=list)
    deep_hits: list[dict[str, Any]] = field(default_factory=list)
    quote_hits: list[str] = field(default_factory=list)
    should_fold: bool = False
    context_block: str = ""


class BM25Index:
    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()
        for d in docs:
            toks = tokenize(f"{d.get('title', '')} {d.get('category', '')} {d.get('text', '')}")
            c = Counter(toks)
            self.doc_tokens.append(c)
            self.doc_lens.append(len(toks))
            for t in c:
                self.df[t] += 1
        self.n = len(docs)
        self.avgdl = (sum(self.doc_lens) / self.n) if self.n else 1.0

    def score_all(self, query: str) -> list[tuple[int, float]]:
        q_toks = tokenize(query)
        if not q_toks or not self.n:
            return []
        scores: list[tuple[int, float]] = []
        for idx, c in enumerate(self.doc_tokens):
            dl = self.doc_lens[idx]
            s = 0.0
            for t in q_toks:
                tf = c.get(t, 0)
                if not tf:
                    continue
                df = self.df.get(t, 0)
                idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                s += idf * (tf * (self.k1 + 1.0) / denom)
            if s > 0:
                scores.append((idx, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores


class GameGuideEngine:
    def __init__(
        self,
        pack_dir: str | Path,
        state_dir: str | Path,
        *,
        vector_enable: bool = False,
        embed_api_base: str = "",
        embed_api_key: str = "",
        embed_model: str = "BAAI/bge-m3",
        fold_min_spoiler: int = 2,
        spoiler_unlock_ttl_days: int = 7,
        rrf_k: int = 10,
    ) -> None:
        self.pack_dir = Path(pack_dir)
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.vector_enable = bool(vector_enable and embed_api_base and embed_api_key)
        self.embed_api_base = embed_api_base.rstrip("/")
        self.embed_api_key = embed_api_key
        self.embed_model = embed_model
        self.fold_min_spoiler = max(1, int(fold_min_spoiler))
        self.unlock_ttl_sec = max(1, int(spoiler_unlock_ttl_days)) * 86400
        self.rrf_k = int(rrf_k)

        self.fact_docs = self._load_jsonl(self.pack_dir / "kb_fact_guide.jsonl")
        self.deep_docs = self._load_jsonl(self.pack_dir / "kb_deep_analysis.jsonl")
        self.fact_bm25 = BM25Index(self.fact_docs)
        self.deep_bm25 = BM25Index(self.deep_docs)

        self.fact_vecs = self._load_vecs(self.pack_dir / "kb_fact_guide.vec.npz", self.fact_docs)
        self.deep_vecs = self._load_vecs(self.pack_dir / "kb_deep_analysis.vec.npz", self.deep_docs)

        self.quote_db_path = self.pack_dir / "quote_lookup.sqlite"
        self.progress_path = self.state_dir / "user_progress.json"
        self.missed_log_path = self.state_dir / "missed_queries.jsonl"
        self._progress: dict[str, dict[str, Any]] = self._load_progress()
        self._last_query: dict[tuple[str, str], tuple[float, str]] = {}

        # Collect S2 entity names from KB metadata for single-entity spoiler isolation
        self.s2_entities: set[str] = set()
        for d in self.fact_docs + self.deep_docs:
            ent = str(d.get("entity", "") or "").strip()
            if ent and int(d.get("spoiler", 0)) == 2:
                self.s2_entities.add(ent)

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        out: list[dict[str, Any]] = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s:
                out.append(json.loads(s))
        return out

    @staticmethod
    def _load_vecs(path: Path, docs: list[dict[str, Any]]) -> np.ndarray | None:
        if not path.exists() or not docs:
            return None
        z = np.load(path, allow_pickle=False)
        id_to_vec = {str(cid): vec for cid, vec in zip(z["ids"], z["vectors"])}
        rows = [id_to_vec.get(str(d["id"])) for d in docs]
        if any(r is None for r in rows):
            return None
        return np.stack(rows, axis=0).astype(np.float32)

    def _load_progress(self) -> dict[str, dict[str, Any]]:
        if not self.progress_path.exists():
            return {}
        try:
            return json.loads(self.progress_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_progress(self) -> None:
        self.progress_path.write_text(json.dumps(self._progress, ensure_ascii=False, indent=2), encoding="utf-8")

    def _get_spoiler_state(self, gid: str, uid: str, query: str, now: float) -> tuple[int, bool, set[str]]:
        key = f"{gid}:{uid}"
        rec = self._progress.get(key, {})
        if now - float(rec.get("updated_at", 0)) > self.unlock_ttl_sec:
            rec = {}

        q = query.strip()
        explicit_unlock = bool(EXPLICIT_UNLOCK_RE.search(q))
        if RESET_SPOILER_RE.search(q):
            rec["s3_unlocked"] = False
            explicit_unlock = False
        elif VETERAN_UNLOCK_RE.search(q):
            rec["s3_unlocked"] = True
            explicit_unlock = True

        rec["updated_at"] = now
        self._progress[key] = rec
        self._save_progress()

        mentioned_s2 = {ent for ent in self.s2_entities if ent in q}
        if explicit_unlock or bool(rec.get("s3_unlocked", False)):
            return 3, True, mentioned_s2
        if mentioned_s2:
            return 2, False, mentioned_s2
        return 1, False, set()

    def _augment_followup(self, gid: str, uid: str, query: str, now: float) -> str:
        key = (gid, uid)
        q = query.strip()
        prev = self._last_query.get(key)
        self._last_query[key] = (now, q)
        if prev and (now - prev[0] <= 300) and len(q) <= 18 and FOLLOWUP_SHORT_RE.search(q):
            return f"{prev[1]} {q}"
        return q

    async def embed_query(self, query: str) -> np.ndarray | None:
        if not self.vector_enable:
            return None

        def _call() -> np.ndarray | None:
            try:
                r = requests.post(
                    f"{self.embed_api_base}/embeddings",
                    headers={"Authorization": f"Bearer {self.embed_api_key}", "Content-Type": "application/json"},
                    json={"model": self.embed_model, "input": [query[:800]]},
                    timeout=4.0,
                )
                r.raise_for_status()
                v = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)
                nrm = float(np.linalg.norm(v))
                return (v / nrm) if nrm > 0 else v
            except Exception:
                return None

        return await asyncio.to_thread(_call)

    def _hybrid_search(
        self,
        query: str,
        docs: list[dict[str, Any]],
        bm25: BM25Index,
        vecs: np.ndarray | None,
        query_vec: np.ndarray | None,
        *,
        max_spoiler: int,
        allowed_s2: set[str],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not docs:
            return []

        def _allowed(d: dict[str, Any]) -> bool:
            sp = int(d.get("spoiler", 0))
            if sp > max_spoiler:
                return False
            if max_spoiler == 2 and sp == 2:
                ent = str(d.get("entity", "") or "").strip()
                if ent and ent not in allowed_s2:
                    return False
            return True

        bm25_ranks: dict[int, int] = {}
        rank = 0
        for idx, _ in bm25.score_all(query):
            if _allowed(docs[idx]):
                rank += 1
                bm25_ranks[idx] = rank
                if rank >= 25:
                    break

        vec_ranks: dict[int, int] = {}
        if vecs is not None and query_vec is not None and len(vecs) == len(docs):
            sims = vecs @ query_vec
            order = np.argsort(-sims)
            rank = 0
            for idx in order:
                i = int(idx)
                if float(sims[i]) < 0.25:
                    break
                if _allowed(docs[i]):
                    rank += 1
                    vec_ranks[i] = rank
                    if rank >= 25:
                        break

        cand = set(bm25_ranks) | set(vec_ranks)
        if not cand:
            return []

        fused: list[tuple[int, float]] = []
        for i in cand:
            score = 0.0
            if i in bm25_ranks:
                score += 1.0 / (self.rrf_k + bm25_ranks[i])
            if i in vec_ranks:
                score += 1.0 / (self.rrf_k + vec_ranks[i])
            fused.append((i, score))
        fused.sort(key=lambda x: x[1], reverse=True)
        return rerank_to_edges([docs[i] for i, _ in fused[:top_k]])

    def lookup_quotes(self, keyword: str, *, max_spoiler: int = 1, limit: int = 3, offset: int = 0) -> list[dict[str, Any]]:
        if not self.quote_db_path.exists():
            return []
        kw = f"%{keyword.strip().lower()}%"
        conn = sqlite3.connect(f"file:{self.quote_db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT speaker, zh, en, spoiler FROM quotes "
                "WHERE spoiler <= ? AND (zh_lower LIKE ? OR en_lower LIKE ? OR lower(speaker) LIKE ?) "
                "LIMIT ? OFFSET ?",
                (max_spoiler, kw, kw, kw, limit, offset),
            ).fetchall()
            return [{"speaker": r[0], "zh": r[1], "en": r[2], "spoiler": r[3]} for r in rows]
        finally:
            conn.close()

    def _log_missed(self, gid: str, query: str, max_spoiler: int) -> None:
        entry = {"ts": int(time.time()), "gid": gid, "max_spoiler": max_spoiler, "query": query[:200]}
        with self.missed_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def plan_turn(
        self,
        gid: str,
        uid: str,
        query: str,
        *,
        query_vec: np.ndarray | None = None,
        now: float | None = None,
    ) -> TurnPlan:
        ts = now if now is not None else time.time()
        max_sp, explicit_unlock, allowed_s2 = self._get_spoiler_state(gid, uid, query, ts)
        search_q = self._augment_followup(gid, uid, query, ts)

        fact_hits = self._hybrid_search(
            search_q, self.fact_docs, self.fact_bm25, self.fact_vecs, query_vec,
            max_spoiler=max_sp, allowed_s2=allowed_s2, top_k=3,
        )
        deep_hits = self._hybrid_search(
            search_q, self.deep_docs, self.deep_bm25, self.deep_vecs, query_vec,
            max_spoiler=max_sp, allowed_s2=allowed_s2, top_k=2,
        )

        quote_hits: list[str] = []
        if QUOTE_CUE_RE.search(query):
            for tok in tokenize(query)[:2]:
                if len(tok) >= 2:
                    for row in self.lookup_quotes(tok, max_spoiler=max_sp, limit=2):
                        quote_hits.append(f"{row['speaker']}：{row['zh']}")
                    if quote_hits:
                        break

        if not fact_hits and not deep_hits and not quote_hits:
            if len(query.strip()) >= 6:
                self._log_missed(gid, query, max_sp)
            return TurnPlan(mode="chat", max_spoiler=max_sp, explicit_unlock=explicit_unlock)

        hit_high_sp = any(int(d.get("spoiler", 0)) >= self.fold_min_spoiler for d in fact_hits + deep_hits)
        should_fold = bool(hit_high_sp or EXPLICIT_UNLOCK_RE.search(query.strip()))

        parts = [f"[检索上下文｜当前允许最高剧透:S{max_sp}｜未在卡片中的剧透严禁自行补充]"]
        for d in fact_hits:
            parts.append(d.get("text", ""))
        for d in deep_hits:
            parts.append(d.get("text", ""))
        if quote_hits:
            parts.append("【官方台词/精确查表核对】\n" + "\n".join(quote_hits[:2]))

        return TurnPlan(
            mode="guide",
            max_spoiler=max_sp,
            explicit_unlock=explicit_unlock,
            fact_hits=fact_hits,
            deep_hits=deep_hits,
            quote_hits=quote_hits[:2],
            should_fold=should_fold,
            context_block="\n\n".join(parts),
        )
