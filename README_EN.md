# AstrBot Game Guide RAG (`astrbot_plugin_game_guide_rag`)

[中文文档](README.md) | **English**

A low-cost, spoiler-safe, hallucination-resistant **hybrid RAG assistant plugin** for AstrBot v4.x, built for dedicated game communities — from narrative CRPGs/AVGs (*Disco Elysium*, *Baldur's Gate 3*) to Paradox grand strategy games (*Hearts of Iron IV*, *Victoria 3*).

> **Core Philosophy**: Move everything expensive or error-prone (hybrid retrieval, edge reranking, entity-level spoiler gating, collapsible spoiler cards, exact quote/data SQLite lookups, and miss logging) into **0-Token deterministic local code**. Let the LLM focus purely on understanding player intent and delivering concise, in-character answers.

---

## Key Features

- **Hybrid Retrieval + RRF (`k=10`)**: Combines local `BM25` (with optional `jieba` Chinese segmentation and zero-dependency CJK bigram fallback) with OpenAI-compatible embeddings (e.g., `BAAI/bge-m3`, 4s timeout fail-open to pure BM25). Uses `k=10` for higher top-rank consensus on focused game KBs compared to the literature default `k=60`.
- **Rerank-to-Edges**: Places the highest-scoring chunks at the very beginning and very end of the injected context to mitigate Lost-in-the-Middle attention decay.
- **Zero Prefix-Cache Breakage**: Injects retrieved cards via `extra_user_content_parts` without mutating `system_prompt`.
- **Entity-Level Spoiler Gate (`S0`–`S3`) + QQ Collapsible Cards**:
  - Defaults to early-game safe mode (`S0`–`S1`);
  - Mentioning a mid/late-game location or character (`S2`) unlocks **only that specific entity**, never leaking unrelated questlines;
  - Veterans can send `已通关` (or customize the trigger) for a persistent 7-day full-spoiler unlock, and reset anytime via `关闭剧透`;
  - Replies touching `S2` / `S3` spoilers are automatically wrapped into QQ **`Comp.Nodes` collapsible merged-forward cards** so unspoiled players never see them accidentally.
- **0-Token SQLite Exact Lookup (`/台词`)**: Exact dialogue lines, console commands, event IDs, or unit/law stats are queried directly from a read-only SQLite database — zero LLM hallucination.
- **Short Follow-up Augmentation & 0-Token Miss Logging**: Automatically appends the previous turn's subject to short 5-minute follow-ups for retrieval; logs unhit queries to `data/missed_queries.jsonl` for offline incremental KB expansion.

---

## Quick Start

### 1. Run Offline Unit Tests (0 API calls)
```bash
python tests/test_engine.py
```

### 2. Install into AstrBot v4.x
1. Place this repository in AstrBot's `data/plugins/astrbot_plugin_game_guide_rag/`;
2. Configure `enabled_groups` and `pack_dir` in the AstrBot WebUI plugin settings;
3. (Optional) Precompute incremental embeddings for your JSONL knowledge packs:
```bash
EMBED_API_BASE=https://api.siliconflow.cn/v1 \
EMBED_API_KEY=your_key \
EMBED_MODEL=BAAI/bge-m3 \
python scripts/build_vec_index.py /path/to/your_pack/kb_fact_guide.jsonl
```
4. Bind a dedicated, concise persona (see `examples/persona_template.md`, recommended ≤ 1,500 chars) to the game group, and isolate it from daily companion memory/self-learning plugins.

---

## Adapting Across Game Genres

| Dimension | Narrative / CRPG / AVG (*Disco Elysium*, *BG3*) | Paradox Grand Strategy (*HOI4*, *Victoria 3*) |
|---|---|---|
| **Primary Pain Point** | Plot spoilers & fabricated dialogue/translations | **Version/DLC drift**, **Mod mixing**, & fabricated formulas/IDs |
| **Rule Gate** | Out-of-the-box `S0`–`S3` entity spoiler gate + collapsible cards | Filter by `version` + `mod` metadata (default to latest `vanilla`, flag outdated patch cards) |
| **SQLite Exact Table** | Official dialogue lookup (`/台词`) | Parse local `common/` & `localisation/` files via Python for console commands, event IDs, and unit/law stats |

---

## Disclaimer & Copyright
This repository contains **only original engine code, build scripts, and synthetic placeholder examples**. No copyrighted game scripts, dialogue dumps, novels, or third-party guides are included. Users must supply their own local knowledge packs.

## License
MIT
