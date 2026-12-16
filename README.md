# AstrBot Game Guide RAG (`astrbot_plugin_game_guide_rag`)

**中文** | [English](README_EN.md)

面向**重度游戏玩家群**（文字冒险 / CRPG 如《极乐迪斯科》《博德之门 3》，以及 Paradox 大战略如《钢铁雄心 4》《维多利亚 3》）的**低成本、防剧透、防幻觉**混合检索攻略助手插件。

> **设计哲学**：把最容易出事故也最烧钱的事（双路混合检索、首尾重排、实体级防剧透、QQ 合并转发折叠、精确台词/数值查表、漏查日志）全部做成 **0-Token 确定性本地工程**；把大模型解放出来，只负责“看懂人话 + 用克制自然的口吻把干货讲清楚”。

---

## 核心特性

- **双路混合检索 + RRF (`k=10`)**：本地 `BM25`（支持 `jieba` 专名分词，无依赖自动回退 CJK 二元分词）+ 可选 OpenAI 兼容 Embedding（推荐 `BAAI/bge-m3`，4 秒超时自动 fail-open 降级纯 BM25）。针对中小规模垂直知识库采用 `k=10` 融合常数，头部信噪比显著优于文献默认 `k=60`。
- **首尾置顶重排（Rerank-to-Edges）**：将得分最高的核心卡片分别放置在上下文最开头与最末尾，对抗大模型的 U 型中段注意力衰退。
- **零破前缀缓存**：检索上下文全部注入 `extra_user_content_parts`，绝不动态修改 `system_prompt`，最大化命中模型前缀缓存。
- **实体级防剧透门（S0–S3）+ QQ 折叠卡片**：
  - 默认锁死前期（S0~S1）；
  - 点名中后期地点/人物（S2）时，**仅放行该单一实体**，绝不顺带剧透其他支线；
  - 老玩家发 `已通关` 可持久化解锁全剧透（默认 7 天 TTL，随时发 `关闭剧透` 复位）；
  - 凡命中 `S2 / S3` 中后期剧透，自动打包成 QQ **`Comp.Nodes` 合并转发折叠卡片**，未通关群友不点开绝对看不到。
- **0-Token SQLite 精确查表（`/台词`）**：台词原文、控制台作弊码、事件 ID、兵种/法律数值等容不得大模型瞎编的数据，全部走只读 SQLite 直查。
- **5 分钟短追问补主语 + 0-Token 漏查日志**：群友发“然后呢/为什么”自动拼接上轮主语仅用于检索；未命中问题自动落盘 `data/missed_queries.jsonl`，方便离线增量补卡。

---

## 目录结构

```text
astrbot_plugin_game_guide_rag/
├── main.py                      # AstrBot v4.x 插件入口
├── engine.py                    # 独立混合检索、防剧透与查表引擎
├── _conf_schema.json            # AstrBot WebUI 可视化配置项
├── metadata.yaml                # 插件元信息
├── scripts/
│   ├── build_vec_index.py       # 增量 Embedding 向量索引构建器（按 id+sha256 缓存）
│   └── init_sample_db.py        # 生成测试用示例 SQLite 库（不含任何版权内容）
├── examples/
│   ├── persona_template.md      # ≤1,500 字精简人格模板
│   └── sample_pack/             # 脱敏示范卡片（S0~S3）
└── tests/
    └── test_engine.py           # 5 项离线单测（0 API 费用）
```

---

## 快速开始

### 1. 运行离线单测（零配置）
```bash
python tests/test_engine.py
```

### 2. 安装到 AstrBot v4.x
1. 将本仓库放入 AstrBot 的 `data/plugins/astrbot_plugin_game_guide_rag/`；
2. 在 WebUI 插件配置中填写 `enabled_groups`（群号）与 `pack_dir`（你的本地知识交付包路径）；
3. 如需开启语义向量检索，先用增量脚本为自己的 `.jsonl` 生成 `.vec.npz`：
```bash
EMBED_API_BASE=https://api.siliconflow.cn/v1 \
EMBED_API_KEY=your_key \
EMBED_MODEL=BAAI/bge-m3 \
python scripts/build_vec_index.py /path/to/your_pack/kb_fact_guide.jsonl
```
4. 建议在 AstrBot 中为该游戏群绑定独立的精简人格（参考 `examples/persona_template.md`），并将该群加入日常记忆/自学习插件黑名单以防串味。

---

## 适配不同游戏品类：叙事/CRPG vs. P 社大战略

| 维度 | 叙事 / 文字冒险 / CRPG（如《极乐迪斯科》《博德之门 3》） | P 社大战略（如《钢铁雄心 4》《维多利亚 3》） |
|---|---|---|
| **核心痛点** | 剧透灾难、译名/台词瞎编 | **版本/DLC 漂移**、**Mod 串台**、数值/代码幻觉 |
| **规则闸门** | 开箱即用的 S0~S3 实体防剧透门 + QQ 折叠卡 | 将 `spoiler` 字段复用或扩展为 `version` + `mod` 过滤（默认锁 `vanilla` 与最新大版本） |
| **SQLite 查表** | 正版官中英台词库（`/台词`） | 直接用 Python 解析游戏本地 `common/` 与 `localisation/` 提取控制台代码、事件 ID、兵种/法律数值表 |

---

## 免责声明与版权说明
本仓库仅包含**纯自研引擎代码、构建脚本与原创脱敏示例**，不包含任何受版权保护的游戏台词、官方美术、小说原文或第三方攻略文章。请用户自行合规准备本地知识包。

## License
MIT
