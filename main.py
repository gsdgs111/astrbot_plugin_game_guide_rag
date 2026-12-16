"""
Standalone AstrBot v4.x Plugin: Game Guide Hybrid RAG Assistant
- Injects retrieved context via extra_user_content_parts (zero system_prompt cache breakage)
- Wraps mid/late-game spoiler replies into QQ Comp.Nodes collapsible merged-forward cards
- Provides 0-Token /台词 (or /查表) SQLite exact lookup command
"""

from __future__ import annotations

from pathlib import Path

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register
import astrbot.api.message_components as Comp

from .engine import GameGuideEngine


@register(
    "astrbot_plugin_game_guide_rag",
    "gsdgs111",
    "通用游戏群混合检索攻略助手（BM25+向量 RRF k=10 / 防剧透折叠 / 0-Token SQLite 查表）",
    "3.0.0",
)
class GameGuideRagPlugin(Star):
    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        self.cfg = config or {}
        self.enabled_groups = {str(g).strip() for g in (self.cfg.get("enabled_groups") or []) if str(g).strip()}

        base_dir = Path(__file__).resolve().parent
        raw_pack = str(self.cfg.get("pack_dir") or "./examples/sample_pack")
        pack_dir = Path(raw_pack) if Path(raw_pack).is_absolute() else (base_dir / raw_pack)
        state_dir = base_dir / "data"

        self.engine = GameGuideEngine(
            pack_dir=pack_dir,
            state_dir=state_dir,
            vector_enable=bool(self.cfg.get("vector_enable", False)),
            embed_api_base=str(self.cfg.get("embed_api_base", "")),
            embed_api_key=str(self.cfg.get("embed_api_key", "")),
            embed_model=str(self.cfg.get("embed_model", "BAAI/bge-m3")),
            fold_min_spoiler=int(self.cfg.get("fold_min_spoiler", 2)),
            spoiler_unlock_ttl_days=int(self.cfg.get("spoiler_unlock_ttl_days", 7)),
        )
        logger.info(
            "[game_guide_rag] loaded fact=%d deep=%d vec=%s",
            len(self.engine.fact_docs),
            len(self.engine.deep_docs),
            self.engine.vector_enable,
        )

    def _is_enabled_group(self, event: AstrMessageEvent) -> bool:
        gid = str(event.get_group_id() or "").strip()
        return bool(gid) and (not self.enabled_groups or gid in self.enabled_groups)

    @filter.command("台词")
    async def cmd_quote(self, event: AstrMessageEvent, keyword: str = ""):
        """0-Token 精确查台词/游戏表：/台词 关键词"""
        if not self._is_enabled_group(event):
            return
        kw = keyword.strip()
        if not kw:
            yield event.plain_result("用法：/台词 关键词（例：/台词 房费）")
            return
        rows = self.engine.lookup_quotes(kw, max_spoiler=1, limit=3)
        if not rows:
            yield event.plain_result(f"未查到包含「{kw}」的前期台词。")
            return
        lines = [f"• {r['speaker']}：{r['zh']}" for r in rows]
        yield event.plain_result("\n".join(lines))

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self._is_enabled_group(event):
            return
        query = (event.message_str or "").strip()
        if not query:
            return
        gid = str(event.get_group_id() or "")
        uid = str(event.get_sender_id() or "")
        qvec = await self.engine.embed_query(query)
        plan = self.engine.plan_turn(gid, uid, query, query_vec=qvec)
        event.set_extra("_game_guide_plan", plan)
        if plan.context_block:
            # Append to extra_user_content_parts so system_prompt prefix cache stays 100% intact
            if getattr(req, "extra_user_content_parts", None) is None:
                req.extra_user_content_parts = []
            req.extra_user_content_parts.append(Comp.Plain(plan.context_block))

    @filter.on_decorating_result()
    async def on_decorating_result(self, event: AstrMessageEvent):
        if not self._is_enabled_group(event):
            return
        plan = event.get_extra("_game_guide_plan")
        if not plan or not plan.should_fold:
            return
        result = event.get_result()
        if not result or not result.chain:
            return
        plain = "".join(str(getattr(seg, "text", "") or "") for seg in result.chain if isinstance(seg, Comp.Plain)).strip()
        if not plain:
            return
        self_id = str(getattr(event, "get_self_id", lambda: "0")() or "0")
        try:
            warn_node = Comp.Node(
                uin=self_id,
                name="⚠️剧透折叠（未通关慎点）",
                content=[Comp.Plain("⚠️ 以下含中后期剧透内容，未通关玩家请勿展开：")],
            )
            body_node = Comp.Node(
                uin=self_id,
                name="游戏攻略助手",
                content=[Comp.Plain(plain)],
            )
            result.chain = [Comp.Nodes([warn_node, body_node])]
        except Exception as exc:
            logger.warning("[game_guide_rag] fold card failed: %r", exc)
