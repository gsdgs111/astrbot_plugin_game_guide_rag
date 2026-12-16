"""Offline unit tests for GameGuideEngine (0 API calls, 0 external dependencies)."""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import GameGuideEngine
from scripts.init_sample_db import build_sample_db


def run_all() -> None:
    sample_pack = ROOT / "examples" / "sample_pack"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_pack = Path(tmp) / "pack"
        tmp_state = Path(tmp) / "state"
        tmp_pack.mkdir()
        for fn in ("kb_fact_guide.jsonl", "kb_deep_analysis.jsonl"):
            (tmp_pack / fn).write_text((sample_pack / fn).read_text(encoding="utf-8"), encoding="utf-8")
        build_sample_db(tmp_pack / "quote_lookup.sqlite")

        eng = GameGuideEngine(tmp_pack, tmp_state, vector_enable=False, fold_min_spoiler=2)

        # 1) Newbie S0/S1 query MUST NOT leak S2 or S3
        p1 = eng.plan_turn("g1", "u_newbie", "第一天房费凑不够怎么办？孤岛真相是什么？")
        assert p1.max_spoiler == 1
        assert not p1.should_fold
        assert all(int(d["spoiler"]) <= 1 for d in p1.fact_hits + p1.deep_hits)
        assert any(d["id"] == "demo_s1_01" for d in p1.fact_hits)

        # 2) Single-entity S2 unlock (mentioning 渔村 allows 渔村 S2 card and triggers folding!)
        p2 = eng.plan_turn("g1", "u_mid", "我刚到渔村，这边的教堂支线怎么触发？")
        assert p2.max_spoiler == 2
        assert any(d["id"] == "demo_s2_01" for d in p2.fact_hits)
        assert p2.should_fold is True

        # 3) Veteran persistent S3 unlock + instant reset via 关闭剧透
        p3 = eng.plan_turn("g1", "u_vet", "已通关，孤岛真相和幕后人物是怎么回事？")
        assert p3.max_spoiler == 3
        assert any(d["id"] == "demo_s3_01" for d in p3.fact_hits)
        assert p3.should_fold is True

        p3_next = eng.plan_turn("g1", "u_vet", "孤岛还有什么细节？")
        assert p3_next.max_spoiler == 3  # persisted across turns

        p3_reset = eng.plan_turn("g1", "u_vet", "关闭剧透，开局属性怎么加点？")
        assert p3_reset.max_spoiler == 1
        assert not any(int(d["spoiler"]) >= 2 for d in p3_reset.fact_hits)

        # 4) 0-Token SQLite exact quote lookup respects spoiler ceiling
        q_safe = eng.lookup_quotes("房费", max_spoiler=1)
        assert len(q_safe) == 1 and q_safe[0]["speaker"] == "旅馆老板"
        q_blocked = eng.lookup_quotes("孤岛", max_spoiler=1)
        assert len(q_blocked) == 0
        q_s3 = eng.lookup_quotes("孤岛", max_spoiler=3)
        assert len(q_s3) == 1

        # 5) Missed query auto-logged
        p_miss = eng.plan_turn("g1", "u_newbie", "火星殖民地反重力反应堆怎么造")
        assert p_miss.mode == "chat"
        assert (tmp_state / "missed_queries.jsonl").exists()

    print("ALL 5 OFFLINE TESTS PASSED!")


if __name__ == "__main__":
    run_all()
