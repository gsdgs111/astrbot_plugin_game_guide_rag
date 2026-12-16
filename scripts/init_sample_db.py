"""Initialize a tiny synthetic quote_lookup.sqlite for local testing (zero copyrighted content)."""

from pathlib import Path
import sqlite3

SAMPLE_ROWS = [
    ("旅馆老板", "今晚九点前不交房费，你就只能去外头吹海风了。", "Pay the room fee before 9 PM, or sleep in the wind.", 1),
    ("搭档", "深呼吸，先从最基础的现场线索查起。", "Take a breath. Start with the basic clues on site.", 0),
    ("神秘人", "（S3剧透测试条目）真相藏在雾后的孤岛上。", "(S3 spoiler demo) The truth lies on the island beyond the fog.", 3),
]


def build_sample_db(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    conn = sqlite3.connect(out_path)
    conn.execute(
        "CREATE TABLE quotes ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "speaker TEXT NOT NULL, "
        "zh TEXT NOT NULL, "
        "en TEXT NOT NULL, "
        "zh_lower TEXT NOT NULL, "
        "en_lower TEXT NOT NULL, "
        "spoiler INTEGER NOT NULL DEFAULT 0)"
    )
    for spk, zh, en, sp in SAMPLE_ROWS:
        conn.execute(
            "INSERT INTO quotes (speaker, zh, en, zh_lower, en_lower, spoiler) VALUES (?, ?, ?, ?, ?, ?)",
            (spk, zh, en, zh.lower(), en.lower(), sp),
        )
    conn.commit()
    conn.close()
    print(f"Built sample SQLite DB: {out_path} ({len(SAMPLE_ROWS)} rows)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_sample_db(root / "examples" / "sample_pack" / "quote_lookup.sqlite")
