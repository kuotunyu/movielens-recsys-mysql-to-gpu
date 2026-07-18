"""套用 schema.sql(冪等:DDL 全部用 CREATE TABLE IF NOT EXISTS)。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def split_statements(sql_text: str) -> list[str]:
    """把 .sql 檔切成單條語句:去掉 -- 行註解後,以「引號外的 ;」分割。
    DDL 的 COMMENT '…;…' 字串內含分號,必須受引號保護;'' / "" 跳脫也要處理。"""
    lines = [ln for ln in sql_text.splitlines() if not ln.strip().startswith("--")]
    text = "\n".join(lines)
    stmts: list[str] = []
    buf: list[str] = []
    in_str = False
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            buf.append(ch)
            if ch == quote:
                if i + 1 < len(text) and text[i + 1] == quote:  # '' / "" 跳脫
                    buf.append(quote)
                    i += 1
                else:
                    in_str = False
        elif ch in ("'", '"'):
            in_str, quote = True, ch
            buf.append(ch)
        elif ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def main() -> None:
    sql_text = (ROOT / "schema.sql").read_text(encoding="utf-8")
    conn = connect()
    with conn.cursor() as cur:
        for stmt in split_statements(sql_text):
            cur.execute(stmt)
        cur.execute("SHOW TABLES")
        tables = sorted(row[0] for row in cur.fetchall())
    conn.commit()
    conn.close()
    print(f"[done] schema 套用完成,現有資料表:{', '.join(tables)}")


if __name__ == "__main__":
    main()
