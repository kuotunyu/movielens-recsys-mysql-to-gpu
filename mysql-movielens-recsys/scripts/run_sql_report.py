"""執行 sql/01–06(一檔恰一條最終 SELECT),產出 results/SQL_REPORT.md。

- 每檔頭部 metadata:`-- name:`(查詢名稱)、`-- interpretation:`(手寫解讀,
  跟查詢一起版本化;報告內的數字與耗時永遠來自本次真實執行)。
- 計時:perf_counter 包住 execute + fetchall。
- 全部成功才原子性寫出報告(先寫 .tmp 再 replace);任何一檔失敗即非零碼退出。
- 附錄:Sanity Check 對照表(ml-25m 公開常識近似值 vs 本次實際結果)。
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from db import connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
REPORT = ROOT / "results" / "SQL_REPORT.md"
MAX_ROWS = 50
TABLES = ["ratings", "movies", "tags", "links", "movie_genres"]


def parse_meta(text: str) -> tuple[str, str]:
    name, interp = "", ""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("-- name:"):
            name = s[len("-- name:"):].strip()
        elif s.startswith("-- interpretation:"):
            interp = s[len("-- interpretation:"):].strip()
    return name, interp


def md_cell(v) -> str:
    return "NULL" if v is None else str(v).replace("|", "\\|")


def render_table(cols: list[str], rows: list[tuple]) -> list[str]:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows[:MAX_ROWS]:
        out.append("| " + " | ".join(md_cell(v) for v in row) + " |")
    if len(rows) > MAX_ROWS:
        out.append(f"\n(僅顯示前 {MAX_ROWS} 列,共 {len(rows)} 列)")
    return out


def sanity_checks(results: dict[str, tuple[list[str], list[tuple]]]) -> list[str]:
    """從六題實際結果推導 Sanity Check;預期值為 ml-25m 公開常識的近似值。"""
    checks = []

    def add(label: str, expected: str, actual: str, ok: bool) -> None:
        checks.append(f"| {label} | {expected} | {actual} | {'✅' if ok else '❌'} |")

    cols, rows = results["01"]
    peak = max(rows, key=lambda r: r[1])
    add("01 分佈峰值", "4.0(約 26–27%)", f"{peak[0]}({peak[2]}%)", str(peak[0]) == "4.0")

    cols, rows = results["02"]
    share = float(rows[0][3])
    add("02 Top 1% 集中度", "約五成上下(±10%)", f"{share}%(Top 1% = {rows[0][0]:,} 部)",
        35.0 <= share <= 65.0)

    cols, rows = results["04"]
    top_user_cnt = rows[0][1]
    add("04 第一名用戶評分數", "數萬級", f"{top_user_cnt:,}", top_user_cnt >= 10_000)

    cols, rows = results["05"]
    champion = str(rows[0][0])
    add("05 加權分冠軍", "Shawshank Redemption (1994),WR≈4.4",
        f"{champion}(WR={rows[0][4]})", "Shawshank" in champion)

    cols, rows = results["06"]
    density = float(rows[0][3])
    add("06 density", "≈0.26%(分母=實際被評電影數)", f"{density}%", 0.2 <= density <= 0.3)
    return checks


def main() -> None:
    files = sorted(SQL_DIR.glob("*.sql"))
    if len(files) != 6:
        sys.exit(f"[error] sql/ 應有 6 檔,實際 {len(files)}")

    conn = connect()
    with conn.cursor() as cur:
        cur.execute("SELECT VERSION(), DATABASE()")
        version, dbname = cur.fetchone()
        table_counts = []
        for t in TABLES:
            cur.execute(f"SELECT COUNT(*) FROM {t}")
            table_counts.append((t, cur.fetchone()[0]))

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# SQL_REPORT — ml-25m 六題探索",
        "",
        f"產生時間:{now};MySQL {version};資料庫 `{dbname}`",
        "",
        "| 表 | 列數 |", "|---|---:|",
    ]
    lines += [f"| {t} | {n:,} |" for t, n in table_counts]

    results: dict[str, tuple[list[str], list[tuple]]] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        name, interp = parse_meta(text)
        stmt = text.strip().rstrip(";")
        print(f"[run] {path.name}({name})…", flush=True)
        t0 = time.perf_counter()
        with conn.cursor() as cur:
            cur.execute(stmt)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        dt = time.perf_counter() - t0
        print(f"      {dt:.2f}s,{len(rows)} 列", flush=True)
        key = path.name[:2]
        results[key] = (cols, list(rows))

        lines += [
            "", f"## {path.name[:2]}. {name}", "",
            f"執行時間:**{dt:.2f} s**;結果 {len(rows)} 列", "",
            "```sql", text.strip(), "```", "",
        ]
        lines += render_table(cols, list(rows))
        lines += ["", f"> 解讀:{interp}"]
    conn.close()

    lines += [
        "", "## 附錄:Sanity Check 對照表", "",
        "(預期值為 ml-25m 公開常識的近似值,僅做方向驗證;實際值全部來自本次執行)", "",
        "| 項目 | 預期(近似) | 實際 | 判定 |", "|---|---|---|---|",
    ]
    lines += sanity_checks(results)
    lines.append("")

    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, REPORT)
    print(f"\n[done] 報告已寫入 {REPORT}")


if __name__ == "__main__":
    main()
