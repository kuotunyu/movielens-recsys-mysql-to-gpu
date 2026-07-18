"""movies.csv 前處理:從 title 尾端解析年份,輸出無 header 的 TSV。

- title 保留原始完整字串(含年份括號),year 是額外欄位。
- regex 錨定字尾:主形式 " (1995)";防禦性接受 "(2006–2007)" / "(2006-)" 區間
  (en-dash 與 hyphen 都接受),再以 1850 <= year <= 2030 值域過濾誤中。
- 解析不到 → year 欄輸出空字串(LOAD DATA 時 NULLIF 轉 NULL);
  失敗清單寫到 data/prepared/movies_year_unparsed.txt 供對帳報告引用。
- TSV 以二進位模式寫出(行尾 \n);movies 的 title/genres 不含 tab/換行,寫出前逐列驗證。
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "ml-25m" / "movies.csv"
OUT_DIR = ROOT / "data" / "prepared"
TSV = OUT_DIR / "movies.tsv"
UNPARSED = OUT_DIR / "movies_year_unparsed.txt"

# 尾端允許一個多餘的 ")":ml-25m 有少數 title 括號不平衡,如 "...(1983))"
YEAR_RE = re.compile(r"\((\d{4})(?:\s*[–-]\s*\d{0,4})?\)\)?\s*$")


def parse_year(title: str) -> int | None:
    m = YEAR_RE.search(title)
    if not m:
        return None
    year = int(m.group(1))
    return year if 1850 <= year <= 2030 else None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_total = 0
    n_year = 0
    unparsed: list[str] = []
    with open(SRC, "r", encoding="utf-8-sig", newline="") as f, open(TSV, "wb") as out:
        reader = csv.reader(f)
        next(reader)  # header
        for movie_id, title, genres in reader:
            n_total += 1
            for field in (title, genres):
                if "\t" in field or "\n" in field or "\r" in field:
                    sys.exit(f"[error] movie_id={movie_id} 欄位含 tab/換行,TSV 假設不成立")
            year = parse_year(title)
            if year is None:
                unparsed.append(f"{movie_id}\t{title}")
            else:
                n_year += 1
            row = f"{movie_id}\t{title}\t{'' if year is None else year}\t{genres}\n"
            out.write(row.encode("utf-8"))
    UNPARSED.write_text("\n".join(unparsed) + ("\n" if unparsed else ""), encoding="utf-8")
    print(f"[done] {TSV.name}:共 {n_total:,} 列,年份解析成功 {n_year:,},"
          f"NULL {len(unparsed):,}(清單見 {UNPARSED.name})")


if __name__ == "__main__":
    main()
