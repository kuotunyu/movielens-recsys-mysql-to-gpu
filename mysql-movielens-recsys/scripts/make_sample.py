"""取 ratings.csv 前 1,000,000 條資料列(含 header)做 benchmark 樣本。

二進位模式串流複製,原始位元組原樣保留(ml-25m 實測為 CRLF 行尾;
文字模式讀寫會把 \r\n 改寫成 \r\r\n,毀掉行尾一致性)。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "ml-25m" / "ratings.csv"
DST = ROOT / "data" / "sample" / "ratings_1m.csv"
N_ROWS = 1_000_000


def main() -> None:
    if DST.exists():
        with open(DST, "rb") as f:
            lines = sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""))
        if lines == N_ROWS + 1:  # header + 1M 資料列
            print(f"[skip] {DST.name} 已存在且列數正確({lines:,} 行)")
            return
    DST.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(SRC, "rb") as src, open(DST, "wb") as dst:
        for line in src:  # 二進位模式逐行(以 b'\n' 切),行尾原樣保留
            dst.write(line)
            written += 1
            if written > N_ROWS:  # header + N_ROWS
                break
    print(f"[done] {DST}(header + {N_ROWS:,} 列,{DST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
