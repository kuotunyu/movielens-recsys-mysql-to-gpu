"""下載 MovieLens ml-25m 並解壓本階段需要的四個 CSV,印出欄位與筆數。

- 冪等:zip 已存在且為有效 zip 就跳過下載;CSV 已存在且大小與 zip 內一致就跳過解壓。
- genome-scores.csv / genome-tags.csv 本階段跳過(README 有註明),不解壓。
- 筆數用二進位 8MB 區塊數 '\n'(678MB 約 1–2 秒),減去 header 一列。
"""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "ml-25m.zip"
URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"

# 本階段需要的檔案(zip 內路徑)
WANTED = [
    "ml-25m/ratings.csv",
    "ml-25m/movies.csv",
    "ml-25m/tags.csv",
    "ml-25m/links.csv",
    "ml-25m/README.txt",
]
CSV_NAMES = ["ratings.csv", "movies.csv", "tags.csv", "links.csv"]


def download() -> None:
    if ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH):
        print(f"[skip] {ZIP_PATH.name} 已存在且為有效 zip({ZIP_PATH.stat().st_size:,} bytes)")
        return
    print(f"[download] {URL}")
    tmp = ZIP_PATH.with_suffix(".zip.part")

    def report(blocks: int, block_size: int, total: int) -> None:
        done = blocks * block_size
        if blocks % 2048 == 0 or done >= total:  # 每 ~16MB 印一次
            pct = f"{done / total * 100:5.1f}%" if total > 0 else "?"
            print(f"  {done / 1e6:7.1f} MB / {total / 1e6:.1f} MB  {pct}", flush=True)

    urllib.request.urlretrieve(URL, tmp, reporthook=report)
    tmp.replace(ZIP_PATH)
    print(f"[done] 下載完成:{ZIP_PATH.stat().st_size:,} bytes")


def extract() -> None:
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = set(zf.namelist())
        for member in WANTED:
            if member not in names:
                sys.exit(f"[error] zip 內找不到 {member}")
            info = zf.getinfo(member)
            dest = RAW_DIR / member
            if dest.exists() and dest.stat().st_size == info.file_size:
                print(f"[skip] {member} 已解壓({info.file_size:,} bytes)")
                continue
            print(f"[extract] {member}({info.file_size:,} bytes)")
            zf.extract(member, RAW_DIR)
    skipped = sorted(n for n in names if n.startswith("ml-25m/genome"))
    print(f"[note] 本階段跳過 genome 檔:{', '.join(skipped)}")


def count_data_rows(path: Path) -> int:
    """二進位計算資料列數(總行數減 header;容忍檔尾無換行)。"""
    n = 0
    last = b""
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            n += chunk.count(b"\n")
            last = chunk
    if last and not last.endswith(b"\n"):
        n += 1
    return n - 1  # 減 header


def describe() -> None:
    print("\n=== 欄位與筆數 ===")
    rows = []
    for name in CSV_NAMES:
        path = RAW_DIR / "ml-25m" / name
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline().strip()
        cnt = count_data_rows(path)
        rows.append((name, header, cnt))
        print(f"{name:<12} 欄位: {header:<40} 資料列數: {cnt:,}")
    print("\n| 檔案 | 欄位 | 資料列數 |")
    print("|---|---|---:|")
    for name, header, cnt in rows:
        print(f"| {name} | {header} | {cnt:,} |")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download()
    extract()
    describe()


if __name__ == "__main__":
    main()
