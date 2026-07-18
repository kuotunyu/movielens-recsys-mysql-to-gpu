"""MySQL 連線單一事實來源。

- .env 一律用專案根的絕對路徑載入(不向上層目錄搜尋——上層另有不相干的 .env)。
- local_infile=True:LOAD DATA LOCAL INFILE 的客戶端旗標(伺服器端在 compose 開 --local-infile=1)。
- 每條連線建立後固定 session 設定:
    time_zone='+00:00'  → FROM_UNIXTIME 恆為 UTC,結果可重現
    unique_checks=0 / foreign_key_checks=0 → bulk load 慣例(本 schema 無 FK,成本為零)
  sql_mode 維持預設 STRICT:ml-25m 資料乾淨,嚴格模式能第一時間抓出格式錯誤。
"""

from __future__ import annotations

import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


def connect() -> pymysql.connections.Connection:
    conn = pymysql.connect(
        host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYSQL_PORT", "3307")),
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
        charset="utf8mb4",
        local_infile=True,
        autocommit=False,
    )
    with conn.cursor() as cur:
        cur.execute("SET time_zone = '+00:00'")
        cur.execute("SET unique_checks = 0")
        cur.execute("SET foreign_key_checks = 0")
    conn.commit()
    return conn


def sql_path(path: Path) -> str:
    """Windows 路徑放進 SQL 字串一律轉正斜線,避免反斜線被當跳脫字元。"""
    return str(path).replace("\\", "/")
