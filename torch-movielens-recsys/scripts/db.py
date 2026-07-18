"""MySQL 連線單一事實來源(自第一階段移植)。

- .env 一律用本專案根的絕對路徑載入(不向上層目錄搜尋——上層另有不相干的 .env)。
- 每條連線固定 session time_zone='+00:00',UNIX_TIMESTAMP/FROM_UNIXTIME 恆為 UTC。
"""

from __future__ import annotations

import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


def connect(cursorclass=None) -> pymysql.connections.Connection:
    kwargs = dict(
        host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYSQL_PORT", "3307")),
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
        charset="utf8mb4",
        autocommit=False,
        # 25M 列串流讀取期間保持 socket 存活
        read_timeout=600,
    )
    if cursorclass is not None:
        kwargs["cursorclass"] = cursorclass
    conn = pymysql.connect(**kwargs)
    with conn.cursor() as cur:
        cur.execute("SET time_zone = '+00:00'")
    conn.commit()
    return conn
