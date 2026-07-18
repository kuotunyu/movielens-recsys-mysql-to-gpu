"""報告章節工具(自第一階段移植,泛化為多份報告共用)。

規則:每支腳本只「擁有」自己的 `## ` 章節,寫報告一律走 upsert_section——
替換自己的章節、保留其他章節,任何腳本單獨重跑都不得摧毀他人的實測數據。
"""

from __future__ import annotations

from pathlib import Path


def upsert_section(path: Path, heading: str, body: str, doc_title: str) -> None:
    """以 '## ' 為章節邊界:替換 heading 相同的章節;不存在則插入並依編號排序。"""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    sections: list[list[str]] = []
    cur: list[str] = []
    for ln in text.splitlines():
        if ln.startswith("## "):
            if cur and cur[0].startswith("## "):
                sections.append(cur)
            cur = [ln]
        elif cur and cur[0].startswith("## "):
            cur.append(ln)
        # 文件頭一律以 doc_title 重建,不保留舊的
    if cur and cur[0].startswith("## "):
        sections.append(cur)

    new_block = body.splitlines()
    for i, sec in enumerate(sections):
        if sec[0].strip() == heading.strip():
            sections[i] = new_block
            break
    else:
        sections.append(new_block)
        sections.sort(key=lambda s: s[0])  # '## 1.' < '## 2.' 字典序即章節序

    out = doc_title + "\n\n" + "\n\n".join("\n".join(s).strip() for s in sections) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out, encoding="utf-8")
