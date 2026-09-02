"""Unit tests for the section-owning report writer."""

from pathlib import Path

from report_utils import DOC_TITLE, upsert_section


def test_creates_document_with_title_and_section(tmp_path: Path):
    report = tmp_path / "LOAD_REPORT.md"
    upsert_section(report, "## 2. full load", "## 2. full load\n\nrows=25,000,095")
    text = report.read_text(encoding="utf-8")
    assert text.startswith(DOC_TITLE + "\n\n")
    assert "rows=25,000,095" in text


def test_replaces_own_section_and_keeps_other_sections(tmp_path: Path):
    report = tmp_path / "LOAD_REPORT.md"
    upsert_section(report, "## 1. benchmark", "## 1. benchmark\n\ninfile=1.35s")
    upsert_section(report, "## 2. full load", "## 2. full load\n\nrows=old")
    upsert_section(report, "## 2. full load", "## 2. full load\n\nrows=new")
    text = report.read_text(encoding="utf-8")
    assert "infile=1.35s" in text          # another script's measurement survives
    assert "rows=new" in text and "rows=old" not in text
    assert text.count("## 2. full load") == 1


def test_sections_are_ordered_by_heading(tmp_path: Path):
    report = tmp_path / "LOAD_REPORT.md"
    upsert_section(report, "## 2. full load", "## 2. full load\n\nb")
    upsert_section(report, "## 1. benchmark", "## 1. benchmark\n\na")
    text = report.read_text(encoding="utf-8")
    assert text.index("## 1. benchmark") < text.index("## 2. full load")
