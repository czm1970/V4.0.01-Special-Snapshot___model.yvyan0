from __future__ import annotations

from tiny_chat.prepare_data import convert_records


def test_convert_records_filters_deduplicates_and_is_deterministic() -> None:
    records = [
        {"instruction": " 打招呼 ", "input": "", "output": " 你好！ "},
        {"instruction": "打招呼", "input": "", "output": "你好！"},
        {"instruction": "计算", "input": "1+1", "output": "2"},
        {"instruction": "", "input": "", "output": "无效"},
        "invalid",
    ]
    rows, stats = convert_records(records, limit=10, seed=7)
    rows_again, _ = convert_records(records, limit=10, seed=7)
    assert rows == rows_again
    assert len(rows) == 2
    assert stats.source_rows == 5
    assert stats.accepted_rows == 2
    assert stats.duplicate_rows == 1
    assert stats.rejected_rows == 2
    assert {row["user"] for row in rows} == {"打招呼", "计算\n1+1"}
