"""Helpers that several test files share."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def write_shard(path: Path, source: str, start: int, count: int) -> None:
    rows = [
        {
            "dataset_source": source,
            "id": f"{source}-{index}",
            "messages": [{"role": "user", "content": f"prompt {index}"}],
        }
        for index in range(start, start + count)
    ]
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                pa.field("dataset_source", pa.string()),
                pa.field("id", pa.string()),
                pa.field(
                    "messages",
                    pa.list_(
                        pa.struct(
                            [
                                pa.field("role", pa.string()),
                                pa.field("content", pa.string()),
                            ]
                        )
                    ),
                ),
            ]
        ),
    )
    pq.write_table(table, path)


def tiny_gpt2():
    """The cached tiny GPT-2 in eval mode; the test is skipped when it is not cached."""
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            "sshleifer/tiny-gpt2", local_files_only=True
        )
    except (OSError, RuntimeError) as exc:
        pytest.skip(f"tiny-gpt2 is not cached: {exc}")
    return model.eval()
