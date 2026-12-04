"""Helpers that several test files share."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).parents[1]


def load_script(name: str):
    """A fresh copy of the module of scripts/<name>.py."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
