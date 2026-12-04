"""Local copy of the base model with a plain ChatML template and an end-of-turn stop token.

- Chat template: Qwen3's template strips the <think>...</think> part of an assistant turn
  unless a user turn precedes it in the same call, and verl's SFT dataset renders each
  message alone, so the off-policy run would lose the R1 reasoning. The plain ChatML
  template keeps every message verbatim; its generation prompt is the same as Qwen3's.
- Stop token: the template ends a turn with <|im_end|>, but the base model's generation
  config only stops at <|endoftext|>, so on-policy samples would run on past the answer.

The weights are unchanged.
Usage: python -m sft.model --repo Qwen/Qwen3-1.7B-Base --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

END_OF_TURN = "<|im_end|>"
CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)


def add_eos_ids(model_dir: str | Path, ids: Iterable[int]) -> list[int]:
    path = Path(model_dir) / "generation_config.json"
    config = json.loads(path.read_text())
    eos = config.get("eos_token_id")
    eos = list(eos) if isinstance(eos, list) else [eos]
    eos += [i for i in ids if i not in eos]
    config["eos_token_id"] = eos
    path.write_text(json.dumps(config, indent=2))
    return eos


def set_chat_template(model_dir: str | Path) -> None:
    path = Path(model_dir) / "tokenizer_config.json"
    config = json.loads(path.read_text())
    config["chat_template"] = CHAT_TEMPLATE
    path.write_text(json.dumps(config, indent=2))
    # A separate template file would take precedence over tokenizer_config.json.
    (Path(model_dir) / "chat_template.jinja").unlink(missing_ok=True)


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    snapshot_download(args.repo, local_dir=args.out_dir)
    set_chat_template(args.out_dir)
    end_of_turn = AutoTokenizer.from_pretrained(args.out_dir).convert_tokens_to_ids(END_OF_TURN)
    print(f"{args.out_dir}: eos_token_id = {add_eos_ids(args.out_dir, [end_of_turn])}")


if __name__ == "__main__":
    main()
