import json

from jinja2 import Template

from sft.model import CHAT_TEMPLATE, add_eos_ids, set_chat_template


def test_add_eos_ids_keeps_existing_and_adds_new(tmp_path):
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps({"eos_token_id": 151643, "do_sample": False}))
    add_eos_ids(tmp_path, [151645])
    config = json.loads(path.read_text())
    assert config["eos_token_id"] == [151643, 151645]
    assert config["do_sample"] is False
    add_eos_ids(tmp_path, [151645])  # idempotent
    assert json.loads(path.read_text())["eos_token_id"] == [151643, 151645]


def _render(messages, add_generation_prompt=False):
    return Template(CHAT_TEMPLATE).render(messages=messages, add_generation_prompt=add_generation_prompt)


def test_chat_template_keeps_reasoning_and_renders_turns_independently():
    user = {"role": "user", "content": "Q?"}
    assistant = {"role": "assistant", "content": "<think>\nwork\n</think>\n\nSo \\boxed{1}."}
    whole = _render([user, assistant])
    assert whole == (
        "<|im_start|>user\nQ?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nwork\n</think>\n\nSo \\boxed{1}.<|im_end|>\n"
    )
    # verl's SFT dataset renders each message alone and concatenates the pieces.
    assert _render([user]) + _render([assistant]) == whole
    # The on-policy prompt ends where the off-policy answer starts.
    assert whole.startswith(_render([user], add_generation_prompt=True))


def test_set_chat_template_writes_tokenizer_config(tmp_path):
    path = tmp_path / "tokenizer_config.json"
    path.write_text(json.dumps({"chat_template": "old", "eos_token": "<|endoftext|>"}))
    set_chat_template(tmp_path)
    config = json.loads(path.read_text())
    assert config["chat_template"] == CHAT_TEMPLATE
    assert config["eos_token"] == "<|endoftext|>"
