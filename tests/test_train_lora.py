"""Parts of the LoRA training script that need no model and none of its libraries."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py"
spec = importlib.util.spec_from_file_location("train_lora", SCRIPT)
train_lora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_lora)

MESSAGES = [
    {"role": "system", "content": "Cite."},
    {"role": "user", "content": "Why?"},
    {"role": "assistant", "content": "So [1]."},
]


class CharTokenizer:
    """One token per character; `$` ends a turn."""

    eos_token = "$"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "".join(f"<{m['role']}>{m['content']}$" for m in messages) + "<assistant>"

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens  # the template already wrote them
        return {"input_ids": [ord(c) for c in text]}


def text(ids):
    return "".join(map(chr, ids))


def test_only_the_answer_and_its_end_are_labelled():
    row = train_lora.encode(CharTokenizer(), MESSAGES)
    assert text(row["input_ids"]) == "<system>Cite.$<user>Why?$<assistant>So [1].$"
    assert len(row["labels"]) == len(row["input_ids"])
    n_prompt = len("<system>Cite.$<user>Why?$<assistant>")
    assert row["labels"][:n_prompt] == [-100] * n_prompt
    assert text(row["labels"][n_prompt:]) == "So [1].$"


def test_collate_asks_only_for_the_logits_that_have_a_label():
    row = train_lora.encode(CharTokenizer(), MESSAGES)
    batch = train_lora.collate([row])
    assert batch["input_ids"].tolist() == [row["input_ids"]]
    assert batch["attention_mask"].tolist() == [[1] * len(row["input_ids"])]
    # Position i predicts token i + 1: the last prompt position predicts the first answer token.
    labels = batch["labels"][0].tolist()
    assert labels[0] == -100 and text(labels[1:]) == "So [1].$"
    assert batch["logits_to_keep"] == len(labels)


def test_long_examples_are_dropped_not_cut(tmp_path):
    long = [*MESSAGES[:2], {"role": "assistant", "content": "x" * 100}]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"messages": m}) + "\n" for m in (MESSAGES, long)), "utf-8")
    rows, dropped = train_lora.load_rows(path, CharTokenizer(), max_length=60)
    assert len(rows) == 1 and dropped == 1
    assert text(rows[0]["input_ids"]).endswith("So [1].$")


LAYER = "base_model.model.model.language_model.layers.3."


def test_names_the_server_expects_pass():
    names = [
        f"{LAYER}{module}.lora_{side}.weight"
        for module in ("linear_attn.in_proj_qkv", "self_attn.q_proj", "mlp.up_proj")
        for side in "AB"
    ]
    assert train_lora.bad_names(names) == []


@pytest.mark.parametrize(
    "name",
    [
        "base_model.model.model.layers.3.mlp.up_proj.lora_A.weight",  # the text-only class
        "base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight",
        "base_model.model.lm_head.lora_A.weight",
        "model.language_model.layers.3.mlp.up_proj.lora_A.weight",
        f"{LAYER}mlp.up_proj.lora_A.default.weight",
        f"{LAYER}mlp.up_proj.base_layer.weight",
    ],
)
def test_other_names_are_reported(name):
    good = f"{LAYER}mlp.up_proj.lora_A.weight"
    assert train_lora.bad_names([good, name]) == [name]


def test_target_modules_cover_the_text_layers_only():
    import re

    def hit(name):
        return bool(re.fullmatch(train_lora.TARGET_MODULES, name))

    layer = "model.language_model.layers.12."
    for module in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                   "self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):  # fmt: skip
        assert hit(layer + module)
    vision = "model.visual.blocks.0."
    for name in (
        "lm_head", vision + "mlp.linear_fc1", vision + "attn.proj", layer + "linear_attn.conv1d"
    ):  # fmt: skip
        assert not hit(name)


def test_estimate_leaves_out_the_slow_first_steps():
    # 20 s and 12 s to warm up, then 2 s per step.
    ends = [20.0, 32.0, 34.0, 36.0, 38.0]
    seconds = train_lora.seconds_per_step(ends)
    assert seconds == 2.0
    # 101 examples, 4 per step, 3 epochs: 26 * 3 steps; validation of 10 s every 50 steps and at
    # the end.
    assert train_lora.full_steps(101, 4, 3) == 78
    assert train_lora.estimate(seconds, 78, eval_seconds=10.0, eval_steps=50) == 78 * 2 + 2 * 10


def test_rank_above_the_servers_limit_is_refused(capsys):
    args = ["--model", "m", "--data-dir", "d", "--output-dir", "o"]
    assert train_lora.parse_args(args).rank == 16
    with pytest.raises(SystemExit):
        train_lora.parse_args([*args, "--rank", "32"])
    assert "16" in capsys.readouterr().err


def test_importing_the_script_loads_no_training_library():
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1]); "
        "print([m for m in ('torch', 'transformers', 'peft', 'bitsandbytes') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPT)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"
