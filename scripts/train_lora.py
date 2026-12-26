"""Train a LoRA adapter on a 4-bit base model with one 16 GB T4 (M5 LoRA design, step 3).

    pip install -r requirements-lora.txt
    python train_lora.py --model Qwen/Qwen3.5-4B --data-dir data --output-dir out --max-steps 100
    python train_lora.py --model Qwen/Qwen3.5-4B --data-dir data --output-dir out

Runs without the rest of the project. --data-dir holds train.jsonl and validation.jsonl from
scripts/make_lora_data.py. The first form is a speed test: it prints seconds per step and the
estimated time of the full run, and writes no checkpoint. The second is the full run; started again
with the same --output-dir, it goes on from the last checkpoint there. The adapter with the lowest
validation loss ends up in <output-dir>/adapter.
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

MAX_RANK = 16  # vllm serve --max-lora-rank 16

# The text layers of Qwen3.5: linear attention (3 of 4 layers), full attention and MLP. A pattern,
# because the vision tower is loaded too and must stay as it is.
TARGET_MODULES = (
    r"model\.language_model\.layers\.\d+\."
    r"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)
# What vLLM looks for. An adapter with other names can load and silently change nothing.
_NAME_RE = re.compile(
    r"base_model\.model\.model\.language_model\.layers\.\d+\.[\w.]+\.lora_[AB]\.weight"
)
WARMUP_STEPS = 2  # left out of the speed measurement


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="e.g. Qwen/Qwen3.5-2B or Qwen/Qwen3.5-4B")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=8, help="examples per step, run one by one")
    parser.add_argument("--max-length", type=int, default=3072, help="longer examples are dropped")
    parser.add_argument("--save-steps", type=int, default=50, help="checkpoint and validation")
    parser.add_argument("--max-steps", type=int, help="stop after this many steps: a speed test")
    parser.add_argument("--max-hours", type=float, help="save and stop; run again to go on")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 1 <= args.rank <= MAX_RANK:
        parser.error(f"--rank must be 1 to {MAX_RANK}, the limit the server is started with")
    if args.max_steps is not None and args.max_steps <= WARMUP_STEPS:
        parser.error(f"--max-steps must be over {WARMUP_STEPS}, which only warm up")
    return args


def encode(tokenizer, messages: list[dict]) -> dict:
    """Token ids as the server sees and writes them; only the answer and its end have labels."""
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer = messages[-1]["content"] + tokenizer.eos_token
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def load_rows(path: Path, tokenizer, max_length: int) -> tuple[list[dict], int]:
    """Encoded rows and how many were too long. Cutting a row would cut its answer."""
    with open(path, encoding="utf-8") as f:
        rows = [encode(tokenizer, json.loads(line)["messages"]) for line in f if line.strip()]
    short = [r for r in rows if len(r["input_ids"]) <= max_length]
    return short, len(rows) - len(short)


def collate(rows: list[dict]) -> dict:
    """A batch of one row, so nothing is padded. Logits are computed only where a label needs
    them: over the whole prompt, with this vocabulary, they would take gigabytes."""
    import torch

    [row] = rows
    n_prompt = row["labels"].count(-100)
    keep = len(row["labels"]) - n_prompt + 1
    ids = torch.tensor([row["input_ids"]])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": torch.tensor([row["labels"][-keep:]]),
        "logits_to_keep": keep,
    }


def bad_names(names: list[str]) -> list[str]:
    """Adapter weight names the vLLM server would not match to a text layer."""
    return [n for n in names if not _NAME_RE.fullmatch(n)]


def check_names(names: list[str]) -> None:
    bad = bad_names(names)
    if bad or not names:
        raise SystemExit(f"{len(bad)} of {len(names)} adapter names do not fit vLLM: {bad[:5]}")
    print(f"adapter names: all {len(names)} fit vLLM")


def seconds_per_step(ends: list[float]) -> float:
    """From the end time of each step, without the first ones."""
    return (ends[-1] - ends[WARMUP_STEPS - 1]) / (len(ends) - WARMUP_STEPS)


def full_steps(n_rows: int, batch: int, epochs: int) -> int:
    return math.ceil(n_rows / batch) * epochs


def estimate(step_seconds: float, steps: int, eval_seconds: float, eval_steps: int) -> float:
    """Seconds of the full run: its steps, a validation every `eval_steps` and one at the end."""
    return steps * step_seconds + (steps // eval_steps + 1) * eval_seconds


def load_model(args: argparse.Namespace):
    """The 4-bit base model with a fresh adapter."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    # The class with the vision tower, not AutoModelForCausalLM: that one calls its layers
    # model.layers.N, and the adapter would not fit the model the server runs.
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.float16,  # a T4 has no bf16
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
    )
    model = prepare_model_for_kbit_training(
        model, activation_checkpointing_kwargs={"use_reentrant": False}
    )
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
    )
    return get_peft_model(model, config)


def main() -> None:
    args = parse_args()
    # Kaggle gives two T4s; the Trainer would use both and double the batch.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    import torch
    from peft import get_peft_model_state_dict
    from safetensors import safe_open
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    started = time.perf_counter()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train, n_long = load_rows(args.data_dir / "train.jsonl", tokenizer, args.max_length)
    val, n_long_val = load_rows(args.data_dir / "validation.jsonl", tokenizer, args.max_length)
    print(
        f"train {len(train)} (too long: {n_long}), validation {len(val)} (too long: {n_long_val})"
    )
    print("one answer as the model learns it:", repr(tokenizer.decode(
        [t for t in train[0]["labels"] if t != -100])))  # fmt: skip

    model = load_model(args)
    model.print_trainable_parameters()
    check_names(list(get_peft_model_state_dict(model)))

    ends: list[float] = []

    class StepTimer(TrainerCallback):
        def on_step_end(self, _args, state, control, **_):
            ends.append(time.perf_counter())
            if args.max_hours and ends[-1] - started > args.max_hours * 3600:
                print(f"time is up at step {state.global_step} of {state.max_steps}")
                control.should_evaluate = control.should_save = True
                control.should_training_stop = True

    speed_test = args.max_steps is not None
    when = "no" if speed_test else "steps"
    cuda = torch.cuda.is_available()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir),
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.batch,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps if speed_test else -1,
            learning_rate=args.learning_rate,
            warmup_steps=0.05,  # below 1: a share of all steps
            lr_scheduler_type="cosine",
            fp16=cuda,
            use_cpu=not cuda,
            seed=args.seed,
            eval_strategy=when,
            save_strategy=when,
            eval_steps=args.save_steps,
            save_steps=args.save_steps,
            save_total_limit=2,
            load_best_model_at_end=not speed_test,
            metric_for_best_model="eval_loss",
            prediction_loss_only=True,
            logging_steps=5,
            logging_nan_inf_filter=False,  # show a broken fp16 run instead of hiding it
            remove_unused_columns=False,
            report_to="none",
        ),
        data_collator=collate,
        train_dataset=train,
        eval_dataset=val,
        callbacks=[StepTimer()],
    )
    checkpoint = None
    if not speed_test and args.output_dir.is_dir():
        checkpoint = get_last_checkpoint(str(args.output_dir))
        print("resuming from", checkpoint)
    trainer.train(resume_from_checkpoint=checkpoint)
    metrics = trainer.evaluate()
    print(f"validation loss {metrics['eval_loss']:.4f}")

    if speed_test:
        step = seconds_per_step(ends)
        steps = full_steps(len(train), args.batch, args.epochs)
        total = estimate(step, steps, metrics["eval_runtime"], args.save_steps)
        print(f"{step:.2f} s per step of {args.batch} examples; full run: {steps} steps, "
              f"about {total / 3600:.1f} h with validation")  # fmt: skip
        if cuda:
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    adapter = args.output_dir / "adapter"
    model.save_pretrained(adapter)
    with safe_open(adapter / "adapter_model.safetensors", framework="pt") as f:
        check_names(list(f.keys()))
    print("adapter saved to", adapter)


if __name__ == "__main__":
    main()
