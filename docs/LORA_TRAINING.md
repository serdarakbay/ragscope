# LoRA training

Steps 2 and 3 of `docs/superpowers/specs/2026-12-24-m5-lora-design.md`. That LoRA, for the
model that writes the answers, was never trained: a change to the prompt did most of its work (`docs/DECISIONS.md`, M5). The LoRA that was trained
and tested is the one of the search model (`docs/superpowers/specs/2026-12-25-m5-retriever-lora-design.md`).

## 1. Make the data (own machine)

Needs the corpus, the question sets, Qdrant and the vLLM server.

```powershell
uv run python scripts/make_lora_data.py
```

| In | |
|---|---|
| `data/processed/arxiv/train_set.jsonl` | training questions, all of them or a part (`--questions`) |
| `data/processed/arxiv/{answer,calib,confirm}_set.jsonl` | the script stops if a training paper is in one of them, or if a file is missing |

| Out, in `data/processed/arxiv/lora/` | |
|---|---|
| `sources.jsonl` | the ranking of each question; read again by the next run |
| `train.jsonl`, `validation.jsonl` | chat-format examples, no paper in both |
| `summary.json` | counts per kind and per rejection reason |

A stopped run goes on from the LLM cache. The answers are written with the `cite-check` prompt and
stored under the `m3-v1` prompt, so the adapter has to learn the habit without being told
(`--sample-prompt`, `--train-prompt`). For another model use `--llm-config`: each model learns from
its own answers.

Look at `summary.json` before training: how many answerable questions are left, the share of each kind,
and `mean_sentences` (if `kept` is far below `sampled`, the adapter also learns to answer shorter).

## 2. Train

Four files go to the GPU machine: `scripts/train_lora.py`, `scripts/requirements-lora.txt`,
`train.jsonl`, `validation.jsonl`. The model is an argument; the examples below use the 4B one.

Always run the speed test first (`--max-steps 100`). Near the top of its log is one answer as the model
learns it; it must end with `<|im_end|>`. The test prints seconds per step, the estimated time of
the full run and the peak GPU memory, and writes no checkpoint. The full run writes a checkpoint and the
validation loss every 50 steps. Started again with the same `--output-dir`, it goes on from the last
checkpoint. Use a new directory after changing the data or a setting.

### Kaggle

1. Upload the four files as a private dataset, for example `ragscope-lora`.
2. New notebook: accelerator **GPU T4 x2** (one is used), internet on, the dataset added as input.
3. Two cells. The path under `/kaggle/input` is shown in the notebook's input panel.

   ```
   !pip install -q -r /kaggle/input/ragscope-lora/requirements-lora.txt
   ```
   ```
   !python /kaggle/input/ragscope-lora/train_lora.py --model Qwen/Qwen3.5-4B \
       --data-dir /kaggle/input/ragscope-lora --output-dir /kaggle/working/lora --max-steps 100
   ```

4. **Save Version → Save & Run All**. It runs without the browser; results are in the version's Output.
5. Full run: replace `--max-steps 100` with `--max-hours 11`. A version that reaches Kaggle's 12-hour
   limit is not saved, so the script stops before it.
6. If the log says `time is up`, add the output of that version as an input and put this cell before
   the training, then save again:

   ```
   !cp -r /kaggle/input/<previous version>/lora /kaggle/working/
   ```

### Colab

Runtime: T4 GPU. Put the four files in `MyDrive/ragscope-lora`. Checkpoints go to Drive, so after a
disconnect the same cells go on.

```
from google.colab import drive
drive.mount("/content/drive")
```
```
%cd /content/drive/MyDrive/ragscope-lora
!pip install -q -r requirements-lora.txt
!python train_lora.py --model Qwen/Qwen3.5-4B --data-dir . --output-dir lora --max-steps 100
```

Then the same command without `--max-steps`.

### Speed

Without `flash-linear-attention`, transformers runs the linear-attention layers in plain PyTorch and
warns that this is much slower. `pip install flash-linear-attention==0.6.2` before the speed test may
help; it is not in the requirements because it is untested on a T4. Compare the seconds per step.

## 3. What comes out

`<output-dir>/adapter/` in PEFT format (`adapter_config.json`, `adapter_model.safetensors`), with the
weights of the lowest validation loss. The script checks its weight names before training and after
saving: vLLM needs `base_model.model.model.language_model.layers.N...`, and an adapter with other names
can load and change nothing. Download the folder and serve it next to the base model:

```bash
vllm serve ... --enable-lora --max-lora-rank 16 --lora-modules cite=/path/to/adapter
```

Before any measurement, compare a few answers with and without the adapter.
