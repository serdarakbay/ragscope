"""Serve Gemma 4 31B with vLLM on a Colab GPU VM, as the claim judge. Not run yet (2026-12-21).

    colab exec -s judge -f scripts/colab/gemma_serve.py   # blocks: a busy kernel keeps the VM up
    ssh -N -L 8002:localhost:8002 ...                     # tunnel to the VM

80 GB or more of GPU memory (G4, H100): the original BF16 weights, served as `gemma-4-31b-it-bf16`
(configs/llm/gemma-judge-colab.yaml). Less (A100 40 GB, L4 24 GB): Google's own 4-bit QAT build,
served as `gemma-4-31b-it-qat-w4a16`; its weights take 19.8 GB, so an L4 gets a short context and
few parallel requests. The served name is part of the LLM cache key, so their verdicts are
never mixed with each other or with the API's.
"""

import os
import subprocess

FULL = ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "bf16")
QAT = (
    "google/gemma-4-31B-it-qat-w4a16-ct",
    "52f3f65bc7a02d555763bc923bd1d9094898219d",
    "qat-w4a16",
)
VENV = "/content/vllm"


def run(cmd: str) -> str:
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, text=True).stdout


gpu = run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits").strip()
print(gpu, flush=True)
gpu_mib = int(gpu.split(",")[1])
model, revision, tag = FULL if gpu_mib >= 80_000 else QAT
small = gpu_mib < 30_000
if not os.path.exists(f"{VENV}/bin/vllm"):
    run("pip install -q uv")
    run(f"uv venv -q --python 3.12 {VENV}")
    run(f"uv pip install -q --python {VENV}/bin/python vllm==0.35.0")
print("serving", model, flush=True)
server = subprocess.Popen(
    [
        *(f"{VENV}/bin/vllm", "serve", model, "--revision", revision),
        *("--served-model-name", f"gemma-4-31b-it-{tag}"),
        *("--max-model-len", "4096" if small else "8192"),
        *("--max-num-seqs", "8" if small else "32"),
        *("--gpu-memory-utilization", "0.97" if small else "0.92"),
        *("--limit-mm-per-prompt", '{"image": 0, "audio": 0, "video": 0}'),
        *("--host", "127.0.0.1", "--port", "8002"),
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for line in server.stdout:
    if "Route:" not in line:
        print(line, end="", flush=True)
