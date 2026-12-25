"""Ask the prompts in prompts.json with the project's own client; every reply is a cache file, so a
later run (or the laptop) continues where this one stopped."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ragscope.config import load_llm_config
from ragscope.llm import QuotaExhausted, make_client

end = time.time() + float(sys.argv[1]) * 60
data = json.loads(Path("cloud/prompts.json").read_text(encoding="utf-8"))
llm = make_client(load_llm_config(Path("configs/llm/gemma-judge.yaml")), Path("out"))
keys = {llm._key(p["prompt"], data["system"]) == p["key"] for p in data["prompts"][:5]}
assert keys == {True}, "the laptop would not recognise these replies"
stop, errors = False, []

def ask(p):
    global stop
    if stop or time.time() > end:
        return 0
    try:
        llm.generate(p["prompt"], system=data["system"])
        return 1
    except QuotaExhausted:
        stop = True
    except Exception as exc:
        errors.append(type(exc).__name__)
    return 0

with ThreadPoolExecutor(12) as pool:
    n = 0
    for ok in pool.map(ask, data["prompts"]):
        n += ok
        if ok and n % 25 == 0:
            print(time.strftime("%H:%M:%S"), n, "/", len(data["prompts"]), flush=True)
print("done", n, "of", len(data["prompts"]), "daily quota reached:", stop, "errors:", len(errors), sorted(set(errors)))
sys.exit(0 if n else 1)
