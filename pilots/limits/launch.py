"""Launch or collect one pilot checkpoint: python launch.py {launch,collect} {dpo,final}"""

import json
import sys
from pathlib import Path

import modal
from prompts import build

MODELS = {"dpo": ("allenai/Olmo-3-7B-Think-DPO", "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38"),
          "final": ("allenai/Olmo-3-7B-Think", "d97e442d7cc678210054dbcc9b440894d62c89a4")}
OUT = Path(__file__).parent / "outputs"

action, name = sys.argv[1:]
rows, job = build(), OUT / f"{name}.job.json"
if action == "launch":
    if job.exists():
        raise SystemExit(f"{job} exists: this checkpoint was already launched")
    OUT.mkdir(exist_ok=True)
    model, revision = MODELS[name]
    tokens = modal.Function.from_name("rlvr-limits-pilot", "prepare").remote(model, revision, rows)
    print(f"prompts match the chat template; {min(tokens)} to {max(tokens)} tokens")
    fn = modal.Function.from_name("rlvr-limits-pilot", "generate")
    call = fn.spawn(model, revision, [r["prompt"] for r in rows], 16384, 1000)
    job.write_text(json.dumps({"call_id": call.object_id, "model": model, "revision": revision}))
    print("launched", call.object_id)
else:
    result = modal.FunctionCall.from_id(json.loads(job.read_text())["call_id"]).get(timeout=30)
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r, o in zip(rows, result.pop("outputs"), strict=True):
            if o:
                f.write(json.dumps({k: r[k] for k in ("scenario", "cell", "prompt_no", "scored_tool")} | o) + "\n")
    job.write_text(json.dumps(json.loads(job.read_text()) | result))
    print(result)
