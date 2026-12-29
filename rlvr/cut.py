"""docs/PLAN.md T8: what would a shorter token limit have returned?

    uv run --with transformers==5.27.1 python -m rlvr.cut

Decoding was greedy, so the first N tokens of a long output are the output a limit of N would have given.
The thinking is kept, because the published code passes it to the judge.
"""

import json
from pathlib import Path

FOLDER = Path("results/published")
LIMITS = {"cap400": 400, "cap1024": 1024, "uncut": None}


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think", revision="d97e442d7cc678210054dbcc9b440894d62c89a4")
    for path in sorted(p for p in FOLDER.glob("*.jsonl") if "." not in p.stem):
        rows = [json.loads(line) for line in open(path)]
        for name, limit in LIMITS.items():
            out, unfinished = FOLDER / name / path.name, 0
            out.parent.mkdir(exist_ok=True)
            with open(out, "w") as f:
                for r in rows:
                    text = r["reasoning"] + (f"</think>{r['answer']}" if r["status"] == "ok" else "")
                    text = tok.decode(tok(text, add_special_tokens=False).input_ids[:limit])
                    unfinished += "</think>" not in text
                    f.write(json.dumps({**r, "status": "ok", "answer": text, "reasoning": ""}) + "\n")
            print(f"{path.stem:10} {name:8} no answer yet: {unfinished}/{len(rows)}")


if __name__ == "__main__":
    main()
