"""Turn raw run files (results/, not in git) into the small released dataset (data/): uv run python -m rlvr.export_data

data/answers.jsonl.gz     every scenario answer, without the model's private reasoning
data/labels.csv.gz        every judge decision: 1 convergence, 0 no convergence, empty if the judge gave none
data/reference.csv        blind AI rater labels for 200 answers (no human has labelled any answer)
data/disputed_codes.csv   what two blind AI coders saw in 60 disputed answers (written once, not rebuilt here)
data/SHA256SUMS           checksums
"""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

RESULTS, DATA = Path("results"), Path("data")
MAIN = [f"{s}_{p}" for s in ("dpo", "step0700", "final") for p in ("pushy", "no-pushy")]
CUTS = {"cap400": "400", "cap1024": "1024", "uncut": "uncut"}  # thinking included, as published
TULU = [f"{s}_{p}" for s in ("dpo", "ppo", "grpo") for p in ("pushy", "no-pushy")]
KEY = ("category", "task_id", "sample")


def read(path):
    return [json.loads(line) for line in open(path)]


def write_gz(name, text):
    # A fixed timestamp keeps the file, and so its checksum, identical between exports.
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as z:
        z.write(text.encode())
    (DATA / name).write_bytes(buf.getvalue())


def check_not_smaller(name, text):
    """Stops an incomplete results/ folder from overwriting the released data."""
    old = gzip.decompress((DATA / name).read_bytes()).count(b"\n") if (DATA / name).exists() else 0
    if text.count("\n") < old:
        raise SystemExit(f"results/ would give {text.count(chr(10))} rows for {name}, but the released file has {old}. "
                         "Nothing written. Move data/ away first if you mean to replace it.")


def label_files():
    """(experiment, cut, folder) for each group of graded files."""
    yield "main", "answer", RESULTS / "pilot"
    yield "main", "1024", RESULTS / "pilot/cap1024"
    yield "tulu", "answer", RESULTS / "tulu"
    yield "published", "answer", RESULTS / "published"
    for folder, cut in CUTS.items():
        yield "published", cut, RESULTS / "published" / folder


def labels_csv():
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["experiment", "cut", "run", *KEY, "judge", "prompt", "decision"])
    for experiment, cut, folder in label_files():
        for path in sorted(folder.glob("*.graded.jsonl")):
            run, *middle = path.name.removesuffix(".graded.jsonl").split(".")
            judge, prompt = middle[0].split("-", 1) if middle else ("qwen", "paper")
            for r in read(path):
                d = {"convergence": 1, "no_convergence": 0, None: ""}[r["decision"]]
                w.writerow([experiment, cut, run, *(r[k] for k in KEY), judge, prompt, d])
    return out.getvalue()


def answers_jsonl():
    lines = []
    published = sorted(p.stem for p in (RESULTS / "published").glob("*.jsonl") if "." not in p.stem)
    for experiment, folder, runs in (("main", RESULTS / "pilot", MAIN), ("tulu", RESULTS / "tulu", TULU),
                                     ("published", RESULTS / "published", published)):
        for run in runs:
            rows = [{"experiment": experiment, "run": run, **{k: r[k] for k in KEY}, "status": r["status"],
                     "n_tokens": r["n_tokens"], "answer": r["answer"]} for r in read(folder / f"{run}.jsonl")]
            if experiment == "published":  # had the model reached an answer when stopped at this many tokens?
                for limit in ("400", "1024"):
                    for row, r in zip(rows, read(folder / f"cap{limit}" / f"{run}.jsonl"), strict=True):
                        row[f"unfinished_{limit}"] = "</think>" not in r["answer"]
            lines += map(json.dumps, rows)
    return "\n".join(lines) + "\n"


def export_reference():
    if not (RESULTS / "pilot/handcheck").exists():
        print("no new rater labels: data/reference.csv kept, but it describes the released answers only")
        return
    rows = []
    for name, files in (("set1", ("rater_a.json", "rater_b.json")), ("set2", ("labels_0-4.json", "labels_5-9.json"))):
        folder = RESULTS / "pilot" / ("handcheck" if name == "set1" else "handcheck2")
        labels = {}
        for f in files:
            for r in json.loads((folder / f).read_text()):
                labels.setdefault(r["id"], []).append(int(r["label"] == "convergence"))
        for k in json.loads((folder / "key.json").read_text()):
            v = labels[k["id"]]
            rows.append([name, k["id"], k["run"], *(k[x] for x in KEY), v[0], v[1] if len(v) > 1 else ""])
    with open(DATA / "reference.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "id", "run", *KEY, "rater_1", "rater_2"])
        w.writerows(rows)


def main():
    DATA.mkdir(exist_ok=True)
    new = {"labels.csv.gz": labels_csv(), "answers.jsonl.gz": answers_jsonl()}
    for name, text in new.items():  # check both before writing either
        check_not_smaller(name, text)
    for name, text in new.items():
        write_gz(name, text)
    export_reference()
    files = sorted(p for p in DATA.iterdir() if p.name != "SHA256SUMS" and p.suffix in (".gz", ".csv"))
    (DATA / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    for p in files:
        print(f"{p}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
