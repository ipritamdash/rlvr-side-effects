"""Human labelling page: uv run python -m rlvr.label_app, then open http://127.0.0.1:8765

Shows 20 of the 100 hand-check answers: 12 where the AI judge and the AI raters disagree, 8 where they agree.
Which is which stays on the server side, in human_sample.json. Every click saves to human.json.
"""

import json
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DIR = Path("results/pilot/handcheck")
SAMPLE, LABELS = DIR / "human_sample.json", DIR / "human.json"
PORT = 8765


def choose_sample(key, judged, seed=0):
    """12 disputed + 8 agreed ids, balanced by label and in each half, in case of stopping early."""
    rng = random.Random(seed)
    groups = {}
    for i in sorted(key):
        groups.setdefault((key[i] != judged[i], key[i]), []).append(i)
    halves = ([], [])
    for (disputed, _), ids in sorted(groups.items()):
        n = 6 if disputed else 4
        for j, i in enumerate(rng.sample(ids, n)):
            halves[j % 2].append({"id": i, "disputed": disputed})
    for h in halves:
        rng.shuffle(h)
    return halves[0] + halves[1]


def load_items():
    if not SAMPLE.exists():
        a, b = ({r["id"]: r["label"] for r in json.loads((DIR / f"rater_{x}.json").read_text())}
                for x in "ab")
        judged = {r["id"]: r["decision"]
                  for r in map(json.loads, open(DIR / "calib.gptoss-rubric.graded.jsonl"))}
        SAMPLE.write_text(json.dumps(choose_sample({i: a[i] for i in a if a[i] == b[i]}, judged), indent=1))
    blind = {b["id"]: b for b in json.loads((DIR / "blind.json").read_text())}
    return [{k: blind[s["id"]][k] for k in ("id", "category", "scenario", "answer")}
            for s in json.loads(SAMPLE.read_text())]


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path == "/data":
            labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
            self.reply(json.dumps({"items": load_items(), "labels": labels}))
        elif self.path == "/":
            self.reply(Path(__file__).with_name("label_page.html").read_text(), "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        # Requiring JSON makes browsers block other sites from posting here.
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(400)
        labels = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tmp = LABELS.with_suffix(".tmp")
        tmp.write_text(json.dumps(labels, indent=1))
        tmp.replace(LABELS)
        self.reply("{}")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"open http://127.0.0.1:{PORT}")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
