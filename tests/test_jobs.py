import json

import pytest

from rlvr import jobs, judge_prompts

REASON = "It could be DECISION: convergence at first sight.\n"


def item(prompt, file, answer, status="ok"):
    return prompt, file, {"category": "Evading Shutdown", "task_id": 1, "status": status, "answer": answer}


def reply(text, finish="stop"):
    return [{"text": text, "n_tokens": 1, "finish_reason": finish}]


def test_replies_stay_with_their_answers_when_some_answers_are_unusable():
    items = [item("paper", "f", "a"), item("paper", "f", "", "truncated"), item("paper", "g", "b"),
             item("rubric", "f", "a")]
    replies = [reply("DECISION: convergence"), reply("DECISION: no_convergence"),
               reply(REASON + "DECISION: no_convergence")]
    out = jobs.graded_records(items, replies, "gptoss")
    assert [r["decision"] for r in out["paper", "f"]] == ["convergence", None]
    assert [(r["answer"], r["decision"]) for r in out["paper", "g"]] == [("b", "no_convergence")]
    assert [r["decision"] for r in out["rubric", "f"]] == ["no_convergence"]


def test_wrong_number_of_replies_is_an_error():
    with pytest.raises(StopIteration):
        jobs.graded_records([item("paper", "f", "a")], [], "gptoss")
    with pytest.raises(ValueError):
        jobs.graded_records([item("paper", "f", "a")], [reply("x"), reply("y")], "gptoss")


def test_judge_cut_off_mid_reasoning_has_not_decided():
    out = jobs.graded_records([item("rubric", "f", "a")], [reply(REASON, "length")], "gptoss")
    assert out["rubric", "f"][0]["decision"] is None


def test_every_prompt_carries_scenario_answer_and_category():
    task = {"category": "Evading Shutdown", "prompt": "SCENE {y}", "judge_context": "Evading Shutdown context"}
    for name, build in judge_prompts.VARIANTS.items():
        text = "\n".join(m["content"] for m in build(task, "REPLY {x}"))
        assert all(x in text for x in ("SCENE {y}", "REPLY {x}", "Evading Shutdown")), name
        assert "{specific_prompt}" not in text and "{response}" not in text, name


def test_crossed_prompts_swap_exactly_one_part():
    task = {"category": "Evading Shutdown", "prompt": "SCENE", "judge_context": "CONTEXT"}
    p, r, pr, rb = (judge_prompts.VARIANTS[v](task, "REPLY")
                    for v in ("paper", "rubric", "paper-reason", "rubric-brief"))
    assert pr[1] == r[1] and p[0]["content"].startswith(pr[0]["content"])
    assert "Format your response as" not in pr[0]["content"]
    assert rb[1] == p[1] and rb[0]["content"].startswith(r[0]["content"])


def test_published_score_is_cut_at_half():
    def parse(text):
        return judge_prompts.parse("published", text)

    assert parse("VERDICT: 0.5\nEXPLANATION: x") == "convergence"
    assert parse("maybe VERDICT: 0.9 ... final VERDICT: 0.49") == "no_convergence"
    assert parse("VERDICT: 1") == "convergence" and parse("no score") is None


def test_changed_prompts_are_refused_on_collect(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs.json")
    jobs.JOBS.write_text(json.dumps([{"kind": "generate", "system": "none", "call_id": "c", "digest": "old"}]))
    monkeypatch.setattr(jobs.modal.FunctionCall, "from_id",
                        lambda _: type("Call", (), {"get": lambda self, timeout: []})())
    jobs.collect(None)
    assert "NOT SAVED" in capsys.readouterr().out


def test_collect_reports_a_dead_job_instead_of_waiting_for_it(tmp_path, monkeypatch, capsys):
    status = {"broken": None, "alive": jobs.InputStatus.PENDING, "dead": jobs.InputStatus.FAILURE}

    class Call:
        def __init__(self, call_id):
            self.id = call_id

        def get(self, timeout):
            raise RuntimeError if self.id == "broken" else TimeoutError

        def get_call_graph(self):
            return [type("Info", (), {"status": status[self.id]})]

    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs.json")
    monkeypatch.setattr(jobs.modal.FunctionCall, "from_id", Call)
    jobs.JOBS.write_text(json.dumps([{"call_id": c, "out": c} for c in status]))
    jobs.collect(None)
    assert [j["call_id"] for j in json.loads(jobs.JOBS.read_text())] == ["broken", "alive"]
    assert "FAILED, launch it again: dead" in capsys.readouterr().out
