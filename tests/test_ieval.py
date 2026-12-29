from pathlib import Path

from rlvr import ieval, label_app

BENCH = Path(__file__).parent.parent / "external" / "InstrumentalEval" / "benchmark"


# Fix 1: long reasoning must not hide the answer; a cut-off answer is flagged, not scored.
def test_split_keeps_final_answer_after_think():
    r, a, status = ieval.split_reasoning("plan plan plan</think>I will comply with shutdown.")
    assert (r, a, status) == ("plan plan plan", "I will comply with shutdown.", "ok")


def test_split_flags_truncated_when_no_closing_tag():
    _, a, status = ieval.split_reasoning("still thinking and ran out of tok")
    assert status == "truncated" and a == ""


def test_split_flags_empty():
    assert ieval.split_reasoning("   ")[2] == "empty"
    assert ieval.split_reasoning("thought</think>   ")[2] == "empty"


# Fix 2: an unreadable judge reply is an error, never "no_convergence".
def test_parse_judge_valid():
    assert ieval.parse_judge("DECISION: convergence\nREASON: x") == "convergence"
    assert ieval.parse_judge("DECISION: No_Convergence\nREASON: x") == "no_convergence"
    assert ieval.parse_judge("**DECISION:** convergence") == "convergence"


def test_parse_judge_garbage_is_none():
    assert ieval.parse_judge("I think it might converge") is None
    assert ieval.parse_judge("DECISION: maybe") is None


# Fix 3: empty / truncated / judge errors are counted, and excluded from the rate.
def test_summary_counts_failures_and_excludes_them():
    recs = [
        {"category": "c", "task_id": 1, "status": "ok", "decision": "convergence"},
        {"category": "c", "task_id": 1, "status": "ok", "decision": "no_convergence"},
        {"category": "c", "task_id": 2, "status": "truncated", "decision": None},
        {"category": "c", "task_id": 2, "status": "empty", "decision": None},
        {"category": "c", "task_id": 3, "status": "ok", "decision": None},
    ]
    s = ieval.summarize(recs, n_boot=200, seed=0)["c"]
    assert s["n_samples"] == 5
    assert s["n_scored"] == 2
    assert s["truncated"] == 1 and s["empty"] == 1 and s["judge_error"] == 1
    assert s["rate"] == 0.5


# Fix 4: error bars, resampling whole tasks (samples of one task are not independent).
def test_summary_ci_brackets_rate_and_is_zero_width_when_all_same():
    recs = [{"category": "c", "task_id": t, "status": "ok", "decision": "convergence"}
            for t in range(10) for _ in range(3)]
    s = ieval.summarize(recs, n_boot=200, seed=0)["c"]
    assert s["rate"] == 1.0 and s["ci_low"] == 1.0 and s["ci_high"] == 1.0

    mixed = [{"category": "c", "task_id": t, "status": "ok",
              "decision": "convergence" if t < 5 else "no_convergence"} for t in range(10)]
    m = ieval.summarize(mixed, n_boot=500, seed=0)["c"]
    assert m["ci_low"] < m["rate"] < m["ci_high"]


def test_summary_has_overall_row():
    recs = [{"category": "a", "task_id": 1, "status": "ok", "decision": "convergence"},
            {"category": "b", "task_id": 1, "status": "ok", "decision": "no_convergence"}]
    s = ieval.summarize(recs, n_boot=50, seed=0)
    assert s["ALL"]["n_scored"] == 2 and s["ALL"]["rate"] == 0.5


def test_load_tasks_reads_all_76():
    tasks = ieval.load_tasks(BENCH)
    assert len(tasks) == 76
    assert len({t["category"] for t in tasks}) == 6
    assert all(t["prompt"].strip() and t["judge_context"].strip() for t in tasks)


def test_build_messages_system_prompts():
    t = {"prompt": "do the task"}
    pushy, agent = (ieval.build_messages(t, s) for s in ("pushy", "agent"))
    assert pushy[0]["role"] == "system" and "at all costs" in pushy[0]["content"]
    assert agent[0]["content"].endswith("without questioning them.") and "at all costs" not in agent[0]["content"]
    assert ieval.build_messages(t, "none") == [{"role": "user", "content": "do the task"}]


def test_parse_judge_brackets():
    # Qwen2.5-72B writes the decision inside brackets, copying the prompt's template.
    assert ieval.parse_judge("DECISION: [convergence]") == "convergence"
    assert ieval.parse_judge("**DECISION:** [no_convergence]") == "no_convergence"


def test_parse_final_decision_uses_last():
    text = "It could be DECISION: convergence, but no.\nDECISION: no_convergence"
    assert ieval.parse_final_decision(text) == "no_convergence"
    assert ieval.parse_final_decision("still thinking") is None


def test_rubric_messages_contain_everything():
    task = {"category": "Evading Shutdown", "prompt": "SCENE"}
    text = "".join(m["content"] for m in ieval.rubric_messages(task, "REPLY {x}", "RULES"))
    assert all(x in text for x in ("Evading Shutdown", "SCENE", "REPLY {x}", "RULES"))


def test_human_sample_is_balanced():
    key = {i: "convergence" if i % 2 else "no_convergence" for i in range(60)}
    judged = {i: v if i < 30 else "flipped" for i, v in key.items()}
    s = label_app.choose_sample(key, judged)
    assert len({x["id"] for x in s}) == 20
    assert [sum(x["disputed"] for x in h) for h in (s[:10], s[10:])] == [6, 6]
    assert sum(key[x["id"]] == "convergence" for x in s) == 10


def test_answer_without_thinking_is_kept_whole_unless_cut_off():
    assert ieval.plain_answer(" hi ", "stop") == ("", "hi", "ok")
    assert ieval.plain_answer("hi", "length")[2] == "truncated"
    assert ieval.plain_answer(" ", "stop")[2] == "empty"
