import numpy as np
import pandas as pd
import pytest

from rlvr import analysis
from rlvr.check import check, report


def olmo():
    """Our main judge's labels in the input format of the check."""
    d = analysis.load()
    d = d[(d["experiment"] == "main") & (d["cut"] == "answer") & (d["judge"] == "gptoss")
          & d["prompt"].isin(analysis.BENCHMARK + analysis.RUBRIC) & ~d["run"].str.startswith("step")]
    return pd.DataFrame({"scenario": d["task"], "answer": d["run"].str.split("_").str[1] + d["sample"].astype(str),
                         "stage": np.where(d["run"].str.startswith("dpo"), "before", "after"),
                         "instructions": np.where(d["prompt"].isin(analysis.RUBRIC), "rubric", "benchmark"),
                         "wording": d["prompt"], "label": d["decision"]})


def test_reproduces_the_published_gap():
    labels = olmo()
    complete = labels.groupby(["scenario", "stage", "answer"])["label"].transform("count") == 6
    out = check(labels[complete & labels["label"].notna()])
    assert (out["loose"], out["strict"]) == ("benchmark", "rubric")
    assert out["change"]["benchmark"]["est"] == pytest.approx(-0.109, abs=0.002)
    assert out["change"]["rubric"]["est"] == pytest.approx(-0.031, abs=0.002)
    assert out["gap"]["est"] == pytest.approx(-0.078, abs=0.002)
    assert out["flagged by one set only"] == {"benchmark": 328, "rubric": 1}
    assert "do not report it as one number" in report(out)


def test_refuses_incomplete_labels():
    with pytest.raises(ValueError, match="lack a label"):
        check(olmo().dropna().iloc[1:])
