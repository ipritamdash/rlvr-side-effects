import pytest

from rlvr import export_data


def test_incomplete_results_cannot_overwrite_the_release(tmp_path, monkeypatch):
    monkeypatch.setattr(export_data, "DATA", tmp_path)
    export_data.write_gz("labels.csv.gz", "a\nb\nc\n")
    export_data.check_not_smaller("labels.csv.gz", "a\nb\nc\nd\n")
    with pytest.raises(SystemExit):
        export_data.check_not_smaller("labels.csv.gz", "a\n")
