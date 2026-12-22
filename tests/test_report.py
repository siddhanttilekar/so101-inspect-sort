from pathlib import Path

import pytest

from so101_inspect_sort.evaluation import load_trials, summarize
from so101_inspect_sort.report import (
    END_MARKER,
    START_MARKER,
    main,
    replace_results_block,
    results_table,
)

DATA = Path(__file__).parent / "data"


def test_results_table_rows():
    table = results_table(summarize(load_trials(DATA / "trials_example.csv")))
    lines = table.splitlines()
    assert lines[0].startswith("| Policy |")
    assert len(lines) == 4  # header, separator, two policies
    assert lines[2] == (
        "| act_baseline | 8 | 7/8 (88%) | **3/6 (50%)** | 2/6 (33%) | **1/2 (50%)** | 0/2 (0%) |"
    )


def test_results_table_empty():
    assert results_table([]) == "_No evaluation runs yet._"


def test_replace_results_block_keeps_surrounding_text():
    text = f"# Title\n\n{START_MARKER}\nold\n{END_MARKER}\n\nFooter\n"
    out = replace_results_block(text, "NEW")
    assert out == f"# Title\n\n{START_MARKER}\nNEW\n{END_MARKER}\n\nFooter\n"
    assert replace_results_block(out, "NEW") == out  # idempotent


def test_replace_results_block_requires_markers():
    with pytest.raises(ValueError, match="must contain"):
        replace_results_block("no markers here", "x")


def test_main_prints_table(capsys):
    assert main([str(DATA)]) == 0
    assert "| modular | 4 |" in capsys.readouterr().out


def test_main_prints_confusion_tables(capsys):
    assert main([str(DATA), "--confusion"]) == 0
    out = capsys.readouterr().out
    assert "**act_baseline**" in out
    assert "| chipped_corner | 1 | 0 | 1 | 0 | 0 |" in out
    assert "| chipped_corner | 0 | 0 | 0 | 2 | 0 |" in out


def test_main_updates_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"{START_MARKER}\n{END_MARKER}\n")
    assert main([str(DATA / "trials_example.csv"), "--readme", str(readme)]) == 0
    assert "| act_baseline |" in readme.read_text()


def test_main_reports_bad_log(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("policy,trial,variant,grasped,placed_in\nact,1,good,no,ok\n")
    assert main([str(bad)]) == 1
    assert "grasped is false" in capsys.readouterr().err


def test_main_missing_path(tmp_path, capsys):
    assert main([str(tmp_path / "nope.csv")]) == 1
    assert "nope.csv" in capsys.readouterr().err
