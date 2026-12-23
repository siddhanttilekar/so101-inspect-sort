import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from so101_inspect_sort import dataset_check as dc
from so101_inspect_sort.schedule import Episode, ScheduleError, read_schedule, write_schedule
from so101_inspect_sort.task import Variant

TASK = "Inspect the part and place it in the matching bin"
REPO = Path(__file__).resolve().parents[1]


def make_dataset(root: Path, lengths: list[int], fps: int = 30, tasks=None, cameras=None) -> Path:
    cameras = cameras or ["wrist", "top"]
    features = {f"observation.images.{c}": {"dtype": "video"} for c in cameras}
    features["action"] = {"dtype": "float32"}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": fps, "features": features}))
    chunk = root / "meta" / "episodes" / "chunk-000"
    chunk.mkdir(parents=True)
    table = pa.table(
        {
            "episode_index": list(range(len(lengths))),
            "length": lengths,
            "tasks": tasks or [[TASK]] * len(lengths),
        }
    )
    pq.write_table(table, chunk / "file-000.parquet")
    return root


def schedule(n: int) -> list[Episode]:
    variants = [Variant.GOOD, Variant.MISSING_HOLE, Variant.MISSING_TAB]
    return [Episode(i, variants[i % 3], f"G{i + 1:02d}", "P1") for i in range(n)]


def test_clean_partial_dataset_reports_next_episode(tmp_path):
    meta = dc.load_meta(make_dataset(tmp_path / "ds", [300, 450]))
    result = dc.check(meta, schedule(4), task=TASK)
    assert result.ok
    assert result.issues == []
    report = dc.format_report(meta, schedule(4), result)
    assert "recorded 2 of 4" in report
    assert "next: episode 2 -> missing_tab G03 at P1 (2 remaining)" in report


def test_short_and_time_limit_episodes_are_warnings(tmp_path):
    meta = dc.load_meta(make_dataset(tmp_path / "ds", [60, 750, 400]))
    result = dc.check(meta, schedule(3))
    assert result.ok
    flagged = {i.episode: i.message for i in result.issues}
    assert "ended by mistake" in flagged[0]
    assert "25 s limit" in flagged[1]
    assert 2 not in flagged


def test_more_episodes_than_schedule_is_an_error(tmp_path):
    meta = dc.load_meta(make_dataset(tmp_path / "ds", [300, 300, 300]))
    result = dc.check(meta, schedule(2))
    assert not result.ok
    assert "labels after episode 1 are unknown" in dc.format_report(meta, schedule(2), result)


def test_wrong_instruction_and_missing_camera_are_errors(tmp_path):
    root = make_dataset(tmp_path / "ds", [300], tasks=[["pick it"]], cameras=["wrist"])
    result = dc.check(dc.load_meta(root), schedule(1), task=TASK)
    messages = [i.message for i in result.issues]
    assert not result.ok
    assert any("cameras missing" in m and "top" in m for m in messages)
    assert any("unexpected instruction" in m for m in messages)


def test_gap_in_episode_indices_is_an_error(tmp_path):
    meta = dc.DatasetMeta(30, ("wrist", "top"), (dc.RecordedEpisode(1, 300, (TASK,)),))
    result = dc.check(meta, schedule(2))
    assert any("not 0..0" in i.message for i in result.issues)


def test_resolve_root_uses_lerobot_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path))
    assert dc.resolve_root("user/data") == tmp_path / "user" / "data"
    monkeypatch.delenv("HF_LEROBOT_HOME")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert dc.lerobot_home() == tmp_path / "hf" / "lerobot"
    assert dc.resolve_root(str(tmp_path)) == tmp_path


def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="meta/info.json"):
        dc.load_meta(tmp_path)


def test_main_exit_codes(tmp_path, capsys):
    sched = tmp_path / "s.csv"
    write_schedule(schedule(3), sched)
    root = make_dataset(tmp_path / "ds", [300, 300])
    assert dc.main([str(root), "--schedule", str(sched), "--task", TASK]) == 0
    assert "recorded 2 of 3" in capsys.readouterr().out
    assert dc.main([str(root), "--schedule", str(sched), "--task", "other"]) == 1
    assert dc.main([str(tmp_path / "nope"), "--schedule", str(sched)]) == 1
    assert "error:" in capsys.readouterr().err


def test_read_schedule_round_trip_and_errors(tmp_path):
    path = tmp_path / "s.csv"
    write_schedule(schedule(3), path)
    assert read_schedule(path) == schedule(3)
    assert len(read_schedule(REPO / "schedules" / "train_v1.csv")) == 90

    path.write_text("episode,variant\n0,good\n")
    with pytest.raises(ScheduleError, match="missing columns"):
        read_schedule(path)
    path.write_text("episode,variant,part_id,position\n1,good,G01,P1\n")
    with pytest.raises(ScheduleError, match="numbered"):
        read_schedule(path)
