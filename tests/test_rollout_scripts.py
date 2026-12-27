"""Which instruction and inspector the rollout script uses, checked with a stand-in for Python."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "rollout_eval.sh"


@pytest.fixture
def run(tmp_path: Path):
    fake = tmp_path / "bin" / "python"
    fake.parent.mkdir()
    fake.write_text('#!/bin/bash\necho "inspector=${INSPECTOR:-off}"\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    (tmp_path / "outputs/inspector").mkdir(parents=True)
    (tmp_path / "outputs/inspector/inspector.pt").touch()

    def start(dataset: str, **settings: str) -> subprocess.CompletedProcess[str]:
        policy = tmp_path / "policy"
        policy.mkdir()
        (policy / "train_config.json").write_text(f'{{"repo_id": "user/{dataset}"}}')
        path = f"{fake.parent}:{os.environ['PATH']}"
        env = {"PATH": path, "HOME": str(tmp_path), "HF_USER": "user", **settings}
        command = ["bash", str(SCRIPT), "policy", "name", "2"]
        return subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)

    return start


def test_instruction_policy_gets_the_inspector_without_being_asked(run) -> None:
    out = run("so101-inspect-sort-instruct_v2").stdout
    assert "inspector=outputs/inspector/inspector.pt" in out
    assert "--dataset.single_task=Pick up the part and place it in the metal bowl" in out


def test_bin_given_by_hand_switches_the_inspector_off(run) -> None:
    out = run("so101-inspect-sort-instruct_v2", BIN="brown", INSPECTOR="x.pt").stdout
    assert "inspector=off" in out
    assert "--dataset.single_task=Pick up the part and place it in the brown box" in out


def test_other_policies_run_without_inspector(run) -> None:
    out = run("so101-inspect-sort-train_v3_masked", INSPECTOR="x.pt").stdout
    assert "inspector=off" in out
    assert "--dataset.single_task=Inspect the part" in out


def test_missing_inspector_stops_the_run(run, tmp_path: Path) -> None:
    (tmp_path / "outputs/inspector/inspector.pt").unlink()
    result = run("so101-inspect-sort-instruct_v2")
    assert result.returncode == 1
    assert "not found" in result.stderr
