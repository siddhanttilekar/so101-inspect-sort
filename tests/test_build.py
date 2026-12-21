import pytest

pytest.importorskip("cadquery", reason="CAD dependency group not installed")

import trimesh  # noqa: E402

from so101_inspect_sort.cad.bracket import Variant  # noqa: E402
from so101_inspect_sort.cad.build import main  # noqa: E402


def test_build_writes_all_outputs(tmp_path, capsys):
    args = ["--out", str(tmp_path), "--bed", "120", "120"]
    args += ["--good", "4", "--missing-hole", "2", "--missing-tab", "2", "--chipped-corner", "1"]
    assert main(args) == 0

    for variant in Variant:
        stl = tmp_path / "stl" / f"bracket_{variant}.stl"
        assert trimesh.load_mesh(stl).is_watertight
    assert (tmp_path / "renders" / "variants.png").stat().st_size > 0
    assert (tmp_path / "renders" / "plate.png").stat().st_size > 0

    plate = trimesh.load_scene(tmp_path / "bracket_plate_120x120.3mf")
    assert len(plate.geometry) == 9  # one object per part, so a failed part can be removed
    (x0, y0, z0), (x1, y1, _) = plate.bounds
    assert z0 == pytest.approx(0)
    assert min(x0, y0) >= 0
    assert max(x1, y1) <= 120
    assert "bracket_plate_120x120.3mf" in capsys.readouterr().out


def test_build_reports_plate_overflow(tmp_path, capsys):
    assert main(["--out", str(tmp_path), "--bed", "60", "60", "--good", "10"]) == 1
    assert "do not fit" in capsys.readouterr().err
