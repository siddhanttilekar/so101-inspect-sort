"""Generate print files and preview images for the inspection test parts.

Usage:
    uv run --group cad python -m so101_inspect_sort.cad.build --bed 220 220 --out cad

Writes:
    <out>/stl/bracket_<variant>.stl        one file per variant
    <out>/bracket_plate_<W>x<D>.3mf        all parts placed on one print plate, one object each
    <out>/renders/variants.png             the four variants side by side
    <out>/renders/plate.png                top view of the plate
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import cadquery as cq
import matplotlib
import numpy as np
import trimesh

from so101_inspect_sort.cad.bracket import BracketParams, Variant, make_bracket
from so101_inspect_sort.cad.layout import LayoutError, Placement, layout_grid

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

DEFAULT_COUNTS = {
    Variant.GOOD: 18,
    Variant.MISSING_HOLE: 6,
    Variant.MISSING_TAB: 6,
    Variant.CHIPPED_CORNER: 6,
}
LABELS = {
    Variant.GOOD: "Good",
    Variant.MISSING_HOLE: "Defect A: missing hole",
    Variant.MISSING_TAB: "Defect B: missing tab",
    Variant.CHIPPED_CORNER: "Defect C: chipped corner\n(held out)",
}
PART_COLOR = np.array([0.20, 0.45, 0.85])


def to_mesh(part: cq.Workplane, tolerance: float = 0.05) -> trimesh.Trimesh:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "part.stl"
        cq.exporters.export(part, str(path), tolerance=tolerance, angularTolerance=0.1)
        mesh = trimesh.load_mesh(path)
    assert isinstance(mesh, trimesh.Trimesh)
    return mesh


def plate_scene(
    meshes: dict[Variant, trimesh.Trimesh], placements: Sequence[Placement]
) -> trimesh.Scene:
    scene = trimesh.Scene()
    counters: dict[str, int] = {}
    for p in placements:
        counters[p.name] = counters.get(p.name, 0) + 1
        mesh = meshes[Variant(p.name)].copy()
        mesh.apply_translation((p.x, p.y, 0.0))
        scene.add_geometry(mesh, geom_name=f"{p.name}_{counters[p.name]:02d}")
    return scene


def _draw(ax: Axes3D, mesh: trimesh.Trimesh) -> None:
    light = np.array([0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(mesh.face_normals @ light, 0, 1)
    colors = np.clip(PART_COLOR[None, :] * shade[:, None], 0, 1)
    # Edges in the face colour hide the seams between triangles.
    faces = Poly3DCollection(mesh.triangles, facecolors=colors, edgecolors=colors, linewidths=0.3)
    ax.add_collection3d(faces)


def render_variants(meshes: dict[Variant, trimesh.Trimesh], path: Path) -> None:
    fig = plt.figure(figsize=(12, 3.6))
    for i, (variant, mesh) in enumerate(meshes.items(), start=1):
        ax = fig.add_subplot(1, len(meshes), i, projection="3d")
        _draw(ax, mesh)
        lo, hi = mesh.bounds
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(0, hi[2])
        ax.set_box_aspect(hi - lo)
        ax.view_init(elev=35, azim=-60)
        ax.set_axis_off()
        ax.set_title(LABELS[variant], fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_plate(scene: trimesh.Scene, bed: tuple[float, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Rectangle((0, 0), *bed, fill=False, linestyle="--", color="grey"))
    for name, geom in scene.geometry.items():
        # Top view: outline of each part's footprint, labelled by variant.
        (x0, y0, _), (x1, y1, _) = geom.bounds
        variant = Variant(name.rsplit("_", 1)[0])
        face = "white" if variant is Variant.GOOD else "#f6c9a8"
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=face, edgecolor="k"))
        tag = {"good": "G", "missing_hole": "A", "missing_tab": "B", "chipped_corner": "C"}
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, tag[variant], ha="center", va="center")
    ax.set_xlim(-5, bed[0] + 5)
    ax.set_ylim(-5, bed[1] + 5)
    ax.set_aspect("equal")
    ax.set_title(f"{len(scene.geometry)} parts on a {bed[0]:g} x {bed[1]:g} mm bed")
    ax.set_xlabel("mm")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build(
    out: Path,
    bed: tuple[float, float],
    counts: dict[Variant, int],
    params: BracketParams | None = None,
    gap: float = 6.0,
) -> list[Path]:
    params = params or BracketParams()
    (out / "stl").mkdir(parents=True, exist_ok=True)
    (out / "renders").mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    meshes: dict[Variant, trimesh.Trimesh] = {}
    for variant in Variant:
        part = make_bracket(variant, params)
        stl = out / "stl" / f"bracket_{variant}.stl"
        cq.exporters.export(part, str(stl), tolerance=0.05, angularTolerance=0.1)
        meshes[variant] = to_mesh(part)
        written.append(stl)

    placements = layout_grid(
        [(v.value, n) for v, n in counts.items()], params.footprint, bed, gap=gap
    )
    scene = plate_scene(meshes, placements)
    plate = out / f"bracket_plate_{bed[0]:g}x{bed[1]:g}.3mf"
    scene.export(plate, file_type="3mf")  # type: ignore[no-untyped-call]
    written.append(plate)

    render_variants(meshes, out / "renders" / "variants.png")
    render_plate(scene, bed, out / "renders" / "plate.png")
    written += [out / "renders" / "variants.png", out / "renders" / "plate.png"]
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("cad"))
    parser.add_argument("--bed", type=float, nargs=2, default=(220.0, 220.0), metavar=("W", "D"))
    parser.add_argument("--gap", type=float, default=6.0, help="space between parts in mm")
    for variant, n in DEFAULT_COUNTS.items():
        flag = "--" + variant.value.replace("_", "-")
        parser.add_argument(flag, type=int, default=n, help=f"number of {variant} parts")
    args = parser.parse_args(argv)

    counts = {v: getattr(args, v.value) for v in Variant}
    try:
        written = build(args.out, tuple(args.bed), counts, gap=args.gap)
    except LayoutError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
