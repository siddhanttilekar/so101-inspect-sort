# Test parts: bracket with defect variants

Parts for the inspection-and-sorting task: one good design and three defect variants with
the same footprint. All defects are in the geometry, so every part prints on one plate with
the same settings.

![Variants](renders/variants.png)

| Variant | File | On the plate | Role |
|---|---|---:|---|
| Good | `stl/bracket_good.stl` | 18 | Good part |
| Defect A: missing hole | `stl/bracket_missing_hole.stl` | 6 | Defect used in training |
| Defect B: missing tab | `stl/bracket_missing_tab.stl` | 6 | Defect used in training |
| Defect C: chipped corner | `stl/bracket_chipped_corner.stl` | 6 | Held out: never shown in training, used to test unseen defects |

Dimensions: base 28 x 28 x 10 mm with an 8 mm through hole, tab 16 x 5 x 12 mm on the back
edge. Total height 22 mm.

## Printing

Open **`bracket_plate_220x220.3mf`** in the slicer (PrusaSlicer, Bambu Studio, OrcaSlicer or
Cura). It holds all 36 parts already placed on a 220 x 220 mm bed, each as a separate object,
so a single failed part can be deleted and reprinted on its own.

![Plate layout](renders/plate.png)

| Setting | Value |
|---|---|
| Material | PLA |
| Colour | One matte colour for all parts, with strong contrast to a light table (blue or orange work well). Avoid black, white and beige. |
| Nozzle / layer height | 0.4 mm / 0.2 mm |
| Walls | 3 |
| Infill | 20 % |
| Supports | None (parts print base-down as placed) |
| Brim | Not needed on a clean bed; add a 3 mm brim if parts lift at the corners |

Filament use is roughly 150–200 g; check the slicer's estimate for the exact amount and time.
The variants are mixed across the plate, so a problem in one area of the bed does not
lose all parts of one kind.

After printing, keep the variants in separate bags. They are easy to mix up at a glance.

## Regenerating the files

The part is parametric ([`bracket.py`](../src/so101_inspect_sort/cad/bracket.py)). After
changing a dimension, or for a different bed size or count:

```bash
uv sync --group cad
uv run --group cad python -m so101_inspect_sort.cad.build --out cad --bed 256 256 --good 25
```

`--bed W D` sets the bed size in mm; `--good`, `--missing-hole`, `--missing-tab` and
`--chipped-corner` set the count of each variant. The layout code
([`layout.py`](../src/so101_inspect_sort/cad/layout.py)) is independent of this part and can
place any batch of parts that share a footprint.
