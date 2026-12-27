"""Generate two same-shape, plain-colored bowl assets for the T3 Bowl-Stacking [C] task.

Clones LIBERO's akita_black_bowl (mesh + collision geoms) twice and replaces its
patterned scan texture with a flat color: gray_bowl / white_bowl. Shape is
identical, so "stack A on B" and "stack B on A" are physically symmetric and
color is the only cue that distinguishes the two roles.

Also widens horizontal_radius_site: the stock file declares 0.025 m but the
scaled bowl rim is ~0.053 m, which lets the placement sampler spawn bowls
overlapping each other.

Run with the libero client venv:
    .venv/bin/python t3_bowl_stack/generate_assets.py
"""

import pathlib
import shutil

from PIL import Image

LIBERO_ASSETS = pathlib.Path(__file__).resolve().parents[3] / "third_party/libero/libero/libero/assets/stable_scanned_objects"
SRC = LIBERO_ASSETS / "akita_black_bowl"
DST_ROOT = pathlib.Path(__file__).parent / "assets"

# Mid gray vs. off-white: ~2x luminance gap, and gray still shows the rim/curvature shading.
COLORS = {
    "gray_bowl": (118, 118, 122),
    "white_bowl": (232, 232, 228),
}
HORIZONTAL_RADIUS = 0.10  # sampler reads pos[0] as radius; two bowls then keep center distance >= 0.20 m


def make_variant(name, rgb):
    dst = DST_ROOT / name
    (dst / "visual").mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / "visual" / "akita_black_bowl_vis.msh", dst / "visual" / f"{name}_vis.msh")
    shutil.copy(SRC / "akita_black_bowl_col.obj", dst / f"{name}_col.obj")
    Image.new("RGB", (16, 16), rgb).save(dst / "texture.png")

    xml = (SRC / "akita_black_bowl.xml").read_text()
    xml = xml.replace("akita_black_bowl", name)
    old = 'pos="0.025 0.025 0" name="horizontal_radius_site"'
    assert old in xml, "horizontal_radius_site patch failed"
    xml = xml.replace(old, f'pos="{HORIZONTAL_RADIUS} {HORIZONTAL_RADIUS} 0" name="horizontal_radius_site"')
    (dst / f"{name}.xml").write_text(xml)
    print(f"{name}: wrote {dst}")


if __name__ == "__main__":
    for name, rgb in COLORS.items():
        make_variant(name, rgb)
