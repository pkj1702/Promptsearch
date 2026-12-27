"""Generate same-shape, differently-colored mug assets for the T2 Mug-on-Plate [C] task.

Clones the LIBERO porcelain_mug asset three times (green/red/blue). Only the
mug exterior is tinted — the cup interior stays white, matching the paper's
Fig. 3 mugs. Interior UV regions are found by classifying OBJ faces with their
winding normals (inner wall faces point toward the cup axis, the inner bottom
faces up) and rasterizing their UV triangles into a mask.

The cloned XMLs also fix the horizontal_radius_site: the stock porcelain_mug
declares 0.025 m, but the real body radius is ~0.048 m (plus handle), which
lets the placement sampler put mugs inside each other. We declare 0.07 m so
sampled scenes keep mugs clearly separated.

Run with the libero client venv:
    .venv/bin/python t2_mug/generate_assets.py
"""

import pathlib
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LIBERO_ASSETS = pathlib.Path(__file__).resolve().parents[3] / "third_party/libero/libero/libero/assets/turbosquid_objects"
SRC = LIBERO_ASSETS / "porcelain_mug"
DST_ROOT = pathlib.Path(__file__).parent / "assets"

# Target colors matched to the paper's Fig. 3 T2 mugs. Boosted ~8% because the
# visible texels of the porcelain texture sit at ~236/255, not pure white.
TINTS = {
    "green_mug": (30, 145, 60),
    "red_mug": (185, 50, 45),
    "blue_mug": (90, 130, 190),
}
HORIZONTAL_RADIUS = 0.07


def load_obj(path):
    verts, uvs, faces = [], [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                verts.append([float(x) for x in p[1:4]])
            elif p[0] == "vt":
                uvs.append([float(x) for x in p[1:3]])
            elif p[0] == "f":
                faces.append([(int(t.split("/")[0]) - 1, int(t.split("/")[1]) - 1) for t in p[1:]])
    return np.array(verts), np.array(uvs), faces


def interior_uv_mask(size):
    """Boolean mask (H, W): True where the texel belongs to the cup interior."""
    verts, uvs, faces = load_obj(SRC / "porcelain_mug.obj")

    # Cup axis: least-squares circle fit on the rim ring (top 1.5 cm, cup only —
    # the handle tops out well below the rim).
    rim = verts[verts[:, 2] > verts[:, 2].max() - 0.015]
    A = np.c_[2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))]
    cx, cy, c = np.linalg.lstsq(A, (rim[:, :2] ** 2).sum(1), rcond=None)[0]
    axis = np.array([cx, cy])
    r_inner = np.linalg.norm(rim[:, :2] - axis, axis=1).min()

    tri = np.array([[vi for vi, _ in f] for f in faces])
    tri_uv = np.array([[ti for _, ti in f] for f in faces])
    p0, p1, p2 = verts[tri[:, 0]], verts[tri[:, 1]], verts[tri[:, 2]]
    centroid = (p0 + p1 + p2) / 3
    normal = np.cross(p1 - p0, p2 - p0)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12

    radial = centroid[:, :2] - axis
    r_c = np.linalg.norm(radial, axis=1)
    radial_unit = radial / (r_c[:, None] + 1e-12)
    n_radial = (normal[:, :2] * radial_unit).sum(1)

    # Fix winding if outer-wall normals point inward.
    outer_wall = (r_c > r_inner + 0.004) & (r_c < 0.05) & (centroid[:, 2] > 0.04)
    if outer_wall.any() and np.median(n_radial[outer_wall]) < 0:
        normal, n_radial = -normal, -n_radial

    inside_cup = r_c < r_inner + 0.002
    inner_wall = inside_cup & (centroid[:, 2] > 0.01) & (n_radial < -0.3)
    inner_bottom = inside_cup & (centroid[:, 2] < 0.03) & (centroid[:, 2] > 0.004) & (normal[:, 2] > 0.5)
    interior = inner_wall | inner_bottom
    print(f"interior faces: {interior.sum()}/{len(faces)} (r_inner={r_inner:.4f}, axis={np.round(axis, 4)})")

    mask_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask_img)
    for f_uv in tri_uv[interior]:
        pts = [(uvs[i][0] * (size - 1), (1.0 - uvs[i][1]) * (size - 1)) for i in f_uv]
        draw.polygon(pts, fill=255)
    # Slight dilation so bilinear filtering does not bleed color into the rim seam.
    mask_img = mask_img.filter(ImageFilter.MaxFilter(5))
    return np.asarray(mask_img) > 127


def tint_texture(src_png, dst_png, rgb, interior_mask):
    img = np.asarray(Image.open(src_png).convert("RGB")).astype(np.float32) / 255.0
    tint = np.clip(np.array(rgb, dtype=np.float32) * 1.08, 0, 255)
    tinted = np.clip(img * tint, 0, 255)
    original = np.clip(img * 255, 0, 255)
    out = np.where(interior_mask[:, :, None], original, tinted).astype(np.uint8)
    Image.fromarray(out).save(dst_png)


def make_variant(name, rgb, interior_mask):
    dst = DST_ROOT / name
    (dst / "visual").mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / "visual" / "porcelain_mug_vis.msh", dst / "visual" / f"{name}_vis.msh")
    tint_texture(SRC / "porcelain_mug_texture.png", dst / f"{name}_texture.png", rgb, interior_mask)
    xml = (SRC / "porcelain_mug.xml").read_text()
    xml = xml.replace("porcelain_mug", name)
    xml = xml.replace(
        'pos="0.025 0.025 0" name="horizontal_radius_site"',
        f'pos="{HORIZONTAL_RADIUS} {HORIZONTAL_RADIUS} 0" name="horizontal_radius_site"',
    )
    assert f'pos="{HORIZONTAL_RADIUS}' in xml, "horizontal_radius_site patch failed"
    (dst / f"{name}.xml").write_text(xml)
    print(f"{name}: wrote {dst}")


if __name__ == "__main__":
    with Image.open(SRC / "porcelain_mug_texture.png") as im:
        size = im.size[0]
    mask = interior_uv_mask(size)
    print(f"interior texels: {mask.mean() * 100:.1f}%")
    for name, rgb in TINTS.items():
        make_variant(name, rgb, mask)
