"""续跑：generalized.py 第 6 节后半（自乘链、2D 掩码、纤维积、着色、dual 轴角）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dimensional_typography import (attributes, contours, evaluate, fonts,
                                    fusion2d, io as IO, lift, metrics,
                                    product, raster, reduce as D, service,
                                    shapes)
from dimensional_typography.preview import render_mesh_colored_png
from render_views import render_contact  # noqa: E402

OUT = Path("results/generalized")
EV = Path("evidence/generalized")
OUT.mkdir(parents=True, exist_ok=True)
EV.mkdir(parents=True, exist_ok=True)
RES = json.loads((OUT / "metrics.json").read_text()) if (OUT / "metrics.json").exists() else {"cases": {}}
RES.setdefault("cases", {})
RES["cases"].setdefault("fusion2d", {})
RES["cases"].setdefault("fusion2d", {})

font = fonts.default_font_path()
ma = raster.render_mask("A", font, 24)
mb = raster.render_mask("B", font, 24)
mc = raster.render_mask("C", font, 24)

# ---- 6b. 自乘迭代 + 2D 掩码对比 ----
cur = fusion2d._square_fit(ma)
ma32 = fusion2d.resize_mask(ma, 32)
chain = []
for step in range(3):
    cur = fusion2d.fuse2d(cur, ma32, "factor", res=32)
    chain.append({"step": step, "fg": round(float(cur.mean()), 4),
                  "iou_with_A": round(
                      fusion2d.mask_iou(cur, ma32), 4)})
RES["cases"]["self_fusion_chain"] = chain
print("self-fusion chain:", chain)

mink = fusion2d.minkowski_sum_mask(ma, mb)
t2d = fusion2d.fuse2d(ma, mb, "factor", res=32)
RES["cases"]["fusion2d"]["minkowski_fg"] = round(float(mink.mean()), 4)
RES["cases"]["fusion2d"]["tensor2d_fg"] = round(float(t2d.mean()), 4)

direct = fusion2d.direct_nary_fuse([ma, mb, mc], "factor", res=48)
for nm, mk in [("fusion2d_AB_tensor", t2d),
               ("fusion2d_ABC_direct", direct),
               ("fusion2d_minkowski_AB", mink)]:
    Image.fromarray((mk.astype(np.uint8) * 255)).resize(
        (384, 384), Image.NEAREST).save(EV / f"{nm}.png")
    print(f"saved {nm}.png fg={mk.mean():.3f}")

# ---- 7. fiber ----
print("== AB fiber ==")
r = service.build_experiment({"text_a": "A", "text_b": "B", "font": font,
                              "resolution": 16, "geometry": "fiber",
                              "reduction": "tensor", "target_dim": 3,
                              "surface": "voxel", "voxel_res": 40})
verts, faces = np.array(r["vertices"]), np.array(r["faces"])
print(f"AB_fiber_voxel: {len(verts)} verts / {len(faces)} faces")
IO.write_obj(OUT / "AB_fiber_voxel.obj", verts, faces)
(OUT / "AB_fiber_voxel.json").write_text(json.dumps(
    {"config": {"text_a": "A", "text_b": "B", "geometry": "fiber",
                "reduction": "tensor", "surface": "voxel", "voxel_res": 40},
     "stats": r["stats"]}, indent=1, ensure_ascii=False))
render_contact(verts, faces, str(EV / "AB_fiber_voxel.png"),
               title="A x B fiber product — tensor lift -> voxel shell")
em = evaluate.emergence_stats(verts, faces, ma, mb, n_dirs=64, grid=32)
RES["cases"]["AB_fiber_voxel"] = {"stats": r["stats"], "emergence": em}
print("  emergence:", em)

# ---- 8. 着色 ----
print("== AB tensor colored ==")
r = service.build_experiment({"text_a": "A", "text_b": "B", "font": font,
                              "resolution": 24, "geometry": "contour",
                              "reduction": "tensor", "target_dim": 3,
                              "loop_res": 32, "surface": "points"})
verts3 = np.array(r["vertices"]); faces = np.array(r["faces"])
ga = service.build_glyph("A", font, 24); gb = service.build_glyph("B", font, 24)
mesh4 = product.contour_mesh(ga["loops"], gb["loops"], loop_res=32)
colors = attributes.contribution_colors(
    attributes.radial_attributes(mesh4.vertices))
for nm, rot in [("AB_tensor_colored_iso", (-0.5, 0.7, 0.0)),
                ("AB_tensor_colored_front", (0.0, 0.0, 0.0))]:
    (EV / f"{nm}.png").write_bytes(render_mesh_colored_png(
        verts3, faces, colors, size=512, rot=rot))
RES["cases"]["AB_tensor_colored"] = {
    "note": "色相编码两因子归一化半径（贡献编码，渲染属性）",
    "views": ["iso", "front"]}
print("  colored renders saved")

# ---- 9. dual 轴角对照 ----
print("== AB dual axis ==")
r = service.build_experiment({"text_a": "A", "text_b": "B", "font": font,
                              "geometry": "dual", "target_dim": 3,
                              "dual_res": 32, "dual_res3": 64})
ax = evaluate.dual_view_score_axis(np.array(r["vertices"]), np.array(r["faces"]),
                                   ma, mb, n_dirs=64, grid=32)
RES["cases"]["AB_dual_axis"] = {"config": {"geometry": "dual", "dual_res3": 64},
                                "metrics": ax}
print("  AB_dual_axis:", ax)

(OUT / "metrics.json").write_text(json.dumps(RES, indent=1, ensure_ascii=False))
print("done -> metrics.json updated")
