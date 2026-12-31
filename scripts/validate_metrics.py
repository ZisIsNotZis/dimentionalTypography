"""评价指标对照验证：正对照（拉伸交集）应双视角高分，
单字形拉伸只应一高一低，随机点应双低；同一嵌入换 surface
（拓扑 vs 体素外壳）分数应接近。"""
import json, numpy as np
from pathlib import Path
from dimensional_typography import fonts, raster as R, product as P, evaluate as E
from dimensional_typography.service import build_experiment

f = fonts.default_font_path()
ma, mb = R.render_mask("A", f, 24), R.render_mask("B", f, 24)
out = {}
inter = P.voxel_solid_mesh(ma, mb, "intersection")
out["intersection_positive_control"] = E.dual_view_score(
    inter.vertices, inter.faces, ma, mb, n_dirs=160, grid=48)
extr = P.voxel_solid_mesh(ma, None, "extrude")
out["extrude_negative_control"] = E.dual_view_score(
    extr.vertices, extr.faces, ma, mb, n_dirs=160, grid=48)
rng = np.random.default_rng(0)
pts = rng.uniform(-1, 1, size=(400, 3))
out["random_points_density"] = E.density_view_score(pts, ma, mb, n_dirs=160, grid=32)
cfg = {"text_a": "A", "text_b": "B", "font": f, "resolution": 16,
       "geometry": "contour", "reduction": "pca", "target_dim": 3, "loop_res": 16}
r1 = build_experiment({**cfg, "surface": "topology"})
r2 = build_experiment({**cfg, "surface": "voxel", "voxel_res": 32})
out["contour_pca_topology"] = E.dual_view_score(
    np.array(r1["vertices"]), np.array(r1["faces"]), ma, mb, n_dirs=160, grid=48)
out["contour_pca_voxel_shell"] = E.dual_view_score(
    np.array(r2["vertices"]), np.array(r2["faces"]), ma, mb, n_dirs=160, grid=48)
Path("evidence").mkdir(exist_ok=True)
Path("evidence/metrics_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2, ensure_ascii=False))
