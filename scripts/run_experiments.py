"""精选实验：生成代表性模型、预览与研究报告。

python scripts/run_experiments.py
产物：results/cases/*.obj + *.json，results/previews/*.png，
      results/contact_sheet_26x26.png，results/report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dimensional_typography import fonts, io as I  # noqa: E402
from dimensional_typography.lab_server import batch_contact_sheet  # noqa: E402
from dimensional_typography.preview import render_mesh_png, render_points_png  # noqa: E402
from dimensional_typography.service import build_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("AA_self_contour", {"text_a": "A", "text_b": "A", "geometry": "contour", "reduction": "pca", "target_dim": 3, "loop_res": 48, "resolution": 24}),
    ("AB_contour", {"text_a": "A", "text_b": "B", "geometry": "contour", "reduction": "pca", "target_dim": 3, "loop_res": 48, "resolution": 24}),
    ("OO_contour", {"text_a": "O", "text_b": "O", "geometry": "contour", "reduction": "pca", "target_dim": 3, "loop_res": 48, "resolution": 24}),
    ("XX_contour", {"text_a": "X", "text_b": "X", "geometry": "contour", "reduction": "pca", "target_dim": 3, "loop_res": 48, "resolution": 24}),
    ("AB_sumdiff", {"text_a": "A", "text_b": "B", "geometry": "contour", "reduction": "sumdiff", "target_dim": 3, "loop_res": 48, "resolution": 24}),
    ("AA_region_voxel", {"text_a": "A", "text_b": "A", "geometry": "region", "reduction": "pca", "target_dim": 3, "voxel_res": 48, "resolution": 24}),
    ("AB_hybrid", {"text_a": "A", "text_b": "B", "geometry": "hybrid", "reduction": "pca", "target_dim": 3, "loop_res": 48, "resolution": 24}),
    ("AB_random", {"text_a": "A", "text_b": "B", "geometry": "contour", "reduction": "random", "target_dim": 3, "seed": 7, "loop_res": 48, "resolution": 24}),
]


def main() -> None:
    font = fonts.default_font_path()
    cjk = next((f.path for f in fonts.get_fonts() if "Noto Sans CJK" in f.family and "Regular" in f.style), font)
    cases = list(CASES)
    cases.append(("RI_ri_contour", {"text_a": "日", "text_b": "日", "font": cjk, "geometry": "contour", "reduction": "pca", "target_dim": 3, "loop_res": 48, "resolution": 24}))
    out_dir = ROOT / "results" / "cases"
    prev_dir = ROOT / "results" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True); prev_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg in cases:
        full = {"font": font, "seed": 42, **cfg}
        r = build_experiment(full)
        verts = np.array(r["vertices"]); faces = np.array(r["faces"])
        obj = out_dir / f"{name}.obj"
        I.write_obj(str(obj), verts, faces, np.array(r["groups"]))
        (out_dir / f"{name}.json").write_text(json.dumps(
            {"config": full, "stats": r["stats"], "basis": r["basis"]},
            ensure_ascii=False, indent=2), encoding="utf-8")
        if verts.shape[1] == 3 and len(faces):
            (prev_dir / f"{name}.png").write_bytes(render_mesh_png(verts, faces, np.array(r["groups"])))
        else:
            (prev_dir / f"{name}.png").write_bytes(render_points_png(verts))
        s = r["stats"]
        rows.append((name, s["text_a"] + "×" + s["text_b"], s["geometry"], s["reduction"],
                     len(verts), len(faces), s.get("distance_correlation"),
                     s.get("degenerate_face_fraction"), s["elapsed_s"]))
        print(f"{name}: {len(verts)} verts, {len(faces)} faces, dc={s.get('distance_correlation')}", flush=True)
    sheet = batch_contact_sheet({"font": font, "resolution": 20, "seed": 42})
    import base64
    (ROOT / "results" / "contact_sheet_26x26.png").write_bytes(
        base64.b64decode(sheet["png"].split(",", 1)[1]))
    lines = ["# 实验记录（自动生成）", "",
             "| 案例 | 组合 | 几何 | 降维 | 顶点 | 面 | 距离相关 | 退化面占比 | 耗时(s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    lines += ["", "## 方法说明",
              "- 轮廓×轮廓：marching squares 提取所有环（外轮廓+孔洞+分量），等弧长重采样后作网格乘积；降维只移动顶点、面不变。两个闭环之积拓扑为环面。",
              "- 区域×区域：A×B 点云线性投影后体素化，marching cubes 取外壳；近似投影实体，不是 4D 边界的逐面投影。",
              "- 混合：A 轮廓 × B 像素邻接图的乘积复形。",
              "- PCA 与古典 MDS（欧氏）在乘积上等价：Cov(A×B) 为 block-diagonal（附缩放因子），特征向量只活在各自的 2D 平面内；tests/test_core.py 有数值验证。",
              "", "## 观察提示",
              "- 自乘（A×A）保持交换对称：两边特征值相同，几何呈现双重对称；与 A×B 相比更'规则'。",
              "- PCA 解释方差高的方向优先来自方差更大的字形平面；sumdiff 基则显式保留和/差结构。",
              "- 退化面占比升高时，投影发生了局部折叠（面被压扁），这是 2D 曲面嵌入 3D 的必然代价，不是 bug。",
              "- 26×26 联系表为区域点云采样 + PCA → 2D 密度；仅用于快速浏览，不保留轮廓拓扑。"]
    (ROOT / "results" / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/report.md")


if __name__ == "__main__":
    main()
