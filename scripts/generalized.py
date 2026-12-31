"""泛化几何融合实验：张量提升、N 元、递归、属性、CJK、合成形状。

运行：python3 scripts/generalized.py
产物：results/generalized/（OBJ + JSON + metrics.json）
      evidence/generalized/（多视角渲染 + 着色 + 掩码对比）
"""
from __future__ import annotations

import io
import json
import sys
import time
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
RESULTS: dict = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "cases": {}}


def save_model(name: str, verts, faces, stats: dict) -> None:
    verts = np.asarray(verts, float); faces = np.asarray(faces, int)
    IO.write_obj(OUT / f"{name}.obj", verts, faces)
    (OUT / f"{name}.json").write_text(json.dumps(
        {"name": name, "stats": stats}, indent=1, ensure_ascii=False))


def score(name: str, verts, faces, ma, mb) -> dict:
    em = evaluate.emergence_stats(verts, faces, ma, mb, n_dirs=64, grid=32)
    ax = evaluate.dual_view_score_axis(verts, faces, ma, mb, n_dirs=64, grid=32)
    merged = {"emergence": em, "axis": ax}
    RESULTS["cases"][name]["metrics"] = merged
    print(f"  {name}: best_A={em.get('best_A')} best_B={em.get('best_B')} "
          f"dual_pair_axis={ax.get('dual_pair_axis')} "
          f"novelty={em.get('novelty')} retention "
          f"A={em.get('retention_A')} B={em.get('retention_B')}")
    return merged


def service_case(name: str, cfg: dict, score_masks=None, render: bool = True):
    t0 = time.time()
    r = service.build_experiment(cfg)
    verts, faces = np.array(r["vertices"]), np.array(r["faces"])
    entry = {"config": cfg, "stats": r["stats"],
             "verts": len(verts), "faces": len(faces),
             "elapsed_s": round(time.time() - t0, 2)}
    RESULTS["cases"][name] = entry
    print(f"{name}: {len(verts)} verts / {len(faces)} faces "
          f"({entry['elapsed_s']}s)")
    save_model(name, verts, faces, {**r["stats"], "config": cfg})
    if render and len(faces):
        render_contact(verts, faces, str(EV / f"{name}.png"),
                       title=f"{name} — {cfg.get('geometry')} / {cfg.get('reduction')}")
    if score_masks is not None:
        score(name, verts, faces, *score_masks)
    return r


def main():
    font = fonts.default_font_path()
    ma = raster.render_mask("A", font, 24)
    mb = raster.render_mask("B", font, 24)
    mo = raster.render_mask("O", font, 24)

    # ---- 1. 核心对比：张量提升 vs 线性 PCA vs SMACOF（A × B）----
    print("== AB tensor ==")
    service_case("AB_tensor", {"text_a": "A", "text_b": "B", "font": font,
                               "resolution": 24, "geometry": "contour",
                               "reduction": "tensor", "target_dim": 3,
                               "loop_res": 32}, score_masks=(ma, mb))
    print("== AB pca ==")
    service_case("AB_pca", {"text_a": "A", "text_b": "B", "font": font,
                            "resolution": 24, "geometry": "contour",
                            "reduction": "pca", "target_dim": 3,
                            "loop_res": 32}, score_masks=(ma, mb))
    print("== AB edge smacof ==")
    service_case("AB_edge_smacof", {"text_a": "A", "text_b": "B", "font": font,
                                    "resolution": 12, "geometry": "edge",
                                    "reduction": "smacof", "target_dim": 3,
                                    "max_iter": 300}, score_masks=(ma, mb))

    # ---- 2. 自乘：O × O 张量提升 ----
    print("== OO tensor ==")
    service_case("OO_tensor", {"text_a": "O", "text_b": "O", "font": font,
                               "resolution": 24, "geometry": "contour",
                               "reduction": "tensor", "target_dim": 3,
                               "loop_res": 32}, score_masks=(mo, mo))

    # ---- 3. CJK 输入：中 × 文（张量提升）+ dual 对照 ----
    cjk = raster.choose_font_for("中")
    print(f"== CJK font: {cjk} ==")
    mz = raster.render_mask("中", cjk, 24)
    mw = raster.render_mask("文", cjk, 24)
    service_case("CJK_tensor", {"text_a": "中", "text_b": "文", "font": cjk,
                                "resolution": 24, "geometry": "contour",
                                "reduction": "tensor", "target_dim": 3,
                                "loop_res": 32}, score_masks=(mz, mw))
    service_case("CJK_dual", {"text_a": "中", "text_b": "文", "font": cjk,
                              "geometry": "dual", "target_dim": 3,
                              "dual_res": 32, "dual_res3": 64},
                 score_masks=(mz, mw))

    # ---- 4. 合成几何输入：圆盘 × 环、圆盘 × 圆盘（张量提升）----
    for sname, (sa, sb) in {
        "disk_annulus": (shapes.shape_mask("disk", 32, radius=0.8),
                         shapes.shape_mask("annulus", 32)),
        "disk_disk": (shapes.shape_mask("disk", 32, radius=0.8),
                      shapes.shape_mask("disk", 32, radius=0.8)),
    }.items():
        la, lb = contours.extract_loops(sa), contours.extract_loops(sb)
        mesh = product.contour_mesh(la, lb, loop_res=32)
        emb, info = lift.lift_embed(mesh.vertices, 3, kind="factor")
        emb, scale = D.normalize_to_unit(emb)
        RESULTS["cases"][f"{sname}_tensor"] = {
            "shapes": [sa.shape, sb.shape], "lift": info,
            "verts": len(emb), "faces": len(mesh.faces)}
        print(f"{sname}_tensor: {len(emb)} verts / {len(mesh.faces)} faces")
        save_model(f"{sname}_tensor", emb, mesh.faces,
                   {"shapes": sname, "lift": info, "scale": scale})
        render_contact(emb, mesh.faces, str(EV / f"{sname}_tensor.png"),
                       title=f"{sname} — tensor lift")
        score(f"{sname}_tensor", emb, mesh.faces, sa, sb)

    # ---- 5. 直接 N 元融合 A × B × C（6D 提升 -> 3D 体素外壳）----
    print("== ABC nary ==")
    mc = raster.render_mask("C", font, 24)
    point_sets = [raster.mask_points(m) for m in (ma, mb, mc)]
    prod6 = lift.nary_product_points(point_sets, cap=12000, seed=42)
    emb6, info6 = lift.lift_embed(prod6, 3, kind="factor", n_factors=3)
    emb6, _ = D.normalize_to_unit(emb6)
    verts, faces = product.voxel_shell(emb6, res=48)
    RESULTS["cases"]["ABC_nary_voxel"] = {
        "product_points": len(prod6), "lift": info6, "verts": len(verts),
        "faces": len(faces),
        "distance_correlation": round(
            metrics.distance_correlation(prod6[::max(1, len(prod6) // 2000)], emb6[::max(1, len(prod6) // 2000)]), 4)}
    print(f"ABC_nary_voxel: {len(verts)} verts / {len(faces)} faces")
    save_model("ABC_nary_voxel", verts, faces, RESULTS["cases"]["ABC_nary_voxel"])
    render_contact(verts, faces, str(EV / "ABC_nary_voxel.png"),
                   title="A x B x C direct nary — tensor lift -> voxel shell")

    # ---- 6. 2D 融合：直接 vs 递归（结合性）+ 自乘迭代 ----
    print("== 2D fusion associativity ==")
    gap = fusion2d.associativity_gap([ma, mb, mc], "factor", res=32)
    direct = fusion2d.direct_nary_fuse([ma, mb, mc], "factor", res=32)
    RESULTS["cases"]["fusion2d"] = {
        "associativity_gap": gap,
        "direct_fg": float(direct.mean()),
    }
    # Minkowski 和尺寸与融合掩码不同，IoU 不可直接比；改记前景占比对比
    mink = fusion2d.minkowski_sum_mask(ma, mb)
    RESULTS["cases"]["fusion2d"]["minkowski_fg"] = float(mink.mean())
    RESULTS["cases"]["fusion2d"]["tensor2d_fg"] = float(
        fusion2d.fuse2d(ma, mb, "factor", res=32).mean())
    print("  associativity:", gap)
    # 自乘迭代：A ⋆ A ⋆ A ⋆ A（左结合链；先把 A 升到融合分辨率）
    cur = fusion2d._square_fit(ma)
    chain = []
    for step in range(3):
        cur = fusion2d.fuse2d(cur, fusion2d._square_fit(ma), "factor", res=32)
        chain.append({"step": step, "fg": round(float(cur.mean()), 4),
                      "iou_with_A": round(
                          fusion2d.mask_iou(cur, fusion2d._square_fit(ma)), 4)})
    RESULTS["cases"]["self_fusion_chain"] = chain
    print("  self-fusion chain:", chain)
    for nm, mk in [("fusion2d_AB_tensor", fusion2d.fuse2d(ma, mb, "factor", res=48)),
                   ("fusion2d_ABC_direct", fusion2d.direct_nary_fuse([ma, mb, mc], "factor", res=48)),
                   ("fusion2d_minkowski_AB", mink)]:
        Image.fromarray((mk.astype(np.uint8) * 255)).resize(
            (384, 384), Image.NEAREST).save(EV / f"{nm}.png")
        print(f"  saved {nm}.png fg={mk.mean():.3f}")

    # ---- 7. Fiber product（x 坐标纤维积）+ 张量提升 + 体素外壳 ----
    print("== AB fiber ==")
    service_case("AB_fiber_voxel", {"text_a": "A", "text_b": "B", "font": font,
                                    "resolution": 16, "geometry": "fiber",
                                    "reduction": "tensor", "target_dim": 3,
                                    "surface": "voxel", "voxel_res": 40},
                 score_masks=(ma, mb))

    # ---- 8. 属性着色：A × B 张量提升的贡献编码 ----
    print("== AB tensor colored ==")
    r = service.build_experiment({"text_a": "A", "text_b": "B", "font": font,
                                  "resolution": 24, "geometry": "contour",
                                  "reduction": "tensor", "target_dim": 3,
                                  "loop_res": 32, "surface": "points"})
    verts3 = np.array(r["vertices"]); faces = np.array(r["faces"])
    # 需要 4D 顶点：surface=points 时 vertices 即投影；重建 4D 顶点取属性
    ga = service.build_glyph("A", font, 24); gb = service.build_glyph("B", font, 24)
    mesh4 = product.contour_mesh(ga["loops"], gb["loops"], loop_res=32)
    colors = attributes.contribution_colors(
        attributes.radial_attributes(mesh4.vertices))
    for nm, rot in [("AB_tensor_colored_iso", (-0.5, 0.7, 0.0)),
                    ("AB_tensor_colored_front", (0.0, 0.0, 0.0))]:
        (EV / f"{nm}.png").write_bytes(render_mesh_colored_png(
            verts3, faces, colors, size=512, rot=rot))
    RESULTS["cases"]["AB_tensor_colored"] = {
        "note": "色相编码两因子归一化半径（贡献编码，渲染属性）",
        "views": ["iso", "front"]}
    print("  colored renders saved")

    # ---- 9. dual 对照（A × B，轴角指标）----
    print("== AB dual (axis metric) ==")
    r = service.build_experiment({"text_a": "A", "text_b": "B", "font": font,
                                  "geometry": "dual", "target_dim": 3,
                                  "dual_res": 32, "dual_res3": 64})
    RESULTS["cases"]["AB_dual_axis"] = {
        "config": {"geometry": "dual", "dual_res3": 64},
        "metrics": evaluate.dual_view_score_axis(
            np.array(r["vertices"]), np.array(r["faces"]), ma, mb,
            n_dirs=64, grid=32)}
    print("  AB_dual_axis:", RESULTS["cases"]["AB_dual_axis"]["metrics"])

    (OUT / "metrics.json").write_text(json.dumps(RESULTS, indent=1,
                                                 ensure_ascii=False))
    print(f"done -> {OUT}/metrics.json")


if __name__ == "__main__":
    main()
