"""统一构建服务：几何构造 × 降维 × surface 表达三轴独立组合。

管线：Glyph representation -> High-dimensional geometry -> Embedding
      -> Surface representation -> 结果（vertices/faces/groups/stats）。

surface 选项：
  * "topology"：降维前生成的原始拓扑曲面（contour/hybrid/edge 面不变）；
  * "voxel"：同一嵌入的点云体素化外壳（marching cubes），适用于任何
    几何/降维组合（含 t-SNE/Isomap 的 region）——不再提前 return；
  * "points"：仅点云，无面。
region 几何默认 3D 用 voxel、2D 用 points；其余默认 topology。
intersection/extrude 是直接生成的 3D 体素实体，不走降维。
"""
from __future__ import annotations

import base64
import io
import time

import numpy as np

from . import contours as C
from . import dual as DUAL
from . import fonts as F
from . import metrics as M
from . import product as P
from . import raster as R
from . import reduce as D
from .preview import density_png


def _b64(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def build_glyph(text: str, font_path: str, resolution: int) -> dict:
    mask = R.render_mask(text, font_path, resolution)
    pts = R.mask_points(mask)
    loops = C.extract_loops(mask)
    return {"text": text, "mask": mask, "points": pts, "loops": loops,
            "foreground": int(mask.sum()), "loop_count": len(loops),
            "loop_lengths": C.loop_lengths(loops),
            "preview": _b64(R.mask_png_bytes(mask))}


def _mesh_stats(mesh: P.Mesh4D, verts: np.ndarray) -> dict:
    out = {}
    faces = np.asarray(mesh.faces, int)
    if len(faces):
        from collections import Counter
        ec = Counter()
        for a, b, c in faces:
            for u, v in ((a, b), (b, c), (c, a)):
                ec[tuple(sorted((u, v)))] += 1
        out["boundary_edges"] = int(sum(1 for v in ec.values() if v == 1))
        out["nonmanifold_edges"] = int(sum(1 for v in ec.values() if v > 2))
        out["degenerate_face_fraction"] = round(
            M.degenerate_face_fraction(faces, verts), 4)
    return out


def _quality(points4d: np.ndarray, proj: np.ndarray) -> dict:
    out = {}
    if len(points4d) <= 20000:
        out["distance_correlation"] = round(M.distance_correlation(points4d, proj), 4)
        out["knn_overlap"] = round(M.knn_overlap(points4d, proj), 4)
    return out


def build_experiment(cfg: dict) -> dict:
    t0 = time.time()
    text_a = str(cfg.get("text_a", "A")) or "A"
    text_b = str(cfg.get("text_b", "B")) or "B"
    font_path = cfg.get("font") or F.default_font_path()
    if not font_path or not F.font_exists(font_path):
        raise ValueError(f"字体不可用：{font_path!r}")
    resolution = int(cfg.get("resolution", 24))
    geometry = str(cfg.get("geometry", "contour"))
    reduction = str(cfg.get("reduction", "pca"))
    target_dim = int(cfg.get("target_dim", 3))
    seed = int(cfg.get("seed", 42))
    loop_res = int(cfg.get("loop_res", 48))
    primary_only = bool(cfg.get("primary_only", False))
    max_points = int(cfg.get("max_points", 30000))
    voxel_res = int(cfg.get("voxel_res", 48))
    surface = str(cfg.get("surface", "") or "")
    connectivity = int(cfg.get("connectivity", 4))
    boundary_only = bool(cfg.get("boundary_only", False))

    # ---- 双挤出求交：直接 3D 构造（当前最优，见 dual.py）----
    if geometry == "dual":
        if target_dim != 3:
            raise ValueError("dual 是 3D 直接构造，target_dim 必须为 3")
        dual_res = int(cfg.get("dual_res", 48))
        mask_a = R.render_mask(text_a, font_path, dual_res)
        mask_b = R.render_mask(text_b, font_path, dual_res)
        if not mask_a.any() or not mask_b.any():
            raise ValueError("字形没有前景像素（检查字体是否覆盖该字符）")
        phi = float(cfg.get("dual_phi", 85.0))
        scale_b = tuple(float(x) for x in cfg.get("dual_scale_b", [0.85, 1.1]))
        offset_b = tuple(float(x) for x in cfg.get("dual_offset_b", [0.0, 0.0]))
        res3 = int(cfg.get("dual_res3", 96))
        smooth = float(cfg.get("dual_smooth", 0.7))
        verts, faces, views = DUAL.dual_intersect_mesh(
            mask_a, mask_b, phi_deg=phi, scale_b=scale_b, offset_b=offset_b,
            res3=res3, smooth=smooth)
        if len(faces) == 0:
            raise ValueError("dual 求交为空：请调整 φ / B 尺度 / 偏移")
        mesh = P.Mesh4D(verts, faces, np.zeros(len(verts), dtype=int),
                        kind="dual-intersect")
        stats = {
            "text_a": text_a, "text_b": text_b, "font": font_path,
            "resolution": dual_res, "geometry": geometry,
            "reduction": "—", "target_dim": 3, "surface": "marching_cubes",
            "glyph_a": {"foreground": int(mask_a.sum()),
                        "loops": len(C.extract_loops(mask_a))},
            "glyph_b": {"foreground": int(mask_b.sum()),
                        "loops": len(C.extract_loops(mask_b))},
            "fusion": {"phi_deg": phi, "scale_b": list(scale_b),
                       "offset_b": list(offset_b), "res3": res3,
                       "smooth": smooth},
            "best_view_A": [round(float(x), 4) for x in views["A"]],
            "best_view_B": [round(float(x), 4) for x in views["B"]],
            "note": ("双挤出求交：π_A=(x,y) 沿 z 看 A；π_B 共享 x 轴、"
                     "第二轴转 φ，沿其核方向看 B。SDF max + Marching Cubes。"),
        }
        return _finish(mesh, None, {"method": "dual-intersect",
                                    "note": "直接 3D 构造，不经降维"},
                       stats, t0, 1.0,
                       glyph_a={"preview": _b64(R.mask_png_bytes(mask_a))},
                       glyph_b={"preview": _b64(R.mask_png_bytes(mask_b))})

    ga = build_glyph(text_a, font_path, resolution)
    gb = build_glyph(text_b, font_path, resolution)
    if len(ga["points"]) == 0 or len(gb["points"]) == 0:
        raise ValueError("字形没有前景像素（检查字体是否覆盖该字符）")

    stats: dict = {
        "text_a": text_a, "text_b": text_b, "font": font_path,
        "resolution": resolution, "geometry": geometry,
        "reduction": reduction, "target_dim": target_dim,
        "glyph_a": {"foreground": ga["foreground"], "loops": ga["loop_count"],
                    "loop_lengths": [round(x, 3) for x in ga["loop_lengths"]]},
        "glyph_b": {"foreground": gb["foreground"], "loops": gb["loop_count"],
                    "loop_lengths": [round(x, 3) for x in gb["loop_lengths"]]},
    }

    # ---- 直接生成的 3D 体素实体（不走降维）----
    if geometry in ("intersection", "extrude"):
        if target_dim != 3:
            raise ValueError(f"{geometry} 是 3D 体素实体，target_dim 必须为 3")
        mesh = P.voxel_solid_mesh(
            ga["mask"], None if geometry == "extrude" else gb["mask"], geometry)
        stats["vertex_count_4d"] = 0
        stats["face_count_4d"] = 0
        stats["surface"] = "voxel_solid"
        stats["note"] = ("共享 x 轴拉伸交集的体素外壳（正对照）：y 方向看 A、"
                         "z 方向看 B。" if geometry == "intersection"
                         else "A 沿 z 拉伸的单字形实体（负对照）。")
        return _finish(mesh, mesh.vertices, {"method": geometry,
                                             "note": "直接体素构造，不经降维"},
                       stats, t0, 1.0, proj_points=mesh.vertices,
                       glyph_a=ga, glyph_b=gb)

    # ---- 4D 几何构造 ----
    if geometry == "contour":
        mesh = P.contour_mesh(ga["loops"], gb["loops"], loop_res, primary_only)
    elif geometry == "hybrid":
        if not ga["loops"]:
            raise ValueError("A 没有轮廓环")
        mesh = P.hybrid_mesh(ga["loops"][0], gb["mask"], loop_res)
    elif geometry == "edge":
        def _pixels(g: dict) -> tuple[np.ndarray, np.ndarray]:
            mask = g["mask"]
            if boundary_only:
                pad = np.pad(mask, 1)
                interior = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] \
                    & pad[1:-1, :-2] & pad[1:-1, 2:]
                mask = mask & ~interior
            return R.mask_points(mask), mask
        pa, ma = _pixels(ga); pb, mb = _pixels(gb)
        mesh = P.edge_mesh(pa, P.pixel_edges(ma, connectivity),
                           pb, P.pixel_edges(mb, connectivity))
    elif geometry in ("region", "points"):
        points4 = P.product_points(ga["points"], gb["points"], max_points, seed)
        mesh = P.Mesh4D(points4, np.empty((0, 3), dtype=int),
                        np.zeros(len(points4), dtype=int), kind="region-points")
    elif geometry == "fiber":
        # 近似 fiber product（对 x 坐标的纤维积）：|a_x - b_x| <= tol 的点对。
        # 这是受约束的乘积子集，不是全笛卡尔积；tol 由 cfg.fiber_tol 给定。
        tol = float(cfg.get("fiber_tol", 0.08))
        rng = np.random.default_rng(seed)
        def _sub(pts: np.ndarray, m: int) -> np.ndarray:
            return pts if len(pts) <= m else pts[rng.choice(len(pts), m, replace=False)]
        pa, pb = _sub(ga["points"], 220), _sub(gb["points"], 220)
        ok_pairs = np.abs(pa[:, None, 0] - pb[None, :, 0]) <= tol
        if ok_pairs.sum() < 50:  # 放宽容差以保证非空（显式记录）
            tol = 0.3
            ok_pairs = np.abs(pa[:, None, 0] - pb[None, :, 0]) <= tol
        ia, ib = np.nonzero(ok_pairs)
        points4 = np.column_stack([pa[ia], pb[ib]])
        stats["fiber_tol"] = tol
        mesh = P.Mesh4D(points4, np.empty((0, 3), dtype=int),
                        np.zeros(len(points4), dtype=int), kind="fiber-points")
    else:
        raise ValueError(f"未知几何模式 {geometry!r}")

    points4d = mesh.vertices
    stats["vertex_count_4d"] = int(len(points4d))
    stats["face_count_4d"] = int(len(mesh.faces))

    if not surface:
        surface = "voxel" if (geometry in ("region", "fiber")
                               and target_dim == 3) else (
            "points" if geometry == "points" else "topology")
    if surface not in ("topology", "voxel", "points"):
        raise ValueError(f"未知 surface {surface!r}")
    if surface == "voxel" and target_dim != 3:
        raise ValueError("voxel 外壳需要 target_dim=3")
    if surface == "topology" and len(mesh.faces) == 0:
        raise ValueError(f"{geometry} 无面，surface=topology 不适用；"
                         "请选 voxel（3D）或 points")

    # ---- 降维：线性基 / 顶点级变换 / 非线性嵌入 ----
    basis_info: dict = {}
    if reduction in ("pca", "mds", "sumdiff", "axes", "random", "rotate"):
        basis, info = D.make_basis(
            reduction, points=points4d, k=target_dim, seed=seed,
            axes_spec=str(cfg.get("axes_spec", "ax,ay,bx")),
            angles=cfg.get("angles") or None)
        proj = D.project(points4d, basis, info.get("center"))
        basis_info = {"method": reduction,
                      "basis": np.round(basis, 6).tolist(),
                      **{k: v for k, v in info.items() if k != "center"}}
    elif reduction == "tensor":
        from . import lift as L
        kind = str(cfg.get("tensor_kind", "factor"))
        cw = float(cfg.get("tensor_couple", 1.0))
        basis, center, vals, info = L.fit_lift_basis(
            points4d, target_dim, kind=kind, couple_weight=cw)
        proj = L.apply_lift_basis(points4d, basis, center, kind=kind,
                                  couple_weight=cw)
        basis_info = {"method": "tensor", "kind": kind, "couple_weight": cw,
                      "eigenvalues": [round(float(x), 6) for x in vals],
                      **{k: v for k, v in info.items() if k != "kind"
                         and k != "couple_weight"}}
        basis_info["note"] = ("特征提升 Φ=(coords, 因子间 a⊗b) 后 PCA；"
                              "注意：独立因子下交叉协方差为均值伪影，"
                              "提升的真实作用是二次特征基（非线性映射）。")
    elif reduction == "whiten":
        proj = D.whiten_pca_embed(points4d, target_dim)
        basis_info = {"method": "whiten",
                      "note": "逐坐标标准化后 PCA；边际白化使两平面方差相等"}
    elif reduction == "perspective":
        c = float(cfg.get("perspective_c", 2.0))
        proj = D.perspective_embed(points4d, c=c)
        proj = proj[:, :target_dim] if proj.shape[1] > target_dim else proj
        basis_info = {"method": "perspective", "c": c,
                      "note": "四维透视 x/(c-w)，w=by；非线性耦合"}
    elif reduction == "graph":
        proj = D.graph_geodesic_embed(points4d, mesh.faces, target_dim)
        basis_info = {"method": "graph",
                      "note": "面邻接图 BFS 测地距离 + Classical MDS"}
    elif reduction in ("smacof", "nonmetric"):
        cap = 3000
        if len(points4d) > cap:
            raise ValueError(
                f"{reduction} 需要 ≤{cap} 个顶点（当前 {len(points4d)}）；"
                "请降低 loop_res / 分辨率，或改用 PCA")
        if reduction == "smacof":
            proj = D.smacof_embed(
                points4d, target_dim, seed=seed,
                init=str(cfg.get("smacof_init", "random")),
                max_iter=int(cfg.get("max_iter", 300)),
                metric=str(cfg.get("smacof_metric", "euclidean")))
        else:
            proj = D.nonmetric_embed(points4d, target_dim, seed=seed,
                                     max_iter=int(cfg.get("max_iter", 300)))
        basis_info = {"method": reduction,
                      "note": "迭代式 MDS（SMACOF）：顶点级变换，面连接原样保留"}
    elif reduction == "tsne":
        cap = 2500
        if len(points4d) > cap:
            raise ValueError(
                f"tsne 需要 ≤{cap} 个顶点（当前 {len(points4d)}）；"
                "请降低 loop_res / 分辨率，或改用 PCA")
        proj = D.tsne_embed(points4d, target_dim,
                            float(cfg.get("perplexity", 30)), seed)
        basis_info = {"method": "tsne",
                      "note": "非线性嵌入：面连接由原始 4D 邻接继承，局部邻域可能被撕裂"}
    elif reduction == "isomap":
        cap = 6000
        if len(points4d) > cap:
            raise ValueError(
                f"isomap 需要 ≤{cap} 个顶点（当前 {len(points4d)}）；"
                "请降低 loop_res / 分辨率，或改用 PCA")
        proj = D.isomap_embed(points4d, target_dim,
                              int(cfg.get("n_neighbors", 10)), seed)
        basis_info = {"method": "isomap",
                      "note": "测地距离 + MDS；种子不影响 Isomap"}
    else:
        raise ValueError(f"未知降维方法 {reduction!r}")

    proj, scale = D.normalize_to_unit(proj)
    stats.update(_quality(points4d, proj))

    # ---- surface 表达（与降维正交：同一嵌入可换 surface）----
    if surface == "voxel":
        try:
            verts, faces = P.voxel_shell(proj, res=voxel_res)
        except ValueError as exc:
            raise ValueError(f"voxel 外壳构造失败：{exc}") from exc
        # 外壳顶点已在原投影坐标系（比例保持）；整体等比缩放供前端显示
        verts, vscale = D.normalize_to_unit(verts)
        shell = P.Mesh4D(verts, faces, np.zeros(len(verts), dtype=int),
                         kind="region-voxel")
        stats["surface"] = "voxel"
        stats["voxel_res"] = voxel_res
        stats["note"] = ("同一嵌入的点云体素化外壳（marching cubes，"
                         "等向采样 + 逆映射回原坐标系，长宽高比例保持）。")
        return _finish(shell, None, basis_info, stats, t0, scale * vscale,
                       proj_points=proj, glyph_a=ga, glyph_b=gb)
    if surface == "points":
        stats["surface"] = "points"
        stats["note"] = "点云表达：无面。"
        # 语义一致性：points 表达不得携带原始拓扑面
        return _finish(P.Mesh4D(proj, np.empty((0, 3), dtype=int),
                                np.zeros(len(proj), dtype=int),
                                kind="points"),
                       None, basis_info, stats, t0, scale,
                       proj_points=proj, glyph_a=ga, glyph_b=gb)
    stats["surface"] = "topology"
    return _finish(mesh, proj, basis_info, stats, t0, scale,
                   proj_points=proj, glyph_a=ga, glyph_b=gb)


def _finish(mesh: P.Mesh4D, proj: np.ndarray | None, basis_info: dict,
            stats: dict, t0: float, scale: float,
            proj_points: np.ndarray | None = None,
            glyph_a: dict | None = None, glyph_b: dict | None = None,
            ) -> dict:
    if proj is None:  # voxel shell 路径：mesh 已是 3D
        verts, faces = mesh.vertices, mesh.faces
    else:
        verts, faces = proj, mesh.faces
    stats["scale"] = round(float(scale), 4)
    stats["elapsed_s"] = round(time.time() - t0, 3)
    stats.update(_mesh_stats(mesh, np.asarray(verts, float)))
    density = None
    if proj_points is not None and proj_points.shape[1] == 2 and len(proj_points) > 0:
        sample = proj_points[::max(1, len(proj_points) // 20000)]
        density = _b64(density_png(sample))
    return {
        "vertices": np.round(np.asarray(verts, float), 5).tolist(),
        "faces": np.asarray(faces, int).tolist(),
        "groups": np.asarray(mesh.groups, int).tolist(),
        "basis": basis_info,
        "stats": stats,
        "density_png": density,
        "glyph_a": {"text": stats["text_a"],
                    "preview": glyph_a["preview"] if glyph_a else ""},
        "glyph_b": {"text": stats["text_b"],
                    "preview": glyph_b["preview"] if glyph_b else ""},
    }

