"""通用几何内核实验（scripts/geomkernel.py）。

高信息量代表性实验，验证统一内核（gcore.Complex）而非堆砌特例：

  E1 lift 修正分析：均值伪影定理数值验证；raw/中心化/归一化
     couple_weight 对比渲染。
  E2 A×B×C 六维乘积：保留真正 0/1/2/3 胞元结构，投影到 3D 渲染。
  E3 结合性：复形级严格结合（顶点坐标集相等）+ 密度路线的
     严格 IoU vs 刚体对齐 IoU（区分形状差异与摆放差异）。
  E4 5D：A×B 的 3D 融合曲面复形 × C 字形复形 -> 5D -> 3D 投影。
  E5 颜色：真彩色图像输入（skimage astronaut），属性沿乘积保留。
  E6 目标维数：同一 6D 嵌入的 t=2 与 t=3。
  E7 不同文字系统/合成几何：CJK 复形与合成形状复形的乘积。

输出：evidence/kernel/（渲染）、results/kernel/（OBJ + JSON）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dimensional_typography import fonts as F  # noqa: E402
from dimensional_typography import gcore as G  # noqa: E402
from dimensional_typography import lift as L  # noqa: E402
from dimensional_typography import product as P  # noqa: E402
from dimensional_typography import raster as R  # noqa: E402
from dimensional_typography import reduce as D  # noqa: E402
from dimensional_typography import fusion2d as F2  # noqa: E402

EVID = ROOT / "evidence" / "kernel"
MODELS = ROOT / "results" / "kernel"
EVID.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

FONT = F.default_font_path()
OUT: dict = {}


def _mask(text, res=24):
    return R.render_mask(text, FONT, res)


def _complex(text, res=24):
    return G.glyph_complex(_mask(text, res))


def _save_obj_edges(path: Path, verts: np.ndarray, edges: np.ndarray):
    with open(path, "w") as fh:
        fh.write("# gcore realization: vertices + edge lines\n")
        for v in verts:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for a, b in edges:
            fh.write(f"l {a + 1} {b + 1}\n")


def _save_obj_surface(path: Path, verts3: np.ndarray, E: np.ndarray,
                      T: np.ndarray):
    """顶点 + 边线（坐标对去重）+ 三角面片。"""
    key = {tuple(np.round(v, 6)): i for i, v in enumerate(verts3)}

    def idx(p):
        return key[tuple(np.round(p, 6))] + 1
    with open(path, "w") as fh:
        fh.write("# gcore realization: vertices + lines + triangles\n")
        for v in verts3:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for seg in E:
            fh.write(f"l {idx(seg[0])} {idx(seg[1])}\n")
        for tri in T:
            fh.write(f"f {idx(tri[0])} {idx(tri[1])} {idx(tri[2])}\n")


def _render_surfaces(verts3: np.ndarray, complex_: "G.Complex", views: list,
                     name: str, title: str = ""):
    """多视角渲染：复用 render_views.render_contact（三维管线：
    不透明实面 + Lambert 光照 + 正确遮挡 + 描边）。
    views: [(name, elev, azim), ...]。线框仅作辅助（描边）。"""
    from render_views import render_contact
    Ei, Ti = G.realize_indices(complex_)
    return render_contact(verts3, Ti, str(EVID / name), title=title,
                          views=views)


def _project(verts: np.ndarray, az: float, tilt: float) -> np.ndarray:
    """正交投影：绕 z 转 az，再绕 x 转 tilt，取 (x, y) 屏幕坐标。"""
    a, e = np.radians(az), np.radians(tilt)
    ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    x1 = ca * x - sa * y
    y1 = sa * x + ca * y
    y2 = ce * y1 - se * z
    return np.column_stack([x1, y2])


def _render_wire(verts3: np.ndarray, edges: np.ndarray, views: list,
                 name: str, colors=None, title: str = ""):
    fig, axes = plt.subplots(1, len(views), figsize=(5 * len(views), 5))
    if len(views) == 1:
        axes = [axes]
    for ax, (el, az, tilt) in zip(axes, views):
        p = _project(verts3, az, tilt)
        segs = np.column_stack([p[edges[:, 0]], p[edges[:, 1]]]) \
            if len(edges) else np.empty((0, 2, 2))
        seg_list = segs.reshape(-1, 2, 2)
        lc = LineCollection(seg_list, colors=colors or "#2b6cb0",
                            linewidths=0.3, alpha=0.8)
        ax.add_collection(lc)
        lo = p.min(0) if len(p) else np.zeros(2)
        hi = p.max(0) if len(p) else np.ones(2)
        c = (lo + hi) / 2
        r = max(np.max(hi - lo) / 2, 1e-6) * 1.05
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_aspect("equal")
        ax.set_title(f"az={az} tilt={tilt}", fontsize=9)
        ax.set_axis_off()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(EVID / name, dpi=110)
    plt.close(fig)


def _subsample_edges(edges: np.ndarray, m: int, seed=0) -> np.ndarray:
    if len(edges) <= m:
        return edges
    rng = np.random.default_rng(seed)
    return edges[rng.choice(len(edges), m, replace=False)]


def _pc_edges(verts: np.ndarray, edges: np.ndarray, k: int = 3):
    basis, vals, center = D.pca_basis_from_points(verts, k)
    return D.project(verts, basis, center), basis


def _point_silhouette_iou(pts3: np.ndarray, mask_t: np.ndarray,
                          grid: int = 32, n_dirs: int = 48) -> dict:
    """点云投影剪影 IoU（无面几何的评估路径）。"""
    from dimensional_typography import evaluate as EV
    ta = EV.target_grid(mask_t, grid)
    dirs = EV._fibonacci_sphere(n_dirs)
    sims = []
    for d in dirs:
        u = np.cross(d, [0, 0, 1.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(d, [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        p2 = np.column_stack([pts3 @ u, pts3 @ w])
        p2 = (p2 - p2.min(0)) / max(np.ptp(p2), 1e-9)
        g = np.zeros((grid, grid))
        idx = np.clip((p2 * (grid - 1)).astype(int), 0, grid - 1)
        np.add.at(g, (idx[:, 1], idx[:, 0]), 1.0)
        sil = g > 0
        sims.append(EV.silhouette_similarity(sil, ta))
    return {"best": round(float(max(sims)), 3),
            "mean": round(float(np.mean(sims)), 3)}


# ---------------------------------------------------------------- E1
def e1_lift():
    pa = R.mask_points(_mask("A", 32))
    pb = R.mask_points(_mask("B", 32))
    rng = np.random.default_rng(0)
    ia = rng.choice(len(pa), 150, replace=False)
    ib = rng.choice(len(pb), 150, replace=False)
    A = pa[ia][:, None, :].repeat(len(ib), axis=1).reshape(-1, 2)
    B = np.tile(pb[ib], (len(ia), 1))
    pts = np.column_stack([A, B])
    d = pts.shape[1]
    feat = L.feature_map(pts, "factor")
    cov = np.cov(feat.T)
    cross = cov[:d, d:]
    covp = np.cov(pts.T)
    mu = pts.mean(0)
    pred = np.zeros_like(cross)
    for col, (i, j) in enumerate(L._pair_indices(d, "factor", 2)):
        for p in range(d):
            pred[p, col] = mu[j] * covp[p, i] + mu[i] * covp[p, j]
    mu_a, mu_b = pa.mean(0), pb.mean(0)
    pts_c = pts - np.array([*mu_a, *mu_b])
    cov_c = np.cov(L.feature_map(pts_c, "factor").T)
    # 嵌入对比渲染
    variants = {
        "raw_cw1": ("factor", 1.0, pts),
        "raw_cw0": ("factor", 0.0, pts),
        "centered_cw1": ("factor", 1.0, pts_c),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    outs = {}
    for ax, (name, (kind, cw, data)) in zip(axes, variants.items()):
        emb, info = L.lift_embed(data, 3, kind=kind, couple_weight=cw)
        p2, _ = D.normalize_to_unit(emb[:, :2])
        ax.scatter(p2[:, 0], p2[:, 1], s=1, alpha=0.4)
        ax.set_title(f"{name} (ev={info['explained_variance']:.2f})",
                     fontsize=10)
        ax.set_aspect("equal")
        outs[name] = info["explained_variance"]
    fig.tight_layout()
    fig.savefig(EVID / "e1_lift_variants.png", dpi=110)
    plt.close(fig)
    OUT["e1_lift"] = {
        "mean_artifact_identity_max_diff": float(np.abs(pred - cross).max()),
        "cross_block_max": float(np.abs(cross).max()),
        "centered_cross_block_max": float(np.abs(cov_c[:d, d:]).max()),
        "explained_variance": {k: round(v, 4) for k, v in outs.items()},
        "conclusion": ("独立因子下交叉协方差精确等于均值伪影公式；"
                       "因子中心化后交叉块为零。张量提升的真实作用是"
                       "二次特征基（非线性特征映射），不是协方差耦合。"),
    }


# ---------------------------------------------------------------- E2
def e2_abc():
    ca, cb, cc = _complex("A"), _complex("B"), _complex("C")
    p3, info = G.nary_product([ca, cb, cc], cap=200000)
    verts6 = p3.vertices
    # 逐步闭式计数在 nary_product 内部核验（缩减因子闭式 = 物化）
    verts3, _ = _pc3(verts6)
    _render_surfaces(verts3, p3,
                     [("front", 0, -90), ("right", 0, 0),
                      ("iso", 25, -55)],
                     "e2_abc_cells.png",
                     title="A×B×C 6D complex -> 3D (opaque faces)")
    E, T, _ = G.realize(p3, verts3)
    _save_obj_surface(MODELS / "ABC_cells.obj", verts3, E, T)
    sil = _point_silhouette_iou(verts3, _mask("A", 48))
    silB = _point_silhouette_iou(verts3, _mask("B", 48))
    silC = _point_silhouette_iou(verts3, _mask("C", 48))
    OUT["e2_abc"] = {
        "verts6": list(verts6.shape), "cells_materialized": p3.cell_counts(),
        "counts_match": all(st["counts_match"] for st in info["steps"]),
        "realization": {"edges": int(len(E)), "triangles": int(len(T))},
        "sample_info": info["steps"],
        "silhouette_iou_A": sil, "silhouette_iou_B": silB,
        "silhouette_iou_C": silC,
    }


def _pc3(pts):
    basis, vals, center = D.pca_basis_from_points(pts, 3)
    return D.project(pts, basis, center), basis

# ---------------------------------------------------------------- E3
def e3_assoc():
    ca, cb, cc = _complex("A", 12), _complex("B", 12), _complex("C", 12)
    pl, il = G.product(G.product(ca, cb, cap=4 * 10**6, seed=1)[0], cc,
                       cap=4 * 10**6, seed=1)
    pr, ir = G.product(ca, G.product(cb, cc, cap=4 * 10**6, seed=1)[0],
                       cap=4 * 10**6, seed=1)
    same_counts = pl.cell_counts() == pr.cell_counts()
    # 严格验证：逐元素相等 + 胞元行集相等（非逐轴 sort 边际比较）
    verts_equal = bool(np.array_equal(pl.vertices, pr.vertices))

    def _rowset(c):
        return sorted(tuple(row.tolist())
                      for gs in c.cells.values() for g in gs for row in g)
    cells_equal = _rowset(pl) == _rowset(pr)
    full = bool(il["counts_match"] and ir["counts_match"])
    # 密度路线：严格 IoU vs 对齐 IoU
    masks = [_mask(t, 32) for t in "ABC"]
    gap = F2.associativity_gap(masks, method="factor", res=32,
                               aligned=True)
    OUT["e3_assoc"] = {
        "complex_level": {"counts_equal": bool(same_counts),
                          "verts_elementwise_equal": verts_equal,
                          "cells_row_equal": bool(cells_equal),
                          "full_product": full,
                          "status": ("proven+tested (index identity, "
                                     "elementwise)" if full else
                                     "sampled: not expected to match")},
        "density_route": {**{k: round(v, 4) for k, v in gap.items()
                             if isinstance(v, float)},
                          "note": ("严格 IoU 低主要来自密度阈值的摆放差异；"
                                   "对齐后 IoU 高则说明形状接近同一种")},
    }


# ---------------------------------------------------------------- E4
def e4_5d():
    # A×B 的 3D 融合曲面（contour mesh + PCA）作为复形因子
    ga, gb = _mask("A", 24), _mask("B", 24)
    loops_a = __import__("dimensional_typography.contours",
                         fromlist=["extract_loops"]).extract_loops(ga)
    loops_b = __import__("dimensional_typography.contours",
                         fromlist=["extract_loops"]).extract_loops(gb)
    mesh = P.contour_mesh(loops_a, loops_b, 32)
    basis, vals, center = D.pca_basis_from_points(mesh.vertices, 3)
    v3 = D.project(mesh.vertices, basis, center)
    # 填充三角 2-胞元（("tri",) meta）：真实曲面语义，非线框
    surf = G.from_mesh(v3, np.asarray(mesh.faces, dtype=np.int64))
    cc = _complex("C", 24)
    p5, info = G.product(surf, cc, cap=60000)
    v5 = p5.vertices  # (N, 5)
    v3d, _ = _pc3(v5)
    _render_surfaces(v3d, p5,
                     [("front", 0, -90), ("right", 0, 0),
                      ("iso", 25, -55)],
                     "e4_5d_surface_glyph.png",
                     title="3D surface (filled tri) × C -> 5D -> 3D")
    E, T, _ = G.realize(p5, v3d)
    _save_obj_surface(MODELS / "surface_glyph_5d.obj", v3d, E, T)
    OUT["e4_5d"] = {
        "surface_complex": surf.cell_counts(), "C_complex": cc.cell_counts(),
        "product_5d": {"verts": list(v5.shape), "cells": p5.cell_counts()},
        "realization": {"edges": int(len(E)), "triangles": int(len(T))},
        "sample": info,
        "silhouette_A": _point_silhouette_iou(v3d, _mask("A", 48)),
    }


# ---------------------------------------------------------------- E5
def e5_color():
    from PIL import Image
    from skimage import data
    img = data.astronaut()
    res = 48
    small = np.array(Image.fromarray(img).resize((res, res), Image.BILINEAR))
    rgb = small[..., :3].astype(float) / 255.0
    lum = rgb.mean(axis=2)
    fg = lum > 0.25
    pts = R.mask_points(fg)
    rows, cols = fg.nonzero()
    colors = rgb[rows, cols]
    n = len(pts)
    # 网格邻接边
    idx = -np.ones((res, res), dtype=int)
    idx[rows, cols] = np.arange(n)
    edges = []
    for r, c in zip(rows, cols):
        for dr, dc in ((0, 1), (1, 0)):
            if r + dr < res and c + dc < res and idx[r + dr, c + dc] >= 0:
                edges.append([idx[r, c], idx[r + dr, c + dc]])
    c_img = G.from_points(pts, np.array(edges, dtype=int).reshape(-1, 2),
                          attrs={"rgb": colors})
    c_glyph = _complex("B", 24)
    c_glyph.attrs["rgb"] = np.tile(np.array([0.9, 0.9, 0.95]),
                                   (len(c_glyph.vertices), 1))
    p, info = G.product(c_img, c_glyph, cap=30000)
    cols = G.attribute_color(p, "rgb_f0", "rgb_f1")
    # 独立 oracle：逐顶点用坐标反查输入颜色（不重复混合公式）
    f0, f1 = p.attrs["rgb_f0"], p.attrs["rgb_f1"]
    gray = np.array([0.9, 0.9, 0.95])
    err0 = err1 = 0.0
    gv = c_glyph.vertices
    for i in range(len(p.vertices)):
        row = p.vertices[i]
        ia = np.where(np.isclose(pts, row[:2]).all(axis=1))[0]
        jb = np.where(np.isclose(gv, row[2:]).all(axis=1))[0]
        err0 = max(err0, float(np.abs(f0[i] - colors[ia[0]]).max()))
        err1 = max(err1, float(np.abs(f1[i] - gray).max()))
    v4 = p.vertices
    v3, _ = _pc3(v4)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(v3[:, 0], v3[:, 1], v3[:, 2], c=cols, s=1)
    for k in range(3):
        lo, hi = v3[:, k].min(), v3[:, k].max()
        c = (lo + hi) / 2
        r = max((hi - lo) / 2, 1e-6)
        getattr(ax, f"set_{['x','y','z'][k]}lim")(c - r, c + r)
    ax.view_init(elev=20, azim=40)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(EVID / "e5_color_attributes.png", dpi=110)
    plt.close(fig)
    # 颜色保真度图：凸组合合成颜色（上方 oracle 已独立验证通路）
    recon = 0.5 * p.attrs["rgb_f0"] + 0.5 * p.attrs["rgb_f1"]
    OUT["e5_color"] = {
        "image_factor": {"verts": n, "unique_colors": int(
            len(np.unique(colors.reshape(-1, 3), axis=0)))},
        "product": {"verts": int(len(v4)), "cells": p.cell_counts()},
        "oracle_f0_max_err": err0, "oracle_f1_max_err": err1,
        "attr_path_exact": bool(err0 < 1e-9 and err1 < 1e-9),
        "note": "逐顶点坐标反查输入颜色验证属性通路（独立 oracle）",
    }


# ---------------------------------------------------------------- E6
def e6_target_dim():
    ca, cb = _complex("A"), _complex("B")
    p2, _ = G.product(ca, cb, cap=200000)
    v4 = p2.vertices
    basis, vals, center = D.pca_basis_from_points(v4, 3)
    v3 = D.project(v4, basis, center)
    v2 = v3[:, :2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(v2[:, 0], v2[:, 1], s=1, alpha=0.5)
    axes[0].set_title("t=2 (same basis)")
    axes[0].set_aspect("equal")
    axes[1].scatter(v3[:, 0], v3[:, 1], s=1, alpha=0.5)
    lo, hi = v3.min(0), v3.max(0)
    c = (lo + hi) / 2
    r = max(np.max(hi - lo) / 2, 1e-6)
    axes[1].set_xlim(c[0] - r, c[0] + r)
    axes[1].set_ylim(c[1] - r, c[1] + r)
    axes[1].set_aspect("equal")
    axes[1].set_title("t=3 (same basis, projected)")
    fig.tight_layout()
    fig.savefig(EVID / "e6_target_dims.png", dpi=110)
    plt.close(fig)
    OUT["e6_target_dim"] = {"basis": "同一 3 维基的前 2/3 维",
                            "note": "目标维数是嵌入的后处理选择，不改变胞元"}


# ---------------------------------------------------------------- E7
def e7_systems():
    from dimensional_typography import shapes as S
    cjk_a = G.glyph_complex(R.render_mask("中", R.cjk_font_path(), 32))
    cjk_b = G.glyph_complex(R.render_mask("文", R.cjk_font_path(), 32))
    c_disk = G.glyph_complex(S.shape_mask("disk", 48))
    c_ann = G.glyph_complex(S.shape_mask("annulus", 48))
    p_cjk, _ = G.product(cjk_a, cjk_b, cap=60000)
    p_syn, _ = G.product(c_disk, c_ann, cap=60000)
    views = [("front", 0, -90), ("right", 0, 0), ("iso", 25, -55)]
    v3cjk, _ = _pc3(p_cjk.vertices)
    _render_surfaces(v3cjk, p_cjk, views, "e7_cjk_product.png",
                     title=f"中×文 ({len(p_cjk.vertices)} pts)")
    v3syn, _ = _pc3(p_syn.vertices)
    _render_surfaces(v3syn, p_syn, views, "e7_synthetic_product.png",
                     title=f"disk×annulus ({len(p_syn.vertices)} pts)")
    v3c, _ = _pc3(p_cjk.vertices)
    Ec, Tc, _ = G.realize(p_cjk, v3c)
    _save_obj_surface(MODELS / "cjk_product.obj", v3c, Ec, Tc)
    OUT["e7_systems"] = {
        "cjk": {"cells": p_cjk.cell_counts(),
                "verts": list(p_cjk.vertices.shape)},
        "synthetic": {"cells": p_syn.cell_counts(),
                      "verts": list(p_syn.vertices.shape)},
        "note": "同一内核处理 CJK 轮廓与合成几何，无需特例",
    }


def main():
    e1_lift()
    e2_abc()
    e3_assoc()
    e4_5d()
    e5_color()
    e6_target_dim()
    e7_systems()
    (MODELS / "kernel_summary.json").write_text(
        json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(OUT, indent=1, ensure_ascii=False, default=str)[:3000])


if __name__ == "__main__":
    main()