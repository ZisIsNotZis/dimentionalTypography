"""映射研究（mapping research）：解释完整乘积的退化现象，并探索
具有真正跨因子交互的正向几何映射。

R1 诊断：E2 A×B×C 六维点云的 PCA 特征值、各因子对主成分方向的
贡献、交叉块（交互特征）占比 —— 检验"每个字形退化为区间"假设
与"立方体来自因子方差可比"假设。

R2 映射方法（内核冻结；以下为作用在乘积顶点上的正向映射，
不改动 gcore）：
  M1 explicit_bilinear  显式双线性交互特征（中心化、显式权重，
                        无 PCA）：4 个二次单项式 -> 固定 3 维组合。
  M2 modulation         几何调制：A 的点控制 B 的旋转/缩放
                        （连续变换场），对称平均推广到双向。
  M3 twist_contour      拓扑感知：A 闭合轮廓的弧长参数 t 驱动
                        B 绕轴连续旋转（扭转挤出）。

用法：python3 scripts/mapping_research.py [r1|r2|r3|all]
输出：evidence/mapping/、results/mapping/。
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
from dimensional_typography import raster as R  # noqa: E402
from dimensional_typography import reduce as D  # noqa: E402

EVID = ROOT / "evidence" / "mapping"
MODELS = ROOT / "results" / "mapping"
EVID.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FONT = F.default_font_path()
OUT: dict = {}
VIEWS = [("front", 0, -90), ("right", 0, 0), ("iso", 25, -55)]


def _mask(text, res=24):
    return R.render_mask(text, FONT, res)


def _complex(text, res=24):
    return G.glyph_complex(_mask(text, res))


def _save_obj_surface(path: Path, verts3: np.ndarray, T: np.ndarray,
                      key=None):
    with open(path, "w") as fh:
        fh.write("# mapping research: projected product surface\n")
        for v in verts3:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in T:
            fh.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


def _render(verts3: np.ndarray, T: np.ndarray, name: str, title: str,
            views=None):
    from render_views import render_contact
    return render_contact(verts3, T, str(EVID / name), title=title,
                          views=views or VIEWS)


def _pc3(pts):
    basis, vals, center = D.pca_basis_from_points(pts, 3)
    return D.project(pts, basis, center), basis, vals


def _stats(x: np.ndarray) -> dict:
    lo, hi = x.min(0), x.max(0)
    return {"min": np.round(lo, 3).tolist(),
            "max": np.round(hi, 3).tolist(),
            "span": np.round(hi - lo, 3).tolist()}


# ---------------------------------------------------------------- R1
def r1_diagnose():
    """E2 退化诊断：投影矩阵、因子贡献、交互特征占比。"""
    ca, cb, cc = _complex("A"), _complex("B"), _complex("C")
    p3, info = G.nary_product([ca, cb, cc], cap=200000)
    v6 = p3.vertices  # (N,6)：因子顺序 (ax,ay,bx,by,cx,cy)
    n = len(v6)
    center = v6.mean(0)
    cov = np.cov((v6 - center).T)

    # 每因子块方差（对角块）与交叉块（交互）
    blocks = {}
    for name, (i, j) in {"A": (0, 2), "B": (2, 4), "C": (4, 6)}.items():
        blocks[name] = float(cov[i:j, i:j].trace())
    cross_blocks = {}
    for nm, (i1, j1, i2, j2) in {
            "A-B": (0, 2, 2, 4), "A-C": (0, 2, 4, 6),
            "B-C": (2, 4, 4, 6)}.items():
        cross_blocks[nm] = float(np.abs(cov[i1:j1, i2:j2]).max())
    tot = float(cov.trace())

    # 前 3 主成分：每个主成分方向的因子构成（按块能量占比）
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    pc_energy = []
    for k in range(3):
        w = vecs[:, k]
        contrib = {"A": float((w[0:2] ** 2).sum()),
                   "B": float((w[2:4] ** 2).sum()),
                   "C": float((w[4:6] ** 2).sum())}
        pc_energy.append({"eigenvalue": float(vals[k]),
                          "var_share": float(vals[k] / tot),
                          "factor_contribution": {k2: round(v2, 4)
                                                  for k2, v2
                                                  in contrib.items()}})
    ev3 = float(vals[:3].sum() / tot)

    # "字形退化为区间"假设：各因子边际点集的二维展布
    marg = {}
    for name, (i, j) in {"A": (0, 2), "B": (2, 4), "C": (4, 6)}.items():
        s = v6[:, i:j]
        sv = np.linalg.svd(s - s.mean(0), compute_uv=False)
        marg[name] = {"sv": np.round(sv, 3).tolist(),
                      "elongation": float(sv[0] / max(sv[1], 1e-9))}

    # 对照：E7 的 A×B 4 维（更小的乘积，同样诊断）
    p2, _ = G.product(ca, cb, cap=200000)
    v4 = p2.vertices
    c4 = v4.mean(0)
    cov4 = np.cov((v4 - c4).T)
    cross4 = float(np.abs(cov4[:2, 2:]).max())
    diag4 = float(np.abs(cov4[:2, :2]).max())
    vals4 = np.linalg.eigvalsh(cov4)[::-1]

    # 渲染 E2 现状（PC 投影）作为对照图
    v3, basis, _ = _pc3(v6)
    E2i, T2 = G.realize_indices(p3)
    _render(v3, T2, "r1_e2_current.png",
            "R1 diagnosis: E2 current (PCA-3 of raw 6D product)")

    OUT["r1_diagnose"] = {
        "product": {"verts": n, "cells": p3.cell_counts()},
        "covariance": {
            "total_variance": round(tot, 4),
            "factor_trace_blocks": {k: round(v, 4)
                                    for k, v in blocks.items()},
            "cross_block_max": cross_blocks,
            "interaction_energy_share": round(
                float(sum(cross_blocks.values()) / tot), 5),
        },
        "pca": {"ev3_share": round(ev3, 4), "top3_pcs": pc_energy},
        "glyph_2d_spread": marg,
        "e2_render": _stats(v3),
        "ab4": {"cross_vs_diag": round(cross4 / max(diag4, 1e-9), 4),
                "eigvals": np.round(vals4, 4).tolist()},
        "conclusion": "见 MAPPING.md §1",
    }
    (MODELS / "mapping_summary.json").write_text(
        json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))


# ---------------------------------------------------------------- R2
def _grid_faces(n: int, m: int, wrap_i: bool = False):
    """张量网格三角化（与内核 grid 胞元语义一致的方向约定）。
    顶点索引 i*m + j；wrap_i 时 i 方向闭合（带无盖）。"""
    i_hi = n if wrap_i else n - 1
    tris = []
    for i in range(i_hi):
        i2 = (i + 1) % n
        for j in range(m - 1):
            a, b = i * m + j, i2 * m + j
            c, d = i2 * m + j + 1, i * m + j + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    return np.asarray(tris, dtype=np.int64)


def _ordered_points(mask, res_order=None):
    """栅格点按 (行,列) 扫描序排列（张量网格的列方向邻接）。"""
    rows, cols = np.nonzero(mask)
    o = np.lexsort((cols, rows))
    from dimensional_typography import raster as R2
    pts = np.column_stack([cols[o], rows[o]]).astype(float)
    return pts


def _contour_loop(mask, n=320):
    """最大闭合轮廓 + 等弧长重采样 + 弧长参数 t。"""
    from dimensional_typography import contours as C
    loops = C.extract_loops(mask)
    if not loops:
        raise ValueError("无轮廓")
    loop = max(loops, key=len)
    pts = np.asarray(loop, float)
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    t /= max(seg.sum(), 1e-9)
    o = np.argsort(t)
    return pts[o], t[o], float(seg.sum())


def r2_mapping_ab():
    """A×B：三种映射的真实曲面（多视角）+ 基线对照。"""
    global OUT
    from dimensional_typography import mgeom as MG
    maskA, maskB = _mask("A", 24), _mask("B", 24)
    P, tP, _ = _contour_loop(maskA)
    Q = _ordered_points(maskB)
    n, m = len(P), len(Q)

    def save(name, mapped2d, title, wrap_i=True, views=None):
        T = _grid_faces(n, m, wrap_i=wrap_i)
        arr = np.asarray(mapped2d, float)
        flat = arr.reshape(-1, arr.shape[-1])
        # 各向同性归一化：居中后除以最大跨度（避免 z 轴被压扁）
        flat = (flat - flat.mean(0)) / max(
            float((flat.max(0) - flat.min(0)).max()), 1e-9)
        _render(flat, T, name, title, views=views)
        _save_obj_surface(MODELS / (name.replace(".png", ".obj")),
                          flat, T)
        return T

    res = {}
    # 基线：恒等嵌入 4D -> PCA-3（当前退化路径）
    G4 = np.zeros((n, m, 4))
    G4[:, :, 0] = P[:, 0][:, None]
    G4[:, :, 1] = P[:, 1][:, None]
    G4[:, :, 2] = Q[:, 0][None, :]
    G4[:, :, 3] = Q[:, 1][None, :]
    flat = G4.reshape(-1, 4)
    v3, basis, vals = _pc3(flat)
    T0 = _grid_faces(n, m)
    _render(v3, T0, "r2_baseline_identity.png",
           "R2 baseline: identity 4D -> PCA-3 (degenerate)")
    res["baseline"] = {"ev": np.round(vals, 4).tolist(),
                       "pc_factor_purity": "each PC in one factor plane"}

    # M1 显式双线性（两种权重）
    for tag, kw in (("anti", {"w_anti": 0.5}),
                    ("anti0", {"w_anti": 0.0}),
                    ("sq", {"w_anti": 0.5, "w_sq": 0.3})):
        f = MG.explicit_bilinear(P, Q, **kw)
        T = save(f"r2_m1_{tag}.png", f.reshape(n, m, 3),
                 f"R2 M1 explicit bilinear ({tag})")
        res[f"m1_{tag}"] = _stats(f)

    # M2 几何调制（单向/对称 × 高度；2D 输出用俯视）
    top_views = [("top", 89.9, -90), ("top2", 89.9, 0),
                 ("tilt", 60, -45)]
    for tag, kw in (("uni", {"symmetric": False}),
                    ("sym", {"symmetric": True}),
                    ("sym_z", {"symmetric": True, "z": "height"})):
        f = MG.modulation(P, Q, kappa=2.0, **kw)
        t_dim = 3 if f.shape[1] == 3 else 2
        mapped = f.reshape(n, m, t_dim)
        if t_dim == 2:
            mapped = np.dstack([mapped, np.zeros((n, m, 1))])
        else:
            # 余弦高度范围 ±1，与像素坐标跨度（~20）不可比；
            # 显示缩放 z×8（诚实标注，不改几何关系）
            mapped[:, :, 2] *= 8.0
        T = save(f"r2_m2_{tag}.png", mapped, f"R2 M2 modulation ({tag})",
                 views=top_views if t_dim == 2 else None)
        res[f"m2_{tag}"] = _stats(f)

    # M3 拓扑感知扭转（A 外轮廓 × B 截面，k=1,2）
    for k in (1, 2):
        f = MG.twist_contour(P, tP, Q, k=k, radius=1.6, tube=0.45)
        T = save(f"r2_m3_twist{k}.png", f.reshape(n, m, 3),
                 f"R2 M3 twist k={k}", wrap_i=False,
                 views=[("front", 15, -90), ("iso", 50, -55),
                        ("top", 75, -30)])
        res[f"m3_twist{k}"] = _stats(f)

    OUT["r2_mapping_ab"] = {
        "grid": [n, m], "results": res,
        "note": "同一张量网格拓扑 (n×m 栅格面) 上的纯映射差异",
    }
    _flush()


def _flush():
    global OUT
    prev = MODELS / "mapping_summary.json"
    if prev.exists():
        OUT = {**json.loads(prev.read_text()), **OUT}
    prev.write_text(json.dumps(OUT, indent=1, ensure_ascii=False,
                               default=str))


def _unit_spine(mask, n=320, scale=2.0):
    """闭合轮廓 -> 单位尺度脊线 (n,3) + 弧长参数。"""
    P, tP, perim = _contour_loop(mask, n=n)
    c = (P.max(0) + P.min(0)) / 2
    s = scale / max((P.max(0) - P.min(0)).max(), 1e-9)
    spine = np.column_stack([(P - c) * s, np.zeros(len(P))])
    return spine, tP


def r3_spine():
    """M3b：字形真实轮廓作脊线的扭转挤出；推广性 + N 元。"""
    from dimensional_typography import mgeom as MG
    from dimensional_typography import shapes as S
    res = {}
    views = [("front", 20, -90), ("iso", 45, -55), ("top", 80, -30)]

    def case(name, maskA, maskB, k=1, radius=0.32, radius_fn=None):
        spine, tP = _unit_spine(maskA)
        Q = _ordered_points(maskB)
        n, m = len(spine), len(Q)
        f = MG.twist_path(spine, tP, Q, k=k, radius=radius,
                          radius_fn=radius_fn)
        T = _grid_faces(n, m)
        flat = (f - f.mean(0)) / max(
            float((f.max(0) - f.min(0)).max()), 1e-9)
        _render(flat, T, name, name.replace(".png", ""), views=views)
        _save_obj_surface(MODELS / name.replace(".png", ".obj"), flat, T)
        res[name] = _stats(flat)

    mA, mB = _mask("A", 24), _mask("B", 24)
    case("r3_spine_AB_k1.png", mA, mB, k=1)
    case("r3_spine_AB_k2.png", mA, mB, k=2)
    # 推广：CJK（复杂轮廓）与合成几何（圆环）
    from dimensional_typography import raster as R2
    case("r3_spine_cjk.png",
         R2.render_mask("中", R2.cjk_font_path(), 32),
         R2.render_mask("文", R2.cjk_font_path(), 32), k=1)
    case("r3_spine_disk.png", S.shape_mask("disk", 48),
         S.shape_mask("annulus", 48), k=1)
    # N 元：第三因子 C 驱动截面径向尺度（几何调制推广）
    mC = _mask("C", 24)
    qC = _ordered_points(mC)

    def radius_fn(Q):
        # 把 C 点集的 x 坐标映射到 [0.4, 1.4] 的径向缩放
        c = qC.mean(0)
        ext = max(np.abs(qC - c).max(), 1e-9)
        v = (Q[:, 0] - c[0]) / ext
        return 0.9 + 0.5 * v

    case("r3_spine_ABC_nary.png", mA, mB, k=1, radius_fn=radius_fn)
    OUT["r3_spine"] = {"results": res,
                       "note": "脊线=字形真实轮廓；截面随弧长扭转"}
    _flush()


def r4_refine():
    """修正后的 M2（归一化坐标 + κ 扫描）与组合 N 元。"""
    from dimensional_typography import mgeom as MG
    from dimensional_typography import raster as R2
    res = {}
    mA, mB = _mask("A", 24), _mask("B", 24)
    P = _ordered_points(mA)
    Q = _ordered_points(mB)
    n, m = len(P), len(Q)

    # M2 归一化修复：单向/对称，κ = 1, 2, 4
    for kappa in (1.0, 2.0, 4.0):
        for tag, sym in (("uni", False), ("sym", True)):
            f = MG.modulation(P, Q, kappa=kappa, symmetric=sym)
            mapped = np.dstack([f.reshape(n, m, 2),
                                np.zeros((n, m, 1))])
            T = _grid_faces(n, m)
            flat = mapped.reshape(-1, 3)
            flat = (flat - flat.mean(0)) / max(
                float((flat.max(0) - flat.min(0)).max()), 1e-9)
            views = [("top", 89.9, -90), ("top2", 89.9, 0),
                     ("tilt", 60, -45)]
            name = f"r4_m2_k{kappa:g}_{tag}.png"
            _render(flat, T, name,
                    f"R4 M2 normalized kappa={kappa:g} ({tag})",
                    views=views)
            _save_obj_surface(MODELS / name.replace(".png", ".obj"),
                              flat, T)
            res[name] = _stats(flat)

    # 组合 N 元：A 脊线 × 截面=M1 双线性(B,C)
    mC = _mask("C", 24)
    qB, qC = _ordered_points(mB), _ordered_points(mC)
    sec = MG.explicit_bilinear(qB, qC, w_anti=0.5)
    # 截面取双线性特征的前 2 维（S,D）作为 2D 截面点集
    spine, tP = _unit_spine(mA)
    nA, mBC = len(spine), len(sec)
    f = MG.twist_path(spine, tP, sec[:, :2], k=1, radius=0.32)
    T = _grid_faces(nA, mBC)
    flat = (f - f.mean(0)) / max(
        float((f.max(0) - f.min(0)).max()), 1e-9)
    views = [("front", 20, -90), ("iso", 45, -55), ("top", 80, -30)]
    _render(flat, T, "r4_compose_ABC.png",
            "R4 compose: spine(A) × bilinear(B,C)", views=views)
    _save_obj_surface(MODELS / "r4_compose_ABC.obj", flat, T)
    res["r4_compose_ABC.png"] = _stats(flat)

    # 中×文 k=2（扭转数敏感性）
    spine_c, tP_c = _unit_spine(R2.render_mask("中", R2.cjk_font_path(), 32))
    qW = _ordered_points(R2.render_mask("文", R2.cjk_font_path(), 32))
    f = MG.twist_path(spine_c, tP_c, qW, k=2, radius=0.32)
    T = _grid_faces(len(spine_c), len(qW))
    flat = (f - f.mean(0)) / max(
        float((f.max(0) - f.min(0)).max()), 1e-9)
    _render(flat, T, "r4_cjk_k2.png", "R4 中×文 twist k=2", views=views)
    _save_obj_surface(MODELS / "r4_cjk_k2.obj", flat, T)
    res["r4_cjk_k2.png"] = _stats(flat)
    OUT["r4_refine"] = {"results": res}
    _flush()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("r1", "all"):
        r1_diagnose()
    if which in ("r2", "all"):
        r2_mapping_ab()
    if which in ("r3", "all"):
        r3_spine()
    if which in ("r4", "all"):
        r4_refine()