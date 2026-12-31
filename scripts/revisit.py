"""系统搜索与方法重比（统一管线 + 剪影双视角指标）。

1) 4D->3D 正交投影由被舍弃的单位方向 u ∈ S^3 决定（3 个自由度）：
   Fibonacci/随机采样 u，投影到 u 的正交补，评估 dual_view。
2) A×B/A×A/O×O × 两字体 × contour/edge × 多种降维的对照表。
产物：evidence/revisit.json。
"""
import json, numpy as np
from pathlib import Path
from dimensional_typography import fonts, raster as R, product as P, evaluate as E
from dimensional_typography.service import build_experiment

def complement_basis(u: np.ndarray) -> np.ndarray:
    M = np.vstack([u, np.eye(4)[1:]])
    Q, _ = np.linalg.qr(M.T)
    return Q[:, 1:].T  # (3,4) 行正交基，span = u 的正交补

def main():
    out = {}
    font = fonts.default_font_path()
    ma, mb = R.render_mask("A", font, 12), R.render_mask("B", font, 12)
    pa, pb = R.mask_points(ma), R.mask_points(mb)
    mesh = P.edge_mesh(pa, P.pixel_edges(ma, 4), pb, P.pixel_edges(mb, 4))
    verts = mesh.vertices
    rng = np.random.default_rng(5)
    scores = []
    for i in range(160):
        u = rng.normal(size=4); u /= np.linalg.norm(u)
        emb = (verts - verts.mean(axis=0)) @ complement_basis(u).T
        emb = emb / np.abs(emb).max()
        sc = E.dual_view_score(emb, mesh.faces, ma, mb, n_dirs=64, grid=32)
        scores.append((sc["dual_pair"], i, u.tolist()))
        if i % 40 == 0: print("S3 scan", i, flush=True)
    scores.sort(reverse=True)
    top = []
    for dual, i, u in scores[:5]:
        emb = (verts - verts.mean(axis=0)) @ complement_basis(np.array(u)).T
        emb = emb / np.abs(emb).max()
        top.append({"rank": len(top) + 1, "u": u,
                    "coarse_dual_pair": dual,
                    **E.dual_view_score(emb, mesh.faces, ma, mb, n_dirs=160, grid=48)})
    out["s3_search_edge_AB"] = {"n": 160, "top": top}
    print("S3 top:", [(t["rank"], t["dual_pair"]) for t in top], flush=True)

    # 方法对照：统一 service + 剪影指标
    libs = [f for f in fonts.get_fonts() if f.family in ("DejaVu Sans", "Liberation Sans")
            and "regular" in f.style.lower()]
    table = []
    for fnt in libs:
        for ta, tb in [("A", "B"), ("A", "A"), ("O", "O")]:
            for geom, red, extra in [
                ("contour", "pca", {"loop_res": 16, "resolution": 16}),
                ("contour", "sumdiff", {"loop_res": 16, "resolution": 16}),
                ("contour", "perspective", {"loop_res": 16, "resolution": 16}),
                ("edge", "pca", {"resolution": 12}),
                ("edge", "smacof", {"resolution": 12, "max_iter": 300}),
                ("edge", "tsne", {"resolution": 12, "perplexity": 15}),
            ]:
                r = build_experiment({"text_a": ta, "text_b": tb, "font": fnt.path,
                                      "geometry": geom, "reduction": red,
                                      "target_dim": 3, **extra})
                ma2 = R.render_mask(ta, fnt.path, 24); mb2 = R.render_mask(tb, fnt.path, 24)
                sc = E.dual_view_score(np.array(r["vertices"]), np.array(r["faces"]),
                                       ma2, mb2, n_dirs=128, grid=40)
                table.append({"font": fnt.family, "pair": f"{ta}x{tb}",
                              "geometry": geom, "reduction": red, **sc})
                print(table[-1], flush=True)
    out["method_table"] = table
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/revisit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote evidence/revisit.json")

if __name__ == "__main__":
    main()
