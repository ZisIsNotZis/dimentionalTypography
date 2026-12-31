import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dimensional_typography import contours, fonts, product, raster, reduce  # noqa: E402
from dimensional_typography.service import build_experiment  # noqa: E402


def _font():
    return fonts.default_font_path()


class TestRasterContours(unittest.TestCase):
    def test_mask_and_loops(self):
        m = raster.render_mask("A", _font(), 24)
        self.assertEqual(m.shape, (24, 24))
        self.assertGreater(int(m.sum()), 20)
        loops = contours.extract_loops(m)
        self.assertGreaterEqual(len(loops), 1)  # A 有外轮廓 + 孔洞
        for loop in loops:
            self.assertTrue(np.all(np.abs(loop) <= 1.0))

    def test_resample_closed(self):
        m = raster.render_mask("O", _font(), 24)
        loop = contours.extract_loops(m)[0]
        out = contours.resample_loop(loop, 32)
        self.assertEqual(out.shape, (32, 2))
        self.assertFalse(np.allclose(out[0], out[-1]))  # 无重复端点


class TestProductMath(unittest.TestCase):
    def setUp(self):
        self.a = raster.mask_points(raster.render_mask("A", _font(), 24))
        self.b = raster.mask_points(raster.render_mask("B", _font(), 24))

    def test_product_cov_block_diagonal(self):
        pts = product.product_points(self.a, self.b)
        cov = np.cov(pts.T)
        self.assertLess(np.abs(cov[:2, 2:]).max(), 1e-12)
        self.assertLess(np.abs(cov[2:, :2]).max(), 1e-12)

    def test_marginal_pca_matches_product_pca(self):
        pts = product.product_points(self.a, self.b)
        _, vals_m, _ = reduce.pca_basis_from_marginals(self.a, self.b, 3)
        _, vals_p, _ = reduce.pca_basis_from_points(pts, 3)
        np.testing.assert_allclose(vals_m, vals_p, atol=1e-10)

    def test_contour_mesh_topology(self):
        la = contours.extract_loops(raster.render_mask("A", _font(), 24))
        lb = contours.extract_loops(raster.render_mask("B", _font(), 24))
        mesh = product.contour_mesh(la, lb, loop_res=16)
        self.assertEqual(mesh.vertices.shape[1], 4)
        self.assertEqual(len(mesh.faces), 2 * len(set(zip(mesh.groups, []))) * 0 + len(mesh.faces))
        # 每个环对贡献 2*16*16 个三角形；环对数 = len(la)*len(lb)
        self.assertEqual(len(mesh.faces), 2 * 16 * 16 * len(la) * len(lb))
        self.assertEqual(mesh.vertices.shape[0], 16 * 16 * len(la) * len(lb))
        self.assertTrue(np.all(mesh.faces < len(mesh.vertices)))

    def test_mds_matches_pca_distances(self):
        rng = np.random.default_rng(0)
        pts = product.product_points(self.a, self.b)
        sample = pts[rng.choice(len(pts), 120, replace=False)]
        emb_mds = reduce.classical_mds(sample, 3)
        basis, _, center = reduce.pca_basis_from_points(sample, 3)
        emb_pca = reduce.project(sample, basis, center)
        # 两嵌入的成对距离应高度一致（旋转无关）
        def dists(e):
            d = np.linalg.norm(e[:, None] - e[None], axis=2)
            return d[np.triu_indices(len(e), 1)]
        self.assertGreater(np.corrcoef(dists(emb_mds), dists(emb_pca))[0, 1], 0.99)

    def test_ab_ba_same_eigenvalues(self):
        _, v_ab, _ = reduce.pca_basis_from_marginals(self.a, self.b, 3)
        _, v_ba, _ = reduce.pca_basis_from_marginals(self.b, self.a, 3)
        np.testing.assert_allclose(np.sort(v_ab)[::-1], np.sort(v_ba)[::-1], atol=1e-12)


class TestService(unittest.TestCase):
    def test_contour_build(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 24, "geometry": "contour",
                              "reduction": "pca", "target_dim": 3, "loop_res": 16})
        self.assertEqual(len(r["vertices"][0]), 3)
        self.assertTrue(len(r["faces"]) > 0)
        self.assertTrue(all(abs(v) <= 1.0001 for v in np.array(r["vertices"]).ravel()))

    def test_region_voxel_build(self):
        r = build_experiment({"text_a": "A", "text_b": "A", "font": _font(),
                              "resolution": 20, "geometry": "region",
                              "reduction": "pca", "target_dim": 3, "voxel_res": 24})
        self.assertTrue(len(r["faces"]) > 0)

    def test_tsne_length_preserved(self):
        # 回归：内部抽稀曾导致嵌入长度 < 输入、面索引越界。
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(40, 4))
        emb = reduce.tsne_embed(pts, 2, perplexity=5, seed=1)
        self.assertEqual(emb.shape, (40, 2))

    def test_tsne_over_cap_rejected(self):
        with self.assertRaises(ValueError):
            build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 24, "geometry": "contour",
                              "reduction": "tsne", "target_dim": 2, "loop_res": 48})

    def test_2d_density(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 16, "geometry": "contour",
                              "reduction": "pca", "target_dim": 2, "loop_res": 16})
        self.assertEqual(len(r["vertices"][0]), 2)
        self.assertTrue(r["density_png"].startswith("data:image/png"))


if __name__ == "__main__":
    unittest.main()


class TestFoundationRepair(unittest.TestCase):
    def test_edge_mesh_counts(self):
        from dimensional_typography import product, raster
        ma = raster.render_mask("A", _font(), 12)
        mb = raster.render_mask("B", _font(), 12)
        mesh = product.edge_mesh(raster.mask_points(ma), product.pixel_edges(ma, 4),
                                 raster.mask_points(mb), product.pixel_edges(mb, 4))
        self.assertEqual(mesh.vertices.shape, (22 * 27, 4))
        self.assertEqual(len(mesh.faces), 2 * 20 * 26)

    def test_glyph_preview_nonempty(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 16, "geometry": "contour",
                              "reduction": "pca", "target_dim": 3, "loop_res": 8})
        self.assertTrue(r["glyph_a"]["preview"].startswith("data:image/png"))
        self.assertTrue(r["glyph_b"]["preview"].startswith("data:image/png"))

    def test_voxel_surface_from_contour(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 16, "geometry": "contour",
                              "reduction": "pca", "target_dim": 3, "loop_res": 8,
                              "surface": "voxel", "voxel_res": 24})
        self.assertEqual(r["stats"]["surface"], "voxel")
        self.assertGreater(len(r["faces"]), 0)

    def test_edge_smacof_small(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 12, "geometry": "edge",
                              "reduction": "smacof", "target_dim": 3,
                              "max_iter": 50})
        self.assertEqual(len(r["vertices"]), 594)
        self.assertEqual(len(r["faces"]), 1040)

    def test_dual_intersect_views(self):
        # 双挤出求交：结构保证沿 π_A 核看 A、沿 π_B 核看 B（dual_pair 高于 PCA）
        from dimensional_typography import dual, evaluate, raster
        ma, mb = raster.render_mask("A", _font(), 48), raster.render_mask("B", _font(), 48)
        verts, faces, views = dual.dual_intersect_mesh(
            ma, mb, phi_deg=85.0, scale_b=(0.85, 1.1), res3=56, smooth=0.7)
        self.assertGreater(len(faces), 1000)
        self.assertAlmostEqual(np.linalg.norm(views["A"]), 1.0, places=6)
        self.assertAlmostEqual(np.linalg.norm(views["B"]), 1.0, places=6)
        sc = evaluate.dual_view_score(verts, faces, ma, mb, n_dirs=48, grid=32)
        self.assertGreater(sc["best_A"], 0.55)
        self.assertGreater(sc["best_B"], 0.55)

    def test_dual_service_build(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "geometry": "dual", "target_dim": 3,
                              "dual_res3": 48})
        self.assertEqual(r["stats"]["geometry"], "dual")
        self.assertEqual(r["stats"]["best_view_A"], [0.0, 0.0, 1.0])
        self.assertGreater(len(r["faces"]), 1000)
        self.assertTrue(r["glyph_a"]["preview"].startswith("data:image/png"))

    def test_intersection_positive_control(self):
        from dimensional_typography import evaluate, product, raster
        ma, mb = raster.render_mask("A", _font(), 24), raster.render_mask("B", _font(), 24)
        mesh = product.voxel_solid_mesh(ma, mb, "intersection")
        sc = evaluate.dual_view_score(mesh.vertices, mesh.faces, ma, mb,
                                      n_dirs=32, grid=32)
        self.assertGreater(sc["best_A"], 0.3)
        self.assertGreater(sc["best_B"], 0.3)


class TestGeneralization(unittest.TestCase):
    def test_lift_dimensions(self):
        from dimensional_typography import lift as L
        self.assertEqual(L.feature_dim(4, "factor"), 8)
        self.assertEqual(L.feature_dim(4, "full"), 14)
        self.assertEqual(L.feature_dim(6, "factor"), 18)
        pts = np.random.default_rng(0).normal(size=(10, 4))
        self.assertEqual(L.feature_map(pts, "factor").shape, (10, 8))

    def test_lift_cross_covariance_is_mean_artifact(self):
        """独立因子下，提升特征的交叉协方差精确等于均值伪影公式；
        因子中心化后交叉块为零。旧的"非 block-diagonal ⇒ 耦合"说法
        已撤回（见 GENERALIZATION.md 推导）。"""
        from dimensional_typography import lift as L
        a = raster.mask_points(raster.render_mask("A", _font(), 16))
        b = raster.mask_points(raster.render_mask("B", _font(), 16))
        prod = product.product_points(a, b)
        d = prod.shape[1]
        feat = L.feature_map(prod, "factor")
        cov = np.cov(feat.T)
        cross = cov[:d, d:]
        covp = np.cov(prod.T)
        mu = prod.mean(0)
        pred = np.zeros_like(cross)
        for col, (i, j) in enumerate(L._pair_indices(d, "factor", 2)):
            for p in range(d):
                pred[p, col] = mu[j] * covp[p, i] + mu[i] * covp[p, j]
        self.assertLess(np.abs(pred - cross).max(), 1e-10)
        # 因子中心化后交叉块为零
        pts_c = prod - mu
        cov_c = np.cov(L.feature_map(pts_c, "factor").T)
        self.assertLess(np.abs(cov_c[:d, d:]).max(), 1e-10)

    def test_nary_cap_respected(self):
        from dimensional_typography import lift as L
        rng = np.random.default_rng(0)
        sets = [rng.normal(size=(50, 2)) for _ in range(3)]
        pts = L.nary_product_points(sets, cap=12000)
        self.assertLessEqual(len(pts), 12000)
        pts2 = L.nary_product_points(sets, cap=100)
        self.assertLessEqual(len(pts2), 100)

    def test_tensor_embed_length_preserved(self):
        from dimensional_typography import lift as L
        rng = np.random.default_rng(1)
        pts = rng.normal(size=(200, 4))
        emb, info = L.lift_embed(pts, 3, kind="factor")
        self.assertEqual(emb.shape, (200, 3))
        self.assertTrue(np.isfinite(emb).all())

    def test_fusion2d_and_associativity(self):
        from dimensional_typography import fusion2d as F2
        ma = raster.render_mask("A", _font(), 24)
        mb = raster.render_mask("B", _font(), 24)
        mc = raster.render_mask("C", _font(), 24)
        fused = F2.fuse2d(ma, mb, "factor", res=32)
        self.assertEqual(fused.shape, (32, 32))
        self.assertGreater(int(fused.sum()), 0)
        gap = F2.associativity_gap([ma, mb, mc], "factor", res=32,
                                   aligned=True)
        self.assertGreaterEqual(gap["iou_left_right"], 0.0)
        self.assertLessEqual(gap["iou_left_right"], 1.0)
        self.assertIn("iou_aligned", gap)
        direct = F2.direct_nary_fuse([ma, mb, mc], "factor", res=32)
        self.assertEqual(direct.shape, (32, 32))

    def test_voxel_shell_preserves_aspect(self):
        """体素外壳顶点必须回到原坐标系，长宽高比例保持。"""
        from dimensional_typography import product as P
        rng = np.random.default_rng(0)
        # 各轴 extent 悬殊的点云 (1, 0.1, 0.1)
        pts = rng.normal(size=(3000, 3)) * np.array([1.0, 0.1, 0.1])
        verts, faces = P.voxel_shell(pts, res=32)
        ext_in = pts.max(0) - pts.min(0)
        ext_out = verts.max(0) - verts.min(0)
        ratio_in = ext_in / ext_in.max()
        ratio_out = ext_out / ext_out.max()
        self.assertTrue(np.allclose(ratio_in, ratio_out, atol=0.25),
                        f"{ratio_in} vs {ratio_out}")

    def test_gcore_product_associative(self):
        """复形级乘积严格结合：逐元素相等 + 胞元行集相等。
        （旧版逐轴 sort 只比边际分布，已按审查意见替换；
        手算级 oracle 见 tests/test_kernel_minimal.py。）"""
        from dimensional_typography import gcore as G
        ca = G.glyph_complex(raster.render_mask("A", _font(), 12))
        cb = G.glyph_complex(raster.render_mask("B", _font(), 12))
        cc = G.glyph_complex(raster.render_mask("C", _font(), 12))
        big = 4 * 10 ** 6
        pl, il = G.product(G.product(ca, cb, cap=big, seed=1)[0], cc,
                           cap=big, seed=1)
        pr, ir = G.product(ca, G.product(cb, cc, cap=big, seed=1)[0],
                           cap=big, seed=1)
        self.assertTrue(il["counts_match"] and ir["counts_match"])
        np.testing.assert_array_equal(pl.vertices, pr.vertices)
        self.assertEqual(pl.cell_counts(), pr.cell_counts())
        for d in pl.cells:
            gl = sorted(tuple(map(tuple, g)) for g in pl.cells[d])
            gr = sorted(tuple(map(tuple, g)) for g in pr.cells[d])
            self.assertEqual(gl, gr)
        # 闭式计数 = 物化计数（完整乘积保证）
        counts = {}
        for d1, n1 in ca.cell_counts().items():
            for d2, n2 in cb.cell_counts().items():
                for d3, n3 in cc.cell_counts().items():
                    k = d1 + d2 + d3
                    counts[k] = counts.get(k, 0) + n1 * n2 * n3
        p3, _ = G.nary_product([ca, cb, cc], cap=big)
        self.assertEqual(p3.cell_counts(), counts)

    def test_points_surface_has_no_faces(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 16, "geometry": "contour",
                              "reduction": "pca", "target_dim": 3,
                              "loop_res": 12, "surface": "points"})
        self.assertEqual(len(r["faces"]), 0)
        self.assertGreater(len(r["vertices"]), 0)

    def test_minkowski_sum_grows(self):
        from dimensional_typography import fusion2d as F2, shapes
        d1 = shapes.shape_mask("disk", 24, radius=0.5)
        d2 = shapes.shape_mask("disk", 24, radius=0.5)
        s = F2.minkowski_sum_mask(d1, d2)
        self.assertGreater(int(s.sum()), int(d1.sum()))
        rows, cols = np.nonzero(d1)  # 和的 bbox 大于单个输入的 bbox
        self.assertGreater(s.shape[0], rows.max() - rows.min() + 1)

    def test_shapes_topology(self):
        from dimensional_typography import shapes
        ann = shapes.shape_mask("annulus", 32)
        self.assertFalse(ann[16, 16])  # 孔洞
        self.assertTrue(ann.any())
        self.assertGreater(int(shapes.shape_mask("star", 32).sum()), 50)

    def test_axis_pair_not_larger_than_oriented(self):
        from dimensional_typography import evaluate
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 16, "geometry": "contour",
                              "reduction": "pca", "target_dim": 3, "loop_res": 12})
        verts, faces = np.array(r["vertices"]), np.array(r["faces"])
        ma = raster.render_mask("A", _font(), 24)
        mb = raster.render_mask("B", _font(), 24)
        old = evaluate.dual_view_score(verts, faces, ma, mb, n_dirs=24, grid=24)
        new = evaluate.dual_view_score_axis(verts, faces, ma, mb, n_dirs=24, grid=24)
        self.assertLessEqual(new["axis_angle_between_best_deg"], 90.0)
        if old.get("dual_pair") is not None and new.get("dual_pair_axis") is not None:
            self.assertLessEqual(new["dual_pair_axis"], old["dual_pair"] + 1e-9)

    def test_service_tensor_and_fiber(self):
        r = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                              "resolution": 16, "geometry": "contour",
                              "reduction": "tensor", "target_dim": 3, "loop_res": 12})
        self.assertEqual(len(r["vertices"][0]), 3)
        self.assertGreater(len(r["faces"]), 0)
        r2 = build_experiment({"text_a": "A", "text_b": "B", "font": _font(),
                               "resolution": 16, "geometry": "fiber",
                               "reduction": "tensor", "target_dim": 3,
                               "surface": "voxel", "voxel_res": 24})
        self.assertGreater(len(r2["faces"]), 0)

    def test_adaptive_resolution(self):
        m, info = raster.render_mask_adaptive("i", _font(), 24)
        self.assertIn("used_res", info)
        self.assertIn(m.shape[0], (24, 48))
        self.assertTrue(raster.font_covers(_font(), "A"))
        self.assertFalse(raster.font_covers(_font(), "中"))
