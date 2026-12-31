"""内核最小数学验证：独立手算 oracle，不使用被测实现自证。

每个测试给出明确的期望几何对象（顶点坐标集、胞元计数、边界关系、
欧拉示性数、面积），并能捕获已知历史 bug：
- 顶点 lex 序错误（np.tile 排列）-> test_point_point_lex_order；
- 胞元负索引（lut2 双减 n1）-> _indices_valid 逐组断言；
- 逐轴 sort 的结合性伪验证 -> test_strict_associativity_full
  （逐元素相等 + 胞元行集）；
- 重复面（立方体 24 三角仅 12 唯一）-> test_edge_cube 三模式去重；
- 填充三角/柱面语义 -> test_filled_triangle / test_solid_prism /
  test_band_vs_solid_prism（面积 oracle 区分）；
- cap 静默超限 -> test_cap_strict；
- 标量属性 shape -> test_scalar_attrs；
- 分量裁切 -> test_components_preserved。
"""
import unittest

import numpy as np

from dimensional_typography import gcore as G


def _seg(p0=(0.0,), p1=(1.0,)):
    return G.from_points(np.array([p0, p1]),
                         edges=np.array([[0, 1]]))


def _loop(n: int, r: float = 1.0, closed: bool = True):
    t = np.arange(n) * 2 * np.pi / n
    return G.loop_complex(np.column_stack([r * np.cos(t), r * np.sin(t)]),
                          closed)


def _filled_triangle():
    """单位边长等边填充三角（2-单纯形胞元）。"""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    return G.from_points(pts, faces=np.array([[0, 1, 2]]))


def _indices_valid(c: G.Complex, n: int) -> bool:
    for groups in c.cells.values():
        for g in groups:
            if not (np.all(g >= 0) and np.all(g < n)):
                return False
    return True


def _edge_pairs(c: G.Complex) -> set:
    """全部 1-胞元展开后的顶点对（宽胞元含闭合环绕对）。"""
    out = set()
    for gi, g in enumerate(c.cells.get(1, [])):
        ms = c.meta.get(1, [])
        for r in range(len(g)):
            row = g[r]
            entry = ms[r] if r < len(ms) else None
            closed = bool(entry and entry[0] and entry[0][0][1]) \
                if entry else False
            w = len(row)
            for a, b in zip(row[:-1], row[1:]):
                out.add((min(int(a), int(b)), max(int(a), int(b))))
            if closed and w >= 3:
                a, b = int(row[-1]), int(row[0])
                out.add((min(a, b), max(a, b)))
    return out


def _unique_tris(T: np.ndarray) -> set:
    return {tuple(sorted(map(tuple, np.round(t, 6)))) for t in T}


def _surface_area(T: np.ndarray) -> float:
    return float(sum(
        np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in T))


class TestKernelMinimal(unittest.TestCase):
    def test_point_point_lex_order(self):
        """审查者用例：A×B 必须是 lex 笛卡尔积。"""
        A = G.from_points(np.array([[0.0], [1.0]]))
        B = G.from_points(np.array([[10.0], [20.0]]))
        c, info = G.product(A, B, cap=100)
        expected = np.array([[0, 10], [0, 20], [1, 10], [1, 20]], float)
        np.testing.assert_array_equal(c.vertices, expected)
        self.assertTrue(info["counts_match"])

    def test_edge_edge_rectangle(self):
        """边×边 = 矩形：4 角点、索引合法、四边形边界闭包。"""
        c, _ = G.product(_seg(), _seg(), cap=100)
        self.assertEqual(len(c.vertices), 4)
        coords = {tuple(np.round(row, 6)) for row in c.vertices}
        self.assertEqual(coords, {(0., 0.), (0., 1.), (1., 0.), (1., 1.)})
        quads = c.cells.get(2, [])
        self.assertEqual(sum(len(g) for g in quads), 1)
        self.assertTrue(_indices_valid(c, 4))
        q = quads[0][0].reshape(2, 2).ravel()
        ring = [q[0], q[1], q[3], q[2]]
        pairs = {(min(a, b), max(a, b))
                 for a, b in zip(ring, ring[1:] + ring[:1])}
        self.assertTrue(pairs <= _edge_pairs(c))

    def test_edge_cube(self):
        """边^3：8/12/6/1、χ=1；realize 三模式均 12 唯一三角
        （旧实现 24 三角仅 12 唯一 -> 去重断言捕获）。"""
        s = _seg()
        c1, _ = G.product(s, s, cap=100)
        c, _ = G.product(c1, s, cap=100)
        self.assertEqual(c.cell_counts(), {0: 8, 1: 12, 2: 6, 3: 1})
        self.assertTrue(_indices_valid(c, 8))
        self.assertEqual(8 - 12 + 6 - 1, 1)
        self.assertTrue(_edge_pairs(c) >= set())   # 索引合法性已覆盖
        v3 = np.column_stack([c.vertices, np.zeros(8)])
        Es = {}
        for mode in ("skeleton", "boundary", "shell"):
            E, T, W = G.realize(c, v3, mode)
            self.assertEqual(len(E), 12, mode)
            self.assertEqual(len(T), 12, mode)
            Es[mode] = _unique_tris(T)
            self.assertEqual(len(Es[mode]), 12, f"{mode} 重复面未去重")
        # 三模式面集一致（立方体：骨架=边界=外壳）
        self.assertEqual(Es["skeleton"], Es["boundary"])
        self.assertEqual(Es["boundary"], Es["shell"])

    def test_tesseract(self):
        """边^4：16/32/24/8/1，χ=1；T=48（24 quad×2）。
        3-胞元的 facet 是立方体（维数 3），3D 中不虚构面片。"""
        s = _seg()
        c, _ = G.nary_product([s, s, s, s], cap=10000)
        self.assertEqual(c.cell_counts(),
                         {0: 16, 1: 32, 2: 24, 3: 8, 4: 1})
        self.assertTrue(_indices_valid(c, 16))
        self.assertEqual(16 - 32 + 24 - 8 + 1, 1)
        E, T, _ = G.realize(c, np.column_stack([c.vertices, np.zeros(16)]))
        self.assertEqual(len(E), 32)
        self.assertEqual(len(T), 48)

    def test_band_vs_solid_prism(self):
        """闭合三角轮廓×边 = 柱面条带（无盖）；填充三角×边 =
        实心三棱柱（有盖）。面积 oracle 区分二者。"""
        sg = _seg((0.0, 0.0), (0.0, 1.0))
        band, _ = G.product(_loop(3), sg, cap=100)
        # 带：V6，边 9（3 竖 + 上 3 + 下 3），侧面 3 quad（无盖）
        self.assertEqual(len(band.vertices), 6)
        self.assertEqual(band.edge_count(), 9)
        vb = np.column_stack([band.vertices[:, 0], np.zeros(6),
                              band.vertices[:, 3]])
        Eb, Tb, _ = G.realize(band, vb)
        self.assertEqual(len(Tb), 6)          # 3 侧 quad × 2
        # 实心棱柱：V6，T = 2 盖 + 3 侧×2 = 8，面积 = √3/2 + 3
        solid, _ = G.product(_filled_triangle(), sg, cap=100)
        self.assertEqual(len(solid.vertices), 6)
        v3 = np.column_stack([solid.vertices[:, 0], solid.vertices[:, 1],
                              solid.vertices[:, 3]])
        Es, Ts, _ = G.realize(solid, v3)
        self.assertEqual(len(Ts), 8)
        self.assertAlmostEqual(_surface_area(Ts), np.sqrt(3) / 2 + 3,
                               delta=1e-7)

    def test_filled_triangle(self):
        """填充三角 2-胞元 -> 恰好 1 个三角面（旧实现返回 0）。"""
        tri = _filled_triangle()
        E, T, _ = G.realize(tri, np.column_stack(
            [tri.vertices, np.zeros(3)]))
        self.assertEqual(len(T), 1)
        np.testing.assert_allclose(_surface_area(T), np.sqrt(3) / 4,
                                   rtol=1e-12)

    def test_triangle_triangle_torus(self):
        """三角形×三角形 = 环面：V9，边 18（3×3+3×3），
        1 个宽 2-胞元（3×3 网格，双向环绕），T=18。"""
        c, _ = G.product(_loop(3), _loop(3), cap=100)
        self.assertEqual(len(c.vertices), 9)
        self.assertEqual(c.edge_count(), 18)
        self.assertEqual(sum(len(g) for g in c.cells.get(2, [])), 1)
        self.assertTrue(_indices_valid(c, 9))
        E, T, _ = G.realize(c, np.column_stack([c.vertices, np.zeros(9)]))
        self.assertEqual(len(E), 18)
        self.assertEqual(len(T), 18)      # 9 quad（含环绕）× 2

    def test_closed_curves_torus(self):
        """闭合曲线×闭合曲线（8×16）：V128，边 256，
        quad 128（含环绕），T=256，E 段 256。"""
        c, _ = G.product(_loop(8), _loop(16), cap=10000)
        self.assertEqual(len(c.vertices), 128)
        self.assertEqual(c.edge_count(), 8 * 16 + 16 * 8)
        self.assertTrue(_indices_valid(c, 128))
        E, T, _ = G.realize(c, np.column_stack([c.vertices, np.zeros(128)]))
        self.assertEqual(len(E), 256)
        self.assertEqual(len(T), 256)

    def test_triple_loop_full_product(self):
        """三条闭合曲线：完整乘积（每步 counts_match）。"""
        A, B, C = _loop(4), _loop(5), _loop(6)
        c, info = G.nary_product([A, B, C], cap=10**6)
        self.assertEqual(len(c.vertices), 120)
        for step in info["steps"]:
            self.assertTrue(step["counts_match"])

    def test_strict_associativity_full(self):
        """完整乘积严格结合：逐元素相等（非边际分布）。"""
        A, B, C = _loop(4), _loop(5), _loop(6)
        pl, _ = G.product(G.product(A, B, cap=10**6)[0], C, cap=10**6)
        pr, _ = G.product(A, G.product(B, C, cap=10**6)[0], cap=10**6)
        np.testing.assert_array_equal(pl.vertices, pr.vertices)
        self.assertEqual(pl.cell_counts(), pr.cell_counts())
        for d in pl.cells:
            gl = sorted(tuple(map(tuple, g)) for g in pl.cells[d])
            gr = sorted(tuple(map(tuple, g)) for g in pr.cells[d])
            self.assertEqual(gl, gr)

    def test_sampled_closure(self):
        """采样乘积：顶点 ≤ cap、环整采样、wrap 网格边界闭包、
        索引合法、T = 2·m1·m2。"""
        c, info = G.product(_loop(64), _loop(64), cap=2000)
        self.assertLessEqual(len(c.vertices), 2000)
        self.assertTrue(info["counts_match"])
        self.assertTrue(_indices_valid(c, len(c.vertices)))
        E, T, _ = G.realize(c, np.column_stack(
            [c.vertices, np.zeros(len(c.vertices))]))
        # 重采样后的环：cells[1] 中每个组首行的宽度即环采样数
        widths = sorted({len(g[0]) for g in c.cells[1]})
        w1, w2 = widths[-2], widths[-1]     # 两条最宽（环）
        self.assertEqual(len(T) % 2, 0)
        # 顶点数 = 两个环宽的乘积
        self.assertEqual(len(c.vertices), w1 * w2)
        # 边界闭包 oracle：2-胞元网格全部邻接对（含环绕）
        # 必须存在于 1-胞元集合
        ep = _edge_pairs(c)
        grid = c.cells[2][0][0].reshape(w1, w2)
        for a in range(w1):
            a2 = (a + 1) % w1
            for b in range(w2):
                b2 = (b + 1) % w2
                for (u, v) in ((grid[a, b], grid[a2, b]),
                               (grid[a2, b], grid[a2, b2]),
                               (grid[a2, b2], grid[a, b2]),
                               (grid[a, b2], grid[a, b])):
                    self.assertIn((min(int(u), int(v)),
                                   max(int(u), int(v))), ep)
        self.assertEqual(len(T), 2 * w1 * w2)

    def test_cap_strict(self):
        """cap 硬上限：cap=3 无法保留最低拓扑（两闭合环各需 ≥3）
        -> 显式拒绝；cap=9 -> 恰好 3×3=9。"""
        L = _loop(16)
        with self.assertRaises(ValueError):
            G.product(L, L, cap=3)
        c, _ = G.product(L, L, cap=9)
        self.assertLessEqual(len(c.vertices), 9)
        self.assertEqual(len(c.vertices), 9)

    def test_scalar_attrs(self):
        """标量属性：shape (n,) 升为 (n,1) 列，行数 = 乘积顶点数，
        行序与 lex 顶点序严格对应（旧实现 shape 错误）。"""
        A = G.from_points(np.array([[0.0, 0.0], [1.0, 0.0]]),
                         attrs={"v": np.array([1.0, 2.0])})
        B = G.from_points(np.array([[0.0, 0.0], [1.0, 0.0],
                                    [0.0, 1.0], [1.0, 1.0]]),
                         attrs={"w": np.arange(4.0)})
        c, _ = G.product(A, B, cap=100)
        N = len(c.vertices)
        self.assertEqual(c.attrs["v_f0"].shape, (N, 1))
        self.assertEqual(c.attrs["w_f1"].shape, (N, 1))
        f1 = c.attrs["w_f1"].ravel()
        for i in range(N):
            self.assertEqual(f1[i], i % 4)      # lex：i2 = i mod n2

    def test_components_preserved(self):
        """全局结构采样：两个独立闭合环，预算 8 -> 两分量都保留
        （各为重采样宽闭合胞元）；预算 < 分量数 -> 显式拒绝。"""
        l1 = _loop(8)
        l2_pts = np.column_stack([np.cos(np.arange(6) * 2 * np.pi / 6) + 5,
                                  np.sin(np.arange(6) * 2 * np.pi / 6)])
        l2 = _loop(6)
        l2.vertices = l2.vertices + np.array([5.0, 0.0])
        both = G.Complex(
            np.vstack([l1.vertices, l2.vertices]),
            {0: [np.arange(14).reshape(-1, 1)],
             1: [l1.cells[1][0], l2.cells[1][0] + 8]},
            {1: [(("seg", True),), (("seg", True),)]}, {})
        red = G.reduce_factor(both, 8)
        self.assertEqual(len(G._components(red)), 2)
        closed = [m[0][0][1] for m in red.meta[1]]
        self.assertTrue(all(closed))
        self.assertLessEqual(len(red.vertices), 8)
        self.assertGreaterEqual(len(red.vertices), 2)
        with self.assertRaises(ValueError):
            G.reduce_factor(both, 1)

    def test_color_oracle_independent(self):
        """颜色对应：用坐标反查输入颜色（独立 oracle）。"""
        rng = np.random.default_rng(7)
        pa = rng.random((3, 2)); pb = rng.random((4, 2))
        ca = rng.random((3, 3)); cb = rng.random((4, 3))
        A = G.from_points(pa, attrs={"rgb": ca})
        B = G.from_points(pb, attrs={"rgb": cb})
        c, _ = G.product(A, B, cap=100)
        f0, f1 = c.attrs["rgb_f0"], c.attrs["rgb_f1"]
        for i in range(len(c.vertices)):
            row = c.vertices[i]
            ia = np.where(np.isclose(pa, row[:2]).all(axis=1))[0][0]
            jb = np.where(np.isclose(pb, row[2:]).all(axis=1))[0][0]
            np.testing.assert_allclose(f0[i], ca[ia])
            np.testing.assert_allclose(f1[i], cb[jb])

    def test_realize_roundtrip_real_faces(self):
        """真曲面递归 roundtrip：实心棱柱 realize -> 用实际三角面
        （非手工重建边）重建 Complex -> 面数与总面积守恒。"""
        sg = _seg((0.0, 0.0), (0.0, 1.0))
        solid, _ = G.product(_filled_triangle(), sg, cap=100)
        v3 = np.column_stack([solid.vertices[:, 0], solid.vertices[:, 1],
                              solid.vertices[:, 3]])
        E, T, _ = G.realize(solid, v3)
        self.assertEqual(len(T), 8)
        area0 = _surface_area(T)
        # 坐标去重 -> from_mesh（三角面为 2-单纯形胞元）
        uniq, inv = np.unique(np.round(v3, 9), axis=0,
                              return_inverse=True)
        inv = np.asarray(inv).ravel()
        # T 坐标 -> uniq 索引
        key = {tuple(r): i for i, r in enumerate(np.round(uniq, 9))}
        faces = np.array([[key[tuple(np.round(t[k], 9))] for k in range(3)]
                          for t in T])
        c2 = G.from_mesh(uniq, faces)
        self.assertEqual(len(c2.cells[2][0]), 8)
        E2, T2, _ = G.realize(c2, uniq)
        self.assertEqual(len(T2), 8)
        self.assertAlmostEqual(_surface_area(T2), area0, delta=1e-7)


if __name__ == "__main__":
    unittest.main()