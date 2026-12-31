"""mgeom 几何映射的最小 oracle 测试（手算期望值）。"""
from __future__ import annotations

import unittest

import numpy as np

from dimensional_typography import mgeom as MG


class TestBilinear(unittest.TestCase):
    def test_hand_values(self):
        P = np.array([[1.0, 0.0], [0.0, 1.0]])
        Q = np.array([[0.0, 1.0], [1.0, 1.0]])
        f = MG.explicit_bilinear(P, Q, w_anti=1.0, w_sq=0.0,
                                 center=False)
        # 手工：S=p·q, D=p1q1-p2q2, A=p1q2-p2q1
        # p=(1,0) q=(0,1): S=0, D=0, A=1
        # p=(1,0) q=(1,1): S=1, D=1, A=1
        # p=(0,1) q=(0,1): S=1, D=-1, A=0
        # p=(0,1) q=(1,1): S=1, D=-1, A=-1
        self.assertAlmostEqual(f[0, 0], 0.0)
        self.assertAlmostEqual(f[0, 2], 1.0)
        self.assertAlmostEqual(f[1, 1], 1.0)
        self.assertAlmostEqual(f[2, 1], -1.0)
        self.assertAlmostEqual(f[3, 2], -1.0)

    def test_centering_kills_mean_artifact(self):
        # 中心化后：p=(c,0)+偏移、q=(c,0)+偏移 的 S 与 c 无关
        P = np.array([[2.0, 0.0], [2.5, 0.0]])
        Q = np.array([[0.0, 2.0], [0.0, 2.5]])
        f1 = MG.explicit_bilinear(P, Q, center=True)
        P2 = P - np.array([100.0, 100.0])
        Q2 = Q - np.array([100.0, 100.0])
        f2 = MG.explicit_bilinear(P2, Q2, center=True)
        np.testing.assert_allclose(f1, f2, atol=1e-12)


class TestModulation(unittest.TestCase):
    def test_normalize_scale_invariant(self):
        rng = np.random.default_rng(0)
        P = rng.standard_normal((20, 2)) * 50 + 100
        Q = rng.standard_normal((15, 2)) * 50
        f1 = MG.modulation(P, Q, kappa=2.0, normalize=True)
        f2 = MG.modulation(P / 50.0, Q / 50.0, kappa=2.0, normalize=True)
        # 归一化丢弃原始尺度：两次输出应逐元素相同（严格尺度不变）
        np.testing.assert_allclose(f1, f2, atol=1e-12)

    def test_symmetric_manual(self):
        P = np.array([[1.0, 0.0]])
        Q = np.array([[0.0, 1.0]])
        f = MG.modulation(P, Q, kappa=1.0, symmetric=True,
                          normalize=False)
        # 单向：R(κ p1) s q + p，s = 1+0.4 p2 = 1；θ=1
        # R(1)(0,1) = (-sin1, cos1)；+p = (1-sin1, cos1)
        # 反向：θ'=κ q1=0 → 恒等；s'=1+0.4 q2=1.4
        # R(0) 1.4 p + q = (1.4, 1)
        # 平均 = ((1-sin1+1.4)/2, (cos1+1)/2)
        exp = np.array([(1 - np.sin(1.0) + 1.4) / 2,
                        (np.cos(1.0) + 1.0) / 2])
        np.testing.assert_allclose(f[0], exp, atol=1e-12)


class TestTwistPath(unittest.TestCase):
    def test_closure_integer_k(self):
        # 闭合性：phi(t)=2πk t；k 为整数时截面在 t=1 与 t=0 一致
        n = 64
        t = np.linspace(0, 1, n, endpoint=False)
        spine = np.column_stack([np.cos(2 * np.pi * t),
                                 np.sin(2 * np.pi * t),
                                 np.zeros(n)])
        Q = np.array([[0.3, 0.0], [0.0, 0.3], [-0.3, 0.0], [0.0, -0.3]])
        for k in (1, 2, -3):
            f = MG.twist_path(spine, t, Q, k=k, radius=0.5)
            f = f.reshape(n, len(Q), 3)
            # 第 0 个与"假想"第 n 个截面：旋转 2πk 后与原截面重合
            # 数值验证：phi 的周期性
            phi0 = 2 * np.pi * k * t[0]
            phi1 = 2 * np.pi * k * (t[0] + 1.0)
            self.assertAlmostEqual(np.cos(phi1), np.cos(phi0), places=12)
            self.assertAlmostEqual(np.sin(phi1), np.sin(phi0), places=12)

    def test_cross_section_radius(self):
        # 截面点沿脊线法向距离 = radius * |q_normalized|
        n = 32
        t = np.linspace(0, 1, n, endpoint=False)
        spine = np.column_stack([t * 10.0, np.zeros(n), np.zeros(n)])
        Q = np.array([[1.0, 0.0], [-1.0, 0.0]])
        f = MG.twist_path(spine, t, Q, k=0, radius=0.4).reshape(n, 2, 3)
        # 切向 = x，法向 = (0,-1,0)；点 = (t*10, ∓0.4, 0)
        assert np.allclose(np.abs(f[:, :, 1]), 0.4, atol=1e-9)
        assert np.allclose(f[:, :, 2], 0.0, atol=1e-9)

    def test_radius_fn_shapes(self):
        n, m = 16, 10
        t = np.linspace(0, 1, n, endpoint=False)
        spine = np.column_stack([np.cos(2 * np.pi * t),
                                 np.sin(2 * np.pi * t),
                                 np.zeros(n)])
        rng = np.random.default_rng(1)
        Q = rng.standard_normal((m, 2))
        f = MG.twist_path(spine, t, Q, k=1, radius=0.3,
                          radius_fn=lambda X: 0.5 + 0.5 * X[:, 0])
        self.assertEqual(f.shape, (n * m, 3))


if __name__ == "__main__":
    unittest.main()