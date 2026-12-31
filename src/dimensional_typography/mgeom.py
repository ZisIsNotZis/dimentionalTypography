"""几何映射（geometry modulation & interaction maps）。

作用在乘积顶点上的正向映射 phi: R^{d1}×...×R^{dn} -> R^t，
不改动冻结内核（gcore）。三个候选方向：

  M1 explicit_bilinear：中心化后的显式双线性交互特征
     （4 个二次单项式 + 显式权重组合 -> R^3），无 PCA。
  M2 modulation：因子 A 的点控制因子 B 的旋转/缩放（连续变换场）；
     symmetric=True 时对双向调制取平均（推广到 N 元：链式调制）。
  M3 twist_contour：拓扑感知；A 闭合轮廓的弧长参数 t 驱动 B 的
     旋转角（扭转挤出），需要轮廓顺序参数（由实验脚本提供）。

数学性质（详见 MAPPING.md）：
  M1 双线性：对每个因子是线性的，跨因子二次；对称选择
     (对称单项式和 + 反对称单项式) 保持 x-y 互换等变性。
  M2 调制：非线性；|det| 度量局部形变体积；旋转部分等距。
  M3 扭转：沿 A 轮廓的连续旋转场；闭合性要求整周旋转量为 2π 的
     整数倍（否则接缝撕裂）——由整数扭数 k 保证。
"""
from __future__ import annotations

import numpy as np


def _rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------- M1
def explicit_bilinear(P: np.ndarray, Q: np.ndarray,
                      w_sym: float = 1.0, w_anti: float = 0.35,
                      w_sq: float = 0.0, center: bool = True) -> np.ndarray:
    """P (n,2), Q (m,2) -> (n*m, 3)。

    特征：中心化后 u=(p1,p2), v=(q1,q2)。
    二次单项式：s = p1q1+p2q2（对称迹）, d = p1q1-p2q2（对称差）,
    a = p1q2-p2q1（反对称/旋转项）。
    3 维输出：(s, d, w_anti/w_sym * a + w_sq * (p2^2+q2^2)/2)。
    权重显式给定（数据无关），不依赖 PCA。
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if center:
        P = P - P.mean(0)
        Q = Q - Q.mean(0)
    p1, p2 = P[:, 0], P[:, 1]
    q1, q2 = Q[:, 0], Q[:, 1]
    S = (p1[:, None] * q1[None, :] + p2[:, None] * q2[None, :]).reshape(-1)
    Dd = (p1[:, None] * q1[None, :] - p2[:, None] * q2[None, :]).reshape(-1)
    Aa = (p1[:, None] * q2[None, :] - p2[:, None] * q1[None, :]).reshape(-1)
    H = (p2[:, None] ** 2 + q2[None, :] ** 2).reshape(-1) / 2
    return np.column_stack([S, Dd, (w_anti * Aa + w_sq * H)
                            / max(w_sym, 1e-9)])


# ---------------------------------------------------------------- M2
def modulation(P: np.ndarray, Q: np.ndarray, kappa: float = 2.0,
               scale_gain: float = 0.4, symmetric: bool = True,
               z: str = "none", normalize: bool = True) -> np.ndarray:
    """几何调制：T_p(q) = R(kappa*p1)*s(p)*q + p，s = 1+scale_gain*p2。

    P 的点控制对 Q 的旋转+缩放再平移回 p 处。normalize=True 时
    两因子各自归一化到 [-1,1]（尺度不变性；否则像素坐标下
    旋转角跨多个 2π 周期混叠）。
    symmetric：再计算 T_q(p)（把 A 调制到 B 上）并取平均。
    z: "none" 输出 2 维；"height" 输出 3 维，z = p·q/|p||q| 余弦高度。
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if normalize:
        def _nz(X):
            c = (X.max(0) + X.min(0)) / 2
            e = max((X.max(0) - X.min(0)).max() / 2, 1e-9)
            return (X - c) / e
        P, Q = _nz(P), _nz(Q)
    p1, p2 = P[:, 0], P[:, 1]
    n, m = len(P), len(Q)
    th = kappa * p1[:, None]
    s = (1.0 + scale_gain * p2[:, None])

    def rot(theta, pts):
        c, sn = np.cos(theta), np.sin(theta)
        x, y = pts[..., 0], pts[..., 1]
        return np.stack([c * x - sn * y, sn * x + c * y], -1)

    out = rot(th, s[..., None] * Q[None]) + P[:, None]
    if symmetric:
        q1, q2 = Q[:, 0], Q[:, 1]
        th2 = kappa * q1[None]               # (1,m)
        s2 = (1.0 + scale_gain * q2)[None]   # (1,m)
        pts = s2[:, :, None] * P[:, None, :]  # (n,m,2)
        out2 = rot(np.broadcast_to(th2, (n, m)), pts) + Q[None, :, :]
        # 两个调制结果在共享坐标系中；取平均即"双向"调制
        out = 0.5 * (out + out2)
    flat = out.reshape(-1, 2)
    if z == "height":
        cosv = (P[:, 0, None] * Q[None, :, 0]
                + P[:, 1, None] * Q[None, :, 1])
        nrm = np.maximum(
            np.linalg.norm(P, axis=1)[:, None]
            * np.linalg.norm(Q, axis=1)[None, :], 1e-9)
        zz = (cosv / nrm).reshape(-1)
        return np.column_stack([flat, zz])
    return flat


# ---------------------------------------------------------------- M3
def twist_contour(A: np.ndarray, tA: np.ndarray, Q: np.ndarray,
                  k: int = 1, radius: float = 1.0, tube: float = 0.5,
                  axis_scale: float = 1.0) -> np.ndarray:
    """拓扑感知扭转：A 的轮廓点 a_i 以弧长参数 t_i 沿半径 radius 的
    圆放置（轴），Q 的点在法平面内旋转角 2π k t_i + 由 q 决定的
    偏移。Q (m,2) -> 截面：把 q 放在 (径向, 竖直) 平面。

    输出 (n*m, 3)：环面状管状曲面，k 为整数扭数（闭合性要求）。
    """
    A = np.asarray(A, float)
    tA = np.asarray(tA, float)
    Q = np.asarray(Q, float)
    n, m = len(A), len(Q)
    theta = 2.0 * np.pi * tA                      # (n,)
    # 轴上位置（圆）：center = radius*(cos,sin,0)，径向单位 rad
    ax = radius * np.column_stack([np.cos(theta), np.sin(theta),
                                   np.zeros_like(theta)])
    rad = np.column_stack([np.cos(theta), np.sin(theta),
                           np.zeros_like(theta)])  # 径向单位 (n,3)
    # 截面归一化到 [-1,1]^2 后再乘 tube 半径（与 radius 可比）
    Qc = Q - Q.mean(0)
    ext = max(np.abs(Qc).max(), 1e-9)
    u, v = Qc[:, 0] / ext * tube, Qc[:, 1] / ext * tube
    # 扭转：截面坐标 (u,v) 随 t 旋转 phi = 2π k t，再放入
    # (径向, z) 截面平面 —— 闭合性要求 k 为整数。
    phi = 2.0 * np.pi * k * tA
    cu, cv = np.cos(phi), np.sin(phi)
    uu = u[None, :] * cu[:, None] + v[None, :] * (-cv)[:, None]
    vv = u[None, :] * cv[:, None] + v[None, :] * cu[:, None]
    pts = ax[:, None, :] + uu[..., None] * rad[:, None, :] \
        + vv[..., None] * np.array([0.0, 0.0, 1.0]) * axis_scale
    return pts.reshape(-1, 3)


def twist_path(spine: np.ndarray, t: np.ndarray, Q: np.ndarray,
               k: int = 1, radius: float = 0.3, z_scale: float = 1.0,
               radius_fn=None) -> np.ndarray:
    """拓扑感知扭转（路径脊线版）：spine (n,3) 为字形 A 的真实
    闭合轮廓（弧长参数 t∈[0,1)），截面 Q 沿脊线挤出并随 t 旋转
    2πk t。截面法平面基：脊线切向在 xy 平面的垂线 + z 轴。
    radius_fn(q_row) -> 标量：第三因子驱动的径向调制（N 元）。
    闭合性：k 为整数时接缝无撕裂。"""
    spine = np.asarray(spine, float)
    t = np.asarray(t, float)
    Q = np.asarray(Q, float)
    n, m = len(spine), len(Q)
    T = np.gradient(spine, axis=0)
    nrm = np.maximum(np.linalg.norm(T[:, :2], axis=1), 1e-9)
    perp = np.column_stack([T[:, 1] / nrm, -T[:, 0] / nrm,
                            np.zeros(n)])          # (n,3) 平面内法向
    Qc = Q - Q.mean(0)
    ext = max(np.abs(Qc).max(), 1e-9)
    u, v = Qc[:, 0] / ext, Qc[:, 1] / ext          # 截面归一化 [-1,1]
    if radius_fn is not None:
        s = np.asarray(radius_fn(Q), float)        # (m,) 径向调制
    else:
        s = np.ones(m)
    u, v = u * s[None, :], v * s[None, :]
    phi = 2.0 * np.pi * k * t
    cu, cv = np.cos(phi), np.sin(phi)
    uu = u[None, :] * cu[:, None] + v[None, :] * (-cv)[:, None]
    vv = u[None, :] * cv[:, None] + v[None, :] * cu[:, None]
    z = np.array([0.0, 0.0, 1.0])
    pts = spine[:, None, :] + radius * (
        uu[..., None] * perp[:, None, :]
        + (vv * z_scale)[..., None] * z[None, None, :])
    return pts.reshape(-1, 3)