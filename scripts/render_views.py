"""多视角曲面渲染：6 标准方向 + 等轴测，Lambert 着色 + 描边。

用于人工视觉判断（字形可辨认性、融合自然度、孔洞/角结构），不替代指标。
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _shade(verts, faces, light=np.array([0.4, 0.5, 0.75])):
    light = light / np.linalg.norm(light)
    tris = verts[faces]  # (F, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    inten = 0.35 + 0.65 * np.abs(n @ light)
    base = np.array([0.35, 0.62, 0.85])
    return np.clip(base[None, :] * inten[:, None], 0, 1)


def render_contact(verts, faces, path, title="", views=None):
    """views: list of (name, elev, azim)。默认 6 方向 + iso。"""
    if views is None:
        views = [("front", 0, -90), ("back", 0, 90), ("right", 0, 0),
                 ("left", 0, 180), ("top", 90, -90), ("bottom", -90, -90),
                 ("iso", 25, -55)]
    cols = _shade(verts, faces)
    fig = plt.figure(figsize=(4 * len(views), 4), dpi=110)
    for i, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, len(views), i + 1, projection="3d")
        pc = Poly3DCollection(verts[faces], facecolors=cols, linewidths=0.15,
                              edgecolors=(0.1, 0.15, 0.2, 0.6))
        ax.add_collection3d(pc)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=11)
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1))
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
