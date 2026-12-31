"""无头 3D 预览：画家算法 + 平面光照，渲染为 PNG（用于实验报告与视觉检查）。

与前端 WebGL-free 的 Canvas 渲染器同理：按平均深度排序三角形，
按法线·光照着色。只依赖 PIL + numpy。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

_PALETTE = [(56, 189, 248), (251, 146, 60), (52, 211, 153), (244, 114, 182),
            (253, 224, 71), (167, 139, 250), (248, 113, 113), (45, 212, 191)]


def _rotate(pts: np.ndarray, ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = (np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay),
                              np.cos(az), np.sin(az))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return pts @ (Rz @ Ry @ Rx).T


def render_mesh_png(verts: np.ndarray, faces: np.ndarray,
                    groups: np.ndarray | None = None, size: int = 512,
                    rot: tuple[float, float, float] = (-0.5, 0.7, 0.0),
                    bg: tuple[int, int, int] = (11, 18, 32)) -> bytes:
    import io
    verts = np.asarray(verts, float)
    if verts.shape[1] != 3:
        raise ValueError("预览需要 3D 顶点")
    faces = np.asarray(faces, int)
    v = _rotate(verts, *rot)
    tri = v[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(ln, 1e-12)
    light = np.array([0.5, 0.7, 0.55]); light /= np.linalg.norm(light)
    shade = np.abs(normals @ light) * 0.75 + 0.25
    depth = tri.mean(axis=1)[:, 2]
    order = np.argsort(depth)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    # 坐标 -> 像素（y 翻转；留 8% 边距，与前端 0.42 缩放一致，避免贴边裁切）
    px = ((tri[:, :, 0] * 0.5 + 0.5) * 0.84 + 0.08) * size
    py = (1 - ((tri[:, :, 1] * 0.5 + 0.5) * 0.84 + 0.08)) * size
    for fi in order:
        if np.any(np.isnan(px[fi])) or np.any(np.isnan(py[fi])):
            continue
        g = 0
        if groups is not None and len(groups) == len(verts):
            g = int(groups[faces[fi, 0]]) % len(_PALETTE)
        base = np.array(_PALETTE[g], float) * shade[fi]
        draw.polygon(list(zip(px[fi], py[fi])), fill=tuple(int(c) for c in base))
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


def render_points_png(points: np.ndarray, size: int = 512,
                      color: tuple[int, int, int] = (56, 189, 248)) -> bytes:
    import io
    pts = np.asarray(points, float)
    if len(pts) == 0:
        img = Image.new("RGB", (size, size), (11, 18, 32))
    else:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        norm = (pts - lo) / np.maximum(hi - lo, 1e-9)
        img = Image.new("RGB", (size, size), (11, 18, 32))
        draw = ImageDraw.Draw(img)
        for x, y in norm:
            draw.ellipse([x * size - 1.5, (1 - y) * size - 1.5,
                          x * size + 1.5, (1 - y) * size + 1.5], fill=color)
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


def density_png(points2d: np.ndarray, size: int = 256) -> bytes:
    """2D 投影点云 -> 对数密度热图（实验联系表用）。"""
    import io
    pts = np.asarray(points2d, float)
    img_arr = np.zeros((size, size), dtype=np.float32)
    if len(pts):
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        norm = (pts - lo) / np.maximum(hi - lo, 1e-9)
        ix = np.clip((norm[:, 0] * (size - 1)).astype(int), 0, size - 1)
        iy = np.clip(((1 - norm[:, 1]) * (size - 1)).astype(int), 0, size - 1)
        np.add.at(img_arr, (iy, ix), 1.0)
    dens = np.log1p(img_arr)
    dens /= max(dens.max(), 1e-9)
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[..., 0] = (dens * 120).astype(np.uint8)
    rgb[..., 1] = (dens * 190).astype(np.uint8)
    rgb[..., 2] = (80 + dens * 175).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()


def render_mesh_colored_png(verts: np.ndarray, faces: np.ndarray,
                            colors: np.ndarray, size: int = 512,
                            rot: tuple[float, float, float] = (-0.5, 0.7, 0.0),
                            bg: tuple[int, int, int] = (11, 18, 32)) -> bytes:
    """顶点着色版：每面取三顶点颜色均值 × 光照。colors: (V, 3) ∈ [0, 1]。"""
    import io
    verts = np.asarray(verts, float); faces = np.asarray(faces, int)
    colors = np.asarray(colors, float)
    v = _rotate(verts, *rot)
    tri = v[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(ln, 1e-12)
    light = np.array([0.5, 0.7, 0.55]); light /= np.linalg.norm(light)
    shade = np.abs(normals @ light) * 0.75 + 0.25
    depth = tri.mean(axis=1)[:, 2]
    order = np.argsort(depth)
    base = colors[faces].mean(axis=1) * 255.0
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    px = ((tri[:, :, 0] * 0.5 + 0.5) * 0.84 + 0.08) * size
    py = (1 - ((tri[:, :, 1] * 0.5 + 0.5) * 0.84 + 0.08)) * size
    for fi in order:
        if np.any(np.isnan(px[fi])) or np.any(np.isnan(py[fi])):
            continue
        draw.polygon(list(zip(px[fi], py[fi])),
                     fill=tuple(int(c) for c in np.clip(base[fi] * shade[fi], 0, 255)))
    buf = io.BytesIO(); img.save(buf, format="PNG"); return buf.getvalue()
