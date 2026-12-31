"""模型与 2D 结果导出：OBJ / STL / PLY / SVG。"""
from __future__ import annotations

import struct

import numpy as np


def write_obj(path: str, verts: np.ndarray, faces: np.ndarray,
              groups: np.ndarray | None = None) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# dimensional-typography export\n")
        for v in np.asarray(verts, float):
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if groups is not None and len(groups):
            current = None
            for gi, f in enumerate(faces):
                g = int(groups[f[0]]) if len(groups) >= len(faces) or len(groups) == len(verts) else 0
                if g != current:
                    fh.write(f"g pair_{g}\n")
                    current = g
                fh.write(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")
        else:
            for f in faces:
                fh.write(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")


def write_stl(path: str, verts: np.ndarray, faces: np.ndarray) -> None:
    verts = np.asarray(verts, float); faces = np.asarray(faces, int)
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 0, normals / np.maximum(norms, 1e-12), 0.0)
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80)
        fh.write(struct.pack("<I", len(tri)))
        for n, t in zip(normals, tri):
            fh.write(struct.pack("<12fH", *(list(n) + list(t.ravel())), 0))


def write_ply(path: str, verts: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(verts)}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write(f"element face {len(faces)}\n")
        fh.write("property list uchar int vertex_indices\nend_header\n")
        for v in np.asarray(verts, float):
            fh.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in faces:
            fh.write(f"3 {int(f[0])} {int(f[1])} {int(f[2])}\n")


def write_svg_points(path: str, points2d: np.ndarray, size: int = 512,
                     color: str = "#38bdf8") -> None:
    pts = np.asarray(points2d, float)
    pts = (pts - pts.min(axis=0)) / np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-9)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
                 f'viewBox="0 0 {size} {size}"><rect width="100%" height="100%" fill="#0b1220"/>')
        for x, y in pts:
            fh.write(f'<circle cx="{x*size:.1f}" cy="{(1-y)*size:.1f}" r="1.2" fill="{color}"/>')
        fh.write("</svg>\n")
