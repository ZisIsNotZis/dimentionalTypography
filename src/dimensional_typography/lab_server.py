"""交互实验室服务：stdlib ThreadingHTTPServer + JSON API。

GET  /                 web/index.html
GET  /api/fonts        字体列表
POST /api/build        构建一次实验（带内存缓存）
POST /api/batch        26×26 联系表（2D 密度）
静态：/web/*           前端资源
导出在前端完成（OBJ/STL/PLY 由浏览器生成），服务端不持有模型文件。
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from . import fonts as F
from . import product as P
from . import raster as R
from . import reduce as D
from .preview import density_png
from .service import build_experiment

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
_cache: dict[str, dict] = {}
_lock = threading.Lock()


def _cache_key(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_cached(cfg: dict) -> dict:
    key = _cache_key(cfg)
    with _lock:
        if key in _cache:
            return _cache[key]
    result = build_experiment(cfg)
    with _lock:
        if len(_cache) > 48:  # 简单上限
            _cache.clear()
        _cache[key] = result
    return result


def batch_contact_sheet(cfg: dict) -> dict:
    """26×26：每格渲染真正的 3D 轮廓环面（contour + PCA，低分辨率）。

    与旧版 2D 点云密度图不同：这里每格都是 3D mesh 的画家渲染
    （与离线 preview.py 同一渲染约定），可直接观察几何而非密度。
    """
    from .preview import render_mesh_png
    from . import contours as C, product as P
    font_path = cfg.get("font") or F.default_font_path()
    res = int(cfg.get("resolution", 16))
    loop_res = int(cfg.get("loop_res", 8))
    cell = int(cfg.get("cell", 48))
    letters = [chr(ord("A") + i) for i in range(26)]
    loops = {}
    for ch in letters:
        try:
            loops[ch] = C.extract_loops(R.render_mask(ch, font_path, res))
        except Exception:
            loops[ch] = []
    sheet = Image.new("RGB", (26 * cell, 26 * cell), (11, 18, 32))
    for i, a in enumerate(letters):
        for j, b in enumerate(letters):
            if not loops[a] or not loops[b]:
                continue
            try:
                mesh = P.contour_mesh(loops[a], loops[b], loop_res, False)
                basis, info = D.make_basis("pca", points=mesh.vertices, k=3)
                proj = D.project(mesh.vertices, basis, info.get("center"))
                proj, _ = D.normalize_to_unit(proj)
                img = Image.open(io.BytesIO(
                    render_mesh_png(proj, mesh.faces, mesh.groups, size=cell)))
                sheet.paste(img, (j * cell, i * cell))
            except Exception:
                continue
    buf = io.BytesIO(); sheet.save(buf, format="PNG")
    return {"png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "letters": letters, "resolution": res}


def list_cases() -> list[dict]:
    """已保存案例的配置与统计（results/cases/*.json），供案例库浏览。"""
    out = []
    cases_dir = Path(__file__).resolve().parents[2] / "results" / "cases"
    if not cases_dir.is_dir():
        return out
    for path in sorted(cases_dir.glob("*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({"name": path.stem, "config": d.get("config", {}),
                    "stats": {k: d.get("stats", {}).get(k) for k in
                              ("text_a", "text_b", "geometry", "reduction",
                               "target_dim", "vertex_count_4d", "face_count_4d",
                               "distance_correlation", "elapsed_s")}})
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # 静默
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/api/fonts":
            self._json({"fonts": [f.to_dict() for f in F.get_fonts()],
                        "default": F.default_font_path()})
            return
        if path == "/api/cases":
            self._json({"cases": list_cases()})
            return
        if path in ("/", "/index.html"):
            self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path.startswith("/web/"):
            target = WEB_DIR / path[len("/web/"):]
            if target.is_file() and WEB_DIR in target.resolve().parents:
                ctype = {".js": "text/javascript", ".css": "text/css",
                         ".html": "text/html", ".png": "image/png"}.get(target.suffix, "application/octet-stream")
                self._send(200, target.read_bytes(), ctype)
                return
        self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        path = self.path.split("?")[0]
        try:
            length = int(self.headers.get("Content-Length", "0"))
            cfg = json.loads(self.rfile.read(length) or b"{}")
        except Exception as exc:
            self._json({"error": f"请求解析失败：{exc}"}, 400)
            return
        try:
            if path == "/api/build":
                self._json(build_cached(cfg))
            elif path == "/api/batch":
                self._json(batch_contact_sheet(cfg))
            else:
                self._json({"error": "未知接口"}, 404)
        except Exception as exc:
            self._json({"error": str(exc)}, 400)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Dimensional Typography 实验室")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dimensional Typography lab → http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
