"""字体发现：优先用 fontconfig（fc-list），回退到常见路径扫描。

返回的每个字体是一个 dict：{id, family, style, path}，id 即文件路径
（TTC 字体用 index=0）。前端据此让用户任意选字体；服务端 raster 用 PIL 打开。
"""
from __future__ import annotations

import glob
import os
import subprocess
from dataclasses import dataclass, asdict


@dataclass
class FontInfo:
    path: str
    family: str
    style: str

    @property
    def id(self) -> str:
        return self.path

    @property
    def label(self) -> str:
        return f"{self.family} — {self.style}"

    def to_dict(self) -> dict:
        return {"id": self.path, "path": self.path, "family": self.family,
                "style": self.style, "label": self.label}


_STYLE_RANK = [
    ("regular", 0), ("book", 1), ("roman", 2), ("normal", 3),
    ("medium", 4), ("semibold", 5), ("bold", 6), ("black", 7),
    ("italic", 8), ("oblique", 9),
]


def _style_rank(style: str) -> int:
    s = style.lower()
    for key, rank in _STYLE_RANK:
        if key in s:
            return rank
    return 20


def discover_fonts() -> list[FontInfo]:
    fonts: dict[tuple[str, str], FontInfo] = {}
    try:
        out = subprocess.run(
            ["fc-list", "--format=%{file}\t%{family}\t%{style}\n"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) < 3 or not parts[0]:
                continue
            path, family, style = parts[0], parts[1].split(",")[0].strip(), parts[2].strip()
            if not os.path.exists(path):
                continue
            key = (path, family)
            if key not in fonts or _style_rank(style) < _style_rank(fonts[key].style):
                fonts[key] = FontInfo(path, family, style)
    except Exception:
        pass
    if not fonts:  # 回退：扫常见目录
        for pattern in ("/usr/share/fonts/**/*.[tT][tT][fF]",
                        "/usr/share/fonts/**/*.otf",
                        os.path.expanduser("~/.local/share/fonts/**/*.[tT][tT][fF")):
            for path in glob.glob(pattern, recursive=True):
                fonts[(path, os.path.basename(path))] = FontInfo(
                    path, os.path.splitext(os.path.basename(path))[0], "Regular")
    # 常用字体优先，其余按家族名排序
    preferred = ["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif",
                 "Noto Sans CJK SC", "Noto Serif CJK SC", "Noto Sans", "Noto Serif",
                 "Arial", "Times New Roman", "Ubuntu", "Calibri"]
    def sort_key(f: FontInfo):
        try:
            return (preferred.index(f.family), _style_rank(f.style), f.path)
        except ValueError:
            return (len(preferred), _style_rank(f.style), f.family, f.path)
    return sorted(fonts.values(), key=sort_key)


_cache: list[FontInfo] | None = None


def get_fonts(refresh: bool = False) -> list[FontInfo]:
    global _cache
    if _cache is None or refresh:
        _cache = discover_fonts()
    return _cache


def default_font_path() -> str | None:
    for want in ("DejaVu Sans", "Liberation Sans", "Noto Sans"):
        for f in get_fonts():
            if f.family == want and "regular" in f.style.lower() or \
               f.family == want and "book" in f.style.lower():
                return f.path
    fonts = get_fonts()
    return fonts[0].path if fonts else None


def font_exists(path: str) -> bool:
    return bool(path) and os.path.exists(path)
