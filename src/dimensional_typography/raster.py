"""字形栅格化。

高分辨率渲染后盒式降采样到 res×res，再阈值化。坐标约定：y 向上，
归一化到 [-1, 1]（以画布为基准，保留不同字形的相对大小，如 'i' < 'H'）。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        # TTC：PIL 默认 index=0；个别字体需显式 index，失败则回退
        return ImageFont.truetype(path, size, index=0)


def render_mask(text: str, font_path: str, res: int = 24,
                supersample: int = 4, threshold: float = 0.5) -> np.ndarray:
    """返回 (res, res) bool 掩码，行 0 为顶部。"""
    if not text:
        raise ValueError("text 为空")
    img_size = int(res) * int(supersample)
    margin = max(2, supersample)  # 超采样像素
    size = img_size
    font = load_font(font_path, size)
    probe = Image.new("L", (img_size, img_size))
    draw = ImageDraw.Draw(probe)
    for _ in range(8):
        bbox = draw.textbbox((0, 0), text, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        avail = img_size - 2 * margin
        if w <= avail and h <= avail and w > 0 and h > 0:
            break
        scale = avail / max(w, h, 1) * 0.98
        size = max(8, int(size * scale))
        font = load_font(font_path, size)
    img = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    x = (img_size - (bbox[2] - bbox[0])) / 2 - bbox[0]
    y = (img_size - (bbox[3] - bbox[1])) / 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=255)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # 盒式降采样
    arr = arr.reshape(res, supersample, res, supersample).mean(axis=(1, 3))
    return arr >= threshold


def mask_points(mask: np.ndarray) -> np.ndarray:
    """前景像素中心 -> (N, 2) 坐标，x 右、y 上，范围 [-1, 1]。"""
    res = mask.shape[0]
    rows, cols = np.nonzero(mask)
    x = (cols.astype(np.float64) + 0.5) / res * 2 - 1
    y = 1 - (rows.astype(np.float64) + 0.5) / res * 2
    return np.column_stack([x, y])


def mask_png_bytes(mask: np.ndarray, scale: int = 8) -> bytes:
    """掩码放大为 PNG（最近邻），供前端展示原始字形。"""
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    img = img.resize((mask.shape[0] * scale, mask.shape[1] * scale),
                     Image.NEAREST)
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 输入泛化：字体覆盖检测、自适应分辨率。
# ---------------------------------------------------------------------------

def font_covers(font_path: str, text: str, res: int = 16) -> bool:
    """字体是否真正覆盖 text（缺字时 PIL 渲染 .notdef 占位框）。

    判定：text 的掩码与两个非字符探针（U+10FFFE / U+10FFFF，
    任何字体都不含字形，恒渲染 .notdef 占位框）是否完全相同；
    相同即判定未覆盖。"""
    try:
        m_text = render_mask(text, font_path, res)
        probes = [render_mask("\U0010fffe", font_path, res),
                  render_mask("\U0010ffff", font_path, res)]
    except Exception:
        return False
    return not any(np.array_equal(m_text, p) for p in probes)


def cjk_font_path() -> str | None:
    import glob
    for pattern in ("/usr/share/fonts/**/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/**/*CJK*.ttc",
                    "/usr/share/fonts/**/*CJK*.otf"):
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            return hits[0]
    return None


def choose_font_for(text: str, default: str | None = None) -> str:
    """含 CJK 字符时优先用 CJK 字体（且确认覆盖），否则用默认字体。"""
    from . import fonts as F
    if any(0x3400 <= ord(ch) <= 0x9FFF or 0xF900 <= ord(ch) <= 0xFAFF
           for ch in text):
        cjk = cjk_font_path()
        if cjk and font_covers(cjk, text):
            return cjk
    return default or F.default_font_path()


def render_mask_adaptive(text: str, font_path: str, base_res: int = 24
                         ) -> tuple[np.ndarray, dict]:
    """自适应分辨率：比较 base 与 2×base 的轮廓数/前景占比/细笔画。

    结构不同（环数变化、前景占比漂移 > 2%、或存在 ≤1 个前景邻居的
    细笔画像素）时返回更细的掩码；否则返回 base。返回 (mask, info)。
    """
    from . import contours as C
    m1 = render_mask(text, font_path, base_res)
    m2 = render_mask(text, font_path, base_res * 2)
    loops1, loops2 = C.extract_loops(m1), C.extract_loops(m2)
    fg1, fg2 = float(m1.mean()), float(m2.mean())
    # 细笔画像素：前景像素的 4 邻居中前景 ≤ 1
    pad = np.pad(m1, 1)
    neigh = (pad[:-2, 1:-1].astype(int) + pad[2:, 1:-1].astype(int)
             + pad[1:-1, :-2].astype(int) + pad[1:-1, 2:].astype(int))
    thin = int(np.sum(m1 & (neigh <= 1)))
    need_finer = (len(loops1) != len(loops2)) or abs(fg1 - fg2) > 0.02 or thin > 0
    info = {"base_res": base_res, "used_res": base_res * 2 if need_finer else base_res,
            "loops_base": len(loops1), "loops_fine": len(loops2),
            "fg_base": round(fg1, 4), "fg_fine": round(fg2, 4),
            "thin_pixels": thin, "need_finer": bool(need_finer)}
    return (m2 if need_finer else m1), info
