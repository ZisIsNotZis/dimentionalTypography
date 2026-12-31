"""spine 家族两阶段细化：φ×scale 粗扫 -> top5 × offset -> 高分辨率渲染。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dimensional_typography.raster import render_mask  # noqa: E402
from dimensional_typography.evaluate import dual_view_score  # noqa: E402
from dimensional_typography.fonts import default_font_path  # noqa: E402
from dual_intersect import build_dual, spine_rotation  # noqa: E402
from render_views import render_contact  # noqa: E402


def score(verts, faces, ma, mb, n_dirs=64, grid=32):
    if len(faces) == 0:
        return None
    sc = dual_view_score(verts, faces, ma, mb, n_dirs=n_dirs, grid=grid)
    return sc


def main():
    font = default_font_path()
    ma = render_mask("A", font, res=48)
    mb = render_mask("B", font, res=48)
    stage1 = []
    for deg in range(70, 131, 5):
        for sx in (0.85, 0.9, 0.95, 1.0, 1.05):
            for sy in (0.9, 1.0, 1.1):
                v, f = build_dual(ma, mb, spine_rotation(np.radians(deg)),
                                  (sx, sy), res3=56)
                sc = score(v, f, ma, mb)
                if sc:
                    stage1.append((sc.get("dual_pair") or 0, sc["best_A"],
                                   sc["best_B"], deg, sx, sy))
    stage1.sort(reverse=True)
    print("stage1 top 6:")
    for r in stage1[:6]:
        print(f"  dual={r[0]} A={r[1]} B={r[2]} phi={r[3]} scale=({r[4]},{r[5]})")

    stage2 = []
    for _, _, _, deg, sx, sy in stage1[:5]:
        for dx in (-0.1, 0.0, 0.1):
            for dy in (-0.1, 0.0, 0.1):
                v, f = build_dual(ma, mb, spine_rotation(np.radians(deg)),
                                  (sx, sy), res3=64, offset_b=(dx, dy))
                sc = score(v, f, ma, mb, n_dirs=80, grid=36)
                if sc:
                    stage2.append((sc.get("dual_pair") or 0, sc["best_A"],
                                   sc["best_B"], deg, sx, sy, dx, dy))
    stage2.sort(reverse=True)
    print("\nstage2 top 6:")
    for r in stage2[:6]:
        print(f"  dual={r[0]} A={r[1]} B={r[2]} phi={r[3]} scale=({r[4]},{r[5]}) "
              f"offset=({r[6]},{r[7]})")

    # 高分辨率渲染 top 3
    for i, r in enumerate(stage2[:3]):
        _, _, _, deg, sx, sy, dx, dy = r
        v, f = build_dual(ma, mb, spine_rotation(np.radians(deg)), (sx, sy),
                          res3=112, offset_b=(dx, dy))
        render_contact(v, f, f"evidence/dual_fine_{i}.png",
                       title=f"A x B phi={deg} scale=({sx},{sy}) off=({dx},{dy})")
        print(f"rendered fine {i}: verts={len(v)} faces={len(f)}")

    Path("evidence/dual_fine.json").write_text(json.dumps(
        {"stage1": stage1[:10], "stage2": stage2[:10]}, indent=1))


if __name__ == "__main__":
    main()
