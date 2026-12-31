"""保存精选 dual 案例（config + stats + OBJ）与多视角证据渲染。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dimensional_typography import service, io  # noqa: E402
from dimensional_typography.evaluate import dual_view_score  # noqa: E402
from dimensional_typography.raster import render_mask  # noqa: E402
from dimensional_typography.fonts import default_font_path  # noqa: E402
from render_views import render_contact  # noqa: E402

CASES = [
    ("AB_dual", "A", "B", 85.0, [0.85, 1.1]),
    ("OO_dual", "O", "O", 85.0, [0.85, 1.1]),
    ("HE_dual", "H", "E", 85.0, [0.85, 1.1]),
    ("AB_dual_phi100", "A", "B", 100.0, [0.9, 1.0]),
]


def main():
    font = default_font_path()
    out_dir = Path("results/cases")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ta, tb, phi, scale in CASES:
        cfg = {"text_a": ta, "text_b": tb, "font": font, "geometry": "dual",
               "target_dim": 3, "dual_phi": phi, "dual_scale_b": scale,
               "dual_offset_b": [0.0, 0.0], "dual_res3": 96, "dual_res": 48}
        r = service.build_experiment(cfg)
        verts = np.array(r["vertices"]); faces = np.array(r["faces"])
        io.write_obj(out_dir / f"{name}.obj", verts, faces)
        (out_dir / f"{name}.json").write_text(json.dumps(
            {"config": cfg, "stats": r["stats"]}, indent=1, ensure_ascii=False))
        ma = render_mask(ta, font, 48); mb = render_mask(tb, font, 48)
        sc = dual_view_score(verts, faces, ma, mb, n_dirs=120, grid=40)
        print(name, "verts", len(verts), "faces", len(faces), sc)
        render_contact(verts, faces, f"evidence/case_{name}.png",
                       title=f"{ta} x {tb} dual phi={phi} scale={scale}")


if __name__ == "__main__":
    main()
