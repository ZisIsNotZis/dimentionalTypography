"""命令行：构建模型、导出、联系表。

python -m dimensional_typography.cli build -a A -b B --geometry contour --reduction pca --out results/cases/AB.obj
python -m dimensional_typography.cli batch --out results/contact_sheet_26x26.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import fonts as F, io as I
from .lab_server import batch_contact_sheet
from .preview import render_mesh_png, render_points_png
from .service import build_experiment


def _write_preview(result: dict, out_path: str) -> str:
    verts = np.array(result["vertices"]); faces = np.array(result["faces"])
    png_path = str(Path(out_path).with_suffix(".png"))
    if verts.shape[1] == 3 and len(faces):
        data = render_mesh_png(verts, faces, np.array(result["groups"]))
    else:
        data = render_points_png(verts)
    Path(png_path).write_bytes(data)
    return png_path


def cmd_build(args) -> None:
    cfg = {"text_a": args.a, "text_b": args.b, "font": args.font,
           "resolution": args.resolution, "geometry": args.geometry,
           "reduction": args.reduction, "target_dim": args.target_dim,
           "seed": args.seed, "loop_res": args.loop_res,
           "voxel_res": args.voxel_res, "primary_only": args.primary_only,
           "perplexity": args.perplexity}
    result = build_experiment(cfg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    verts = np.array(result["vertices"]); faces = np.array(result["faces"])
    if verts.shape[1] == 3 and len(faces):
        if args.out.endswith(".stl"):
            I.write_stl(args.out, verts, faces)
        elif args.out.endswith(".ply"):
            I.write_ply(args.out, verts, faces)
        else:
            I.write_obj(args.out, verts, faces, np.array(result["groups"]))
    elif args.out.endswith(".svg"):
        I.write_svg_points(args.out, verts)
    else:
        raise SystemExit("2D 结果请用 --out *.svg，或改为 target_dim=3")
    Path(str(Path(args.out).with_suffix(".json"))).write_text(
        json.dumps({"config": cfg, "stats": result["stats"],
                    "basis": result["basis"]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    png = _write_preview(result, args.out)
    print(f"wrote {args.out} ({len(verts)} verts, {len(faces)} faces) + {png}")
    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))


def cmd_batch(args) -> None:
    result = batch_contact_sheet({"font": args.font, "resolution": args.resolution,
                                  "seed": args.seed})
    import base64
    data = base64.b64decode(result["png"].split(",", 1)[1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(data)
    print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Dimensional Typography CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("-a", default="A"); b.add_argument("-b", default="B")
    b.add_argument("--font", default=None)
    b.add_argument("--resolution", type=int, default=24)
    b.add_argument("--geometry", default="contour",
                   choices=["contour", "region", "hybrid", "points"])
    b.add_argument("--reduction", default="pca",
                   choices=["pca", "mds", "random", "axes", "sumdiff", "rotate",
                            "tsne", "isomap"])
    b.add_argument("--target-dim", type=int, default=3, choices=[2, 3])
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--loop-res", type=int, default=48)
    b.add_argument("--voxel-res", type=int, default=48)
    b.add_argument("--perplexity", type=float, default=30)
    b.add_argument("--primary-only", action="store_true")
    b.add_argument("--out", default="results/cases/AB.obj")
    b.set_defaults(func=cmd_build)
    bt = sub.add_parser("batch")
    bt.add_argument("--font", default=None)
    bt.add_argument("--resolution", type=int, default=20)
    bt.add_argument("--seed", type=int, default=42)
    bt.add_argument("--out", default="results/contact_sheet_26x26.png")
    bt.set_defaults(func=cmd_batch)
    args = ap.parse_args()
    if args.font is None:
        args.font = F.default_font_path()
    args.func(args)


if __name__ == "__main__":
    main()
