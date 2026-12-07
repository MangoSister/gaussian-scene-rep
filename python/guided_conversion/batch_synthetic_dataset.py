"""Batch-process every GLTF/GLB asset in a directory by invoking
blender_synthetic_dataset.py on each one.

Each input model produces a sibling output directory named after the model
stem (e.g. sir_frog.glb -> <output_root>/sir_frog/{train,test, transforms_*.json}).
The defaults match blender_synthetic_dataset.py.

Usage:
  python batch_synthetic_dataset.py \
    --blender path/to/blender.exe \
    --assets_dir path/to/models \
    --output_root path/to/datasets \
    --hdri_dir path/to/hdri
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


SCRIPT_PATH = Path(__file__).parent / "blender_synthetic_dataset.py"


def find_models(assets_dir: Path):
    return sorted(
        [p for p in assets_dir.iterdir()
         if p.is_file() and p.suffix.lower() in (".glb", ".gltf")]
    )


def run_one(blender: str, model: Path, output_dir: Path, forwarded_args: list[str]):
    cmd = [
        # --python-exit-code: Blender otherwise exits with 0 when the script raises.
        blender, "-b", "--python-exit-code", "1", "-P", str(SCRIPT_PATH), "--",
        "--gltf", str(model),
        "--output_dir", str(output_dir),
        *forwarded_args,
    ]
    print(">>", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    return subprocess.call(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blender", default="blender",
                        help="Path to the Blender executable.")
    parser.add_argument("--assets_dir", required=True,
                        help="Directory containing .glb/.gltf models.")
    parser.add_argument("--output_root", required=True,
                        help="Output root; per-model dirs are created under it.")
    parser.add_argument("--hdri_dir", required=True,
                        help="Directory with train/ (exactly 1 HDRI) and "
                             "test/ (N extra HDRIs) subdirectories.")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip a model if its output dir already has "
                             "transforms_train.json.")
    parser.add_argument("--continue_on_error", action="store_true",
                        help="If a model fails, log and continue with the next.")

    # Forwarded to blender_synthetic_dataset.py.
    parser.add_argument("--resolution", type=int, default=1200)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--num_main", type=int, default=100)
    parser.add_argument("--num_close", type=int, default=100)
    parser.add_argument("--num_test", type=int, default=30)
    parser.add_argument("--radius_main", type=float, default=4.0)
    parser.add_argument("--radius_close", type=float, default=1.5)
    parser.add_argument("--focal_length", type=float, default=50.0)
    parser.add_argument("--sensor_width", type=float, default=32.0)
    parser.add_argument("--model_scale", type=float, default=2.0)
    parser.add_argument("--close_jitter_deg", type=float, default=20.0)
    parser.add_argument("--test_elevation_deg", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    assets_dir = Path(args.assets_dir).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if not SCRIPT_PATH.exists():
        sys.exit(f"renderer script not found: {SCRIPT_PATH}")

    models = find_models(assets_dir)
    if not models:
        sys.exit(f"no .glb/.gltf files found under {assets_dir}")

    forwarded = [
        "--hdri_dir", str(Path(args.hdri_dir).resolve()),
        "--resolution", str(args.resolution),
        "--samples", str(args.samples),
        "--num_main", str(args.num_main),
        "--num_close", str(args.num_close),
        "--num_test", str(args.num_test),
        "--radius_main", str(args.radius_main),
        "--radius_close", str(args.radius_close),
        "--focal_length", str(args.focal_length),
        "--sensor_width", str(args.sensor_width),
        "--model_scale", str(args.model_scale),
        "--close_jitter_deg", str(args.close_jitter_deg),
        "--test_elevation_deg", str(args.test_elevation_deg),
        "--seed", str(args.seed),
    ]

    print(f"Found {len(models)} model(s) under {assets_dir}:")
    for m in models:
        print(f"  - {m.name}")
    print(f"Writing to {output_root}")
    print()

    failures = []
    t_total = time.time()
    for i, model in enumerate(models, 1):
        out_dir = output_root / model.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        marker = out_dir / "transforms_train.json"
        if args.skip_existing and marker.exists():
            print(f"[{i}/{len(models)}] skip {model.name} (already has {marker.name})")
            continue

        print(f"[{i}/{len(models)}] {model.name} -> {out_dir}")
        t0 = time.time()
        rc = run_one(args.blender, model, out_dir, forwarded)
        dt = time.time() - t0
        if rc != 0:
            failures.append((model.name, rc))
            print(f"[{i}/{len(models)}] FAILED ({rc}) after {dt:.1f}s: {model.name}")
            if not args.continue_on_error:
                sys.exit(rc)
        else:
            print(f"[{i}/{len(models)}] OK in {dt:.1f}s: {model.name}")

    print()
    print(f"Total elapsed: {time.time() - t_total:.1f}s")
    if failures:
        print("Failures:")
        for name, rc in failures:
            print(f"  - {name} (exit {rc})")
        sys.exit(1)


if __name__ == "__main__":
    main()
