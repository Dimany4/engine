#!/usr/bin/env python3
"""Compile the matrix-multiply kernels of the engine's `xdna` executor.

One source, mlir-aie's `whole_array` matrix multiply, serves both NPU
generations: `--dev npu` is XDNA1 (Phoenix, Hawk Point) and `--dev npu2` is
XDNA2 (Strix, Strix Halo, Krackan). No NPU is needed to compile. Every shape
shares one array configuration, so a kernel directory holds one xclbin and one
instruction stream per shape.

Run it inside an environment with the `mlir_aie` and `llvm-aie` wheels and a
checkout of the mlir-aie release the wheel came from.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

DESIGN = "programming_examples/basic/matrix_multiplication/whole_array/whole_array.py"
COLUMNS = {"npu": 4, "npu2": 8}
# The tile each core multiplies: rows, inner size, columns.
TILE = (32, 64, 64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mlir_aie", type=Path, help="mlir-aie checkout")
    ap.add_argument("out", type=Path, help="kernel directory to write")
    ap.add_argument("--dev", choices=sorted(COLUMNS), required=True)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--ffn", type=int, default=4096)
    ap.add_argument("--rows", type=int, nargs="+", default=[128, 256, 512, 1024])
    ap.add_argument(
        "--bfp16",
        action="store_true",
        help="XDNA2 only: multiply in block floating point, faster and less exact",
    )
    args = ap.parse_args()
    if args.bfp16 and args.dev != "npu2":
        ap.error("--bfp16 needs --dev npu2")

    m, k, n = TILE
    h, f = args.hidden, args.ffn
    shapes = [(h, 3 * h), (h, h), (h, f), (f, h)]
    args.out.mkdir(parents=True, exist_ok=True)
    streams, config = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for rows in args.rows:
            for inner, cols in shapes:
                name = f"{rows}x{inner}x{cols}"
                xclbin = Path(tmp) / f"{name}.xclbin"
                insts = args.out / f"{name}.insts"
                cmd = [sys.executable, args.mlir_aie / DESIGN, "--dev", args.dev]
                cmd += ["--n-aie-cols", COLUMNS[args.dev]]
                cmd += ["-M", rows, "-K", inner, "-N", cols, "-m", m, "-k", k, "-n", n]
                cmd += ["--dtype_in", "bf16", "--dtype_out", "f32"]
                cmd += ["--emulate-bf16-mmul-with-bfp16", int(args.bfp16)]
                cmd += [f"--xclbin-path={xclbin}", f"--insts-path={insts}"]
                subprocess.run([str(c) for c in cmd], check=True)
                pdi = xclbin.with_suffix(".prj") / "main.pdi"
                digest = hashlib.sha256(pdi.read_bytes()).hexdigest()
                if config is None:
                    config = digest
                    (args.out / "mm.xclbin").write_bytes(xclbin.read_bytes())
                elif digest != config:
                    raise SystemExit(f"{name} needs a different array configuration")
                streams.append(dict(rows=rows, inner=inner, cols=cols, file=insts.name))
                print(name, flush=True)
    index = dict(
        target=args.dev,
        arithmetic="bfp16" if args.bfp16 else "bf16",
        xclbin="mm.xclbin",
        streams=streams,
    )
    (args.out / "kernels.json").write_text(json.dumps(index, indent=1) + "\n")


if __name__ == "__main__":
    main()
