#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate a tiny test Core ML model matching the NpuBench contract.

Runs on the macOS build machine / GitHub Actions runner (needs coremltools).
The model takes `input_ids` int32 [1, 4] and outputs `logits` float32 [1, 8]
so the iOS driver and benchmark UI can be validated end to end without a real
exported 4B/9B/27B model. It is not a performance or quality measurement.
"""

from __future__ import annotations

import pathlib
import shutil

import numpy as np


def main() -> int:
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4), dtype=types.int32)])
    def prog(input_ids):
        x = mb.cast(x=input_ids, dtype="fp32", name="ids_fp32")
        weight = mb.const(
            val=(np.arange(32, dtype=np.float32).reshape(8, 4) / 32.0),
            name="weight",
        )
        bias = mb.const(val=np.arange(8, dtype=np.float32), name="bias")
        return mb.linear(x=x, weight=weight, bias=bias, name="logits")

    model = ct.convert(
        prog,
        source="milinternal",
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
    )
    res_dir = pathlib.Path(__file__).resolve().parent / "NpuBenchApp" / "Resources"
    res_dir.mkdir(parents=True, exist_ok=True)
    out = res_dir / "model.mlpackage"
    if out.exists():
        shutil.rmtree(out)
    model.save(str(out))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
