#!/usr/bin/env python3
"""Verify the interior of one fixed NetCDF nest against full-domain output.

Run with Python 3, netCDF4 and NumPy. Use a full-domain file and the
corresponding compact history chunk written at the same model times.
The reference may come from a different run of the same executable.
"""
from argparse import ArgumentParser
from pathlib import Path

import netCDF4 as nc
import numpy as np


def check(full_path, compact_path):
    with nc.Dataset(full_path) as a, nc.Dataset(compact_path) as b:
        for f in (a, b):
            f.set_auto_maskandscale(False)
        np.testing.assert_array_equal(a["ocean_time"][:], b["ocean_time"][:])
        times = len(a.dimensions["ocean_time"])
        if not times or a["ocean_time"].units != b["ocean_time"].units:
            raise ValueError("Output times are empty or use different reference dates")
        if set(a.variables) != set(b.variables):
            raise ValueError("Output variable sets differ")
        np.testing.assert_array_equal(a["CellSize"][0], b["CellSize"][0])
        lo = b["Geom.smallend"][0] - a["Geom.smallend"][0]
        hi = a["Geom.bigend"][0] - b["Geom.bigend"][0]
        if (lo < 0).any() or (hi < 0).any() or (lo[2], hi[2]) != (0, 0):
            raise ValueError("Compact grid is outside the reference grid")
        if not any(lo + hi):
            raise ValueError("This test needs a proper subset of the full domain")
        for key, shift in (("probLo", lo), ("probHi", -hi)):
            np.testing.assert_allclose(b[key][:], a[key][:] + shift * a["CellSize"][0],
                                       rtol=5e-13, atol=1e-9, err_msg=key)
        checked = set()
        for key, v in b.variables.items():
            ref = a[key]
            if ref.dimensions != v.dimensions or ref.dtype != v.dtype:
                raise ValueError(f"Inconsistent type or dimension order for {key}")
            if key in ("probLo", "probHi", "Geom.smallend", "Geom.bigend", "CellSize"):
                continue
            aa, bb = [], []
            timed = "ocean_time" in v.dimensions
            for dim in v.dimensions:
                if dim == "ocean_time":
                    continue
                if dim.startswith(("xi_", "eta_")):
                    axis = 0 if dim.startswith("xi_") else 1
                    n = len(b.dimensions[dim])
                    if n + lo[axis] + hi[axis] != len(a.dimensions[dim]):
                        raise ValueError(f"Bad crop for {dim}")
                    aa.append(slice(1 + lo[axis], n - 1 + lo[axis]))
                    bb.append(slice(1, n - 1))
                else:
                    aa.append(slice(None))
                    bb.append(slice(None))
            if timed and v.dimensions[0] != "ocean_time":
                raise ValueError(f"Unexpected record dimension for {key}")
            for it in range(times if timed else 1):
                rec = (it,) if timed else ()
                x = ref[rec + tuple(aa)]
                y = v[rec + tuple(bb)]
                np.testing.assert_array_equal(x, y, err_msg=f"{key} record {it}")
            checked.add(key)
        required = {"zeta", "ubar", "vbar", "u", "v", "h", "pm", "pn",
                    "mask_rho", "mask_u", "mask_v", "ocean_time"}
        if not required.issubset(checked):
            raise ValueError(f"Missing fields {required - checked}")
        print(f"{times} records, {len(checked)} variables, origin shift {tuple(map(int, lo))}")
        print(f"{full_path.stat().st_size} bytes full, {compact_path.stat().st_size} bytes compact")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("compact", type=Path)
    args = parser.parse_args()
    check(args.full, args.compact)
