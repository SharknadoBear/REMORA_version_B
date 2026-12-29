# Compact NetCDF output for fixed nests

Set `remora.netcdf_compact_nest = true` for a static refined patch.
Each refined file covers the smallest box containing the level's grids.
Level zero keeps the standard full domain. Without the switch all levels
keep the default full domain. The writer fills gaps within each box.
Field-based and time-dependent refinement criteria are rejected in compact
mode. Preserve the footprint and output mode when continuing a history.

## Reproduce the analytic test

Build `remora_exec` with MPI and PnetCDF. Use Python 3 with netCDF4 and
NumPy. From an empty working directory, with `SRC` set to the repository
root and `EXE` pointing to the built executable, run the following command.

```bash
bash "$SRC/Tests/perf/compact_nest/run_analytic.sh" "$EXE" mpiexec -n 1
```

The launcher and options after the executable are optional. Choose a
launcher appropriate for your MPI installation. A CUDA build needs a GPU.
The script combines the existing DogboneAnalytic inputs and the NetCDF
test additions, sets a 25-step output interval and creates two directories
named `full` and `compact`. It uses the same executable for both runs and
compares the refined histories on common interior points. No external
grid, observations or forcing data are needed for this test. With one
A100 this test matched 33 child variables over five records at a nonzero
origin of (6, 0, 0). A separate comparison matched all 38 variables in
the two parent files.

## Columbia benchmark settings

`inputs.columbia` is the tested two-hour case. It requires the matching
grid, resting state and boundary forcing in `../common/grid.nc`,
`../common/rest.nc` and `../common/bry.nc`. These inputs are external.
For a full run change `remora.max_step` from 600 to 122400 and
`remora.check_int` from -1 to 7200. The parent step is 12 s with
`ndtfast = 16`. The child subcycles three times at 4 s per step. The
two grids have ten layers and exchange information in both directions.
The model starts from rest on 19 August 2022 UTC.

Use one MPI rank on one 80 GB A100, double precision, PnetCDF and a
release build with profiling and OpenMP disabled. The tested environment
used GNU 14, CUDA 13.2, Cray MPICH 9.1.0, Cray Parallel-NetCDF 1.12.3.21
and AMReX `49e10e1`. The same-fork reference uses the identical executable
with the compact flag omitted. Preserve `remora.cf_2d_fill_cache = 1`,
`amr.regrid_int = -1` and `amr.max_grid_size = 560` in both cases.

Run the two settings in separate sibling directories under the same
parent as `common`. Then compare the corresponding files.

```bash
python3 "$SRC/Tests/check_compact_nest.py" full/cr_his00000_d02.nc compact/cr_his00000_d02.nc
```

The checker compares time, cell spacing, origin, extent, physical bounds,
variable types and all values on the shared interior. It excludes the
outer ring on horizontal dimensions. For this case the refined interior
is 288 by 240 cells with a logical origin of (288, 576, 0). Read
`Geom.smallend` before relating file indices to the full domain.

## Results on Perlmutter

Three paired runs alternated order on the same A100. Elapsed time spans
the solver launch through exit including history output. Each run produced
13 records at ten-minute intervals.

| Child output | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) | File bytes |
|---|---:|---:|---:|---:|---:|
| Full domain | 50.89 | 49.22 | 47.41 | 49.22 | 4,903,420,604 |
| Compact | 40.55 | 45.07 | 39.74 | 40.55 | 213,098,684 |

The ratio of medians was **1.21×** with **95.65% less child storage**.
Individual speedups ranged from 1.09× to 1.25×. All 35 checked variables
matched exactly over the common interior. A separate restart at step 50
reproduced the uninterrupted wet state through step 100 on both levels.
A time-dependent refinement criterion was rejected as expected.

The full 17-day nested workflow took 7,537 s on one A100, compared with
36,576 s for historical REMORA `8f1f606`. That 4.85× ratio includes
upstream numerical changes and boundary caching, fixed-grid settings,
layout and output. Only the paired experiment isolates this writer.
The upgrade changes the historical solution slightly. Over 14 days after
spin-up, surface RMS changes from the historical REMORA run were 0.0247 mm
on the parent and 0.0196 mm on the child. Maximum local 3D component
changes reached 0.021 m/s. No speedup or file-size ratio is universal.

ROMS on one CPU node took 13,679 s with 32 MPI ranks and an 8 by 4 tile
layout on both grids. Its executable was unchanged. The two grids matched
the archived 128-rank wet state exactly at all 2,449 times for surface
height, depth-mean u and v, and 3D u and v. The REMORA and ROMS surface
RMS differences were 6.51 mm and 1.06 mm on the parent and child during
the 14-day evaluation. Individual 3D velocity differences reached 0.492 m/s
offshore on the parent. A dedicated replay from the 27 August checkpoint
with caching switched off reproduced every wet field through 23:50 UTC.
These cross-model differences cannot be interpreted as numerical error
of the compact writer.
