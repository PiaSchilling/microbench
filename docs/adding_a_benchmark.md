# Adding a benchmark

How to write a new benchmark so that `build.sh`, `run_suite.sh`, the monitoring and the analysis
scripts take it up without changes. The binding rules are in `docs/benchmark_contract.md`; this
guide is the short path through them. A complete, minimal example to copy:
`src/experimental/example_scale.cpp` (STREAM Scale, fp64/fp32, `--blocks`, `--values`).

## Steps

1. **Copy the example** to `src/<name>.cpp`. The file name is the benchmark name (letters, digits,
   `_`); it is also the name of the binary and the name used in `config/runs.cfg`.
2. **Metadata block** at the very top (contract section 3): set `benchmark=<name>`, `level`,
   `component`, a one-line `description`, `tags`, `version=0.1.0`, `precisions` (if the benchmark
   has `--precision`), and one `param.<name>=<default>|<valid values>|<effect>` line per option.
3. **Kernel**: replace `scale_kernel`. Only the kernel and its launch parameters are really new;
   keep everything around it.
4. **Arguments** (contract section 4): every option as `--key value`; `--duration` is required;
   `--check` validates the arguments and returns 0/1 without touching the GPU; common options go
   through `common_option(...)` from `src/common/bench.h`.
5. **Output** (contract section 5): exactly one flat JSON line on stdout with the required fields;
   everything for humans on stderr.
6. **Run lines**: add the runs to `config/runs.cfg` (label `<name>_<level or precision>_<suffixes>`,
   `--duration {DURATION}`).
7. **Test**: `./build.sh <name>`, then `./run_suite.sh --mode check --only '<name>*'` (checks
   arguments, metadata and the output contract), then `--mode profile` for counters and telemetry.
8. **Document** the benchmark in `docs/benchmarks.md` (purpose, kernel, expected and measured
   values, history).

## Checklist

| | Rule | Contract |
|---|---|---|
| ☐ | One file `src/<name>.cpp` + `#include "common/bench.h"`; no other includes from the suite, no external libraries | 1 |
| ☐ | Metadata block is the first thing in the file; `benchmark=` equals the file name | 3 |
| ☐ | Every option documented as `param.*`; every documented default is accepted by `--check` | 3 |
| ☐ | `--duration` required; `--key value` pairs only; unknown or invalid values → message on stderr, exit 1 | 4 |
| ☐ | `--check` returns before any GPU call | 4 |
| ☐ | Always device 0 (the wrapper sets `HIP_VISIBLE_DEVICES`) | 4 |
| ☐ | `--blocks` via `common_option` and `grid_blocks(common, <own grid>)`, if the grid can vary | 4 |
| ☐ | `--values` only if the input data come from memory filled before the timed loop (`common.allow_values = true`; fill with `fill_bytes` / `fill_numbers<T>` / `number_value<T>`) | 4 |
| ☐ | Warmup launch before the timed loop | 6 |
| ☐ | Timed loop = ROI: launch until `duration` is reached, at least once; `steady_clock` and `system_clock` taken right around it | 6 |
| ☐ | One launch much shorter than `duration` (well below a second) | 6 |
| ☐ | Verification after the ROI; `verify_ok` true/false, or `null` without verification | 5, 6 |
| ☐ | Random values only with a fixed seed | 6 |
| ☐ | Exactly one JSON line on stdout with: `runtime_s`, `iterations`, `roi_start/end_unix`, `roi_start/end_mono_ns`, `e_pci_bus_id`, `a_gflop`, `a_gbyte`, `a_intensity`, `d_gflop_per_s`, `d_gbyte_per_s`, `verify_ok` | 5 |
| ☐ | `d_* = a_* / runtime_s`, `a_intensity = a_gflop / a_gbyte`; `a_gbyte` = bytes the algorithm needs (not what the hardware moves) | 5 |
| ☐ | Effective values that may differ from the request as `e_` fields (`e_blocks`, `e_threads`, `e_values`, sizes); no `m_` fields | 5 |
| ☐ | Exit code 0 ok, 1 error, 2 variant not supported on this hardware, 3 verification failed | 7 |

## Common pitfalls

- **The compiler removes the work.** Results that are never stored are optimised away. Store a
  result (e.g. one value per thread, or only if it equals an impossible value), or use an empty
  `asm volatile` that "uses" the registers. Check the disassembly (`--save-temps`) once.
- **One-round grids.** A grid with exactly as many blocks as fit at once leaves CUs idle at the
  end of every launch (tail effect). The suite uses 128 blocks per CU.
- **Launch too long or too short.** Too long: the ROI overshoots `duration`. Too short: launch
  overhead dominates. Aim for about 0.1–0.2 s per launch.
- **Data values change the power.** inf/NaN/subnormal values, or values that never change, can
  shift the power by 10–30 % at the same utilisation (`docs/benchmarks.md#data-values---values-level-2`).
  Keep values bounded and say in the docs what they are.
- **Integer overflow in index arithmetic** for large arrays: use `size_t` for indices above 2^31.
