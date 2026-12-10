# Benchmarks

Background, history and implementation notes of the benchmarks in `src/`. Each source file
only carries its metadata (contract Section 3) and a short description; the interface of all
benchmarks is described in `docs/benchmark_contract.md`.

| Benchmark | Level | Component | Measures |
|---|---|---|---|
| [fma](#fma) | 1 | VALU | peak vector throughput per precision |
| [mfma](#mfma) | 1 | Matrix Cores | peak matrix throughput per precision |
| [smfma](#smfma) | 1 | Matrix Cores (sparse) | peak sparse matrix throughput per precision |
| [read](#read) | 1 | L1, L2, LLC | read bandwidth per cache level (own kernel, 16-byte loads, no arithmetic) |
| [read_nt](#read_nt) | 1 | HBM | read bandwidth (non-temporal loads) |
| [write](#write) | 1 | L2, LLC, HBM | write bandwidth |
| [copy](#copy) | 1 | L2, LLC, HBM | bandwidth (read + write, same pattern) |
| [chase](#chase) | 1 | L1, L2, LLC, HBM | load latency per memory level (reference value) |
| [shared_read](#shared_read) | 1 | LDS | LDS read bandwidth |
| [shared_write](#shared_write) | 1 | LDS | LDS write bandwidth |
| [shared_copy](#shared_copy) | 1 | LDS | LDS bandwidth, read + write |
| [shared_chase](#shared_chase) | 1 | LDS | LDS load latency (reference value) |
| [read_compute](#read_compute) | 2 | VALU + L1, L2, LLC, HBM | arithmetic intensity sweep and operation type (`--ops_per_element`, `--op`) |
| [gather](#gather) | 2 | L1, L2, LLC, HBM | irregular reads (strided or random order; L1 set conflicts) |
| [scatter](#scatter) | 2 | L2, LLC, HBM | irregular writes (strided or random order) |
| [shared_strided](#shared_strided) | 2 | LDS | LDS bank conflicts (`--stride_words`) |
| [gemm](#gemm) | 3 | VALU, LDS, memory | dense linear algebra; load shifted between memory and compute via K |
| [srad](#srad) | 3 | L1, L2, LLC, HBM, VALU | structured grids: speckle reducing anisotropic diffusion (application as in OpenDwarfs) |
| [spmv](#spmv) | 3 | L1, L2, LLC, HBM | sparse linear algebra: CSR matrix-vector multiply, one thread per row (application as in OpenDwarfs) |
| [lavamd](#lavamd) | 3 | VALU, LDS | n-body: particle interactions within neighbour boxes (Rodinia lavaMD) |
| [bfs](#bfs) | 3 | L2, LLC, HBM | graph traversal: breadth-first search, level by level (application as in OpenDwarfs/Rodinia) |
| [fft](#fft) | 3 | L1, L2, LLC, HBM, LDS, VALU | spectral methods: many 512-point FFTs (OpenDwarfs fft, after the SHOC original) |
| [reuse](#reuse) | ref | L1, L2, LLC | reference only: rocprof-compute cache kernel, for comparison with read |
| [shared_read_rocprof](#shared_read_rocprof) | ref | LDS | reference only: rocprof-compute LDS kernel, for comparison with shared_read |
| [shared_read_rocprof_prefill](#shared_read_rocprof_prefill) | test | LDS | test only: LDS_bw after filling the LDS with a pattern |
| [stencil](#stencil) | experiment | L1, L2, LLC, HBM | Jacobi stencil (structured grids), replaced in the suite by srad |
| [cfd](#cfd) | experiment | L1, L2, LLC, HBM, VALU | unstructured grids: finite volume Euler solver (OpenDwarfs cfd, after Rodinia); moved out of the suite |

Level 2 parameters on Level 1 benchmarks: `--blocks` (parallelism) and `--values` (data values),
see the two sections below. Reference and test kernels are in `src/experimental/` (run config
`config/runs_experimental.cfg`), as are the experiments `l1_width`, `copy_unroll` and the
example for new benchmarks `example_scale` (`docs/adding_a_benchmark.md`).

## Names (renamed 2026-12-03)

Benchmark names follow one scheme: `[memory space_]operation`. The memory space is omitted for
global memory and `shared_` for the LDS; the operation says how the addresses are formed (direct
and consecutive: `read`, `write`, `copy`; with a stride: `shared_strided`; indirect through an
index array: `gather`, `scatter`; dependent on the previous value: `chase`). Order, memory level
and degree are parameters, not part of the name. Run labels in `config/runs.cfg` are
`<benchmark>_<level>_<parameter suffixes>`.

Renamed on 2026-12-03 (source, kernel output and run labels; result directories measured before
keep the old names):

| Old name | New name | Why |
|---|---|---|
| `read` | `read_nt` | the rocprof-compute HBM kernel with non-temporal loads; the special case |
| `cached_read` | `read` | the plain read with the memory level set by `--working_set_bytes`, as `copy` and `write` |
| `shared_conflict` | `shared_strided` | names the addressing (stride), not its effect (bank conflicts) |
| `intensity` | `read_compute` | names what the kernel does (read, then compute), not the lever |

Run labels change the same way (`read_hbm` → `read_nt_hbm`, `cached_read_l2` → `read_l2`,
`shared_conflict_s4` → `shared_strided_s4` (since 2026-12-07 `shared_strided_w4`), `intensity_fma_fp64_hbm_n8` →
`read_compute_fma_fp64_hbm_n8` (since 2026-12-07 `_o8`)). Older entries in this file use the names valid at the time
only where they quote a version history; everything else uses the new names.

**Label suffixes (renamed 2026-12-07).** Every suffix has one meaning; `_s` and `_n` had two:

| suffix | meaning | old suffix |
|---|---|---|
| `_l1` `_l2` `_llc` `_hbm` | memory level (via `--working_set_bytes`) | |
| `_fp64` `_int8` … | precision (`--precision`) | |
| `_fma` `_div` … | operation (`--op`, read_compute) | |
| `_random` `_strided` | access pattern (`--pattern`, gather/scatter) | |
| `_b<N>` | `--blocks` | |
| `_t<N>` | `--block_size` (threads per block) | |
| `_v<mode>` | `--values` | |
| `_k<K>` | gemm `--k` (M = N = 8192) | |
| `_s<N>` | `--stride_bytes` (gather, scatter) | |
| `_w<N>` | `--stride_words` (shared_strided) | `_s<N>` |
| `_sq<N>` | gemm `--size` (square M = N = K) | `_s<N>` |
| `_o<N>` | `--ops_per_element` (read_compute) | `_n<N>` |
| `_n<N>` | number of lines = working set / stride (gather set conflicts) | |

Result directories measured before carry the old labels; `analysis/suite_view.py` maps them to
the new ones (`LABEL_RENAMES`).

## Parallelism: `--blocks` (Level 2 sweep)

All benchmarks except `chase` and `gemm` accept `--blocks <n>` (Level 1, and the Level 2 benchmarks
`gather`, `scatter`, `read_compute`: what Level 1 can do, Level 2 can do as well), the number of thread blocks of 256
threads. `chase` runs one wavefront by design; its parallelism lever is the number of independent
chains (planned). `gemm` (Level 3) derives its grid from the matrix size (one block per tile).
Without the option (or with `--blocks auto`) every benchmark runs its Level 1 grid, which
fills the GPU: 128 blocks per CU (as in rocprof-compute; only 8 are resident at a time, the rest
queue). On the MI300A (228 CUs) that is 29 184 blocks. (`fma` used 8 blocks per CU, exactly one
round, until 0.8.0; that left the VALU at 91-93 % of its peak, see `fma`.)

Fewer blocks lower the utilisation of the unit the kernel loads, in two ranges:

- **At least one block per CU** (≥ 228 blocks): every CU works, but with fewer wavefronts to switch
  between while one waits (for an instruction result or for memory). Units with a short latency
  (VALU, L1) stay busy longer than units with a long latency (HBM: about 400 ns, many requests must
  be in flight for the full bandwidth).
- **Fewer than one block per CU** (< 228 blocks): whole CUs are idle; the active ones work as in
  the Level 1 run. 114 blocks = half, 57 = a quarter of the GPU.

The work per thread stays the same (fma, mfma, smfma, read, shared_read: operations or
iterations per thread; copy and write in the cache runs: about 16 per thread), except for the
large buffers: read, and copy and write above 64 MiB, pass over the whole buffer once per launch,
so fewer threads do more iterations each. The
reported values (`a_gflop`, `a_gbyte`) are computed from the actual grid; `e_blocks` in the JSON
output gives it. Sweep runs in `config/runs.cfg` are named after the Level 1 run with the suffix
`_b<blocks>` (e.g. `copy_hbm_b228`) and count as Level 2.

## Parallelism: `--block_size` (Level 2)

`fma`, `copy` and `read_nt` accept `--block_size auto|N` (common option, `src/common/bench.h`;
added 2026-12-08). N = threads per block (1 … 1024), `auto` = 256. The block count is scaled so the
total number of threads stays that of the Level 1 grid (128 blocks of 256 per CU): only the grouping
of the same work into blocks changes, one quantity as Level 2 requires. Sizes that are not a
multiple of 64 leave lanes of the last wavefront of every block idle (96 = 1.5 wavefronts, 160 =
2.5): the same effect as branch divergence, without branches. With `--blocks` given as well, N blocks
of the given size are launched (two quantities at once; not used in `config/runs.cfg`).

Other benchmarks keep 256: their kernels use the block size as a constant (addressing in `read` and
`read_compute`, LDS buffers in the `shared_*` benchmarks); supporting it there means changing the
kernel. Runs: `<Level 1 label>_t<N>` for `fma_fp64`, `copy_hbm`, `read_nt_hbm` (1, 16, 32, 64, 96,
128, 160, 512, 1024).

Results (2026-12-08, one repetition each; GPU401):

| Run | Result | Power | Clock | VALU axis | VALU lanes |
|---|---|---|---|---|---|
| `fma_fp64_t1` | 0.94 TFLOP/s | 370 W | 2073 MHz | 99.7 % | 1.6 % |
| `fma_fp64_t16` | 14.6 TFLOP/s | 650 W | 2015 MHz | 99.0 % | 25.0 % |
| `fma_fp64_t32` | 26.8 TFLOP/s | 751 W | 1860 MHz | 98.6 % | 50.0 % |
| `fma_fp64_t96` | 36.3 TFLOP/s | 751 W | 1691 MHz | 98.0 % | 75.0 % |
| `fma_fp64_t128` (= 64, 512, 1024) | 45.2 TFLOP/s | 753 W | 1582 MHz | 97.7 % | 100.0 % |
| `fma_fp64_t160` | 39.2 TFLOP/s | | 1649 MHz | | |
| `copy_hbm_t1` | 0.28 TB/s | 503 W | 2073 MHz | | |
| `copy_hbm_t16` | 3.42 TB/s | 755 W | 2048 MHz | | |
| `copy_hbm_t32` | 3.51 TB/s | 734 W | 2074 MHz | | |
| `copy_hbm_t64` | 3.46 TB/s | 711 W | 2077 MHz | | |
| `read_nt_hbm_t1` | 0.33 TB/s | 638 W | 2071 MHz | | |
| `read_nt_hbm_t16` | 3.80 TB/s | 759 W | 1986 MHz (power-limited) | | |
| `read_nt_hbm_t32` | 4.12 TB/s | 759 W | 2025 MHz | | |
| `read_nt_hbm_t64` | 4.11 TB/s | 745 W | 2071 MHz | | |

- **fma:** FLOP/s = Level 1 value × share of active lanes × clock / 1582 MHz, within 1–2 %. At the
  power limit (t32, t96, t160) the idle lanes save power that the firmware turns into clock. The VALU
  axis stays at 98–100 % in every case: it counts issued wavefront instructions, not active lanes.
  The extra metric `VALU lanes` (`SQ_THREAD_CYCLES_VALU / (SQ_ACTIVE_INST_VALU * 64)`, see
  `analysis/kiviat.py`) shows the share exactly.
- **copy, read_nt:** multiples of 64 and 96/160 make no difference. With smaller blocks the full
  bandwidth is reached from 16 threads per block (`copy`) or 32 (`read_nt`); with 1 thread it falls
  to about 8 %. Energy per byte at t1 is 9× (`copy`) and 11× (`read_nt`) that of t64. At the same
  bandwidth, smaller blocks need more power (`copy` t16 755 W vs. t64 711 W), probably because
  every wavefront issues its instructions for fewer lanes.

## Data values: `--values` (Level 2)

`fma`, `read`, `read_nt`, `copy` and `read_compute` accept `--values default|zero|const|random`
(common option, `src/common/bench.h`). It changes only the input data (and for the multiply-add
chains the kernel arguments a, b), never the measured kernel, so the Level 1 runs stay valid.
Lever: bit toggle rate. Same instructions and the same utilisation can draw very different power
(`fma` 0.4.0 with inf values: 530 W vs. 751 W in 0.5.0).

| mode | raw memory (`read`, `read_nt`, `copy`) | numbers (`fma`, `read_compute`) |
|---|---|---|
| `default` | each benchmark's own data (unchanged): `read`/`copy` structured `value(e)`, `read_nt` 0xA5 | own data: floats 0.5 + (i % 1000) / 1000, integers hashed index |
| `zero` | all bits 0 | input 0; multiply-add pair a = 1, b = 0 |
| `const` | every byte 0xA5 | input 1; a = 1, b = 0 |
| `random` | pseudo-random 64-bit words | pseudo-random in [0.5, 1.5) |

- **Where `default` sits.** Only `read_nt` matches a mode exactly (`const`); integer `fma` is
  statistically like `random` (hashed index). The others are *structured*: neighbouring elements
  or lanes differ mostly in the low bits (`value(e)`; floats 0.001 apart), so their bit toggle rate
  lies between `const` and `random`. Expected power: const ≤ default ≤ random.
- **Why a = 1, b = 0 for zero/const.** The chains run `r = r·a + b`, then back with ai, bi. With
  a = 1.3, b = 0.7 the values change in every instruction even if all inputs are equal (0 → 0.7
  → 0 ...). With a = 1, b = 0 every chain keeps its start value: no bit changes over time and none
  between lanes. Integer `fma` uses no constants (`r = r·r + r`): there `--values` only makes the
  lanes equal or different.
- **Why random floats in [0.5, 1.5) and not random bits.** Random bit patterns contain inf, NaN and
  subnormal numbers, which change the power on their own; the lever would mix two effects.
- `read_nt` already filled its buffer with 0xA5 (as rocprof-compute): its `default` equals `const`.
  With `zero` every thread stores one 16-byte value to `src[0]` after its loop (the kernel's
  keep-alive condition); negligible against the reads.
- Not supported: `write` (the measured kernel computes the stored values itself; data from memory
  would add reads), `mfma`/`smfma` (operands are constants inside the kernel; possible later by
  loading them once before the loop), `chase` (the buffer holds the chain), `gather`/`scatter`,
  LDS benchmarks.
- Runs: `<Level 1 label>_v<mode>` in `config/runs.cfg`; the JSON field `e_values` reports the mode.

**Measured 2026-12-07** (one repetition each; power limit 760 W, highest gfx clock 2100 MHz):

| run | zero | const | random |
|---|---|---|---|
| `fma_fp64` | 57.6 TF · 701 W · 1999 MHz | 57.6 TF · 696 W · 2003 MHz | 44.9 TF · 753 W · 1576 MHz |
| `fma_fp32` | 108.9 TF · 750 W · 1894 MHz | 109.1 TF · 750 W · 1894 MHz | 89.2 TF · 754 W · 1561 MHz |
| `fma_int32` | 54.9 TOP/s · 749 W · 1909 MHz | 54.4 TOP/s · 749 W · 1894 MHz | 46.3 TOP/s · 752 W · 1620 MHz |
| `read_l2` | 22.1 TB/s · 461 W | 22.0 TB/s · 468 W | 21.5 TB/s · 665 W |
| `read_nt_hbm` | 4.12 TB/s · 676 W · 2079 MHz | 4.12 TB/s · 742 W · 2080 MHz | 4.12 TB/s · 757 W · 1756 MHz |
| `copy_hbm` | 3.49 TB/s · 637 W | 3.46 TB/s · 694 W | 3.47 TB/s · 757 W · 2053 MHz |
| `read_compute_fma_fp64_hbm_o64` | 46.7 TF · 2.92 TB/s · 1625 MHz | 44.9 TF · 2.81 TB/s · 1566 MHz | 37.1 TF · 2.32 TB/s · 1309 MHz |

- **Same utilisation, different power or clock.** Every pair has the same instructions and (apart
  from throttled runs) the same utilisation on all axes. Random data costs up to 200 W more
  (`read_l2`: 461 → 665 W, +44 %) or, at the power limit, up to 28 % throughput (`fma_fp64`).
- **Compute (`fma`):** zero = const (both without bit changes); random drives the run to the power
  limit, the firmware lowers the clock (2000 → 1576 MHz), the VALU stays at ~98 % of its peak at
  that clock. The Level 1 default (45.1 TF at 1582 MHz) equals random: the changing chain (×1.3)
  toggles almost all mantissa bits whatever the inputs are.
- **Memory:** zero < const < random at the same bandwidth. const has no bit changes between
  elements but still costs 50-70 W more than zero (`read_nt` +66 W, `copy` +57 W): the value
  itself matters, not only the toggling (zero detection somewhere in the path, or ones costing
  more than zeros on the lines; not distinguishable with these three modes, a 0xFF pattern would).
- **`read_nt_hbm` random:** at the power limit the GPU clock drops by 320 MHz with no loss of
  bandwidth (memory-bound): the firmware already lowers the clock that costs nothing here; zero
  and const run the same kernel at the full 2080 MHz.
- **Mixed (`read_compute` at the ridge point):** all three at the power limit; random lowers the
  clock to 1309 MHz and with it FLOP/s *and* bandwidth (-20 %); the HBM axis falls from 55 to
  44 %. Here the data values move the run along the roofline.


## fma

**Kernel.** Based on Guerreiro et al. (HPCA 2018, `computeKernel.cu`), ported to HIP. Each
thread loads one value, runs four independent chains of `--iterations` multiply-adds and
stores the sum. fp32 and fp16 use explicit two-element vectors, so each chain holds two values
and every instruction is a packed multiply-add (`v_pk_fma_f32`, `v_pk_fma_f16`). Accounting:
2 operations per multiply-add; per iteration and thread 8 operations (fp64, integers) or 16
(fp32, fp16). `--iterations` only sets the
length of one launch; it is not an intensity knob (one load and one store per thread and launch,
so small values make the run launch-bound, not memory-bound).

**Floating point (since 0.5.0).** The original chain `r = r*r + r` overflows to inf after 7
(fp16), 10 (fp32) or 13 (fp64) iterations; afterwards the same value repeats, hardly any bits
toggle and the power draw is far too low although the VALU is fully busy. Now each chain alternates between two FMAs that undo each other:

    r = r * a  + b        (a = 1.3, b = 0.7)
    r = r * ai + bi       (ai = 1/a, bi = -b/a)

The values stay bounded and change in every step (they jump between two values per chain).
`a, b, ai, bi` are kernel arguments, so the compiler cannot fold the two FMAs at compile time.

**Integer types.** Unchanged, `r = r*r + r`. They are unsigned, so overflow is defined
(wrap-around) and the values keep changing. 16-bit integers are computed explicitly in unsigned,
because C++ promotes them to signed `int` (65535 × 65535 would overflow → undefined behaviour).

**Not included.** bf16 (no native VALU arithmetic on gfx942).

**Known behaviour.** int64 has no native multiply-add; the compiler emits three instructions,
and the VALU utilization counter exceeds 100 %.

**Changes in 0.8.0 and why (measurements 2026-12-02, fp64 unless noted).** 0.7.0 reached
44.3 TFLOP/s at 1665 MHz, 91 % of the peak at that clock (228 CUs × 128 FLOP/clock); the
`read_compute` benchmark (fma, 4096 operations per value) reached 46.4 TFLOP/s at 1602 MHz, 99 %.
Found step by step:
- Grid (main effect): 128 blocks per CU in many short rounds instead of 8 per CU in one round
  (`--blocks 29184`, same work): 46.4 TFLOP/s. With one round the blocks are as long as the
  launch, and CUs that finish early stay idle until the last block ends.
- Eight chains instead of four: 44.8 TFLOP/s at 1660 MHz with the old grid, +2 points. Not kept:
  with eight `uint8_t` chains the compiler packed the int8 values into 32-bit registers and spent
  about two shift/or/perm instructions per multiply-add on unpacking (19.3 TOP/s instead of 55.7);
  four chains as in Guerreiro's kernel keep the kernel simple. They must be named variables
  (`r0`..`r3`) as in Guerreiro's kernel: an array `r[4]` of `uint8_t` was again packed into one
  register (23.3 TOP/s); the integer loop is Guerreiro's loop unchanged.
- fp32/fp16: packed explicitly as two-element vectors. Without the empty asm statement the
  compiler kept the four constants in scalar registers and copied them to vector registers in every
  pass (fp32: 22 moves per 16 `v_pk_fma_f32`, 42 % of the packed peak).
- Loop counters count down to 0, so the loop condition is a scalar instruction.
- Default `--iterations` 62500 (500000 / 8: 16 times as many blocks, twice the values per thread in
  fp32/fp16; about the same work per launch).
With eight chains and the new grid (intermediate state): fp64 98 %, fp32 98 %, fp16 99 % of the peak
at the measured clock. To be confirmed with four chains.

**History.** 0.8.0 (2026-12-02): grid 128 blocks per CU instead of 8, explicit packing for
fp32/fp16 with the constants in vector registers, loop counters count down; still four chains;
default `--iterations` 62500. Results before 0.8.0 are below the peak (fp64 about 9 %, fp32 more).
0.7.0 (2026-12-02): `--ops_per_element` renamed to `--iterations` (same name as in
`mfma`, `smfma`, `read`, `shared_read`); JSON field `e_ops_per_element` → `e_loop_iterations`.

## mfma

**Kernel.** The `mfma_*` kernels are taken unchanged from the roofline benchmark of
rocprofiler-compute (ROCm Compute Profiler), github.com/ROCm/rocm-systems, branch develop,
commit 06cf5fb, `projects/rocprofiler-compute/src/roofline/benchmark/gfx9/benchmark_gfx9_base.py`
(fp32, fp64) and `gfx9/benchmark_gfx942.py` (fp16, bf16, int8, fp8). Launch configuration and
FLOP count from `benchmark_base.py` (`matrix_bench`): 256 threads per block, 128 blocks per CU,
2000 iterations,

    FLOP = blocks * (256 / 64) * iters * ops_per_instruction
    ops_per_instruction = 2 * M * N * K of the instruction

**Data.** Each wavefront runs one dependent chain `result = A*B + result`. The operands are
constant (`threadIdx.x`) for the whole run; only the accumulator changes. Few bits toggle in the
inputs, so the power draw is probably lower than with changing data.
Kept as in rocprof-compute for now, to compare with its roofline peak.

**Changes for this suite.** Compiled ahead of time instead of hiprtc; kernel names without
`extern "C"`; time loop over `--duration` with ROI time stamps and JSON output; argument check;
no verification (the store only prevents dead-code elimination; `verify_ok = null`). fp8 on
gfx942 is the "fnuz" variant (AMD comment in `benchmark_gfx942.py`). License: MIT (notice in
the source file).

**History.** 0.4.0 (2026-12-02): `--iters` renamed to `--iterations`, JSON field `e_iters` →
`e_loop_iterations` (same names in all benchmarks).

**tf32 (own addition, version 0.2.0).** rocprof-compute has no tf32 kernel. `mfma_xf32` follows the
same pattern as `mfma_f32` with `__builtin_amdgcn_mfma_f32_32x32x4_xf32` (expected
`v_mfma_f32_32x32x4_xf32`): on gfx942 the tf32 format is called xf32 (fp32 inputs with reduced
internal precision, accumulation in fp32). A and B hold 2 floats per lane because K = 4;
ops_per_instruction = 2 × 32 × 32 × 4 = 8192. Expected peak: 4 × the fp32 matrix rate (AMD lists
490.3 TFLOP/s tf32 matrix for the MI300A at 2100 MHz). Note: xf32 exists on gfx940–942 only; later
architectures (gfx950) emulate tf32 in software.

## smfma

**Name.** AMD calls the instructions `v_smfmac` (sparse matrix fused multiply-accumulate); the
benchmark is called `smfma` for consistency with `mfma`, since it does the same `D = A*B + C`.

**Kernel.** Own implementation (rocprof-compute has no sparse kernel), same pattern and launch
configuration as `mfma`: every wavefront runs one dependent chain `result = A*B + result` with
constant operands, 256 threads per block, 128 blocks per CU, 2000 iterations. Instructions
(`__builtin_amdgcn_smfmac_*`): fp16 `v_smfmac_f32_32x32x16_f16`, bf16 `v_smfmac_f32_32x32x16_bf16`,
int8 `v_smfmac_i32_32x32x32_i8`, fp8 `v_smfmac_f32_32x32x32_fp8_fp8` (fnuz on gfx942).

**Sparsity.** A is 2:4 structured sparse along K: of every 4 values 2 are zero. A stores only the 2
non-zero values per group (half of K per lane), B all values; an index operand (2 bits per stored
value) says where the stored values belong. The hardware skips the zeros, so one instruction covers
twice the K of the dense instruction (32x32x16 f16 vs. 32x32x8). The index is the same constant for
all groups and lanes (`0x44444444`: positions 0 and 1); any valid pattern costs the same.

**FLOP.** Dense-equivalent, as in AMD's sparse peak figures: `2 * M * N * K` with the K of the
instruction name (fp16/bf16: 32768, int8/fp8: 65536 per instruction). Expected: about 2 × the dense
`mfma` rate of the same precision.

**Local ISA check (2026-11-24).** The four kernels, rewritten in plain C with the same builtins and
compiled with clang 18 for gfx942, emit the expected `v_smfmac_*` instructions in the loop (23 VGPRs,
no scratch, occupancy 8 waves per SIMD). To be confirmed with hipcc on the node.

**History.** 0.3.0 (2026-12-02): `--iters` renamed to `--iterations`, JSON field `e_iters` →
`e_loop_iterations` (same names in all benchmarks).

## copy

**Kernel.** Copy kernel as in STREAM (McCalpin) / BabelStream: `B[e] = A[e]`, no computation.
Since 0.4.0 with 16-byte elements (`uint4`, expected `global_load_dwordx4` / `global_store_dwordx4`),
the widest access per lane as in all Level 1 memory benchmarks. Same access pattern for read and
write (sequential), so it is Level 1 (see the Level 1/2 boundary).

**Grid and repetitions.** As in `write`: fixed grid (128 blocks per CU × 256 threads), grid-stride
loop over the copies of one launch; copy `k` copies element `k mod n`, the position is advanced
incrementally. `--working_set_bytes` is the size of both arrays together (half each) and selects
the level: `copy_l2` 2 MiB, `copy_llc` 64 MiB, `copy_hbm` 4 GiB. Up to 64 MiB a launch passes over
the arrays several times (about 16 copies per thread), otherwise a launch of a few microseconds
would mostly measure the launch overhead; above, every element is copied once per launch, as in
STREAM. Within a pass neighbouring lanes copy neighbouring elements (coalesced), also after the
wrap-around. No L1 run: the L1 is write-through (`scatter` on an L1-sized table is as fast as on
an L2-sized one).

**Difference to STREAM Copy.** Element type `uint4` instead of `double` (STREAM makes the type
configurable); the cache-level runs deliberately break the STREAM rule that the arrays must be
much larger than all caches.

**Address arithmetic (since 0.5.0).** The position is a 32-bit byte offset from the array base
pointers, so the compiler uses loads and stores with a scalar base and a 32-bit vector offset:
6 VALU instructions per copy (offset update, wrap-around, loop counter) instead of about 11 with
64-bit indices in 0.4.0 (local clang check), where `copy_l2` showed 21 % VALU although copy
computes nothing. Limit: at most 2 GiB per array (`--working_set_bytes` ≤ 4 GiB).

**Bytes.** 16 B read + 16 B written per copy (`a_gbyte`).

**Verification.** A is filled with `value(e)` by a setup kernel, B with zeros; after the timed loop
every element of B is compared with `value(e)`.

**History.** Named `stream` until 2026-11-10; renamed because it is only the Copy kernel of
STREAM, not the full benchmark with Copy, Scale, Add and Triad. 0.4.0 (2026-11-25): `uint4`
elements, fixed grid with grid-stride loop and repetitions per launch, `--working_set_bytes`
instead of `--elements`, runs for L2 and LLC, full verification. 0.5.0 (2026-11-25): 32-bit byte offsets instead of 64-bit indices. Up to 0.3.0: one `double` per
thread, 100 launches per synchronization, HBM only (copy_hbm 3.76 TB/s, 2 GiB).

## read_nt

**Kernel.** `HBM_bw`, taken from the roofline benchmark of rocprofiler-compute,
github.com/ROCm/rocm-systems, branch develop, commit 787f6e7 (2026-11-17),
`projects/rocprofiler-compute/src/roofline/benchmark/gfx9/benchmark_gfx9_base.py`. Every thread
reads its own 16-byte elements (`__uint128_t`) in a grid-stride loop with
`__builtin_nontemporal_load`, 16 loads per step; the results are combined with a bitwise OR, so
there is no floating-point work (`a_gflop = 0`). Each byte is read once per launch: no reuse, no
writes. Launch configuration as there: 256 threads per block, 128 blocks per CU, 4 GiB requested,
rounded up to whole steps (blocks × 256 threads × 16 loads × 16 B, ≈ 1.9 GB per step on the
MI300A, so 4 GiB become ≈ 5.7 GB).

**Why not `reuse` with an HBM-sized buffer.** In `reuse` every block reads the same buffer; with a
buffer larger than the Infinity Cache, thousands of blocks would read the same addresses at about
the same time and hit in L2 or the Infinity Cache instead of HBM.

**Changes for this suite.** Compiled ahead of time instead of hiprtc; kernel without
`extern "C"`; time loop over `--duration` with ROI time stamps and JSON output; argument check;
the buffer is filled with a non-zero pattern (the kernel stores to `src[0]` only if all loaded
values are zero; rocprof-compute reads uninitialized memory); no verification (`verify_ok = null`).
License: MIT (notice in the source file).

## write

**Kernel.** Own implementation, the counterpart of `read_nt`. The threads store 16-byte elements
(`uint4`, expected `global_store_dwordx4`) in a grid-stride loop; neighbouring lanes write
neighbouring elements (coalesced). Nothing is read and there is no arithmetic (`a_gflop = 0`).
Normal stores (not non-temporal), so the memory level is selected by the buffer size.

**Grid and memory level.** Fixed grid as in `read_nt` and `gather`: 128 blocks per CU × 256 threads.
`--working_set_bytes` selects the level, as in `gather`: buffers up to 64 MiB are written in a whole
number of rounds per launch (about 16 stores per thread, always the same value per element), larger
buffers once per launch. No L1 run: the L1 is write-through, stores go on to the L2 (confirmed
2026-11-25: `scatter` L1 runs ≈ L2 runs). With 2 MiB every XCD writes the whole buffer into its
own L2; the write-back at the end of each launch is small compared with the bytes per launch.

**Addresses (since 0.2.0).** 32-bit byte offsets from the buffer base pointer (helper `at(p, off)`),
as in `copy` 0.5.0: the compiler uses stores with a scalar base and a 32-bit vector offset instead
of 64-bit address arithmetic. 0.1.0 had 22 % VALU in `write_l2` without any value computation
besides `value()`. Inner loop (local clang 18 check, gfx942): 11 → 8 VALU instructions per store
(`value()` itself needs 2; copy 11 → 6 without a value). Limit: buffer ≤ 2 GiB (`write_hbm` therefore 2 GiB instead of 4 GiB; for `copy`
2 GiB and 4 GiB gave the same bandwidth).

**Bytes.** Nominal = bytes stored (16 B per store).

**Verification.** Every element holds a value derived from its byte offset (`value(off)`, since 0.2.0;
0.1.0: from the element index); after the timed loop the whole buffer is compared on the host.

## read

**Kernel.** Own implementation, read counterpart of `write` and `copy` for the cache levels. All
blocks read the same buffer of `--working_set_bytes` (a power of two) with 16-byte loads (`uint4`,
expected `global_load_dwordx4`). Per iteration every thread makes four independent reads, one in
each quarter of the buffer at the same offset; within a wavefront the 64 lanes read 64 consecutive
elements (coalesced). Every block sweeps its quarters in steps of one block (256 elements = 4 KiB)
per iteration, starting at a pseudo-random, 4 KiB-aligned position per block (since 0.2.0), so
blocks that run at the same time read unrelated parts of the buffer and an element is only re-read
after a long reuse distance. Addresses are 32-bit byte offsets from four base pointers with a bit
mask, so the compiler uses loads with a scalar base and a 32-bit vector offset: 2 VALU instructions
per 4 loads (local clang check). The loaded values only feed an empty `asm volatile` statement (as
`shared_read --consume asm`): the compiler must perform every read, but no arithmetic follows.

**History.** 0.1.0 (2026-11-25): start element `tid + 64 · iteration`; neighbouring wavefronts
re-read each other's data one iteration later, so `read_llc` (64 MiB) was served mostly by
the L2 (20.6 TB/s, L2 68 %, beyond L2 69 %) instead of the Infinity Cache. 0.2.0 (2026-11-26):
block-wise sweep with pseudo-random start positions.

**Why not `reuse`.** `reuse` (rocprof-compute) computes a modulo index for every 4-byte load and is
therefore VALU-bound for the L1 (VALU 97 %; AMD's own comment in the source notes the cost).

**Grid and levels.** Fixed grid (128 blocks per CU × 256 threads), `--iterations` (default 1000)
sets the launch length (blocks × 256 × iterations × 4 × 16 B per launch). Runs: `read_l1`
16 KiB (L1: 32 KiB per CU), `read_l2` 2 MiB (L2: 4 MiB per XCD), `read_llc` 64 MiB
(Infinity Cache). HBM reads: `read_nt`.

**Verification.** The buffer is filled with `value(e)` by a setup kernel. Block 0 writes per thread
the XOR of the 16 words of the last iteration, the host recomputes it; all other blocks store only
if their result equals a magic value, so the loop cannot be removed in any block.

## reuse

*Source in `src/experimental/`, not built by default: build and run it with `config/runs_experimental.cfg` (`--src-dir src/experimental`).*

**Reference only, not part of the coverage analysis** (since 2026-11-26). The runs in `runs_experimental.cfg`
are named `ref_reuse_l1`, `ref_reuse_l2`, `ref_reuse_llc`. `read` reaches the same
bandwidth on all three levels with VALU ≈ 0 (L1: 260 W less) and replaces it as the Level 1
benchmark for the cache levels.

**Kernel.** `Cache_bw`, taken unchanged from the roofline benchmark of rocprofiler-compute,
github.com/ROCm/rocm-systems, branch develop, commit 06cf5fb,
`projects/rocprofiler-compute/src/roofline/benchmark/benchmark_base.py` (kernel source there as a
string, compiled with hiprtc). Launch configuration as there: 256 threads per block, 128 blocks
per CU, float loads. Every block reads the whole buffer `passes` times, so the buffer (one cache
size) is shared by all blocks of a CU/XCD.

**Buffer sizes (gfx942).** L1 32 KiB (100 passes), L2 4 MiB (10 passes), LLC 64 MiB (1 pass).
LLC = Infinity Cache; AMD calls it MALL (Memory Attached Last Level cache). 64 MiB is larger than
all L2 caches together (6 × 4 MiB) and smaller than the Infinity Cache (256 MB).

**Changes for this suite.** Compiled ahead of time instead of hiprtc; time loop over
`--duration` with ROI time stamps and JSON output; argument check; the buffer is initialized
(in rocprof-compute it is summed uninitialized); no verification (all blocks write the same
result array, `verify_ok = null`). License: MIT (notice in the source file).

**Known behaviour.** For L1 the index calculation limits the throughput (VALU ≈ 97 %), not the
cache.

**History.** Named `cache` until 2026-11-10 (renamed: too similar to `chase`, and the only
benchmark named after its component; `reuse` names the access pattern). It replaces cache 0.1.0
(own kernel: every block read its own chunk, 4 blocks per CU, double), which reached only
~14 TB/s for both L1 and L2, probably because of too few blocks per CU.

## chase

**Kernel.** Pointer chasing as in Mei & Chu (2017): one thread follows a random chain,
`j = next[j]`. Every access depends on the previous one, so nothing can run in parallel or be
prefetched. The chain is a random permutation with exactly one cycle through all nodes
(Sattolo's algorithm, fixed seed). The buffer size selects the memory level. Loads go through
the vector L1 (not the scalar cache).

## gather

**Level 2.** Level 1 drives one path with the ideal access to its maximum; deliberate deviations
from the ideal (irregular order, partial lines, expensive operations, conflicts) are Level 2.
gather reaches no new maximum: on L1 and L2 it loads the same units as `read` and `copy`,
with less useful data per request.

**Kernel.** Own implementation. The threads read elements of the table `t` at the addresses
given by an index array, `t[idx[k]]`, and sum them; every thread stores its sum once
(contiguous). The accesses are independent of each other; this is the counterpart of `chase`,
where every access depends on the previous one. Gather/scatter as an access type is standard
(vector machines, HPC Challenge RandomAccess); no code was taken over (the HPCC RandomAccess
code has no license).

**Index.** The index visits every `stride`-th element of `t` exactly once (default stride 128 B =
one access per cache line). `--pattern strided`: the lines in address order. `--pattern random`
(default): the same lines in a random permutation (Fisher–Yates, fixed seed), without duplicates.
Both orders touch the same lines with the same number of accesses; only the order differs.

**Grid and memory level.** Fixed grid as in `read_nt` and `reuse`: 128 blocks per CU × 256 threads,
independent of the table size. The threads run a grid-stride loop over the accesses `k` of one
launch; access `k` reads `t[idx[k mod n]]` (`n` = index length; the position is advanced
incrementally, without a division per access). The memory level is selected by
`--working_set_bytes` (size of `t`), as in `chase`:
- tables up to 64 MiB (L1, L2, LLC): a whole number of rounds over the index, about 16 accesses
  per thread; all CUs read the whole table many times, so it stays in the target cache (the same
  principle as `reuse`). Without this, a 2 MiB table with one access per line would give only
  16 384 accesses, i.e. 64 blocks for 228 CUs (fixed in version 0.2.0);
- larger tables (HBM): every element once per launch.

**Element width.** 16-byte elements (`uint4`, expected `global_load_dwordx4`), the widest load per
lane, as in all Level 1 memory benchmarks (`read_nt`, `write`, `shared_read`): Level 1 drives the path
to its maximum. For irregular accesses the limit is the number of requests (one cache line per
access), not the data width; 16 B per request gives the most useful data at that request rate. The
sums are integer adds (`a_gflop = 0`). Up to version 0.2.0: 8-byte `double` elements.

**Bytes.** Nominal: 16 B table + 4 B index per access, plus 16 B result per thread and launch.
The hardware moves whole cache lines; with one access per line (stride 128 B) and a table larger
than the caches, the bytes moved from HBM are up to 8 times the nominal table bytes. The
counters show the difference (an example for the roofline question: nominal intensity and actual
traffic diverge). With few accesses per launch (large stride on a large table) the result stores
dominate the nominal bytes; compare such runs by `d_gaccess_per_s`. The extra field
`d_gaccess_per_s` gives the accesses per second (comparable to GUPS).

**Verification.** The sums of all threads are recomputed on the host (about as many additions as
accesses per launch). A sample with a fixed step is not enough: with `g mod n = 0` every thread
visits only one index position, so a sample can miss whole positions.

**Strided vs. random.** Measured 2026-11-25 (stride 128 B): strided and
random differ by < 5 % on every level, for gather and scatter. Stride sweep 2026-11-26 (gather, L2
2 MiB and HBM 4 GiB, strided / random):

| stride | L2 [TB/s] | HBM [TB/s] |
|---|---|---|
| 16 B | 18.5 / 3.47 | 3.62 / 0.58 |
| 64 B | 6.57 / 3.40 | 1.14 / 0.58 |
| 128 B | 3.54 / 3.36 | 0.62 / 0.60 |
| 256 B | 3.61 / 3.42 | 0.69 / 0.67 |
| 4096 B | 3.66 / 3.34 | (invalid: 1 M accesses per launch, result stores dominate, 128 MiB of lines fit the Infinity Cache) |

Below 128 B strided accesses share cache lines (factor ≈ accesses per line: 16 B coalesced like
`read_nt`, 64 B two per line); from 128 B on every access touches its own line in both orders and the
order does not matter, in the caches and in HBM; 4096 B on the L2 shows no channel or set conflict
effect. The Level 2 runs therefore use the random order. The strided order matters below 128 B:
at 16 B it is coalesced (like `read_nt`/`read`), at 32–64 B the lines are only partly used.
Runs (2026-12-03): `gather_random_<level>` / `scatter_random_<level>` (stride 128 B) and a stride
sweep `gather_strided_<level>_s<16|32|64|128>` / `scatter_strided_...`, the global-memory
counterpart of `shared_strided_w*` (renamed from `gather_<level>` / `scatter_<level>`).

**Stride sweep (measured 2026-12-03, one repetition, profile mode).** Useful bandwidth in TB/s,
power in W:

| level | s16 | s32 | s64 | s128 | power s16 → s128 |
|---|---|---|---|---|---|
| L1 (16 KiB) | 22.2 | 22.2 | 15.1 | 8.7 | 749 → 446 |
| L2 (2 MiB) | 18.5 | 11.9 | 6.6 | 3.6 | 758 → 485 |
| LLC (64 MiB) | 4.2 | 2.4 | 1.3 | 0.70 | 536 → 453 |
| HBM (4 GiB) | 3.6 | 2.0 | 1.1 | 0.62 | 758 → 708 |

From s32 on the bandwidth halves with every doubling of the stride (line rate × used share of the
line; exact on LLC and HBM). On the L1, s16 and s32 are equal: there the limit at s16 is not the
line rate but something else (probably address processing per clock, cf. the `l1_width`
experiment); open, not followed up. On HBM the power hardly falls (758 → 708 W) while the useful
bandwidth drops to a sixth: the memory stays busy, most of it with unused bytes. Energy per useful
byte: 0.21 nJ/B at s16, 1.14 nJ/B at s128 (5.5×).

**L1 cache set conflicts (measured 2026-12-03).** Same number of lines `n` (= working set /
stride), stride 128 B vs. 4 KiB (runs `gather_strided_n<lines>_s<stride>`), TB/s:

| lines (touched) | s128 | s4096 |
|---|---|---|
| 64 (8 KiB) | 8.66 | 3.85 |
| 128 (16 KiB) | 8.66 | 4.25 |
| 256 (32 KiB) | 8.52 | 3.67 |
| 2048 (256 KiB) | 4.58 | 3.42 |

A 4 KiB stride uses only every 32nd cache set (set = line number mod number of sets), so fewer
lines fit; at 4 KiB already 64 lines (8 KiB) miss the 32 KiB L1. Counters at 512 lines (per
dispatch, same L1 accesses in both): requests to the L2 (`TCC_REQ`) 26 % of the L1 accesses at
s128, 82 % at s4096; L2 → HBM requests (`TCC_EA0_RDREQ`) near zero in both, so the L2 shows no set
conflict (probably address hashing). Same data, 2.3× bandwidth and ≈ 90 W less power. General
rule: used sets = sets / gcd(stride in lines, sets); conflicts once n > used sets × ways (the same
gcd rule as LDS bank conflicts). n = 2048 does not fit the L1 in either case (cross-check).

**History.** 0.4.0 (2026-11-26) removed `--pattern strided` after the measurements above; 0.5.0
(2026-12-01) restored it for the partly-used-line case (32–64 B); 0.6.0 (2026-12-02) added
`--blocks` (common option, as the Level 1 benchmarks).

## scatter

**Kernel.** Own implementation, the mirror image of `gather`. The threads write 16-byte elements
(`uint4`, the widest store per lane, see `gather`) to the table `t` at the address given by the
index: `t[idx[k]] = value(k)`. The value is computed from `k`, so apart from the index nothing is
read: 16 B irregular write + 4 B index per access, as `gather` has 16 B irregular read + 4 B index.
The accesses are independent of each other; there is no arithmetic (`a_gflop = 0`).
Up to version 0.2.0 the kernel also read a sequential stream `b` (`t[idx[k]] = b[k]`); that combines
two access patterns and was removed.

**Index, grid, memory level.** Exactly as in `gather`: the index visits every `stride`-th element
of `t` once, in address order (`strided`) or as a random permutation (`random`, default, same seed); fixed
grid of 128 blocks per CU × 256 threads; tables up to 64 MiB are written in a whole number of
rounds per launch (about 16 accesses per thread), larger ones once per launch. In the cache runs
the same element of `t` is therefore written several times per launch, always with the same value
`value(k)`; concurrent writes of the same value are harmless.

**Bytes.** Nominal: 16 B written to `t` + 4 B index per access. With one
access per line (stride 128 B) every write touches its own cache line and writes only 16 B of it;
what the hardware moves (partial-line writes, possibly read-for-ownership) shows in the counters.
`d_gaccess_per_s` gives the accesses per second.

**Verification.** Every word of `t` is initialised with `0xFFFFFFFF`. After the timed loop the
whole table is compared with the expected one: `t[idx[k]] == value(k)` for every `k`, and every other element still
untouched. This also detects writes to wrong positions.

**Stride sweep (measured 2026-12-03, one repetition, profile mode).** Useful bandwidth in TB/s:

| level | s16 | s32 | s64 | s128 |
|---|---|---|---|---|
| L2 (2 MiB) | 9.1 | 4.8 | 2.5 | 2.6 |
| LLC (64 MiB) | 4.2 | 1.9 | 1.2 | 1.2 |
| HBM (4 GiB) | 3.6 | 0.98 | 0.51 | 0.39 |

Differs from `gather` in two points (hypotheses, not yet checked):
- L2 and LLC: s64 ≈ s128. For writes the unit seems to be the write request, not the line
  (fits the 32-byte write requests seen in the value validation).
- HBM: s16 → s32 falls by 3.6×, not 2×. A partly written line may need a read before the write
  (read-modify-write, e.g. for ECC). Check: HBM read requests (`TCC_EA0_RDREQ`) of scatter should
  rise from s32 on.
The power values jump between neighbouring strides (L2 s32 573 W, s64 343 W); one repetition only.

**History.** 0.6.0 (2026-12-02) added `--blocks` (common option, as the Level 1 benchmarks).

## shared_read

**Kernel.** Own implementation. Every block (256 threads) fills 16 KiB of LDS (`__shared__`,
1024 elements of 16 B) once and then reads it in a loop: per iteration every thread makes four
independent 16-byte reads (`uint4`, expected `ds_read_b128`) at constant offsets 0, 4, 8 and
12 KiB from a start element `base`. Within a wavefront the 64 lanes read 64 consecutive
16-byte elements, so the reads are free of bank conflicts. `base` moves by one wavefront
(64 elements = 1 KiB) per iteration; without this shift the compiler could hoist the reads out
of the loop.

**`--consume asm|sum`** (since 0.2.0). How the loaded values are used, so that the compiler
cannot remove the reads:
- `asm` (default): the 16 registers of an iteration feed an empty `asm volatile` statement.
  The compiler must perform every read in every iteration but emits no instruction for the use,
  so the VALU stays close to 0 and the run is a pure LDS point.
- `sum`: the values are summed with three-operand adds (expected `v_add3_u32`, two VALU
  instructions per read; measured VALU ≈ 40 %), as in version 0.1.0. Run `test_shared_read_sum` (`config/runs_experimental.cfg`);
  compared with `asm` it separates the power of the VALU from that of the LDS reads.

Why not a dependent chain like `shared_read_rocprof` (`index = buf[index]`), only with 16 B: then
every wavefront has only one read in flight, and whether the LDS is saturated depends on the
latency and the occupancy; that is the principle of `chase`, not of a bandwidth benchmark.

**Grid.** Fixed grid as in `read_nt` and `gather`: 128 blocks per CU × 256 threads. With 16 KiB per
block, 4 blocks (16 wavefronts) fit on a CU at the same time (64 KiB LDS per CU).
`--iterations` (default 1000) sets the launch length: per launch
blocks × 256 × iterations × 4 × 16 B (≈ 0.48 TB on the MI300A, a few milliseconds).

**Bytes.** `a_gbyte` / `d_gbyte_per_s` are LDS bytes, not memory traffic. Theoretical peak:
128 B per clock and CU (32 banks × 4 B), ≈ 61 TB/s at 2100 MHz with 228 CUs; the log line gives
the share of this value. The SoL counter formula in the counter wishlist uses the same peak.

**Verification.** Block 0 writes the result of every thread; the host recomputes all 256 values
(same fill pattern and arithmetic; for `asm` the XOR of the 16 words of the last iteration,
for `sum` the XOR of the four sums). All other blocks store only if their result equals a magic
value, so the loop cannot be removed in any block.

**Why not the rocprof-compute kernel.** See `shared_read_rocprof`: it reads single bytes in a dependent
chain and counts 4 B per read, so it measures the LDS access rate rather than the data bandwidth;
the original also reads out of bounds (result depends on leftover LDS contents, see
`shared_read_rocprof_prefill`). It is kept as a reference run for comparison.

## shared_write

**Kernel.** Write counterpart of `shared_read` (own implementation). Every block (256 threads) writes
16 KiB of LDS per iteration: every thread writes four 16-byte elements (`ds_write_b128`), one in each
4 KiB quarter, consecutive lanes write consecutive elements (no bank conflicts). Theoretical peak as
for reads: 128 B per clock and CU.

**Same addresses in every iteration.** Unlike `shared_read` the start element does not move: every
element is written by exactly one thread, so the content after the loop is defined. With moving
addresses, wavefronts that are at different iterations would write the same element in an undefined
order. For stores there is nothing to hoist, so moving addresses are not needed.

**Keeping the stores.** The stored values are never read inside the loop, so the compiler could drop
or merge them. An empty `asm volatile("" ::: "memory")` after the four stores tells it that memory
may be read there; it emits no instruction. Local ISA check (clang 18, gfx942, plain C with the same
loop): 4 `ds_write_b128` and 4 `v_add_u32` per iteration.

**Data.** The written value changes in every iteration (four adds of constant increments per
thread), so the stored bits keep changing.

**Write bandwidth (measured 2026-12-02).** 37 TB/s at 2060 MHz, 61 % of the read peak
(`shared_read`: 59 TB/s, 99 %). The LDS is busy 61 % of the time, no bank conflicts. Not the kernel:
a variant with two register sets written in turn (so that the adds of the next iteration never change
registers that pending writes still read) gave the same 61 %. Probably a property of the hardware
for 16-byte writes; for Level 1 this is still the write pole (the maximum reached). Open: narrower
writes (8 or 4 B per lane) would show whether the width matters (candidate `shared_narrow`).

**Verification.** After the loop and a barrier every thread reads back its four elements; block 0
compares them with the value of its last iteration on the host.

## shared_copy

**Kernel.** LDS counterpart of `copy` (own implementation): the same access pattern on both sides,
mixed read and write traffic on one path (Level 1 rule). Every block uses 16 KiB of LDS, an 8 KiB
source (filled once) and an 8 KiB destination (4 blocks per CU, as `shared_read`). Per iteration
every thread reads two 16-byte elements of the source as in `shared_read` (start element moves by
one wavefront per iteration) and writes them to its two own destination elements as in
`shared_write` (fixed addresses). An empty `asm volatile("" ::: "memory")` keeps every read and
write. Local ISA check (clang 18, gfx942): 2 `ds_read_b128`, 2 `ds_write_b128` per iteration; each
write waits for its read (`s_waitcnt lgkmcnt`), as in any copy, hidden by the other wavefronts.

**Accounting.** Bytes = read + written (as `copy`). Expected between `shared_write` (37 TB/s) and
`shared_read` (59 TB/s), if reads and writes share the LDS bandwidth.

**Verification.** After the loop every thread reads back its two destination elements; block 0
compares them with the source elements of its last iteration.

## shared_strided

**Purpose (Level 2).** Lever "LDS access quality": bank conflicts, as in the AMD HIP performance
guidelines and Eschweiler et al. (PDP 2011). Written by the author (kernel structure) and completed
with AI assistance (index masking, verification, host part).

**Background.** The LDS has 32 banks of 4 bytes. Byte address `a` lies in word `a / 4` and bank
`(a / 4) % 32`; one bank delivers one word per clock. If several lanes of a wavefront need different
words of the same bank, they are served one after the other (bank conflict). Two lanes reading the
same word are no conflict (broadcast).

**Kernel.** Every block fills 16 KiB of LDS (4096 words) once. Lane `l` (`threadIdx.x % 64`) reads
word `l × stride` plus a shift of one word per iteration (keeps the compiler from hoisting the reads;
shifting all lanes by one bank does not change the conflict pattern). Four reads per thread and
iteration, 256 words apart (256 % 32 = 0: the same banks, the same conflict degree). The base is
masked once per iteration to [0, 2048) (2048 % 32 = 0: the wrap-around does not change the bank;
stride ≤ 32 keeps 63 × 32 = 2016 below 2048, so no two lanes wrap onto the same word); the four reads
use constant offsets. Local ISA check (clang 18, gfx942): two `ds_read2st64_b32` (two reads each)
and three VALU instructions per iteration. 4-byte reads instead of 16 bytes: only then does one lane
map to exactly one bank.

**Parameter.** `--stride_words 0 … 32`. Conflict degree = gcd(stride, 32): 1 and odd strides none,
2 → 2-way, 4 → 4-way, … 32 → 32-way; 0 = broadcast. The degree is written to the JSON
(`e_conflict_degree`). Reference point: stride 1 of this benchmark (not `shared_read`, which reads
16 bytes per lane). Bytes counted: useful bytes (4 per read); `SQ_LDS_BANK_CONFLICT` shows the
conflict cycles.

**Verification.** Block 0: xor of the four words of the last iteration against the host reference.

## shared_chase

**Kernel.** LDS counterpart of `chase` (own implementation). One block of 256 threads copies a
random chain (a single cycle through all nodes, Sattolo, as in `chase`) from global memory into the
LDS; then one thread follows it. The chain stores byte offsets, so every loaded value is directly the
address of the next load: per access one `ds_read_b32` and a wait, no address computation (local ISA
check, clang 18, gfx942). `--nodes` (default 4096 = 16 KiB, at most 16384 = 64 KiB), `--accesses`
(default 10^6).

**What it measures.** The LDS load latency, `d_ns_per_access` (cycles: × the measured clock). The
LDS has no cache lines and no levels, so the number of nodes should not matter; the random order only
keeps the hardware and compiler from predicting addresses. The copy into the LDS (at most 64 KiB) is
part of every launch but small compared with 10^6 dependent loads.

**Level.** Reference value of Level 1, like the latency of `chase` (no utilisation axis; it sits at
the origin of the resource space, like `chase`).

## shared_read_rocprof_prefill

*Source in `src/experimental/`, not built by default: build and run it with `config/runs_experimental.cfg` (`--src-dir src/experimental`).*

**Test only, not part of the coverage analysis.** Runs the unchanged `LDS_bw` kernel (see
`shared_read_rocprof`) after a prefill kernel has written the whole LDS of every CU
(`--prefill zero|random`, or `none` = no prefill). The threads 64–255 of `LDS_bw` start outside
`shmem[64]` and read bytes the kernel never writes, so they read whatever earlier kernels left in
the LDS.

**Motivation (2026-11-24).** The LDS peak reported by rocprof-compute differs between runs: about
57.5 TB/s in older roofline results, 53.2 TB/s in a recent run, 42.0 TB/s in a run together with
`gemm` (which uses the LDS heavily). Hypothesis: the out-of-range reads make the result depend on
leftover LDS contents (zeros → threads join the 64-byte chain, no bank conflicts; other data →
random jumps, bank conflicts). If `zero` gives about the `--variant fixed` value and `random` a lower
one, the AMD reference value is not reproducible.

**Prefill kernel.** Own code: `16 × CUs` blocks of 256 threads, each with 64 KiB dynamic LDS (the
whole LDS of a CU), write zeros or pseudo-random words and synchronise. It runs once before the
warm-up; `LDS_bw` never writes the bytes in question, so the pattern stays for all launches.
Whether reads beyond the workgroup's LDS allocation return the prefilled data or 0 depends on the
hardware; if all three variants give the same result, the reads stay inside the allocation and are
zero/garbage-independent.

## shared_read_rocprof

*Source in `src/experimental/`, not built by default: build and run it with `config/runs_experimental.cfg` (`--src-dir src/experimental`).*

**Reference only, not part of the coverage analysis.** The run in `runs.cfg` is named
`ref_shared_read_rocprof`.

**Kernel.** `LDS_bw`, taken unchanged (except `extern "C"`) from the roofline benchmark of
rocprofiler-compute, github.com/ROCm/rocm-systems, branch develop, commit 6f44164,
`projects/rocprofiler-compute/src/roofline/benchmark/benchmark_base.py`. Thread 0 fills 64 bytes
of LDS as a chain (`shmem[i] = i+1`, `shmem[63] = 0`); every thread then follows
`index = shmem[index]` for 2000 steps. Each read depends on the previous one, reads 1 byte
(`ds_read_u8` expected) and is counted as 4 bytes (`sizeof(float)`) by rocprof-compute. Threads
with `tid >= 64` start outside the 64-byte array (as in the original). Launch configuration as
there: 256 threads, 128 blocks per CU, 2000 iterations.

**What it measures.** Rather latency × parallelism of dependent LDS reads than bandwidth.
`d_gbyte_per_s` follows the rocprof-compute counting (4 B per read) so the value can be compared
with the LDS peak that rocprof-compute reports; `d_gbyte_per_s_actual` (1 B per read) and
`d_gread_per_s` (reads per second) are given as well.

**Changes for this suite.** Compiled ahead of time instead of hiprtc; time loop over
`--duration` with ROI time stamps and JSON output; argument check; no verification
(`verify_ok = null`). License: MIT (notice in the source file).

**Out-of-range reads and `--variant`.** `shmem` has 64 entries, but with 256 threads per block the
start index `index = tid` reaches 255: threads 64–255 read outside the array (undefined behaviour in
C++). On the hardware they read whatever lies beyond the array in the block's LDS allocation (or 0),
so their chain is undefined and may cause bank conflicts that depend on leftover LDS contents.
`--variant fixed` (own change, version 0.2.0) runs the same kernel with `index = tid % 64` as the only
difference; the run `ref_shared_read_rocprof_fixed` compares both. Same result: the bug exists but does
not change the number. Different result: the AMD reference value is distorted by the bug. The byte
counting (4 B counted per 1-byte read) is a separate, questionable but explainable choice (one 4-byte
bank slot per access, as in the rocprof-compute counter formula), not a bug.

## read_compute

**Purpose (Level 2).** Changes one quantity, the arithmetic intensity, so that a run moves from
the memory pole (`read`, or `read_nt` for HBM) to the compute pole (`fma`) on a chosen memory
level. The intensity as the knob follows Guerreiro et al. (HPCA 2018); there the occupancy is a
measured quantity, here `--blocks` sets it as a separate lever. Replaces the planned `sfu`
benchmark (Uwe's divide, sqrt, exp, log, sin loops) via `--op`.

**Kernel.** Access as in `read`: four independent 16-byte reads per thread and iteration,
one in each quarter of a buffer shared by all blocks; `--working_set_bytes` selects L1, L2, LLC or
HBM (sizes as in `read`: 16 KiB, 2 MiB, 64 MiB; HBM: 4 GiB as in `read_nt`, the upper limit). Every loaded value (2 per read in fp64, 4 in fp32, so 8 or 16 independent values per thread
and iteration) gets `--ops_per_element` operations; the loop over the operations is outside, the
loop over the values inside, so the values form independent chains. The processed values are
summed (one add per value, not counted); block 0 writes the sum of its last iteration for the
verification, all other blocks only store if the total equals an impossible value.

**Operations.**
- `fma`: pairs of multiply-adds that undo each other (`x·a + b`, `x·ai + bi`, as in `fma`);
  values stay bounded. 2 operations per multiply-add.
- `div`, `sqrt`, `exp`, `sin`, `log`: `s += f(y)`, `y += d` with `d = 2^-20` (a new argument per
  call; a chain would run away for exp and converge for sqrt). 1 operation per call; the two adds
  per call are not counted. Standard (accurate) functions as real code uses them: in fp64 and
  partly in fp32 these are instruction sequences, not one hardware instruction (check the ISA).
  `ops_per_element` ≤ 10^7 keeps `y` below about 11, so `exp` cannot overflow in fp32.

**Accounting.** Bytes = bytes read by the threads (as `read`). Intensity of `fma`:
`2 · ops_per_element / sizeof(T)` (fp64: ops_per_element / 4). Expected ridge point on HBM in fp64:
about 61.3 TFLOP/s (228 CUs × 128 FLOP/clock × 2.1 GHz) / 5.3 TB/s ≈ 12 FLOP/B, i.e.
ops_per_element ≈ 46 (on the measured clock and bandwidth, not the nominal ones, it shifts).

**Self-check.** `--ops_per_element 0` should reach the bandwidth of `read` on the same level
(the added sum costs one VALU add per value); a large value with `--op fma` the throughput of
`fma` in the same precision (fp32: packed `v_pk_fma_f32`, as in `fma`).

**Verification.** Block 0 against a host reference (same fused multiply-adds, so `fma` is exact;
special functions with a relative tolerance of 1e-9 in fp64 and 1e-4 in fp32). Skipped
(`verify_ok = null`) if the host would need more than about 2·10^9 operations.

**Not included (yet).** `--values` (data values), MFMA instead of VALU, fp16.

## gemm

**Kernel.** Matrix multiplication `C = A * B` on the VALU (no Matrix Cores), blocked or naive.
Level 3 (since 2026-12-01; metadata 0.3.2): K shifts the load between memory (small K) and compute (large K).

| `--precision` | `--accumulate` | input | accumulation | output |
|---|---|---|---|---|
| fp64 | native | fp64 | fp64 | fp64 |
| fp32 | native | fp32 | fp32 | fp32 |
| fp16 | native | fp16 | fp16 | fp16 |
| fp16 | fp32 | fp16 | fp32 | fp16 |
| int8 | native | int8 | int32 | int32 |
| int16 | native | int16 | int32 | int32 |
| int32 | native | int32 | int32 | int32 |
| int64 | native | int64 | int64 | int64 |

**`--kernel blocked` (default).** Each workgroup (256 threads) computes one TILE × TILE tile of
C. It loads its row strip of A (TILE × K) and column strip of B (K × TILE) into the LDS in chunks
of one cache line depth; each thread accumulates RT × RT elements in registers. Every loaded
element is reused TILE times. M and N must be multiples of 128; K is arbitrary.

Traffic model `kernel_level` (exactly what the kernel loads from and writes to global memory):

    Bytes = s_in * (M*K * N/TILE + K*N * M/TILE) + s_out * M*N
    FLOP  = 2 * M*N*K
    AI    = 2K / (s_in * 2K/TILE + s_out)          (independent of M and N)
    fp64: AI = 16 K / (K + 64)   -> K sets the AI from ~0.25 (K = 1) up to almost 16

Every loaded cache line is fully used as long as K ≤ 128 / s_in or K is a multiple of it
(otherwise the rows of A do not start on line boundaries). The model therefore describes the
traffic between kernel and L1/L2. HBM traffic can be lower when workgroups share strips of A/B
via L2 or Infinity Cache.

**`--kernel naive`.** One thread per element of C, without tiles and LDS. Each thread reads its
whole row of A and column of B; reuse depends only on the caches. Traffic model `minimal`: A, B
and C exactly once. This is a lower bound for the real traffic (upper bound for the AI); the
actual traffic is orders of magnitude higher.

## stencil

Level 3, Berkeley dwarf "Structured Grids" (Asanović et al. 2006). Added 2026-12-08 (0.1.0).
Moved to `src/experimental/` on 2026-12-09 (runs in `config/runs_experimental.cfg`, label suffixes
`_2d`/`_3d` = `--dims`): the suite takes one application per dwarf as chosen by OpenDwarfs, which
uses srad for structured grids.

**Kernel.** Jacobi sweeps as in a simple explicit heat equation solver: every time step reads the
old grid and writes the new one, then the two grids swap roles (one launch per time step).

    3D: new = 1/4 * old[x,y,z] + 1/8 * (sum of the 6 neighbours)
    2D: new = 1/2 * old[x,y]   + 1/8 * (sum of the 4 neighbours)

The weights add up to 1, so every new value is a weighted mean and the values stay in their
initial range. Boundary points are fixed and never written. One thread per interior point, blocks
of 64 x 4 points (one wavefront per row in x), no LDS tiling: written like a straightforward GPU
port; how much neighbour reuse the caches catch is part of the measurement. Default grids: 512^3
(3D) and 8192^2 (2D), two grids of 1 GiB / 512 MiB in fp64, above the Infinity Cache.

**Contract values.** `a_gbyte` = each interior point read once and written once per step (16 B in
fp64): ideal neighbour reuse, a lower bound for the real traffic. `a_gflop` = 8 (3D) or 6 (2D) per
point ((2 * dims - 1) additions, 1 multiply, 1 fma). AI = 0.5 (3D fp64), 0.375 (2D fp64), 1.0
(3D fp32).

**Verification.** (1) A small grid (64^3 / 512^2) runs 20 steps on the GPU and is compared point
by point with a host reference that uses the same operations in the same order. (2) After the ROI
every value of the large grid must be finite and inside the initial range.

**Data values.** `--values` sets the initial grid (default = random). The grid smooths over the
time steps (diffusion), so the data values, and probably the power, change during a run.

**Results (2026-12-08, one repetition each, GPU401):**

| Run | useful bandwidth | GFLOP/s | power | clock | VALU | L1 | L2 | beyond L2 | HBM |
|---|---|---|---|---|---|---|---|---|---|
| `stencil_fp64_3d` | 1.73 TB/s | 864 | 757 W | 1881 MHz | 11.3 % | 50.8 % | 22.5 % | 77.8 % | 36.7 % |
| `stencil_fp64_2d` | 2.78 TB/s | 1044 | 757 W | 1616 MHz | 12.1 % | 57.5 % | 22.5 % | 76.9 % | 58.4 % |
| `stencil_fp32_3d` | 1.48 TB/s | 1480 | 758 W | 1962 MHz | 19.0 % | 29.0 % | 21.8 % | 75.8 % | 34.6 % |

- The link between L2 and the fabric is saturated in all three runs: "beyond L2" at 76–78 %, the
  practical maximum of that axis (78–80 %, axis validation 2026-11-26). The HBM axis stays at
  35–37 % in 3D: a large part of the traffic is served by the Infinity Cache.
- Values per point that cross the L2–fabric link (beyond-L2 bytes / points per second; ideal 2 =
  one read + one write, maximum 8): 4.8 (3D fp64), 2.9 (2D fp64), 2.7 (3D fp32). Presumably the
  z neighbours (one plane = 2 MiB apart in fp64) and part of the y neighbours do not stay in the
  4 MiB L2 per XCD and are fetched again from the Infinity Cache; in 2D a row is only 64 KiB.
  Not verified.
- All three runs are at the power limit although memory-bound; the clock drops to 1616–1962 MHz.
- VALU 11–19 % (address arithmetic and the stencil sum); `VALU lanes` ≈ 100 % (boundary threads
  do not matter).
- Prediction before the measurement: useful bandwidth close to `copy` (3.2–3.5 TB/s). Wrong: the
  missing neighbour reuse in L2 halves it in 3D.

## srad

Level 3, Berkeley dwarf "Structured Grids". Added 2026-12-09 (0.1.0; 0.2.0 same day: input as in
OpenDwarfs, validation tool; 0.2.1: region kernel renamed to `noise_stat_kernel`). The suite takes one
application per dwarf as chosen by OpenDwarfs (Feng et al. 2012; OpenDwarfs 2025, Ropero et al.),
which uses srad from Rodinia (Che et al. 2009) for this dwarf. Written from scratch after the
algorithm (Yu and Acton 2002, equations 33, 58, 61); no code taken over (OpenDwarfs is OpenCL and
LGPL; host code, timing and verification have to follow the suite contract anyway).

**Kernel.** One time step = three launches:
1. `noise_stat_kernel` (one block): mean and variance of the region 0..127 x 0..127, q0^2 = var / mean^2.
   OpenDwarfs copies the whole image to the host and back in every step for this.
2. `srad1_kernel` (OpenDwarfs `srad_cuda_1`): per pixel the differences to the 4 neighbours and the diffusion coefficient c
   (eq. 33, 5 divisions), clamped to [0, 1]; writes dN, dS, dW, dE, c.
3. `srad2_kernel` (OpenDwarfs `srad_cuda_2`): divergence (eq. 58) and image update J += lambda/4 * divergence (eq. 61).

Blocks of 16 x 16 pixels as in the original, one thread per pixel, no LDS; neighbours outside the
image are clamped to the edge (as the original does at the block borders of the image). Input as
in OpenDwarfs: J = exp(u), u pseudo-random in [0, 1), so J in [1, e] (OpenDwarfs: u = rand() /
RAND_MAX with srand(7); the suite uses its fixed-seed hash, the same image on every system). 0.1.0
used u in [0.5, 1.5) without exp. No `--values`: a zero or constant image makes the region
variance 0.

**Sizes.** Chosen per memory level as in Johnston & Milthorpe 2018 (Extended OpenDwarfs: problem
sizes by cache level). 6 image-sized arrays: 24 B per pixel in fp32. `srad_fp32_hbm` 8192^2
(1.5 GiB), `srad_fp32_llc` 2048^2 (96 MiB, fits the 256 MiB Infinity Cache), `srad_fp64_hbm`
8192^2 (3 GiB). Region 0..127 x 0..127 and lambda 0.5 as in the OpenDwarfs inputs.

**Contract values.** Per pixel and step 13 values (srad1: read 1, write 5; srad2: read 6, write 1),
52 B in fp32: ideal neighbour reuse. 41 FLOP per pixel (a division counted as 1). AI = 0.79 (fp32),
0.39 (fp64).

**Verification (every run).** (1) A 256 x 256 image runs 10 steps on the GPU and is compared with a
host reference (same formulas; relative tolerance 1e-4 in fp32, 1e-10 in fp64). (2) After the ROI
every pixel of the large image must be finite and inside the initial range [1, e] (c in [0, 1]
keeps the update a weighted mean). Both checks are written by the same author as the kernels.

**Validation against OpenDwarfs (once, independent).** The suite kernels run on exactly the input
of the OpenDwarfs original, and the images after the same number of steps are compared pixel by
pixel. Both programs must run on the same machine (same `rand()`).

    # 1. OpenDwarfs original (OpenCL, outside the suite; github.com/uva-trasgo/OpenDwarfs2025)
    git clone https://github.com/uva-trasgo/OpenDwarfs2025.git && cd OpenDwarfs2025
    ./autogen.sh && mkdir build && cd build
    ../configure --with-apps=srad --with-opencl-sdk=/opt/rocm --with-opencl=/opt/rocm/lib && make
    ./srad -t 1 -- 256 256 0 127 0 127 0.5 10 -o -B 16   # GPU; -> srad_out.txt (5 decimals)
    # 2. suite kernels on the same input (from the suite directory)
    hipcc -O3 -std=c++17 -ffp-contract=fast --offload-arch=gfx942 tools/srad_compare.cpp -o build/srad_compare
    build/srad_compare 256 256 0.5 10 suite_out.txt
    # 3. compare
    python3 tools/compare_srad.py <path>/srad_out.txt suite_out.txt     # PASS / FAIL

Expected differences: rounding of the reference output (5e-6) plus the region statistics, which
OpenDwarfs sums in float on the host and the suite in double; in a numpy model of the original this
gave up to 8e-5 after 10 steps and 5e-6 with double sums (tolerance of the script: 2e-4).
Result on GPU401 (2026-12-09, 256 x 256, 10 steps, lambda 0.5): PASS. 65 536 pixels, values
1.17498 ... 2.35419; largest difference 8.2e-5 (row 80, col 151: 1.934130 vs. 1.934048), mean
8.5e-6, no pixel above 2e-4. Largest difference and its position are the same as in the numpy
model of the original with float sums, i.e. the deviation comes from the float summation of the
region statistics in the original.

**Results (2026-12-09, 0.1.0 with input in [0.5, 1.5), one repetition each, GPU401):**

| Run | useful bandwidth | GFLOP/s | power | clock | VALU | L1 | L2 | beyond L2 | HBM | values per pixel over L2-fabric |
|---|---|---|---|---|---|---|---|---|---|---|
| `srad_fp32_hbm` | 1.95 TB/s | 1540 | 730 W | 2062 MHz | 21.8 % | 10.1 % | 17.3 % | 65.5 % | 38.7 % | 23.2 |
| `srad_fp32_llc` | 1.86 TB/s | 1465 | 582 W | 2062 MHz | 18.9 % | 8.8 % | 15.0 % | 60.7 % | 15.9 % | 22.6 |
| `srad_fp64_hbm` | 2.67 TB/s | 1054 | 757 W | 1920 MHz | 15.1 % | 27.3 % | 18.7 % | 62.6 % | 49.6 % | 16.2 |

(values per pixel = beyond-L2 bytes / (useful bytes / 52 or 104 B); ideal 13)

- fp32 moves 1.8x the ideal traffic, fp64 only 1.25x. Presumably the 16 x 16 blocks: a wavefront
  covers 4 rows of 16 pixels, i.e. 64 B per row in fp32 (half a 128-byte line) but a full line in
  fp64. Not verified.
- The L2-fabric link is not saturated (61-66 % vs. the practical maximum of 78-80 %), the VALU is
  at 15-22 %, and fp32 runs at the full clock below the power limit: no single component limits.
  The LLC run (data in the Infinity Cache, HBM 16 %) reaches the same useful bandwidth as the HBM
  run, so HBM is not the limit either. Candidates (not verified): partial-line writes of the five
  output arrays, the three dependent launches per step with a one-block reduction in between, many
  concurrent streams (6 arrays).
- Only fp64 is at the power limit (757 W, 1920 MHz).
- Prediction before the measurement (Claude): 2-3 TB/s useful, VALU 20-35 %, at the power limit.
  fp64 inside, fp32 slightly below; VALU lower; power limit only for fp64.

## spmv

Level 3, Berkeley dwarf "Sparse Linear Algebra". Added 2026-12-09 (0.1.0). Application as chosen
by OpenDwarfs ("csr", originally by Bell and Garland, NVIDIA; Apache License 2.0). Written from
scratch after the algorithm of the OpenDwarfs kernel.

**Kernel.** out = y + A x with A in CSR format (row pointers Ap, column indices Aj, values Ax).
One thread per row, 256 threads per block: the thread starts from y[row] and adds the products of
its row in order. The reads of x are indirect (gather through Aj). Deviation from the original:
the original writes the sum back into y, the suite into a separate out, so that repeated launches
compute the same thing (same traffic).

**Matrix.** Generated like OpenDwarfs `createcsr` (`rand_csr`): non-zeros per row normally
distributed (mean N x density, standard deviation stddev x mean, clamped to 0 ... 2 x mean),
distinct uniformly random columns sorted per row, values uniform in (-1, 1) without 0; x and y
uniform in [0, 1). Random numbers from the suite's fixed-seed hash instead of `rand()` (same matrix
on every system, generated in parallel). Density 0.5 % and stddev 0.01 as in the OpenDwarfs inputs
(Johnston & Milthorpe 2018: `createcsr -n N -d 5000`). The benchmark prints the matrix statistics
(non-zeros, mean and standard deviation per row) to compare with `createcsr`.

**Sizes** per memory level (as srad): `spmv_fp32_hbm` N = 163840 (134 M non-zeros, 1.07 GiB, about
4x the Infinity Cache), `spmv_fp32_llc` N = 40960 (8.4 M, 64 MiB), `spmv_fp64_hbm` N = 163840
(1.6 GiB).

**Contract values.** Bytes per launch: Ap, Aj, Ax once, x once (ideal reuse of the gathered
elements), y read, out written. FLOP: 2 per non-zero. AI ~ 0.25 (fp32), ~ 0.17 (fp64).

**Verification (every run).** Every row against a host reference in double precision. Tolerance per
row = the error bound of recursive summation (Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., sec. 4.2): 2 gamma_n sum |terms|, gamma_n = n u / (1 - n u), u = unit
roundoff, n = terms in the row.

**Validation against OpenDwarfs (once, independent).** `tools/spmv_compare.cpp` reads a matrix file
written by the original `createcsr`, builds x and y exactly as the original `csr` program does
(`rand()` without `srand`), runs the suite kernel on the GPU and the original serial reference
`spmv_csr_cpu` (copied unchanged from OpenDwarfs `csr.c`) on the host, and compares row by row.
Tolerance fixed before the comparison: the same summation bound as above (both sum in float in the
same order; they may differ only in rounding, e.g. fused multiply-add on the GPU).

    # 1. OpenDwarfs createcsr (only the matrix generator is needed; no OpenCL)
    git clone https://github.com/uva-trasgo/OpenDwarfs2025.git && cd OpenDwarfs2025
    ./autogen.sh && mkdir build && cd build
    ../configure --with-apps=csr --with-opencl-sdk=/opt/rocm --with-opencl=/opt/rocm/lib && make
    ./createcsr -n 16384 -d 5000 -R -f matrix_16384.txt      # -R: fixed seed
    # 2. suite kernel vs. original reference (from the suite directory)
    hipcc -O3 -std=c++17 -ffp-contract=fast --offload-arch=gfx942 tools/spmv_compare.cpp -o build/spmv_compare
    build/spmv_compare <path>/matrix_16384.txt                # PASS / FAIL

Result on GPU401 (2026-12-09, `createcsr -n 16384 -d 5000 -R`, 1 342 264 non-zeros): PASS.
4147 of 16 384 rows bitwise equal; largest difference 2.4e-6 (row 12258: 4.52823734 vs.
4.52823496, about 5 units in the last place of float), mean 2.7e-7; the largest difference uses
1.2 % of its row tolerance, no row above it. The differences are rounding: presumably the GPU fuses
multiply and add (one rounding) and the host reference (x86 without -mfma) rounds twice; not checked in
the disassembly. (Test of the tool before: a
kernel that skips the last element of each row fails in every row.)

**Results (2026-12-09, one repetition each, GPU401):**

| Run | useful bandwidth | GFLOP/s | power | clock | VALU | VALU lanes | L1 | L2 | beyond L2 | HBM |
|---|---|---|---|---|---|---|---|---|---|---|
| `spmv_fp32_hbm` | 137 GB/s | 34.2 | 504 W | 2075 MHz | 0.3 % | 97.7 % | 10.8 % | 21.1 % | 76.7 % | 3.0 % |
| `spmv_fp32_llc` | 440 GB/s | 108.9 | 459 W | 2046 MHz | 1.1 % | 97.7 % | 33.9 % | 66.0 % | 9.6 % | 0.0 % |
| `spmv_fp64_hbm` | 204 GB/s | 33.9 | 520 W | 2076 MHz | 0.3 % | 97.7 % | 10.7 % | 22.5 % | 77.0 % | 4.0 % |

- About 25x slower than `copy` although the result is correct (validation above). The link between
  L2 and the fabric is saturated (77 %, ~4.1 TB/s), but only 137 GB/s of it is useful: every byte
  crosses it ~30 times. The HBM axis (3 %) matches the useful bandwidth (137 GB/s of 5.3 TB/s):
  each byte comes from HBM once, the repeated fetches are served by the Infinity Cache.
- Presumably the access pattern of one thread per row: the 64 lanes of a wavefront walk 64
  different rows, every load instruction touches 64 different cache lines, and a line (32 values
  in fp32) is evicted from L2 before the lane needs its next value, so it is fetched again up to
  32 times. Known weakness of this "scalar CSR" kernel on GPUs (Bell and Garland 2009 propose a
  kernel with one wavefront per row instead). Not verified with counters per cache level.
- `VALU lanes` 97.7 %: lanes whose row is shorter finish the loop early and idle (rows differ by
  about 1 % in length).
- Prediction before the measurement (Claude): 0.5-1.5 TB/s useful. Wrong by a factor 4-10: the
  repeated fetches were not foreseen.

## lavamd

Level 3, Berkeley dwarf "N-Body". Added 2026-12-09 (0.1.0). OpenDwarfs' N-Body application (gem)
needs molecule input files; the suite generates all inputs itself, so this dwarf follows Rodinia
(Che et al. 2009): lavaMD (Szafaryn et al., derived from the molecular dynamics code ddcMD). Rule:
application as in OpenDwarfs, where that is not runnable without external files: Rodinia (from
which OpenDwarfs took most of its applications). Written from scratch after the algorithm of the
Rodinia CUDA version.

**Kernel.** The space is divided into boxes1d^3 boxes of 100 particles. Every particle interacts
with all particles of its own box and of its (up to 26) neighbour boxes; per pair:
r2 = v_i + v_j - (x_i x_j + y_i y_j + z_i z_j), vij = exp(-2 alpha^2 r2), contributions q_j vij
to the potential and q_j 2 vij (pos_i - pos_j) to the force (alpha = 0.5). As in Rodinia: one block
of 128 threads per home box (100 threads with a particle, 28 idle), the home box and each neighbour
box staged in LDS. Deviation: the sums stay in registers and are written once (Rodinia adds into
the result in global memory and runs the kernel once from 0: same result), so repeated launches
compute the same thing.

**Input.** v, x, y, z and charge of every particle in {0.1, 0.2, ..., 1.0} as in Rodinia (there
`rand() % 10 + 1` with `srand(time)`, i.e. a different input in every run; here the suite's
fixed-seed hash). fp64 as in Rodinia; fp32 added.

**Size.** boxes1d 30 (2.7 M particles, 7.3 G pair interactions per launch); Rodinia's run script
uses 10. The data (194 MiB in fp64) fit the Infinity Cache; the kernel is compute-bound, so the
size mainly sets the launch length.

**Contract values.** FLOP per pair interaction: 24 (exp counted as 1). Bytes per launch: every
particle read once and its result written once (ideal reuse of the neighbour boxes). AI ~ 1000.

**Verification (every run).** 64 boxes spread over the space (corners, edges, interior) against a
host reference in double. Tolerance per particle and component: twice the summation error bound
(Higham, sec. 4.2) plus 12 units in the last place per term for exp() and the products.

**Validation against Rodinia (once, independent).** `tools/lavamd_compare.cpp` contains Rodinia's
serial/OpenMP reference (`kernel_cpu` of `openmp/lavaMD`, the box construction of `main.c` and the
structs of `main.h`; code lines unchanged, BSD-style Rodinia licence, notice kept; source: Rodinia
3.1 via github.com/yuhc/gpu-rodinia, commit 9c10d3e). It runs Rodinia's reference and the suite
kernel (fp64) on the same input and compares all four results of every particle. Tolerance fixed
before the comparison: as in the verification above. No external files needed.

    hipcc -O3 -std=c++17 -ffp-contract=fast --offload-arch=gfx942 -fopenmp tools/lavamd_compare.cpp -o build/lavamd_compare
    build/lavamd_compare 10                                   # PASS / FAIL

Result on GPU401 (2026-12-09, boxes1d 10, 100 000 particles, 400 000 results): PASS. 224 483 results
bitwise equal; largest difference 9.1e-13 (particle 15639, potential v = 1964.03258502337, about 2
units in the last place of double); it uses 0.3 % of its tolerance, no result above it. (Test of
the tool before: a kernel with factor 2.001 instead of 2 in the force fails in every force result.)

**Results (2026-12-09, one repetition each, GPU401):**

| Run | GFLOP/s | power | clock | VALU | VALU lanes | LDS | SALU | L1 | L2 | beyond L2 | HBM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `lavamd_fp64` | 11 972 | 743 W | 1674 MHz | 104.0 % | 78.1 % | 52.9 % | 7.0 % | 1.0 % | 1.1 % | 1.1 % | 0.0 % |
| `lavamd_fp32` | 16 960 | 729 W | 1934 MHz | 107.8 % | 78.1 % | 32.4 % | 3.8 % | 0.6 % | 0.7 % | 0.5 % | 0.0 % |

- Compute-bound: all memory axes about 1 %, the VALU axis above 100 % (multi-cycle instructions,
  here exp, as for `fma_int64` and the special functions of `read_compute`, H10).
- `VALU lanes` 78.1 % = 100 / 128 exactly: 28 of the 128 threads per block have no particle. As
  predicted; the first application where the lane metric shows idle lanes that the VALU axis hides.
- LDS 53 % (fp64) / 32 % (fp32): the staged neighbour boxes are read by every thread for every
  pair. Together with the VALU this is a mixture (VALU + LDS) that no Level 1 or 2 benchmark has
  (presumably; to be checked in the coverage analysis).
- Close to the power limit (743 / 729 W of 760 W); fp64 at 1674 MHz.

## bfs

Level 3, Berkeley dwarf "Graph Traversal". Added 2026-12-09 (0.1.0). Application as chosen by
OpenDwarfs, which took it from Rodinia; algorithm of Harish and Narayanan (HiPC 2007, "Accelerating
Large Graph Algorithms on the GPU using CUDA"). Written from scratch after the algorithm. BFS is
also the core kernel of the Graph500 benchmark.

**Algorithm.** Result: for every node its distance (number of edges) from the source node, -1 if
unreachable. Level-synchronous: one iteration of the level loop handles the current frontier.
- `bfs1_kernel`: every node in the frontier (`mask`) leaves it and marks its unvisited neighbours
  (cost = own cost + 1, `updating_mask` = 1).
- `bfs2_kernel`: every marked node joins the new frontier and becomes visited; a flag tells the
  host that something changed.
- The host reads the flag after every level (one small copy per level, as the original) and stops
  when nothing changed. Two separate masks keep the current level and the next one apart (same
  principle as the two grids of a Jacobi solver).

One thread per node, 512 threads per block as in the original. Only threads of frontier nodes do
work: divergence, and many short launches with little work. Two threads may mark the same node in
one level; both write the same cost, so the result is unique. One iteration of the timed loop = one
complete search (reset kernel + all levels). Graph stored as in the original: per node (starting,
no_of_edges) into one edge list (the CSR format of `spmv` without values).

**Graph.** Generated like Rodinia/OpenDwarfs `graphgen`: every node draws 2-4 edges to uniformly
random nodes, each stored in both directions (about 6 entries per node; self-loops and duplicates
possible, as in the original). Random numbers and the source node from the suite's fixed-seed hash
instead of `rand()`/`time()`; no graph file (the original reads one).

**Sizes** per memory level: `bfs_hbm` 2^25 nodes (~200 M edge entries, 1.3 GB), `bfs_llc` 2^22
nodes (160 MB). Rodinia's largest standard input has 1 M nodes.

**Contract values.** No floating point (`a_gflop` = 0). Bytes per search: per level the two flags of
every node (2 B per node and level), per node its record and cost (12 B), per edge entry its target
and the target's visited flag (5 B). Extra field `d_gteps`: traversed edge entries per second (the
Graph500 measure).

**Verification (every run).** All costs against a queue-based host BFS (a different algorithm than
the level-synchronous one), exact.

**Validation against Rodinia (once, independent).** `tools/bfs_compare.cpp` contains Rodinia's
OpenMP traversal (the level loop of `openmp/bfs/bfs.cpp`, code lines unchanged, BSD-style Rodinia
licence, notice kept). It runs it and the suite kernels on the same graph and compares the cost of
every node exactly (integers, no tolerance). The graph can come from the original generator:

    # graph from OpenDwarfs graphgen (writes to ../test/graph-traversal/bfs/graph<name>.txt)
    cd OpenDwarfs2025 && mkdir -p test/graph-traversal/bfs gg && cd gg
    g++ -O2 -std=c++17 ../graph-traversal/bfs/graphgen.cpp -o graphgen && ./graphgen 1000000 1M
    # suite kernels vs. Rodinia's traversal (from the suite directory)
    hipcc -O3 -std=c++17 --offload-arch=gfx942 -fopenmp tools/bfs_compare.cpp -o build/bfs_compare
    build/bfs_compare --file <path>/test/graph-traversal/bfs/graph1M.txt      # PASS / FAIL
    build/bfs_compare --nodes 1000000                                         # suite's own graph

Result on GPU401 (2026-12-09, graph from the original graphgen, 1 000 000 nodes, 5 999 728 edge
entries, source 444920): PASS, all 1 000 000 costs equal; all nodes reached, depth 11, 12 GPU
levels (the last finds nothing). (Test of the tool before: a kernel that adds 1 to the cost for some
nodes fails.)

**Results (2026-12-09, one repetition each, GPU401):**

| Run | GTEPS | bytes/s (contract) | power | clock | VALU | VALU lanes | L1 | L2 | beyond L2 | HBM |
|---|---|---|---|---|---|---|---|---|---|---|
| `bfs_hbm` | 17.4 | 203 GB/s | 567 W | 2076 MHz | 4.8 % | 40.4 % | 11.7 % | 20.2 % | 59.7 % | 21.9 % |
| `bfs_llc` | 18.9 | 208 GB/s | 480 W | 2077 MHz | 4.7 % | 37.4 % | 11.7 % | 20.1 % | 51.8 % | 15.9 % |

- `VALU lanes` 37-40 %: most lanes idle, because only threads of frontier nodes work (in the first
  and last levels almost none). The divergence of the level-synchronous scheme, visible directly.
- Full clock, well below the power limit (480-570 W): the GPU does little useful work per cycle.
- Irregular accesses (neighbours at random positions): traffic beyond L2 52-60 % but useful
  bytes only ~0.2 TB/s; the LLC run is hardly faster than the HBM run.
- Time per search: ~11.5 ms (hbm, ~200 M edge entries) and ~1.3 ms (llc, ~25 M) for 12 levels,
  i.e. ~0.1 ms per level in the small graph: launches and the host check per level presumably
  weigh in there (not measured separately).



## fft

Level 3, Berkeley dwarf "Spectral Methods". Added 2026-12-10 (0.1.0). Application as chosen by
OpenDwarfs (fft), which took it over from the SHOC suite (Danalis et al. 2010, level 1 "FFT"). Rule:
the application is chosen as in OpenDwarfs, the implementation follows the original from which
OpenDwarfs ported it (here SHOC). SHOC's kernel uses the algorithm of Volkov and Kazian ("Fitting
FFT onto G80 Architecture", UC Berkeley 2008). Written from scratch after the algorithm.

**Kernel.** Many independent forward FFTs of 512 complex points, X[k] = sum_n x[n] exp(-2 pi i n k / 512).
One workgroup of 64 threads per FFT, every thread holds 8 values in registers. With
n = a + 8b + 64j and k = k0 + 8k1 + 64k2 the FFT splits into three radix-8 passes:
- pass 1: thread a + 8b loads x[t + 64j] (coalesced), 8-point DFT over j, twiddle factors;
- exchange through LDS (barrier), pass 2: 8-point DFT over b, twiddle factors;
- exchange through LDS (barrier), pass 3: 8-point DFT over a, coalesced store of X[t + 64 k2].

The 8-point DFT is a radix-2 decimation in frequency in registers (3 of the 9 radix-2 stages), so
there are 2 LDS exchanges instead of 8. Real and imaginary parts are exchanged in separate LDS
arrays of 8 x 8 x 9 values as in SHOC. Differences to SHOC:
- out of place (input buffer -> output buffer) instead of in place, so that repeated launches compute
  the same thing; the traffic is the same (every value read once, written once);
- own LDS index layout, free of bank conflicts for 4-byte values (SHOC: padding 66 and 72);
- twiddle factors with `sincospi` of the exactly reduced angle (SHOC: `cos`/`sin`);
- OpenDwarfs runs a single FFT per launch (too small for the GPU); SHOC runs many, as here.

**Input.** Real and imaginary parts in [-1, 1) as in SHOC (there `rand()` without seed; here the
suite's fixed-seed hash). fp32 and fp64 as in SHOC.

**Sizes** per memory level: `fft_fp32_hbm` 262 144 FFTs (input and output 1 GiB each),
`fft_fp32_llc` 12 288 FFTs (96 MiB together), `fft_fp64_hbm` 262 144 FFTs (4 GiB). SHOC's sizes:
1, 8, 96 and 256 MB.

**Contract values.** FLOP: the usual count 5 n log2(n) per FFT (as SHOC). Bytes: every value read once
and written once. AI = 2.8 (fp32), 1.4 (fp64). Expected `[H]`: memory-bound from HBM.

**Verification (every run).** 64 FFTs spread over the buffer against the direct DFT in long double
(80-bit on x86) of the same rounded input. Tolerance per FFT, normwise, fixed before the
comparison: error bound of the Cooley-Tukey FFT (Higham, Accuracy and Stability of Numerical
Algorithms, 2nd ed., Theorem 24.2): log2(n) eta / (1 - log2(n) eta), eta = mu + gamma_4 (sqrt2 + mu),
twiddle error mu = 4u. n = 512: 5.2e-6 (fp32), 9.7e-15 (fp64). Extra field `e_verify_rel_error`: the
largest relative error found.

**Validation against SHOC (once, independent).** `tools/fft_compare.cpp` runs the suite kernel (HIP)
and SHOC's `fft1D_512` (OpenCL; SHOC's kernel file read unchanged from a SHOC checkout, build
options and launch as in SHOC) on the same input. Tolerance fixed before the comparison:
(1) every FFT: suite vs. SHOC within 2 tol (both lie within tol of the exact result); (2) 64 FFTs:
suite and SHOC each within tol of the long double DFT. SHOC's own `--dump-sp` option is not used:
it prints only 6 significant digits, too few for this tolerance. (SHOC's own check runs forward and
inverse on two identical halves of the buffer and compares the halves: a consistency check, not a
comparison with the exact result.)

    git clone -b master-2025 https://github.com/vetter/shoc.git
    hipcc -O3 -std=c++17 --offload-arch=gfx942 tools/fft_compare.cpp -lOpenCL -o build/fft_compare
    build/fft_compare --shoc-kernel shoc/src/opencl/level1/fft/fft.cl --precision fp32   # PASS / FAIL
    build/fft_compare --shoc-kernel shoc/src/opencl/level1/fft/fft.cl --precision fp64

Result on GPU401 (2026-12-10, 2048 FFTs, 1 048 576 values, SHOC master-2025): PASS in both precisions.
- fp32: 9.4 % of the values bitwise equal; largest difference suite vs. SHOC 1.42e-7 (FFT 1424),
  1.4 % of the allowed 2 tol; against the long double DFT: suite 1.09e-7, SHOC 1.35e-7 (tol 5.18e-6).
- fp64: 6.8 % bitwise equal; largest difference 3.0e-16 (FFT 1247), 1.6 % of 2 tol; against the long
  double DFT: suite 1.99e-16, SHOC 2.80e-16 (tol 9.65e-15).
Both implementations lie about 40-50 times below the bound; the suite kernel is slightly more
accurate than SHOC (presumably the exactly reduced twiddle angles, `[H]`). (Test of the
verification before, CPU emulation: a wrong twiddle factor gives relative error 0.012 and fails.)

**Results (2026-12-10, one repetition each, GPU401):**

| Run | GFLOP/s | bytes/s (contract) | power | clock | VALU | VALU lanes | LDS | L1 | L2 | beyond L2 | HBM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `fft_fp32_hbm` | 9 429 | 3.35 TB/s | 757 W | 1233 MHz | 93.3 % | 100 % | 14.3 % | 28.6 % | 25.5 % | 66.7 % | 62.5 % |
| `fft_fp32_llc` | 8 251 | 2.93 TB/s | 758 W | 1781 MHz | 64.2 % | 100 % | 9.9 % | 19.7 % | 17.7 % | 60.7 % | 22.7 % |
| `fft_fp64_hbm` | 4 845 | 3.45 TB/s | 757 W | 1358 MHz | 59.6 % | 100 % | 15.6 % | 15.6 % | 27.8 % | 66.7 % | 64.3 % |

- All three runs at the power limit (757-758 W of 760 W), clock reduced to 1233-1781 MHz: the first
  Level 3 application that is limited by power together with high memory traffic.
- Prediction "memory-bound from HBM" only partly right: HBM 62-64 % and 3.4 TB/s useful, but the
  VALU is busy at the same time (fp32: 93 % at 1233 MHz). Memory and VALU load together drive the
  power to the limit, the limit lowers the clock.
- `VALU lanes` 100 %: 64 threads per FFT, no divergence (as expected). LDS 10-16 %: the two
  exchanges are not the bottleneck (as predicted).
- `fft_fp32_llc` slower than `fft_fp32_hbm` (2.93 vs. 3.35 TB/s) although its data come from the
  Infinity Cache (HBM 22.7 %). One launch moves only 96 MiB (~34 us); launch overhead presumably
  weighs in `[H]`, not measured.

## cfd

**Experiment, not part of the suite** (decided 2026-12-10): built and checked on the CPU, then moved
to `src/experimental/` and `config/runs_experimental.cfg`; the solver is too complex to be explained
within the thesis. The Unstructured Grids dwarf is therefore not covered by the suite (limitation).

Berkeley dwarf "Unstructured Grids". Added 2026-12-10 (0.1.0). Application as chosen by
OpenDwarfs (cfd), ported there from Rodinia; original: the finite volume solver for the 3D Euler
equations of compressible flow by Corrigan et al. (AIAA 2009-4001), Rodinia CUDA version
`euler3d.cu`. Written from scratch after the algorithm. (Rodinia also lists backprop under
Unstructured Grids; its access pattern is a dense matrix-vector product, so it is not used here.)

**Kernel.** State per cell: density, momentum x/y/z, energy, stored as structure of arrays as in
Rodinia. Per cell 4 faces: neighbour index (or -1 wall, -2 far field) and face normal (into the cell,
length = face area). One iteration as in Rodinia: device copy of the state, `step_factor`
(0.5 / (sqrt(volume) (|v| + c))), then 3 Runge-Kutta stages of `flux` (own flux contribution; per
face the neighbour's state through the index list, artificial viscosity, mean of both flux
contributions times the normal; wall: pressure times normal; far field: free-stream values) and
`time_step`. One thread per cell, 192 threads per block. Constants as in Rodinia (gamma 1.4, Mach
1.2, smoothing 0.2). Differences: bounds check instead of padding the cell count; free-stream values
as kernel argument instead of `__constant__` memory.

**Mesh.** Rodinia reads a mesh file (`fvcorr.domn.097K` / `193K`, around a wing); the suite generates
its mesh: cubes^3 cubes of edge 1/4, each split into 6 tetrahedra (Freudenthal subdivision,
conforming), small obstacles (3^3 cubes) on a lattice of spacing 12 cubes so that the flow is
disturbed everywhere, far field on the outside. Checked when generated (tests): every neighbour
relation is mutual with opposite normals, the normals of every cell sum to zero.
`--order ordered` numbers the cells as generated (cube by cube: neighbours mostly close in memory),
`--order random` renumbers them randomly (fixed seed). Same mesh and same physics, only the memory
layout differs: the numbering is a lever inside the application.

**Window.** The state starts uniform at the free stream as in Rodinia. On the generated mesh the
scheme becomes unstable after about 450-700 iterations (inf/NaN); Rodinia's own CPU code on the same
mesh blows up at the same point (checked with `tools/cfd_compare.cpp`), so this is a property of the
scheme on this mesh, not of the port. The benchmark therefore repeats a fixed window: setup runs 100
iterations from the uniform start (about 70 % of the cells then differ from the free stream) and
saves the state; the timed loop restores it every 100 iterations (one device copy, not counted).
Every run computes iterations 100-200 of the flow.

**Sizes.** `cfd_fp32_hbm_ordered` / `_random`: 110^3 cubes, 7.9 M cells, 1.2 GB; `cfd_fp32_llc_ordered`:
46^3 cubes, 0.58 M cells, ~85 MiB; `cfd_fp64_hbm_ordered`: 2.2 GB. Rodinia's meshes (97 K / 193 K cells)
would fit the Infinity Cache.

**Contract values.** FLOP counted per operation in the kernels (division and square root as 1): about
1400 per cell and iteration for an interior cell (exact count per mesh in `flop_per_iteration`).
Bytes per cell and iteration: every array element once, the neighbours' states not counted (ideal
reuse): 131 values and 12 indices (572 B in fp32). AI ~ 2.4 (fp32).

**Verification (every run).** One flux evaluation of the final state, 64 cells spread over the mesh
plus 16 at walls and 16 at the far field, against a host reference in long double; no inf/NaN in the
state. Tolerance per value, fixed before the comparison: gamma_n sum|terms| (recursive summation,
Higham sec. 4.2) plus 32 u per term. The 32 u are an estimate per term (about 20 rounded operations;
the pressure p = 0.4 (E - rho |v|^2 / 2) loses about a factor 1.4 to cancellation at Mach 1.2), not a
derived bound. Test before (CPU emulation): a factor 1.0001 in one viscosity term fails.

**Validation against Rodinia (once, independent).** `tools/cfd_compare.cpp` contains Rodinia's CPU
solver (`openmp/cfd/euler3d_cpu.cpp`: lines 17-368 unchanged, the far-field setup and mesh reading
of `main()` unchanged in a function; Rodinia 3.1 via github.com/yuhc/gpu-rodinia, commit 9c10d3e;
copyright notice kept). Procedure, tolerances fixed before the comparison:
0. the suite's mesh is written in Rodinia's file format and read with Rodinia's code; it must be
   identical (format check);
1. both run 100 iterations from the uniform start; the difference is reported only (rounding
   differences grow over the nonlinear iterations, no bound derived);
2. from Rodinia's state after 100 iterations each kernel once in both, same input: flux within 2 tol
   of each other and each within tol of the long double reference; step factor within 32 u
   (relative); time step within 2 x 3 u (|old| + |factor flux|).

Only fp32 (Rodinia's double CPU version stores the state in another layout); fp64 shares the
template code and is checked by the verification of every run.

    hipcc -O3 -std=c++17 --offload-arch=gfx942 tools/cfd_compare.cpp -o build/cfd_compare
    build/cfd_compare --cubes 24 --order ordered      # PASS / FAIL
    build/cfd_compare --cubes 24 --order random
    build/cfd_compare --mesh <rodinia>/data/cfd/fvcorr.domn.097K   # optional: Rodinia's own mesh

Test of the tool before (CPU emulation, HIP kernels on the CPU): PASS on 24^3 cubes (89.7 % of the
flux values bitwise equal, 2.0 % of 2 tol); a factor 1.0001 in one viscosity term fails (249 values).
Rodinia's own mesh: not available (only in the Rodinia data package, not in the GitHub mirror); open.

Result on GPU401: open.

**Results:** open.
