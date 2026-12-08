// ---- benchmark metadata ----
// benchmark=stencil
// level=3
// component=GPU/Memory/Bandwidth
// description=Jacobi sweeps of a structured grid (Berkeley dwarf Structured Grids): 7-point stencil in 3D or 5-point in 2D, one thread per grid point, neighbours through the caches
// tags=stencil;dwarf;structured-grid;memory-bound
// version=0.1.0
// precisions=fp64,fp32
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.dims=3|2, 3|3: 7-point stencil on an n x n x n grid; 2: 5-point stencil on an n x n grid
// param.size=auto|auto; 3D: 16 ... 1024; 2D: 64 ... 32768|Edge length n of the grid (points per dimension, boundary included); auto = 512 (3D) or 8192 (2D): two grids of 1 GiB (3D) or 512 MiB (2D) in fp64, above the 256 MiB Infinity Cache
// param.precision=fp64|see precisions|Data type
// param.values=default|default, zero, const, random|Initial values of the grid (common option, src/common/bench.h); default = random (as --values random)
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// stencil: Jacobi sweeps of a structured grid, as in a simple explicit heat
// equation solver. Every time step reads the old grid and writes the new one:
//
//   3D: new = c0 * old[x,y,z] + c1 * (sum of the 6 neighbours)    c0 = 1/4, c1 = 1/8
//   2D: new = c0 * old[x,y]   + c1 * (sum of the 4 neighbours)    c0 = 1/2, c1 = 1/8
//
// c0 + (2 * dims) * c1 = 1: every new value is a weighted mean of old values, so
// values stay inside their initial range (no overflow over many steps). The
// boundary points are fixed (Dirichlet) and never written. One kernel launch per
// time step, then the two grids swap roles (ping-pong).
//
// Level 3: written like a straightforward GPU port of such a solver (one thread
// per point, blocks of 64 x 4 points, no LDS tiling, no temporal blocking); how
// much of the neighbour reuse the caches catch is part of what is measured.
// Note: the grid smooths over the time steps (diffusion), so the data values
// change during the run (fewer bit changes in later steps).
// Source: from scratch by Claude (Opus 5.5).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <vector>

static const int BX = 64;              // threads per block in x (one wavefront per row)
static const int BY = 4;               // threads per block in y; 256 threads per block
static const int STEPS_PER_CHECK = 8;  // time steps launched between two clock checks
static const int VERIFY_STEPS = 20;    // time steps of the small verification run

// ---------------------------------------------------------------------------
// Kernels: one thread per interior point
// ---------------------------------------------------------------------------

// The sum is formed in a fixed order and the last step uses an explicit fma, so the
// host reference below gives the same rounding (no freedom for -ffp-contract).
template <typename T>
__global__ void stencil3d_kernel(const T* __restrict__ in, T* __restrict__ out, int n, T c0, T c1) {
    const int x = 1 + blockIdx.x * BX + threadIdx.x;
    const int y = 1 + blockIdx.y * BY + threadIdx.y;
    const int z = 1 + blockIdx.z;
    if (x > n - 2 || y > n - 2) return;
    const size_t sx = 1, sy = (size_t)n, sz = (size_t)n * n;
    const size_t i = (size_t)z * sz + (size_t)y * sy + x;
    const T sum = in[i - sx] + in[i + sx] + in[i - sy] + in[i + sy] + in[i - sz] + in[i + sz];
    out[i] = fma(c0, in[i], c1 * sum);
}

template <typename T>
__global__ void stencil2d_kernel(const T* __restrict__ in, T* __restrict__ out, int n, T c0, T c1) {
    const int x = 1 + blockIdx.x * BX + threadIdx.x;
    const int y = 1 + blockIdx.y * BY + threadIdx.y;
    if (x > n - 2 || y > n - 2) return;
    const size_t sx = 1, sy = (size_t)n;
    const size_t i = (size_t)y * sy + x;
    const T sum = in[i - sx] + in[i + sx] + in[i - sy] + in[i + sy];
    out[i] = fma(c0, in[i], c1 * sum);
}

// Grid of blocks over the interior points: x and y in tiles of 64 x 4, z (3D) one per block row
static dim3 launch_grid(int dims, int n) {
    const unsigned gx = (unsigned)((n - 2 + BX - 1) / BX);
    const unsigned gy = (unsigned)((n - 2 + BY - 1) / BY);
    return dims == 3 ? dim3(gx, gy, (unsigned)(n - 2)) : dim3(gx, gy, 1);
}

template <typename T>
static void step(int dims, int n, const T* in, T* out, T c0, T c1) {
    if (dims == 3) hipLaunchKernelGGL(stencil3d_kernel<T>, launch_grid(3, n), dim3(BX, BY), 0, 0, in, out, n, c0, c1);
    else           hipLaunchKernelGGL(stencil2d_kernel<T>, launch_grid(2, n), dim3(BX, BY), 0, 0, in, out, n, c0, c1);
}

// ---------------------------------------------------------------------------
// Host reference (same arithmetic, same order) for the small verification run
// ---------------------------------------------------------------------------

template <typename T>
static void host_step(int dims, int n, const std::vector<T>& in, std::vector<T>& out, T c0, T c1) {
    const size_t sy = (size_t)n, sz = (size_t)n * n;
    const int zlo = dims == 3 ? 1 : 0, zhi = dims == 3 ? n - 2 : 0;
    for (int z = zlo; z <= zhi; ++z)
        for (int y = 1; y <= n - 2; ++y)
            for (int x = 1; x <= n - 2; ++x) {
                const size_t i = (size_t)z * sz + (size_t)y * sy + x;
                T sum = in[i - 1] + in[i + 1] + in[i - sy] + in[i + sy];
                if (dims == 3) sum = sum + in[i - sz] + in[i + sz];
                out[i] = std::fma(c0, in[i], c1 * sum);
            }
}

// Kernel and host reference on a small grid, VERIFY_STEPS steps; compares every point
template <typename T>
static bool verify_small(int dims, ValueMode vm, T c0, T c1) {
    const int n = dims == 3 ? 64 : 512;
    const size_t total = dims == 3 ? (size_t)n * n * n : (size_t)n * n;
    std::vector<T> a(total), b(total);
    for (size_t i = 0; i < total; ++i) a[i] = number_value<T>(i, vm);
    b = a;                                               // boundary identical in both grids

    T *d_a, *d_b;
    HIP_CHECK(hipMalloc(&d_a, total * sizeof(T)));
    HIP_CHECK(hipMalloc(&d_b, total * sizeof(T)));
    HIP_CHECK(hipMemcpy(d_a, a.data(), total * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, b.data(), total * sizeof(T), hipMemcpyHostToDevice));
    T *din = d_a, *dout = d_b;
    for (int s = 0; s < VERIFY_STEPS; ++s) {
        step<T>(dims, n, din, dout, c0, c1);
        HIP_CHECK(hipGetLastError());
        std::swap(din, dout);
        host_step<T>(dims, n, a, b, c0, c1);
        std::swap(a, b);
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<T> g(total);
    HIP_CHECK(hipMemcpy(g.data(), din, total * sizeof(T), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));

    // same operations in the same order: equal up to rounding differences of the
    // device math library (none expected); tolerance only as a safety margin
    const double tol = sizeof(T) == 8 ? 1e-12 : 1e-5;
    for (size_t i = 0; i < total; ++i)
        if (!(std::fabs((double)g[i] - (double)a[i]) <= tol * std::fabs((double)a[i]) + tol)) {
            fprintf(stderr, "stencil: verification (small grid) failed at %zu: %.17g vs. %.17g\n",
                    i, (double)g[i], (double)a[i]);
            return false;
        }
    return true;
}

// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

template <typename T>
static int run(double duration, int dims, int n, const char* precision, const CommonOptions& common) {
    const T c0 = dims == 3 ? (T)0.25 : (T)0.5;
    const T c1 = (T)0.125;
    const ValueMode vm = common.values == VALUES_DEFAULT ? VALUES_RANDOM : common.values;
    const size_t total = dims == 3 ? (size_t)n * n * n : (size_t)n * n;
    const size_t interior = dims == 3 ? (size_t)(n - 2) * (n - 2) * (n - 2) : (size_t)(n - 2) * (n - 2);
    const dim3 grid = launch_grid(dims, n);
    const unsigned long long blocks = (unsigned long long)grid.x * grid.y * grid.z;

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    fprintf(stderr, "stencil: device %s (%s), %dD n=%d precision=%s values=%s, %.2f GiB per grid\n",
            prop.name, pci, dims, n, precision, value_mode_name(common.values),
            (double)total * sizeof(T) / (1 << 30));

    // ---- setup (not part of the ROI) ----
    T *d_a, *d_b;
    HIP_CHECK(hipMalloc(&d_a, total * sizeof(T)));
    HIP_CHECK(hipMalloc(&d_b, total * sizeof(T)));
    fill_numbers<T>(d_a, total, vm);
    HIP_CHECK(hipMemcpy(d_b, d_a, total * sizeof(T), hipMemcpyDeviceToDevice));   // same boundary

    // ---- warmup (not part of the ROI) ----
    T *din = d_a, *dout = d_b;
    step<T>(dims, n, din, dout, c0, c1);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::swap(din, dout);

    // ---- timed loop = ROI: time steps until duration is reached (contract) ----
    // STEPS_PER_CHECK launches are queued between two clock checks, as a solver
    // would do; one launch = one time step = one iteration.
    long steps = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        for (int s = 0; s < STEPS_PER_CHECK; ++s) {
            step<T>(dims, n, din, dout, c0, c1);
            std::swap(din, dout);
        }
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        steps += STEPS_PER_CHECK;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI) ----
    // 1. small grid against the host reference (same kernel, VERIFY_STEPS steps)
    bool ok = verify_small<T>(dims, vm, c0, c1);
    // 2. large grid: every value finite and inside the initial range (weighted means)
    {
        const double lo = vm == VALUES_ZERO ? 0.0 : vm == VALUES_CONST ? 1.0 : 0.5;
        const double hi = vm == VALUES_ZERO ? 0.0 : vm == VALUES_CONST ? 1.0 : 1.5;
        const double tol = sizeof(T) == 8 ? 1e-12 : 1e-5;
        std::vector<T> h(total);
        HIP_CHECK(hipMemcpy(h.data(), din, total * sizeof(T), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < total && ok; ++i) {
            const double v = (double)h[i];
            if (!(std::isfinite(v) && v >= lo - tol && v <= hi + tol)) {
                fprintf(stderr, "stencil: verification (large grid) failed at %zu: %.17g outside [%g, %g]\n",
                        i, v, lo, hi);
                ok = false;
            }
        }
    }

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    // Bytes the algorithm needs per interior point and step: the point read once and
    // written once (neighbours reused through the caches; the real traffic is higher
    // when they are not). FLOP: (2 * dims - 1) additions, 1 multiply, 1 fma.
    const double a_gbyte = (double)steps * interior * 2 * sizeof(T) / 1e9;
    const double a_gflop = (double)steps * interior * (2 * dims + 2) / 1e9;
    const double a_intensity = a_gflop / a_gbyte;
    fprintf(stderr, "stencil: %ld steps  %.3f s  %.1f GB/s  %.1f GFLOP/s  %.3f ms per step  verify %s\n",
            steps, elapsed, a_gbyte / elapsed, a_gflop / elapsed, 1e3 * elapsed / steps, ok ? "ok" : "FAILED");

    // contract: exactly one flat JSON line on stdout with the required fields
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"flop\", "
           "\"e_dims\": %d, \"e_size\": %d, \"e_points\": %zu, "
           "\"e_blocks\": %llu, \"e_threads\": %d, \"e_values\": \"%s\"}\n",
           elapsed, steps, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", precision, dims, n, total, blocks, BX * BY,
           value_mode_name(common.values));
    fflush(stdout);

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    return ok ? 0 : 3;                                  // contract: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4): --key value pairs, --check, common options
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    long dims = 3;
    unsigned long long size = 0;                        // 0 = auto
    const char* precision = "fp64";
    bool check = false, have_duration = false, have_dims = false, have_size = false, have_prec = false;
    CommonOptions common;                               // --values (common/bench.h)
    common.allow_values = true;                         // input comes from memory filled before the ROI

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "stencil: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--dims")) {
            seen = &have_dims;
            valid = parse_long(val, &dims) && (dims == 2 || dims == 3);
        } else if (!strcmp(key, "--size")) {
            seen = &have_size;
            valid = !strcmp(val, "auto") ? (size = 0, true) : parse_ull(val, &size);
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            precision = val;
            valid = !strcmp(val, "fp64") || !strcmp(val, "fp32");
        } else if (!strcmp(key, "--blocks")) {
            fprintf(stderr, "stencil: --blocks is not supported (the grid follows the problem size)\n");
            return 1;
        } else if (int r = common_option("stencil", key, val, &common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "stencil: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "stencil: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "stencil: invalid value for %s: '%s' (see: run_suite.sh --help stencil)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "stencil: --duration is required\n"); return 1; }
    // size range depends on --dims, so it is checked after the loop
    if (size == 0) size = dims == 3 ? 512 : 8192;
    const unsigned long long smin = dims == 3 ? 16 : 64, smax = dims == 3 ? 1024 : 32768;
    if (size < smin || size > smax) {
        fprintf(stderr, "stencil: --size must be auto or between %llu and %llu for --dims %ld (got %llu)\n",
                smin, smax, dims, size);
        return 1;
    }
    if (check) return 0;                                // contract: --check never touches the GPU

    if (!strcmp(precision, "fp32")) return run<float>(duration, (int)dims, (int)size, "fp32", common);
    return run<double>(duration, (int)dims, (int)size, "fp64", common);
}
