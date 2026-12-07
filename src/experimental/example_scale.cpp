// ---- benchmark metadata ----
// benchmark=example_scale
// level=2
// component=GPU/Memory/Bandwidth
// description=EXAMPLE for new benchmarks (docs/adding_a_benchmark.md): STREAM Scale b[i] = s * a[i] in a grid-stride loop, fp64 or fp32; not a coverage point
// tags=example;memory-bound;bandwidth
// version=0.1.0
// precisions=fp64,fp32
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.elements=67108864|>= 1024, <= 1073741824|Elements per array (both arrays: 2 x elements x size of the type); selects the memory level
// param.precision=fp64|see precisions|Data type
// param.values=default|default, zero, const, random|Contents of a (common option, src/common/bench.h): default = 0.5 ... 1.5 by index
// param.blocks=auto|auto or 1 ... 1048576|Number of thread blocks (256 threads each); auto = 128 per CU, fills the GPU
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// example_scale: template for a new benchmark. Every part a benchmark needs is
// here, in this order: metadata, argument loop with --check and the common
// options, setup, warmup, timed loop (ROI), verification, one JSON line on
// stdout, exit code. Copy it, rename it (file name = benchmark name), replace
// the kernel. Lines marked "contract" must stay as they are.
// Source: STREAM Scale (McCalpin).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <vector>

static const int THREADS = 256;
static const int BLOCKS_PER_CU = 128;   // Level 1 grid of the suite: fills the GPU

// ---------------------------------------------------------------------------
// Kernel (the only part that is really new in a benchmark)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void scale_kernel(const T* __restrict__ a, T* __restrict__ b, T s, size_t n) {
    const size_t g = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += g) b[i] = s * a[i];
}

// Own input data (--values default); also computed on the host for verification
template <typename T>
static T own_value(size_t i) { return (T)(0.5 + (double)(i % 1000) / 1000.0); }

// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

template <typename T>
static int run(double duration, unsigned long long n, const char* precision, const CommonOptions& common) {
    const T s = (T)3.0;

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const unsigned blocks = grid_blocks(common, BLOCKS_PER_CU * (unsigned)prop.multiProcessorCount);
    fprintf(stderr, "example_scale: device %s (%s), precision=%s elements=%llu blocks=%u values=%s\n",
            prop.name, pci, precision, n, blocks, value_mode_name(common.values));

    // ---- setup (not part of the ROI) ----
    std::vector<T> h_a(n);
    for (size_t i = 0; i < n; ++i)
        h_a[i] = common.values == VALUES_DEFAULT ? own_value<T>(i) : number_value<T>(i, common.values);
    T *d_a, *d_b;
    HIP_CHECK(hipMalloc(&d_a, n * sizeof(T)));
    HIP_CHECK(hipMalloc(&d_b, n * sizeof(T)));
    HIP_CHECK(hipMemcpy(d_a, h_a.data(), n * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_b, 0, n * sizeof(T)));

    // ---- warmup (not part of the ROI) ----
    hipLaunchKernelGGL(scale_kernel<T>, dim3(blocks), dim3(THREADS), 0, 0, d_a, d_b, s, (size_t)n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launch until duration is reached, at least once (contract) ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL(scale_kernel<T>, dim3(blocks), dim3(THREADS), 0, 0, d_a, d_b, s, (size_t)n);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        ++launches;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI) ----
    std::vector<T> h_b(n);
    HIP_CHECK(hipMemcpy(h_b.data(), d_b, n * sizeof(T), hipMemcpyDeviceToHost));
    bool ok = true;
    for (size_t i = 0; i < n && ok; ++i) ok = (h_b[i] == s * h_a[i]);
    if (!ok) fprintf(stderr, "example_scale: verification failed\n");

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    const double a_gbyte = (double)launches * n * 2 * sizeof(T) / 1e9;   // 1 load + 1 store
    const double a_gflop = (double)launches * n / 1e9;                   // 1 multiply
    const double a_intensity = a_gflop / a_gbyte;
    fprintf(stderr, "example_scale: %ld launches  %.3f s  %.1f GB/s  verify %s\n",
            launches, elapsed, a_gbyte / elapsed, ok ? "ok" : "FAILED");

    // contract: exactly one flat JSON line on stdout with the required fields
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"flop\", "
           "\"e_elements\": %llu, \"e_blocks\": %u, \"e_threads\": %d, \"e_values\": \"%s\"}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", precision, n, blocks, THREADS, value_mode_name(common.values));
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
    unsigned long long n = 64ULL << 20;
    const char* precision = "fp64";
    bool check = false, have_duration = false, have_n = false, have_prec = false;
    CommonOptions common;                               // --blocks, --values (common/bench.h)
    common.allow_values = true;                         // only if the input comes from memory

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "example_scale: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--elements")) {
            seen = &have_n;
            valid = parse_ull(val, &n) && n >= 1024 && n <= (1ULL << 30);
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            precision = val;
            valid = !strcmp(val, "fp64") || !strcmp(val, "fp32");
        } else if (int r = common_option("example_scale", key, val, &common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "example_scale: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "example_scale: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "example_scale: invalid value for %s: '%s' (see: run_suite.sh --help example_scale)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "example_scale: --duration is required\n"); return 1; }
    if (check) return 0;                                // contract: --check never touches the GPU

    if (!strcmp(precision, "fp32")) return run<float>(duration, n, "fp32", common);
    return run<double>(duration, n, "fp64", common);
}
