// ---- benchmark metadata ----
// benchmark=srad
// level=3
// component=GPU/Memory/Bandwidth
// description=Speckle reducing anisotropic diffusion on a 2D image (Berkeley dwarf Structured Grids, application as in OpenDwarfs/Rodinia): two stencil kernels per step with a data-dependent, nonlinear diffusion coefficient
// tags=srad;dwarf;structured-grid;stencil;memory-bound
// version=0.2.1
// precisions=fp32,fp64
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.rows=8192|128 ... 32768|Image rows
// param.cols=8192|128 ... 32768|Image columns; default 8192 x 8192: 6 arrays of 256 MiB in fp32 (1.5 GiB), above the 256 MiB Infinity Cache
// param.precision=fp32|see precisions|Data type (OpenDwarfs: fp32 only)
// param.lambda=0.5|> 0, <= 1|Diffusion rate (OpenDwarfs inputs: 0.5)
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// srad: Speckle Reducing Anisotropic Diffusion (Yu and Acton, IEEE Trans. Image
// Processing 11(11), 2002), the application that OpenDwarfs (Feng et al. 2012;
// OpenDwarfs 2025, Ropero et al.) and Rodinia (Che et al. 2009) use for the
// Structured Grids dwarf. Written from scratch after the algorithm of the
// OpenDwarfs/Rodinia GPU version (equations 33, 58, 61 of the paper); no code taken
// over (OpenDwarfs: OpenCL, LGPL).
//
// One time step = three kernels:
//   noise_stat_kernel  noise level of the image: mean and variance of a fixed
//                      region of interest (rows 0..127, cols 0..127, as in the
//                      OpenDwarfs inputs) -> q0^2 = var / mean^2. OpenDwarfs copies
//                      the whole image to the host and back in every step for this
//                      (no kernel there); here it is a one-block reduction on the GPU.
//   srad1_kernel       (OpenDwarfs srad_cuda_1) per pixel: differences to the 4
//                      neighbours (dN, dS, dW, dE) and the diffusion coefficient c
//                      (instantaneous coefficient of variation, eq. 33), clamped to [0, 1]
//   srad2_kernel       (OpenDwarfs srad_cuda_2) per pixel: divergence of c * gradient
//                      (eq. 58), image update J += lambda/4 * divergence (eq. 61)
// Neighbours outside the image are clamped to the edge (difference 0). Blocks of
// 16 x 16 pixels as in the original; one thread per pixel, no LDS.
//
// Input: J = exp(u) with u pseudo-random in [0, 1), as in OpenDwarfs (there u =
// rand() / RAND_MAX with srand(7); here the suite's fixed-seed hash, so the image is
// the same on every system). --values is not offered: zero or constant images make
// the region variance 0 and the coefficient undefined. The image smooths over the
// steps, so the data (and the coefficient) change during a run; c, the weights in
// eq. 61, stays in [0, 1], so pixel values stay inside the initial range [1, e].
// Validation against the OpenDwarfs original: tools/srad_compare.cpp (same input,
// same steps, image compared pixel by pixel; docs/benchmarks.md#srad).
// Source: from scratch by Claude (Opus 5.5).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <vector>

static const int BX = 16, BY = 16;                     // block of 16 x 16 pixels, as in OpenDwarfs
static const int ROI_ROWS = 128, ROI_COLS = 128;       // region of interest 0..127 x 0..127
static const int ROI_THREADS = 256;
static const int STEPS_PER_CHECK = 8;
static const int VERIFY_ROWS = 256, VERIFY_COLS = 256, VERIFY_STEPS = 10;

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// One block: sum and sum of squares over the region (double accumulation, fixed
// order per thread and a fixed tree), q0^2 = var / mean^2 written to *q0sqr
template <typename T>
__global__ void noise_stat_kernel(const T* __restrict__ J, int cols, T* __restrict__ q0sqr) {
    __shared__ double s1[ROI_THREADS], s2[ROI_THREADS];
    double a = 0, b = 0;
    for (int k = threadIdx.x; k < ROI_ROWS * ROI_COLS; k += ROI_THREADS) {
        const double v = (double)J[(size_t)(k / ROI_COLS) * cols + (k % ROI_COLS)];
        a += v;
        b += v * v;
    }
    s1[threadIdx.x] = a;
    s2[threadIdx.x] = b;
    __syncthreads();
    for (int s = ROI_THREADS / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) { s1[threadIdx.x] += s1[threadIdx.x + s]; s2[threadIdx.x] += s2[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double n = (double)ROI_ROWS * ROI_COLS;
        const double mean = s1[0] / n, var = s2[0] / n - mean * mean;
        *q0sqr = (T)(var / (mean * mean));
    }
}

template <typename T>
__global__ void srad1_kernel(const T* __restrict__ J, T* __restrict__ dN, T* __restrict__ dS,
                             T* __restrict__ dW, T* __restrict__ dE, T* __restrict__ C,
                             int rows, int cols, const T* __restrict__ q0sqr_p) {
    const int x = blockIdx.x * BX + threadIdx.x;
    const int y = blockIdx.y * BY + threadIdx.y;
    if (x >= cols || y >= rows) return;
    const size_t i = (size_t)y * cols + x;
    const T q0sqr = *q0sqr_p;
    const T jc = J[i];
    const T n = J[(size_t)(y > 0 ? y - 1 : 0) * cols + x] - jc;
    const T s = J[(size_t)(y < rows - 1 ? y + 1 : rows - 1) * cols + x] - jc;
    const T w = J[(size_t)y * cols + (x > 0 ? x - 1 : 0)] - jc;
    const T e = J[(size_t)y * cols + (x < cols - 1 ? x + 1 : cols - 1)] - jc;
    const T g2 = (n * n + s * s + w * w + e * e) / (jc * jc);
    const T l = (n + s + w + e) / jc;
    const T num = (T)0.5 * g2 - (T)(1.0 / 16.0) * (l * l);
    T den = (T)1 + (T)0.25 * l;
    const T qsqr = num / (den * den);
    den = (qsqr - q0sqr) / (q0sqr * ((T)1 + q0sqr));                   // eq. 33
    T c = (T)1 / ((T)1 + den);
    c = c < (T)0 ? (T)0 : (c > (T)1 ? (T)1 : c);
    dN[i] = n; dS[i] = s; dW[i] = w; dE[i] = e; C[i] = c;
}

template <typename T>
__global__ void srad2_kernel(T* __restrict__ J, const T* __restrict__ dN, const T* __restrict__ dS,
                             const T* __restrict__ dW, const T* __restrict__ dE, const T* __restrict__ C,
                             int rows, int cols, T lambda) {
    const int x = blockIdx.x * BX + threadIdx.x;
    const int y = blockIdx.y * BY + threadIdx.y;
    if (x >= cols || y >= rows) return;
    const size_t i = (size_t)y * cols + x;
    const T cc = C[i];
    const T cs = C[(size_t)(y < rows - 1 ? y + 1 : rows - 1) * cols + x];
    const T ce = C[(size_t)y * cols + (x < cols - 1 ? x + 1 : cols - 1)];
    const T d = cc * dN[i] + cs * dS[i] + cc * dW[i] + ce * dE[i];        // eq. 58
    J[i] = J[i] + (T)0.25 * lambda * d;                                    // eq. 61
}

template <typename T>
struct Image {
    int rows, cols;
    T *J, *dN, *dS, *dW, *dE, *C, *q0sqr;
};

template <typename T>
static Image<T> alloc_image(int rows, int cols) {
    Image<T> im{rows, cols, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const size_t bytes = (size_t)rows * cols * sizeof(T);
    HIP_CHECK(hipMalloc(&im.J, bytes));
    HIP_CHECK(hipMalloc(&im.dN, bytes));
    HIP_CHECK(hipMalloc(&im.dS, bytes));
    HIP_CHECK(hipMalloc(&im.dW, bytes));
    HIP_CHECK(hipMalloc(&im.dE, bytes));
    HIP_CHECK(hipMalloc(&im.C, bytes));
    HIP_CHECK(hipMalloc(&im.q0sqr, sizeof(T)));
    return im;
}

template <typename T>
static void free_image(Image<T>& im) {
    HIP_CHECK(hipFree(im.J)); HIP_CHECK(hipFree(im.dN)); HIP_CHECK(hipFree(im.dS));
    HIP_CHECK(hipFree(im.dW)); HIP_CHECK(hipFree(im.dE)); HIP_CHECK(hipFree(im.C));
    HIP_CHECK(hipFree(im.q0sqr));
}

static dim3 launch_grid(int rows, int cols) {
    return dim3((unsigned)((cols + BX - 1) / BX), (unsigned)((rows + BY - 1) / BY));
}

// one time step: region statistics, coefficient, update
template <typename T>
static void step(const Image<T>& im, T lambda) {
    const dim3 g = launch_grid(im.rows, im.cols);
    hipLaunchKernelGGL(noise_stat_kernel<T>, dim3(1), dim3(ROI_THREADS), 0, 0, im.J, im.cols, im.q0sqr);
    hipLaunchKernelGGL(srad1_kernel<T>, g, dim3(BX, BY), 0, 0, im.J, im.dN, im.dS, im.dW, im.dE, im.C,
                       im.rows, im.cols, im.q0sqr);
    hipLaunchKernelGGL(srad2_kernel<T>, g, dim3(BX, BY), 0, 0, im.J, im.dN, im.dS, im.dW, im.dE, im.C,
                       im.rows, im.cols, lambda);
}

// Input image: J = exp(u), u pseudo-random in [0, 1) (fixed-seed hash of bench.h)
template <typename T>
__host__ __device__ inline T input_value(size_t i) {
    return (T)exp(number_value<double>(i, VALUES_RANDOM) - 0.5);
}

template <typename T>
__global__ void fill_image_kernel(T* J, size_t n) {
    const size_t g = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += g) J[i] = input_value<T>(i);
}

template <typename T>
static void fill_image(const Image<T>& im) {
    hipLaunchKernelGGL(fill_image_kernel<T>, dim3(4096), dim3(256), 0, 0, im.J, (size_t)im.rows * im.cols);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// Host reference (same formulas, same order) for the small verification run
// ---------------------------------------------------------------------------

template <typename T>
static void host_step(int rows, int cols, std::vector<T>& J, T lambda) {
    const size_t npx = (size_t)rows * cols;
    std::vector<T> dN(npx), dS(npx), dW(npx), dE(npx), C(npx);
    double a = 0, b = 0;
    for (int r = 0; r < ROI_ROWS; ++r)
        for (int c = 0; c < ROI_COLS; ++c) { const double v = (double)J[(size_t)r * cols + c]; a += v; b += v * v; }
    const double nroi = (double)ROI_ROWS * ROI_COLS, mean = a / nroi, var = b / nroi - mean * mean;
    const T q0sqr = (T)(var / (mean * mean));
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            const size_t i = (size_t)y * cols + x;
            const T jc = J[i];
            const T n = J[(size_t)(y > 0 ? y - 1 : 0) * cols + x] - jc;
            const T s = J[(size_t)(y < rows - 1 ? y + 1 : rows - 1) * cols + x] - jc;
            const T w = J[(size_t)y * cols + (x > 0 ? x - 1 : 0)] - jc;
            const T e = J[(size_t)y * cols + (x < cols - 1 ? x + 1 : cols - 1)] - jc;
            const T g2 = (n * n + s * s + w * w + e * e) / (jc * jc);
            const T l = (n + s + w + e) / jc;
            const T num = (T)0.5 * g2 - (T)(1.0 / 16.0) * (l * l);
            T den = (T)1 + (T)0.25 * l;
            const T qsqr = num / (den * den);
            den = (qsqr - q0sqr) / (q0sqr * ((T)1 + q0sqr));
            T c = (T)1 / ((T)1 + den);
            c = c < (T)0 ? (T)0 : (c > (T)1 ? (T)1 : c);
            dN[i] = n; dS[i] = s; dW[i] = w; dE[i] = e; C[i] = c;
        }
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            const size_t i = (size_t)y * cols + x;
            const T cc = C[i];
            const T cs = C[(size_t)(y < rows - 1 ? y + 1 : rows - 1) * cols + x];
            const T ce = C[(size_t)y * cols + (x < cols - 1 ? x + 1 : cols - 1)];
            const T d = cc * dN[i] + cs * dS[i] + cc * dW[i] + ce * dE[i];
            J[i] = J[i] + (T)0.25 * lambda * d;
        }
}

// GPU and host reference on a small image, VERIFY_STEPS steps. The compiler may fuse
// multiply-adds differently on host and device (-ffp-contract=fast), and the
// coefficient is nonlinear, so the comparison has a tolerance.
template <typename T>
static bool verify_small(T lambda) {
    const int rows = VERIFY_ROWS, cols = VERIFY_COLS;
    const size_t npx = (size_t)rows * cols;
    std::vector<T> ref(npx);
    for (size_t i = 0; i < npx; ++i) ref[i] = input_value<T>(i);
    Image<T> im = alloc_image<T>(rows, cols);
    fill_image(im);
    for (int s = 0; s < VERIFY_STEPS; ++s) {
        step<T>(im, lambda);
        host_step<T>(rows, cols, ref, lambda);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<T> g(npx);
    HIP_CHECK(hipMemcpy(g.data(), im.J, npx * sizeof(T), hipMemcpyDeviceToHost));
    free_image(im);
    const double tol = sizeof(T) == 8 ? 1e-10 : 1e-4;
    for (size_t i = 0; i < npx; ++i)
        if (!(std::fabs((double)g[i] - (double)ref[i]) <= tol * std::fabs((double)ref[i]))) {
            fprintf(stderr, "srad: verification (small image) failed at %zu: %.9g vs. %.9g\n",
                    i, (double)g[i], (double)ref[i]);
            return false;
        }
    return true;
}

// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

template <typename T>
static int run(double duration, int rows, int cols, T lambda, const char* precision) {
    const size_t npx = (size_t)rows * cols;
    const dim3 grid = launch_grid(rows, cols);

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    fprintf(stderr, "srad: device %s (%s), %d x %d precision=%s lambda=%g, %.2f GiB in 6 arrays\n",
            prop.name, pci, rows, cols, precision, (double)lambda, 6.0 * npx * sizeof(T) / (1 << 30));

    // ---- setup (not part of the ROI) ----
    Image<T> im = alloc_image<T>(rows, cols);
    fill_image(im);

    // ---- warmup (not part of the ROI) ----
    step<T>(im, lambda);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: time steps until duration is reached (contract) ----
    // one iteration = one time step = three kernel launches
    long steps = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        for (int s = 0; s < STEPS_PER_CHECK; ++s) step<T>(im, lambda);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        steps += STEPS_PER_CHECK;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI) ----
    // 1. small image against the host reference
    bool ok = verify_small<T>(lambda);
    // 2. large image: every pixel finite and inside the initial range [1, e]
    {
        std::vector<T> h(npx);
        HIP_CHECK(hipMemcpy(h.data(), im.J, npx * sizeof(T), hipMemcpyDeviceToHost));
        const double tol = sizeof(T) == 8 ? 1e-12 : 1e-5;
        for (size_t i = 0; i < npx && ok; ++i) {
            const double v = (double)h[i];
            if (!(std::isfinite(v) && v >= 1.0 - tol && v <= std::exp(1.0) + tol)) {
                fprintf(stderr, "srad: verification (large image) failed at %zu: %.9g outside [1, e]\n", i, v);
                ok = false;
            }
        }
    }

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    // Values the algorithm needs per pixel and step (neighbours reused through the
    // caches): srad1 reads J, writes dN, dS, dW, dE, C (6); srad2 reads C, dN, dS,
    // dW, dE, J and writes J (7) -> 13 values. Region statistics: 128 x 128 reads.
    // FLOP per pixel, a division counted as 1: srad1 31 (5 divisions), srad2 10 -> 41;
    // region: 3 per pixel of the region.
    const double roi = (double)ROI_ROWS * ROI_COLS;
    const double a_gbyte = (double)steps * (13.0 * npx + roi) * sizeof(T) / 1e9;
    const double a_gflop = (double)steps * (41.0 * npx + 3.0 * roi) / 1e9;
    const double a_intensity = a_gflop / a_gbyte;
    fprintf(stderr, "srad: %ld steps  %.3f s  %.1f GB/s  %.1f GFLOP/s  %.3f ms per step  verify %s\n",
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
           "\"e_rows\": %d, \"e_cols\": %d, \"e_lambda\": %g, "
           "\"e_blocks\": %u, \"e_threads\": %d}\n",
           elapsed, steps, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", precision, rows, cols, (double)lambda,
           grid.x * grid.y, BX * BY);
    fflush(stdout);

    free_image(im);
    return ok ? 0 : 3;                                  // contract: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4): --key value pairs, --check
// (tools/srad_compare.cpp includes this file with SRAD_NO_MAIN to reuse the kernels)
// ---------------------------------------------------------------------------

#ifndef SRAD_NO_MAIN
int main(int argc, char** argv) {
    double duration = 0, lambda = 0.5;
    unsigned long long rows = 8192, cols = 8192;
    const char* precision = "fp32";
    bool check = false, have_duration = false, have_rows = false, have_cols = false,
         have_prec = false, have_lambda = false;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "srad: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--rows")) {
            seen = &have_rows;
            valid = parse_ull(val, &rows) && rows >= 128 && rows <= 32768;
        } else if (!strcmp(key, "--cols")) {
            seen = &have_cols;
            valid = parse_ull(val, &cols) && cols >= 128 && cols <= 32768;
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            precision = val;
            valid = !strcmp(val, "fp32") || !strcmp(val, "fp64");
        } else if (!strcmp(key, "--lambda")) {
            seen = &have_lambda;
            valid = parse_double(val, &lambda) && lambda > 0 && lambda <= 1;
        } else {
            fprintf(stderr, "srad: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "srad: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "srad: invalid value for %s: '%s' (see: run_suite.sh --help srad)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "srad: --duration is required\n"); return 1; }
    if (check) return 0;                                // contract: --check never touches the GPU

    if (!strcmp(precision, "fp64")) return run<double>(duration, (int)rows, (int)cols, lambda, "fp64");
    return run<float>(duration, (int)rows, (int)cols, (float)lambda, "fp32");
}
#endif  // SRAD_NO_MAIN
