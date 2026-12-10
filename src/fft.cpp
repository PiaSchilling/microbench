// ---- benchmark metadata ----
// benchmark=fft
// level=3
// component=GPU/Memory/Bandwidth
// description=Many independent 512-point complex FFTs (Berkeley dwarf Spectral Methods, application fft of OpenDwarfs, taken over there from SHOC): one workgroup of 64 threads per FFT, 3 radix-8 passes in registers, 2 exchanges through LDS
// tags=fft;dwarf;spectral;lds;memory-bound
// version=0.1.0
// precisions=fp32,fp64
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.ffts=262144|1 ... 1048576|Number of independent 512-point FFTs; default 262144: input and output 1 GiB each in fp32 (8 B per complex value), above the 256 MiB Infinity Cache
// param.precision=fp32|see precisions|Data type (SHOC: fp32 and fp64)
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// fft: the Spectral Methods application of OpenDwarfs (Feng et al. 2012; OpenDwarfs
// 2025, Ropero et al.), which took its fft over from the SHOC suite (Danalis et al.
// 2010, level 1 "FFT"). The suite follows the original, SHOC: many independent
// forward FFTs of 512 points, as in the SHOC kernel fft1D_512 (algorithm of Volkov
// and Kazian, "Fitting FFT onto G80 Architecture", UC Berkeley 2008). OpenDwarfs runs
// a single FFT per launch, too small for the GPU. Written from scratch after the
// algorithm; no code taken over (SHOC: BSD licence).
//
// Forward DFT, X[k] = sum_n x[n] exp(-2 pi i n k / 512). With n = a + 8b + 64j and
// k = k0 + 8 k1 + 64 k2 (all digits 0..7) it splits into three radix-8 passes:
//   pass 1  thread t = a + 8b loads x[t + 64j], j = 0..7 (coalesced), 8-point DFT
//           over j -> k0, twiddle exp(-2 pi i t k0 / 512)
//   LDS exchange 1: thread a + 8 k0 gets the 8 values of b
//   pass 2  8-point DFT over b -> k1, twiddle exp(-2 pi i 8 a k1 / 512)
//   LDS exchange 2: thread k0 + 8 k1 gets the 8 values of a
//   pass 3  8-point DFT over a -> k2, stores X[t + 64 k2] (coalesced)
// The 8-point DFT is a radix-2 decimation in frequency in registers (3 stages).
// LDS layouts: real and imaginary parts in separate arrays of 8*8*9 values as in SHOC,
// index chosen without bank conflicts for 4-byte values (exchange 1: a + 8b + 72 k0,
// exchange 2: k0 + 68 a + 8 k1).
// Deviation: SHOC transforms in place; here in -> out (separate buffers), so that
// repeated launches compute the same thing (same traffic: read once, write once).
//
// Input: real and imaginary parts in [-1, 1), as in SHOC (there rand() without seed;
// here the suite's fixed-seed hash).
// Validation against the SHOC original: tools/fft_compare.cpp runs this kernel and
// SHOC's fft1D_512 (OpenCL, kernel file unchanged) on the same input
// (docs/benchmarks.md#fft).
// Source: from scratch by Claude (Opus 5.5).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <vector>

static const int FFT_N = 512;
static const int FFT_LOG2N = 9;
static const int FFT_THREADS = 64;
static const int LDS_SIZE = 8 * 8 * 9;   // 576 >= largest index + 1 of both layouts
static const int STEPS_PER_CHECK = 8;

template <typename T>
struct Cplx { T x, y; };

template <typename T>
__host__ __device__ inline Cplx<T> cadd(Cplx<T> a, Cplx<T> b) { return Cplx<T>{a.x + b.x, a.y + b.y}; }
template <typename T>
__host__ __device__ inline Cplx<T> csub(Cplx<T> a, Cplx<T> b) { return Cplx<T>{a.x - b.x, a.y - b.y}; }
template <typename T>
__host__ __device__ inline Cplx<T> cmul(Cplx<T> a, Cplx<T> b) {
    return Cplx<T>{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// exp(-2 pi i e / 512); e reduced to 0..511 so that the argument of sincospi is exact
__device__ inline Cplx<float> twiddle(float, int e) {
    float s, c;
    sincospif(-2.0f * (float)(e & (FFT_N - 1)) / FFT_N, &s, &c);
    return Cplx<float>{c, s};
}
__device__ inline Cplx<double> twiddle(double, int e) {
    double s, c;
    sincospi(-2.0 * (double)(e & (FFT_N - 1)) / FFT_N, &s, &c);
    return Cplx<double>{c, s};
}

// 8-point forward DFT in registers, result in natural order: v[k] = X[k]
template <typename T>
__device__ inline void fft8(Cplx<T>* v) {
    const T r = (T)0.70710678118654752440;
    // stage 1: pairs at distance 4, then times W8^i
    for (int i = 0; i < 4; ++i) { const Cplx<T> u = v[i], w = v[i + 4]; v[i] = cadd(u, w); v[i + 4] = csub(u, w); }
    v[5] = Cplx<T>{(v[5].x + v[5].y) * r, (v[5].y - v[5].x) * r};      // * (1 - i)/sqrt2
    v[6] = Cplx<T>{v[6].y, -v[6].x};                                     // * (-i)
    v[7] = Cplx<T>{(v[7].y - v[7].x) * r, -(v[7].x + v[7].y) * r};     // * (-1 - i)/sqrt2
    // stage 2: pairs at distance 2 in each half, then times W4^i
    for (int h = 0; h < 8; h += 4)
        for (int i = 0; i < 2; ++i) { const Cplx<T> u = v[h + i], w = v[h + i + 2]; v[h + i] = cadd(u, w); v[h + i + 2] = csub(u, w); }
    v[3] = Cplx<T>{v[3].y, -v[3].x};
    v[7] = Cplx<T>{v[7].y, -v[7].x};
    // stage 3: neighbouring pairs
    for (int h = 0; h < 8; h += 2) { const Cplx<T> u = v[h], w = v[h + 1]; v[h] = cadd(u, w); v[h + 1] = csub(u, w); }
    // bit-reversed -> natural order
    Cplx<T> s = v[1]; v[1] = v[4]; v[4] = s;
    s = v[3]; v[3] = v[6]; v[6] = s;
}

// ---------------------------------------------------------------------------
// Kernel: one block of 64 threads per FFT
// ---------------------------------------------------------------------------

template <typename T>
__global__ void fft512_kernel(const Cplx<T>* __restrict__ in, Cplx<T>* __restrict__ out) {
    __shared__ T sx[LDS_SIZE];
    __shared__ T sy[LDS_SIZE];
    const int t = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * FFT_N;
    Cplx<T> v[8];

    // pass 1: thread t = a + 8b, values j
    for (int j = 0; j < 8; ++j) v[j] = in[base + t + 64 * j];
    fft8(v);
    for (int k0 = 1; k0 < 8; ++k0) v[k0] = cmul(v[k0], twiddle((T)0, t * k0));

    // exchange 1: element (a, b, k0) at a + 8b + 72 k0; thread a + 8 k0 reads all b
    for (int k0 = 0; k0 < 8; ++k0) { sx[t + 72 * k0] = v[k0].x; sy[t + 72 * k0] = v[k0].y; }
    __syncthreads();
    {
        const int a = t & 7, k0 = t >> 3;
        for (int b = 0; b < 8; ++b) v[b] = Cplx<T>{sx[a + 8 * b + 72 * k0], sy[a + 8 * b + 72 * k0]};
    }
    __syncthreads();                                   // all reads done before exchange 2 writes

    // pass 2: thread a + 8 k0, values b -> k1
    fft8(v);
    {
        const int a = t & 7, k0 = t >> 3;
        for (int k1 = 1; k1 < 8; ++k1) v[k1] = cmul(v[k1], twiddle((T)0, 8 * a * k1));
        // exchange 2: element (a, k0, k1) at k0 + 68 a + 8 k1; thread k0 + 8 k1 reads all a
        for (int k1 = 0; k1 < 8; ++k1) { sx[k0 + 68 * a + 8 * k1] = v[k1].x; sy[k0 + 68 * a + 8 * k1] = v[k1].y; }
    }
    __syncthreads();
    {
        const int k0 = t & 7, k1 = t >> 3;
        for (int a = 0; a < 8; ++a) v[a] = Cplx<T>{sx[k0 + 68 * a + 8 * k1], sy[k0 + 68 * a + 8 * k1]};
    }

    // pass 3: thread k0 + 8 k1 = t, values a -> k2; X[t + 64 k2]
    fft8(v);
    for (int k2 = 0; k2 < 8; ++k2) out[base + t + 64 * k2] = v[k2];
}

// ---------------------------------------------------------------------------
// Input and host reference
// ---------------------------------------------------------------------------

// value i of the input (real part: 2i, imaginary part: 2i + 1), in [-1, 1)
__host__ __device__ inline double input_part(size_t i) {
    return 2.0 * (number_value<double>(i, VALUES_RANDOM) - 0.5) - 1.0;
}

template <typename T>
__global__ void fill_input_kernel(Cplx<T>* p, size_t n) {
    const size_t g = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += g)
        p[i] = Cplx<T>{(T)input_part(2 * i), (T)input_part(2 * i + 1)};
}

template <typename T>
static void fill_input(Cplx<T>* p, size_t n) {
    hipLaunchKernelGGL(fill_input_kernel<T>, dim3(4096), dim3(256), 0, 0, p, n);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
}

template <typename T>
static void launch(const Cplx<T>* in, Cplx<T>* out, size_t nffts) {
    hipLaunchKernelGGL(fft512_kernel<T>, dim3((unsigned)nffts), dim3(FFT_THREADS), 0, 0, in, out);
}

// Reference: direct DFT in long double (80-bit on x86: unit roundoff 2^-64), angles
// reduced exactly (n k mod 512) before sin/cos.
struct RefTable {
    long double c[FFT_N], s[FFT_N];
    RefTable() {
        const long double pi = 3.14159265358979323846264338327950288L;
        for (int e = 0; e < FFT_N; ++e) { c[e] = cosl(-2 * pi * e / FFT_N); s[e] = sinl(-2 * pi * e / FFT_N); }
    }
};

template <typename T>
static void dft_ref(const Cplx<T>* x, long double* re, long double* im) {
    static const RefTable tab;
    for (int k = 0; k < FFT_N; ++k) {
        long double sr = 0, si = 0;
        for (int n = 0; n < FFT_N; ++n) {
            const int e = (n * k) & (FFT_N - 1);
            sr += (long double)x[n].x * tab.c[e] - (long double)x[n].y * tab.s[e];
            si += (long double)x[n].x * tab.s[e] + (long double)x[n].y * tab.c[e];
        }
        re[k] = sr;
        im[k] = si;
    }
}

// Tolerance (normwise, per FFT): error bound of the Cooley-Tukey FFT (Higham, Accuracy
// and Stability of Numerical Algorithms, 2nd ed., Theorem 24.2):
//   ||X_computed - X|| / ||X|| <= log2(n) eta / (1 - log2(n) eta),
//   eta = mu + gamma_4 (sqrt2 + mu),  gamma_4 = 4u / (1 - 4u),
// mu = error of the computed twiddle factors; mu = 4u is taken (sincospi and the
// constant 1/sqrt2 are accurate to a few units in the last place). The 512-point FFT
// here consists of 9 radix-2 stages (3 per pass), with at most one twiddle
// multiplication per stage. The long double reference adds < 1e-16 relative.
static inline double fft_tolerance(double u) {
    const double mu = 4.0 * u;
    const double g4 = 4.0 * u / (1.0 - 4.0 * u);
    const double eta = mu + g4 * (std::sqrt(2.0) + mu);
    return FFT_LOG2N * eta / (1.0 - FFT_LOG2N * eta);
}

// ||X_computed - X||_2 / ||X||_2 of one FFT against the reference
template <typename T>
static double rel_error(const Cplx<T>* got, const long double* re, const long double* im) {
    long double d = 0, nrm = 0;
    for (int k = 0; k < FFT_N; ++k) {
        const long double dr = (long double)got[k].x - re[k], di = (long double)got[k].y - im[k];
        d += dr * dr + di * di;
        nrm += re[k] * re[k] + im[k] * im[k];
    }
    return (double)sqrtl(d / nrm);
}

#ifndef FFT_NO_MAIN
// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

template <typename T>
static int run(double duration, size_t nffts, const char* precision) {
    const size_t npts = nffts * FFT_N;
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    fprintf(stderr, "fft: device %s (%s), %zu FFTs of %d points, precision=%s, input + output %.1f MiB\n",
            prop.name, pci, nffts, FFT_N, precision, 2.0 * npts * sizeof(Cplx<T>) / 1048576.0);

    // ---- setup (not part of the ROI) ----
    Cplx<T> *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, npts * sizeof(Cplx<T>)));
    HIP_CHECK(hipMalloc(&d_out, npts * sizeof(Cplx<T>)));
    fill_input(d_in, npts);
    HIP_CHECK(hipMemset(d_out, 0, npts * sizeof(Cplx<T>)));

    // ---- warmup (not part of the ROI) ----
    launch<T>(d_in, d_out, nffts);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launches until duration is reached (contract) ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        for (int s = 0; s < STEPS_PER_CHECK; ++s) launch<T>(d_in, d_out, nffts);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        launches += STEPS_PER_CHECK;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI): 64 FFTs spread over the buffer against the
    // long double DFT of the same (rounded) input, normwise tolerance per FFT ----
    const double u = sizeof(T) == 8 ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const double tol = fft_tolerance(u);
    std::vector<Cplx<T>> x(FFT_N), y(FFT_N);
    std::vector<long double> re(FFT_N), im(FFT_N);
    bool ok = true;
    double worst = 0;
    const size_t nsample = std::min<size_t>(64, nffts);
    for (size_t s = 0; s < nsample; ++s) {
        const size_t f = nsample > 1 ? s * (nffts - 1) / (nsample - 1) : 0;
        for (int n = 0; n < FFT_N; ++n) {
            const size_t i = f * FFT_N + n;
            x[n] = Cplx<T>{(T)input_part(2 * i), (T)input_part(2 * i + 1)};
        }
        HIP_CHECK(hipMemcpy(y.data(), d_out + f * FFT_N, FFT_N * sizeof(Cplx<T>), hipMemcpyDeviceToHost));
        dft_ref(x.data(), re.data(), im.data());
        const double e = rel_error(y.data(), re.data(), im.data());
        worst = std::max(worst, e);
        if (!(e <= tol)) {
            fprintf(stderr, "fft: verification failed for FFT %zu: relative error %.3g (tolerance %.3g)\n", f, e, tol);
            ok = false;
            break;
        }
    }

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    // FLOP: the usual FFT count 5 n log2(n) per FFT (as SHOC). Bytes the algorithm
    // needs: every input value read once and every output value written once.
    const double a_gflop = (double)launches * nffts * 5.0 * FFT_N * FFT_LOG2N / 1e9;
    const double a_gbyte = (double)launches * npts * 2.0 * sizeof(Cplx<T>) / 1e9;
    const double a_intensity = a_gflop / a_gbyte;
    fprintf(stderr, "fft: %ld launches  %.3f s  %.1f GFLOP/s  %.1f GB/s  %.3f ms per launch  verify %s (worst relative error %.3g, tolerance %.3g)\n",
            launches, elapsed, a_gflop / elapsed, a_gbyte / elapsed, 1e3 * elapsed / launches,
            ok ? "ok" : "FAILED", worst, tol);

    // contract: exactly one flat JSON line on stdout with the required fields
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"flop\", "
           "\"e_ffts\": %zu, \"e_points\": %d, \"e_verify_rel_error\": %.6g, "
           "\"e_blocks\": %zu, \"e_threads\": %d}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", precision, nffts, FFT_N, worst, nffts, FFT_THREADS);
    fflush(stdout);

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    return ok ? 0 : 3;                                  // contract: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4): --key value pairs, --check
// (tools/fft_compare.cpp includes this file with FFT_NO_MAIN to reuse the kernel)
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long nffts = 262144;
    const char* precision = "fp32";
    bool check = false, have_duration = false, have_ffts = false, have_prec = false;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "fft: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--ffts")) {
            seen = &have_ffts;
            valid = parse_ull(val, &nffts) && nffts >= 1 && nffts <= (1ull << 20);
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            precision = val;
            valid = !strcmp(val, "fp32") || !strcmp(val, "fp64");
        } else {
            fprintf(stderr, "fft: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "fft: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "fft: invalid value for %s: '%s' (see: run_suite.sh --help fft)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "fft: --duration is required\n"); return 1; }
    if (check) return 0;                                // contract: --check never touches the GPU

    if (!strcmp(precision, "fp64")) return run<double>(duration, (size_t)nffts, "fp64");
    return run<float>(duration, (size_t)nffts, "fp32");
}
#endif  // FFT_NO_MAIN
