// ---- benchmark metadata ----
// benchmark=lavamd
// level=3
// component=GPU/Compute/VALU
// description=Particle interactions within a cutoff, space divided into boxes, each particle interacts with the particles of its own and the 26 neighbour boxes (Berkeley dwarf N-Body, application lavaMD from Rodinia); LDS staging of the neighbour boxes, exp per pair
// tags=lavamd;nbody;dwarf;lds;transcendental;compute-bound
// version=0.1.0
// precisions=fp64,fp32
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.boxes1d=30|2 ... 64|Boxes per dimension (boxes1d^3 boxes of 100 particles); Rodinia runs use 10, default 30: 2.7 M particles, 7.3 G pair interactions per launch
// param.precision=fp64|see precisions|Data type (Rodinia: fp64 only)
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// lavamd: the N-Body application of Rodinia (Che et al. 2009), lavaMD (Szafaryn et
// al.; derived from the molecular dynamics code ddcMD). OpenDwarfs' N-Body
// application (gem) needs molecule input files; the suite generates all inputs
// itself, so the N-Body dwarf follows Rodinia instead (rule: OpenDwarfs, else Rodinia).
// Written from scratch after the algorithm of the Rodinia CUDA version; no code taken
// over.
//
// The space is divided into boxes1d^3 boxes of 100 particles. Each particle i of a
// home box interacts with every particle j of the home box and of its (up to 26)
// neighbour boxes:
//   r2 = v_i + v_j - (x_i x_j + y_i y_j + z_i z_j),  vij = exp(-2 alpha^2 r2), fs = 2 vij
//   f_i.v += q_j vij;  f_i.{x,y,z} += q_j fs (pos_i - pos_j)            alpha = 0.5
// As in the Rodinia CUDA kernel: one block of 128 threads per home box (100 threads
// with a particle, 28 idle), the home box and then each neighbour box staged in LDS,
// thread i loops over the 100 particles of the staged box. Deviation: the sums are
// kept in registers and written once per launch (Rodinia adds into f in global memory
// and runs the kernel once, starting from f = 0: same result), so that repeated
// launches compute the same thing.
//
// Input: v, x, y, z, q of every particle in {0.1, 0.2, ..., 1.0}, as in Rodinia
// (there rand() % 10 + 1 with srand(time); here the suite's fixed-seed hash).
// Validation against the Rodinia original: tools/lavamd_compare.cpp runs this kernel
// and Rodinia's kernel_cpu (OpenMP version) on the same input (docs/benchmarks.md#lavamd).
// Source: from scratch by Claude (Opus 5.5).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <vector>

static const int PAR_PER_BOX = 100;   // particles per box (Rodinia NUMBER_PAR_PER_BOX)
static const int LMD_THREADS = 128;   // threads per block (Rodinia NUMBER_THREADS)
static const int MAX_NEI = 26;
static const double LMD_ALPHA = 0.5;  // Rodinia par.alpha
static const int STEPS_PER_CHECK = 4;

template <typename T>
struct Vec4 { T v, x, y, z; };

// ---------------------------------------------------------------------------
// Kernel: one block per home box
// ---------------------------------------------------------------------------

template <typename T>
__global__ void lavamd_kernel(int nboxes, const int* __restrict__ nn, const int* __restrict__ nei,
                              const Vec4<T>* __restrict__ rv, const T* __restrict__ qv,
                              Vec4<T>* __restrict__ fv, T a2) {
    __shared__ Vec4<T> rA[PAR_PER_BOX];
    __shared__ Vec4<T> rB[PAR_PER_BOX];
    __shared__ T qB[PAR_PER_BOX];
    const int bx = blockIdx.x, tx = threadIdx.x;
    if (bx >= nboxes) return;
    const size_t first_i = (size_t)bx * PAR_PER_BOX;
    for (int w = tx; w < PAR_PER_BOX; w += LMD_THREADS) rA[w] = rv[first_i + w];
    T fvv = 0, fx = 0, fy = 0, fz = 0;
    const int nbox = 1 + nn[bx];
    for (int k = 0; k < nbox; ++k) {
        const int pointer = k == 0 ? bx : nei[bx * MAX_NEI + k - 1];
        const size_t first_j = (size_t)pointer * PAR_PER_BOX;
        __syncthreads();                                   // previous box no longer in use
        for (int w = tx; w < PAR_PER_BOX; w += LMD_THREADS) { rB[w] = rv[first_j + w]; qB[w] = qv[first_j + w]; }
        __syncthreads();
        if (tx < PAR_PER_BOX) {
            const Vec4<T> a = rA[tx];
            for (int j = 0; j < PAR_PER_BOX; ++j) {
                const Vec4<T> b = rB[j];
                const T r2 = a.v + b.v - (a.x * b.x + a.y * b.y + a.z * b.z);
                const T u2 = a2 * r2;
                const T vij = exp(-u2);
                const T fs = (T)2 * vij;
                const T q = qB[j];
                fvv += q * vij;
                fx += q * (fs * (a.x - b.x));
                fy += q * (fs * (a.y - b.y));
                fz += q * (fs * (a.z - b.z));
            }
        }
    }
    if (tx < PAR_PER_BOX) fv[first_i + tx] = Vec4<T>{fvv, fx, fy, fz};
}

// ---------------------------------------------------------------------------
// Boxes and input (setup), as in Rodinia main.c
// ---------------------------------------------------------------------------

struct Boxes {
    int boxes1d, nboxes;
    std::vector<int> nn;      // number of neighbour boxes per box
    std::vector<int> nei;     // neighbour box numbers, MAX_NEI per box
};

// Neighbours in the order of Rodinia: z, y, x from -1 to 1, the box itself skipped
static Boxes make_boxes(int b1) {
    Boxes b;
    b.boxes1d = b1;
    b.nboxes = b1 * b1 * b1;
    b.nn.assign(b.nboxes, 0);
    b.nei.assign((size_t)b.nboxes * MAX_NEI, 0);
    int nh = 0;
    for (int i = 0; i < b1; ++i)
        for (int j = 0; j < b1; ++j)
            for (int k = 0; k < b1; ++k, ++nh)
                for (int l = -1; l < 2; ++l)
                    for (int m = -1; m < 2; ++m)
                        for (int n = -1; n < 2; ++n) {
                            if (l == 0 && m == 0 && n == 0) continue;
                            if (i + l < 0 || j + m < 0 || k + n < 0 || i + l >= b1 || j + m >= b1 || k + n >= b1) continue;
                            b.nei[(size_t)nh * MAX_NEI + b.nn[nh]++] = (i + l) * b1 * b1 + (j + m) * b1 + (k + n);
                        }
    return b;
}

// value in {0.1, ..., 1.0} of stream s, element i (Rodinia: (rand() % 10 + 1) / 10.0)
static inline double tenth(unsigned long long s, size_t i) {
    return (double)(value_hash(s * 0x9E3779B97F4A7C15ull + i) % 10 + 1) / 10.0;
}

static void make_input(size_t npar, std::vector<double>& r4, std::vector<double>& q) {
    r4.resize(4 * npar);
    q.resize(npar);
    for (size_t i = 0; i < npar; ++i) {
        r4[4 * i + 0] = tenth(1, i);
        r4[4 * i + 1] = tenth(2, i);
        r4[4 * i + 2] = tenth(3, i);
        r4[4 * i + 3] = tenth(4, i);
        q[i] = tenth(5, i);
    }
}

template <typename T>
struct LmdDevice {
    int nboxes = 0;
    int *nn = nullptr, *nei = nullptr;
    Vec4<T> *rv = nullptr, *fv = nullptr;
    T* qv = nullptr;
};

template <typename T>
static LmdDevice<T> to_device(const Boxes& b, const std::vector<double>& r4, const std::vector<double>& q) {
    LmdDevice<T> d;
    d.nboxes = b.nboxes;
    const size_t npar = q.size();
    std::vector<Vec4<T>> rv(npar);
    std::vector<T> qv(npar);
    for (size_t i = 0; i < npar; ++i) {
        rv[i] = Vec4<T>{(T)r4[4 * i], (T)r4[4 * i + 1], (T)r4[4 * i + 2], (T)r4[4 * i + 3]};
        qv[i] = (T)q[i];
    }
    HIP_CHECK(hipMalloc(&d.nn, b.nn.size() * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.nei, b.nei.size() * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.rv, npar * sizeof(Vec4<T>)));
    HIP_CHECK(hipMalloc(&d.qv, npar * sizeof(T)));
    HIP_CHECK(hipMalloc(&d.fv, npar * sizeof(Vec4<T>)));
    HIP_CHECK(hipMemcpy(d.nn, b.nn.data(), b.nn.size() * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.nei, b.nei.data(), b.nei.size() * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.rv, rv.data(), npar * sizeof(Vec4<T>), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.qv, qv.data(), npar * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d.fv, 0, npar * sizeof(Vec4<T>)));
    return d;
}

template <typename T>
static void free_device(LmdDevice<T>& d) {
    HIP_CHECK(hipFree(d.nn)); HIP_CHECK(hipFree(d.nei)); HIP_CHECK(hipFree(d.rv));
    HIP_CHECK(hipFree(d.qv)); HIP_CHECK(hipFree(d.fv));
}

template <typename T>
static void launch(const LmdDevice<T>& d) {
    const T a2 = (T)(2.0 * LMD_ALPHA * LMD_ALPHA);
    hipLaunchKernelGGL(lavamd_kernel<T>, dim3(d.nboxes), dim3(LMD_THREADS), 0, 0,
                       d.nboxes, d.nn, d.nei, d.rv, d.qv, d.fv, a2);
}

// Tolerance per particle and component: each result is a sum of n terms; by the
// error bound of recursive summation (Higham, Accuracy and Stability of Numerical
// Algorithms, 2nd ed., sec. 4.2) within gamma_n * sum|terms| of the exact value, two
// results within twice that. Each term also contains exp(), whose implementations
// (GPU math library, host libm) may differ by a few units in the last place: 8 u per
// term is added for that, and 4 u for the products in the term.
static inline double lmd_tolerance(size_t n_terms, double abs_sum, double u) {
    const double nu = (double)(n_terms + 1) * u;
    return (2.0 * nu / (1.0 - nu) + 12.0 * u) * abs_sum;
}

#ifndef LAVAMD_NO_MAIN
// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

template <typename T>
static int run(double duration, int boxes1d, const char* precision) {
    const Boxes b = make_boxes(boxes1d);
    const size_t npar = (size_t)b.nboxes * PAR_PER_BOX;
    std::vector<double> r4, q;
    make_input(npar, r4, q);
    size_t pairs = 0;                                  // pair interactions per launch
    for (int i = 0; i < b.nboxes; ++i) pairs += (size_t)(1 + b.nn[i]) * PAR_PER_BOX * PAR_PER_BOX;

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    fprintf(stderr, "lavamd: device %s (%s), boxes1d=%d (%d boxes, %zu particles, %.2f G pairs per launch) precision=%s\n",
            prop.name, pci, boxes1d, b.nboxes, npar, pairs / 1e9, precision);

    // ---- setup (not part of the ROI) ----
    LmdDevice<T> d = to_device<T>(b, r4, q);

    // ---- warmup (not part of the ROI) ----
    launch<T>(d);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launches until duration is reached (contract) ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        for (int s = 0; s < STEPS_PER_CHECK; ++s) launch<T>(d);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        launches += STEPS_PER_CHECK;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI): 64 boxes spread over the space (corners,
    // edges and interior) against a host reference in double ----
    std::vector<Vec4<T>> fv(npar);
    HIP_CHECK(hipMemcpy(fv.data(), d.fv, npar * sizeof(Vec4<T>), hipMemcpyDeviceToHost));
    const double u = sizeof(T) == 8 ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const double a2 = 2.0 * LMD_ALPHA * LMD_ALPHA;
    bool ok = true;
    const int nsample = std::min(64, b.nboxes);
    for (int s = 0; s < nsample && ok; ++s) {
        const int box = (int)((long long)s * (b.nboxes - 1) / std::max(1, nsample - 1));
        for (int i = 0; i < PAR_PER_BOX && ok; ++i) {
            const size_t pi = (size_t)box * PAR_PER_BOX + i;
            const double av = (T)r4[4 * pi], ax = (T)r4[4 * pi + 1], ay = (T)r4[4 * pi + 2], az = (T)r4[4 * pi + 3];
            double ref[4] = {0, 0, 0, 0}, abs_sum[4] = {0, 0, 0, 0};
            const int nbox = 1 + b.nn[box];
            for (int k = 0; k < nbox; ++k) {
                const int pointer = k == 0 ? box : b.nei[(size_t)box * MAX_NEI + k - 1];
                for (int j = 0; j < PAR_PER_BOX; ++j) {
                    const size_t pj = (size_t)pointer * PAR_PER_BOX + j;
                    const double bv = (T)r4[4 * pj], bxv = (T)r4[4 * pj + 1], byv = (T)r4[4 * pj + 2], bzv = (T)r4[4 * pj + 3];
                    const double qj = (T)q[pj];
                    const double vij = std::exp(-a2 * (av + bv - (ax * bxv + ay * byv + az * bzv)));
                    const double t[4] = {qj * vij, qj * 2 * vij * (ax - bxv), qj * 2 * vij * (ay - byv), qj * 2 * vij * (az - bzv)};
                    for (int c = 0; c < 4; ++c) { ref[c] += t[c]; abs_sum[c] += std::fabs(t[c]); }
                }
            }
            const double got[4] = {(double)fv[pi].v, (double)fv[pi].x, (double)fv[pi].y, (double)fv[pi].z};
            const size_t n_terms = (size_t)nbox * PAR_PER_BOX;
            for (int c = 0; c < 4 && ok; ++c) {
                const double tol = lmd_tolerance(n_terms, abs_sum[c], u);
                if (!(std::fabs(got[c] - ref[c]) <= tol)) {
                    fprintf(stderr, "lavamd: verification failed at particle %zu component %d: %.12g vs. %.12g (tolerance %.3g)\n",
                            pi, c, got[c], ref[c], tol);
                    ok = false;
                }
            }
        }
    }

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    // FLOP per pair interaction (exp counted as 1): r2 7, u2 1, exp 1, fs 1, three
    // differences 3, three products with fs 3, four products with q and four sums 8 -> 24.
    // Bytes the algorithm needs per launch: every particle's position, v and charge
    // read once and its result written once (ideal reuse of the neighbour boxes).
    const double a_gflop = (double)launches * pairs * 24.0 / 1e9;
    const double a_gbyte = (double)launches * npar * (2 * sizeof(Vec4<T>) + sizeof(T)) / 1e9;
    const double a_intensity = a_gflop / a_gbyte;
    fprintf(stderr, "lavamd: %ld launches  %.3f s  %.1f GFLOP/s  %.3f ms per launch  verify %s\n",
            launches, elapsed, a_gflop / elapsed, 1e3 * elapsed / launches, ok ? "ok" : "FAILED");

    // contract: exactly one flat JSON line on stdout with the required fields
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"flop\", "
           "\"e_boxes1d\": %d, \"e_particles\": %zu, \"e_pairs\": %zu, "
           "\"e_blocks\": %d, \"e_threads\": %d}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", precision, boxes1d, npar, pairs, b.nboxes, LMD_THREADS);
    fflush(stdout);

    free_device(d);
    return ok ? 0 : 3;                                  // contract: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4): --key value pairs, --check
// (tools/lavamd_compare.cpp includes this file with LAVAMD_NO_MAIN to reuse the kernel)
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long boxes1d = 30;
    const char* precision = "fp64";
    bool check = false, have_duration = false, have_boxes = false, have_prec = false;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "lavamd: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--boxes1d")) {
            seen = &have_boxes;
            valid = parse_ull(val, &boxes1d) && boxes1d >= 2 && boxes1d <= 64;
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            precision = val;
            valid = !strcmp(val, "fp64") || !strcmp(val, "fp32");
        } else {
            fprintf(stderr, "lavamd: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "lavamd: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "lavamd: invalid value for %s: '%s' (see: run_suite.sh --help lavamd)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "lavamd: --duration is required\n"); return 1; }
    if (check) return 0;                                // contract: --check never touches the GPU

    if (!strcmp(precision, "fp32")) return run<float>(duration, (int)boxes1d, "fp32");
    return run<double>(duration, (int)boxes1d, "fp64");
}
#endif  // LAVAMD_NO_MAIN
