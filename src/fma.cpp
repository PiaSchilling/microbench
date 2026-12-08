// ---- benchmark metadata ----
// benchmark=fma
// level=1
// component=GPU/Compute/VALU
// description=Four independent FMA chains per thread (fp32/fp16: four packed chains of two values) with bounded, changing values; compute pole of the design space
// tags=compute-bound;valu
// version=0.10.0
// precisions=fp64,fp32,fp16,int64,int32,int16,int8
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.iterations=62500|>= 1|Multiply-adds per chain and thread; sets the length of one launch. Not an intensity knob: each thread loads and stores one element per launch, so small values make the run launch-bound, not memory-bound (intensity sweep: benchmark read_compute)
// param.precision=fp64|see precisions|Data type of the computation (integers are unsigned)
// param.values=default|default, zero, const, random|Input data (Level 2 data-value lever): default = values 0.5 ... 1.5 by index (floats) or hashed (integers) with the changing multiply-add pair; zero / const = input 0 / 1 in every thread and a = 1, b = 0, so the chains keep their values (no bit changes over time or between lanes; integers: lanes equal only); random = pseudo-random input per thread (floats in [0.5, 1.5)) with the changing pair
// param.block_size=auto|auto or 1 ... 1024|Threads per block (Level 2 parallelism lever); auto = 256. The block count is scaled so the total number of threads stays that of the Level 1 grid; sizes that are not a multiple of 64 leave lanes idle
// param.blocks=auto|auto or 1 ... 1048576|Number of thread blocks (256 threads each); auto = 128 per CU (32 wavefronts per CU resident, the rest in further rounds), fills the GPU (Level 1). Fewer blocks leave wave slots or whole CUs idle (Level 2 parallelism sweep; 228 = one block per CU on the MI300A)
//
// # Expectations (profile mode). To be confirmed with a disassembly (--save-temps)
// # before they are enabled: the compiler may emit v_fmac_* instead of v_fma_*.
// # expect_isa.fp64=v_fma_f64
// # expect_isa.fp32=v_pk_fma_f32
// # expect_isa.fp16=v_pk_fma_f16
// expect_counters=
// ---- end metadata ----
//
// fma: every thread runs four independent chains of multiply-adds on values in
// registers; no memory traffic inside the loop. Measures peak VALU throughput
// per precision (compute corner of the design space). fp32 and fp16 use explicit
// two-element vectors, so every instruction is a packed multiply-add on two
// values (8 values per thread).
// Source: Guerreiro et al. (HPCA 2018), ported to HIP and adapted.
// Details: docs/benchmarks.md#fma
// Interface: docs/benchmark_contract.md

#include "common/bench.h"
#include <cstdint>
#include <type_traits>

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

// Multiply-add a*b+c (with -ffp-contract=fast this becomes an FMA for floats).
// Level 1 grid: 128 blocks x 256 threads per CU, as in read_nt, read and mfma.
// 32 wavefronts per CU are resident at a time; the remaining blocks follow in
// many short rounds, which keeps all CUs busy until the end of the launch. With
// exactly one round (8 blocks per CU) fp64 reached only 91-93 % of the peak.
static const int BLOCKS_PER_CU = 128;

template <typename T>
__device__ __forceinline__ T mad(T a, T b, T c) { return a * b + c; }

// 16-bit integers are promoted to (signed) int in C++; 65535*65535 does not fit
// into int -> undefined behaviour. Therefore compute explicitly in unsigned.
template <>
__device__ __forceinline__ uint16_t mad<uint16_t>(uint16_t a, uint16_t b, uint16_t c) {
    return (uint16_t)((unsigned)a * (unsigned)b + (unsigned)c);
}

// Register type of one chain: two packed values for fp32 and fp16 (the VALU has
// packed multiply-adds for both), one value otherwise.
template <typename T> struct Lane { typedef T type; static constexpr int n = 1; };
template <> struct Lane<float> {
    typedef float type __attribute__((vector_size(8))); static constexpr int n = 2; };
template <> struct Lane<_Float16> {
    typedef _Float16 type __attribute__((vector_size(4))); static constexpr int n = 2; };

// Start value of chain c: x + c (one value) or (x + 2c, x + 2c + 1) (two values)
template <typename T>
__device__ __forceinline__ typename Lane<T>::type start(T x, int c) {
    typename Lane<T>::type v;
    if constexpr (Lane<T>::n == 1) v = x + (T)c;
    else for (int l = 0; l < Lane<T>::n; ++l) v[l] = x + (T)(c * Lane<T>::n + l);
    return v;
}

// Value with all lanes set to x
template <typename T>
__device__ __forceinline__ typename Lane<T>::type splat(T x) {
    typename Lane<T>::type v;
    if constexpr (Lane<T>::n == 1) v = x;
    else for (int l = 0; l < Lane<T>::n; ++l) v[l] = x;
    return v;
}

// Sum of all values of a chain
template <typename T>
__device__ __forceinline__ T lane_sum(typename Lane<T>::type v) {
    if constexpr (Lane<T>::n == 1) return v;
    else { T s = 0; for (int l = 0; l < Lane<T>::n; ++l) s += v[l]; return s; }
}

// Four independent chains r0..r3 per thread, as in Guerreiro et al. (named
// variables, no array: the compiler may turn a small array of 8-bit values into
// one packed register, and then needs extra instructions to unpack it).
// N multiply-adds per value in total (accounting: 2 operations per multiply-add,
// 4 x Lane<T>::n values per thread). a, b, ai, bi are only used for floats.
template <typename T>
__global__ void arith(const T* A, T* B, long N, T a, T b, T ai, T bi) {
    typedef typename Lane<T>::type V;
    size_t threadId = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    const T x = A[threadId];
    V r0 = start(x, 0), r1 = start(x, 1), r2 = start(x, 2), r3 = start(x, 3);

    if constexpr (std::is_integral<T>::value) {
        // as in Guerreiro et al.
#pragma unroll 4
        for (long i = 0; i < N; i++) {
            r0 = mad(r0, r0, r0);
            r1 = mad(r1, r1, r1);
            r2 = mad(r2, r2, r2);
            r3 = mad(r3, r3, r3);
        }
    } else {
        // pairs of FMAs that undo each other: values stay bounded and change
        V av = splat(a), bv = splat(b), aiv = splat(ai), biv = splat(bi);
        // Keep the four constants in vector registers. Otherwise the compiler keeps
        // them in scalar registers and copies them to vector registers again in
        // every pass (fp32: 22 moves per 16 packed multiply-adds, 42 % of the peak).
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(av), "+v"(bv), "+v"(aiv), "+v"(biv));
#endif
        // the counter counts down to 0: a 64-bit comparison with 0 is a scalar
        // instruction ("less than" would be a vector instruction)
#pragma unroll 1
        for (long i = N >> 1; i != 0; --i) {
            r0 = r0 * av + bv;    r1 = r1 * av + bv;    r2 = r2 * av + bv;    r3 = r3 * av + bv;
            r0 = r0 * aiv + biv;  r1 = r1 * aiv + biv;  r2 = r2 * aiv + biv;  r3 = r3 * aiv + biv;
        }
        if (N & 1) {              // odd N: one more step, so the total stays N
            r0 = r0 * av + bv;    r1 = r1 * av + bv;    r2 = r2 * av + bv;    r3 = r3 * av + bv;
        }
    }

    B[threadId] = (T)(lane_sum<T>(r0) + lane_sum<T>(r1) + lane_sum<T>(r2) + lane_sum<T>(r3));
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

// Input values. Floats: 0.5 ... 1.5. Integers: pseudo-random values
// (casting 0.5...1.5 to an integer would give only 0 and 1).
template <typename T>
static T make_value(size_t i) {
    if constexpr (std::is_integral<T>::value) {
        uint64_t h = (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
        return (T)h;
    } else {
        return (T)(0.5 + (double)(i % 1000) / 1000.0);
    }
}

template <typename T>
static int run(double duration, long N, const char* precision, const CommonOptions& common) {
    const ValueMode vm = common.values;
    constexpr bool is_int = std::is_integral<T>::value;
    const char* op_type = is_int ? "iop" : "flop";
    const char* unit    = is_int ? "GIop/s" : "GFlop/s";

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);

    const int threads = (int)block_threads(common);
    const int blocks = (int)grid_blocks(common, BLOCKS_PER_CU * prop.multiProcessorCount);
    const size_t total = (size_t)blocks * threads;
    fprintf(stderr, "fma: device %s (%s), precision=%s blocks=%d threads=%d values=%s\n",
            prop.name, pci, precision, blocks, threads, value_mode_name(vm));

    T* h_A = (T*)malloc(total * sizeof(T));
    if (!h_A) { fprintf(stderr, "host memory allocation failed\n"); return 1; }
    for (size_t i = 0; i < total; ++i)
        h_A[i] = vm == VALUES_DEFAULT ? make_value<T>(i) : number_value<T>(i, vm);

    T *d_A, *d_B;
    HIP_CHECK(hipMalloc(&d_A, total * sizeof(T)));
    HIP_CHECK(hipMalloc(&d_B, total * sizeof(T)));
    HIP_CHECK(hipMemcpy(d_A, h_A, total * sizeof(T), hipMemcpyHostToDevice));

    // Constants of the FMA pair (floating point only), computed in double and
    // converted to T; passed as kernel arguments (see header). --values zero /
    // const: a = 1, b = 0, so every chain keeps its start value.
    const bool still = vm == VALUES_ZERO || vm == VALUES_CONST;
    const double a_d = still ? 1.0 : 1.3, b_d = still ? 0.0 : 0.7;
    const T a = (T)a_d, b = (T)b_d, ai = (T)(1.0 / a_d), bi = (T)(-b_d / a_d);

    // Warmup (not part of the ROI)
    hipLaunchKernelGGL(arith<T>, dim3(blocks), dim3(threads), 0, 0, d_A, d_B, N, a, b, ai, bi);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // Timed loop = ROI: launch until duration is reached, at least once.
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL(arith<T>, dim3(blocks), dim3(threads), 0, 0, d_A, d_B, N, a, b, ai, bi);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        ++launches;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // Verification (after the ROI): floating point results must be finite.
    // Integers: no verification (wrap-around is intended).
    const char* verify = "null";
    if constexpr (!is_int) {
        T* h_B = (T*)malloc(total * sizeof(T));
        if (!h_B) { fprintf(stderr, "host memory allocation failed\n"); return 1; }
        HIP_CHECK(hipMemcpy(h_B, d_B, total * sizeof(T), hipMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < total; ++i) bad += !std::isfinite((double)h_B[i]);
        free(h_B);
        verify = bad ? "false" : "true";
        if (bad) fprintf(stderr, "fma: verification failed: %zu of %zu results not finite\n", bad, total);
    }

    // 4 chains x lanes multiply-adds per iteration, 2 operations each (mul + add).
    // For integers these are nominal operations, not necessarily 2 instructions.
    const double a_gflop = (double)launches * total * N * 4 * Lane<T>::n * 2 / 1e9;
    const double a_gbyte = (double)launches * total * 2 * sizeof(T) / 1e9;   // 1 load + 1 store
    const double a_intensity = a_gflop / a_gbyte;

    fprintf(stderr, "fma: precision=%s iterations=%ld  %ld launches  %.3f s  %.1f %s\n",
            precision, N, launches, elapsed, a_gflop / elapsed, unit);

    // Exactly one line on stdout (contract section 5)
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"%s\", "
           "\"e_blocks\": %d, \"e_threads\": %d, \"e_loop_iterations\": %ld, \"e_values\": \"%s\"}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           verify, precision, op_type, blocks, threads, N, value_mode_name(vm));
    fflush(stdout);

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    free(h_A);
    return strcmp(verify, "false") ? 0 : 3;    // contract section 7: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4)
// ---------------------------------------------------------------------------

static const char* const PRECISIONS[] = {"fp64", "fp32", "fp16", "int64", "int32", "int16", "int8"};

int main(int argc, char** argv) {
    double duration = 0;
    long N = 62500;                         // = --iterations
    const char* precision = "fp64";
    bool check = false, have_duration = false, have_ops = false, have_prec = false;
    CommonOptions common;                          // --blocks, --values (common/bench.h)
    common.allow_values = true;
    common.allow_block_size = true;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "fma: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        if (!strcmp(key, "--duration")) {
            if (have_duration) { fprintf(stderr, "fma: --duration given twice\n"); return 1; }
            have_duration = true;
            if (!parse_double(val, &duration) || duration <= 0) {
                fprintf(stderr, "fma: --duration must be a number > 0 (got '%s')\n", val);
                return 1;
            }
        } else if (!strcmp(key, "--iterations")) {
            if (have_ops) { fprintf(stderr, "fma: --iterations given twice\n"); return 1; }
            have_ops = true;
            if (!parse_long(val, &N) || N < 1) {
                fprintf(stderr, "fma: --iterations must be an integer >= 1 (got '%s')\n", val);
                return 1;
            }
        } else if (!strcmp(key, "--precision")) {
            if (have_prec) { fprintf(stderr, "fma: --precision given twice\n"); return 1; }
            have_prec = true;
            precision = val;
        } else if (int r = common_option("fma", key, val, &common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "fma: unknown option %s\n", key);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "fma: --duration is required\n"); return 1; }

    bool known = false;
    for (const char* p : PRECISIONS) known = known || !strcmp(precision, p);
    if (!known) {
        fprintf(stderr, "fma: --precision '%s' is not valid (fp64, fp32, fp16, int64, int32, int16, int8)\n",
                precision);
        return 1;
    }

    if (check) return 0;                    // arguments valid, no GPU access

    if (!strcmp(precision, "fp64"))  return run<double>(duration, N, "fp64", common);
    if (!strcmp(precision, "fp32"))  return run<float>(duration, N, "fp32", common);
    if (!strcmp(precision, "fp16"))  return run<_Float16>(duration, N, "fp16", common);
    if (!strcmp(precision, "int64")) return run<uint64_t>(duration, N, "int64", common);
    if (!strcmp(precision, "int32")) return run<uint32_t>(duration, N, "int32", common);
    if (!strcmp(precision, "int16")) return run<uint16_t>(duration, N, "int16", common);
    return run<uint8_t>(duration, N, "int8", common);
}
