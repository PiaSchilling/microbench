// ---- benchmark metadata ----
// benchmark=read_compute
// level=2
// component=GPU/Compute/VALU
// description=Reads like read and applies an operation ops_per_element times to every loaded value; the arithmetic intensity sweeps from memory-bound (0) to compute-bound (large), on the memory level the buffer fits in (L1, L2, LLC, HBM)
// tags=mixed;valu;bandwidth;intensity;sfu
// version=0.2.0
// precisions=fp64,fp32
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.op=fma|fma, div, sqrt, exp, sin, log|Operation applied to every loaded value (fma = multiply-add on the VALU; the others are special functions)
// param.ops_per_element=0|0 ... 10000000|Operations per loaded value; 0 = reading only (memory-bound), large = compute-bound. Arithmetic intensity (fma) = 2 x ops_per_element / bytes per value
// param.precision=fp64|see precisions|Data type of the values and the computation
// param.working_set_bytes=16384|power of two, >= 16384, <= 4294967296|Size of the shared buffer; selects the memory level (L1 32 KiB per CU, L2 4 MiB per XCD, LLC 256 MiB; HBM: 4 GiB as in read_nt, much larger than the LLC)
// param.iterations=1000|>= 1|Loop iterations per thread and launch (4 reads of 16 B each); with ops_per_element it sets the launch length
// param.values=default|default, zero, const, random|Buffer contents (Level 2 data-value lever): default = 0.5 ... 1.5 by index; zero / const = all values 0 / 1, and for --op fma a = 1, b = 0 so the chains keep their values (no bit changes); random = pseudo-random values in [0.5, 1.5). Changes only data and kernel arguments, not the kernel
// param.blocks=auto|auto or 1 ... 1048576|Number of thread blocks (256 threads each); auto = 128 per CU, fills the GPU. Fewer blocks leave wave slots or whole CUs idle (228 = one block per CU on the MI300A)
//
// # Expectations (profile mode). To be confirmed with a disassembly (--save-temps).
// # expect_isa.fp64=global_load_dwordx4;v_fma_f64
// # expect_isa.fp32=global_load_dwordx4;v_pk_fma_f32
// expect_counters=
// ---- end metadata ----
//
// read_compute: every thread reads like read (four independent 16-byte reads per
// iteration, one in each quarter of a buffer shared by all blocks, consecutive
// lanes read consecutive addresses, every block starts at its own pseudo-random
// position) and then applies an operation ops_per_element times to every loaded
// value. One 16-byte read holds 2 (fp64) or 4 (fp32) values, so a thread works on
// 8 or 16 independent values per iteration: enough independent operations that a
// large ops_per_element measures throughput, not latency.
//
// Operations:
//   fma    pairs of multiply-adds that undo each other, as in fma:
//          x = x*a + b, then x = x*ai + bi (ai = 1/a, bi = -b/a). The value stays
//          bounded and changes in every step.
//   div, sqrt, exp, sin, log
//          special functions. Applied as s += f(y), y += d (y starts at the loaded
//          value, d = 2^-20): every call gets a new argument, the value cannot run
//          away (exp) or converge (sqrt). Per call one add for y and one for s
//          come on top; they are not counted. div computes a / y.
//          The functions are the standard (accurate) ones, as real code uses them:
//          in fp64 and partly in fp32 they are instruction sequences, not one
//          hardware instruction.
// Per iteration the processed values are summed (one add per value, not counted);
// the sum keeps all reads and operations alive. ops_per_element = 0 is a read
// kernel that adds the loaded values; compare with read on the same level.
// Counted: fma 2 operations per multiply-add, special functions 1 operation per call.
// Source: own implementation; arithmetic intensity as the knob follows
// Guerreiro et al. (HPCA 2018); access pattern from read.
// Details: docs/benchmarks.md#read_compute
// Interface: docs/benchmark_contract.md

#include "common/bench.h"
#include <vector>

static const int THREADS = 256;          // threads per block, as in read
static const int BLOCKS_PER_CU = 128;    // fixed grid, as in read
static const int SLICES = 4;             // 16-byte reads per thread and iteration
static const unsigned STEP_BYTES = THREADS * 16;   // a block moves by one block (4 KiB) per iteration
static const unsigned PACK_BYTES = 16;   // bytes per read
static const long MAX_OPS = 10000000;    // keeps y = x + k*d small enough for exp in fp32

enum OpKind { OP_FMA, OP_DIV, OP_SQRT, OP_EXP, OP_SIN, OP_LOG };

// One 16-byte read: 2 (fp64) or 4 (fp32) values
template <typename T>
struct alignas(16) Pack { T v[PACK_BYTES / sizeof(T)]; };

// Value of element i (also computed on the host for verification): 0.5 ... 1.5
template <typename T>
__host__ __device__ inline T value(unsigned i) {
    return (T)0.5 + (T)(i % 1000u) / (T)1000;
}

// Fills the buffer with value(i) (setup, not part of the ROI)
template <typename T>
__global__ void fill_kernel(T* buf, unsigned n) {
    const unsigned g = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += g) buf[i] = value<T>(i);
}

// Pseudo-random, 4 KiB-aligned start offset of a block (block 0 starts at 0), as in read
__host__ __device__ inline unsigned block_start(unsigned block) {
    return (block * 2654435761u) & ~(STEP_BYTES - 1);
}

// Special functions on the device
template <int OP, typename T>
__device__ inline T special(T y, T a) {
    if constexpr (OP == OP_DIV)       return a / y;
    else if constexpr (OP == OP_SQRT) return sqrt(y);
    else if constexpr (OP == OP_EXP)  return exp(y);
    else if constexpr (OP == OP_SIN)  return sin(y);
    else                              return log(y);
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

template <typename T, int OP>
__global__ void read_compute(const Pack<T>* __restrict__ buf, unsigned quarter, int iters, long nops,
                          T a, T b, T ai, T bi, T d, T magic, T* out)
{
    constexpr int P = PACK_BYTES / sizeof(T);   // values per read
    constexpr int V = SLICES * P;               // values per thread and iteration

    // addressing as in read: 32-bit byte offsets from four base pointers
    // (a quarter is at most 1 GiB, so the offsets fit in 32 bits)
    const char* p0 = (const char*)buf;
    const char* p1 = p0 + (size_t)quarter * PACK_BYTES;
    const char* p2 = p1 + (size_t)quarter * PACK_BYTES;
    const char* p3 = p2 + (size_t)quarter * PACK_BYTES;
    const unsigned mask = quarter * PACK_BYTES - 1;      // quarter = packs / 4, a power of two
    const unsigned off0 = block_start(blockIdx.x) + threadIdx.x * PACK_BYTES;
    T acc = 0, last = 0;

    // b and bi in vector registers: a multiply-add can take only one scalar
    // operand (a); without the empty asm the compiler copies b and bi from scalar
    // to vector registers again in every pass of the inner loop (3 extra VALU
    // instructions per 16 multiply-adds, about 20 % less throughput).
    T bv = b, biv = bi;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(bv), "+v"(biv));
#endif
    // Loop counters count down to 0: a 64-bit comparison with 0 is a scalar
    // instruction; k + 1 < nops would be a vector compare in every pass.
    const long pairs = nops >> 1;

    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        const unsigned off = (off0 + (unsigned)it * STEP_BYTES) & mask;
        Pack<T> q[SLICES];
        q[0] = *(const Pack<T>*)(p0 + off);
        q[1] = *(const Pack<T>*)(p1 + off);
        q[2] = *(const Pack<T>*)(p2 + off);
        q[3] = *(const Pack<T>*)(p3 + off);
        T x[V];
        #pragma unroll
        for (int s = 0; s < SLICES; ++s)
            #pragma unroll
            for (int j = 0; j < P; ++j) x[s * P + j] = q[s].v[j];

        // operations: the loop over k is outside, the loop over the V values inside,
        // so the V values form independent chains
        if constexpr (OP == OP_FMA) {
            #pragma unroll 1
            for (long k = pairs; k != 0; --k) {
                #pragma unroll
                for (int e = 0; e < V; ++e) x[e] = fma(x[e], a, bv);
                #pragma unroll
                for (int e = 0; e < V; ++e) x[e] = fma(x[e], ai, biv);
            }
            if (nops & 1) {
                #pragma unroll
                for (int e = 0; e < V; ++e) x[e] = fma(x[e], a, bv);
            }
        } else {
            if (nops > 0) {
                T y[V];
                #pragma unroll
                for (int e = 0; e < V; ++e) { y[e] = x[e]; x[e] = 0; }
                #pragma unroll 1
                for (long k = nops; k != 0; --k) {
                    #pragma unroll
                    for (int e = 0; e < V; ++e) { y[e] += d; x[e] += special<OP>(y[e], a); }
                }
            }
        }

        T sum = 0;
        #pragma unroll
        for (int e = 0; e < V; ++e) sum += x[e];
        acc += sum;
        last = sum;
    }
    // Block 0 writes the sum of its last iteration for the verification; all other
    // blocks only store if the total equals magic, so the loop is needed in every block.
    if (blockIdx.x == 0) out[threadIdx.x] = last;
    else if (acc == magic) out[THREADS] = acc;
}

// ---------------------------------------------------------------------------
// Host reference: sum of the last iteration of thread t in block 0
// ---------------------------------------------------------------------------

template <int OP, typename T>
static T host_special(T y, T a) {
    if constexpr (OP == OP_DIV)       return a / y;
    else if constexpr (OP == OP_SQRT) return std::sqrt(y);
    else if constexpr (OP == OP_EXP)  return std::exp(y);
    else if constexpr (OP == OP_SIN)  return std::sin(y);
    else                              return std::log(y);
}

template <typename T, int OP>
static T reference(unsigned t, unsigned quarter, int iters, long nops, T a, T b, T ai, T bi, T d,
                   ValueMode vm) {
    constexpr int P = PACK_BYTES / sizeof(T);
    const unsigned mask = quarter * PACK_BYTES - 1;
    const unsigned off = (block_start(0) + t * PACK_BYTES + (unsigned)(iters - 1) * STEP_BYTES) & mask;
    const unsigned pack = off / PACK_BYTES;
    T sum = 0;
    for (int s = 0; s < SLICES; ++s) {
        for (int j = 0; j < P; ++j) {
            const size_t i = (size_t)(pack + s * quarter) * P + j;
            T x = vm == VALUES_DEFAULT ? value<T>((unsigned)i) : number_value<T>(i, vm);
            if constexpr (OP == OP_FMA) {
                for (long k = 0; k + 1 < nops; k += 2) { x = std::fma(x, a, b); x = std::fma(x, ai, bi); }
                if (nops & 1) x = std::fma(x, a, b);
            } else if (nops > 0) {
                T y = x;
                x = 0;
                for (long k = 0; k < nops; ++k) { y += d; x += host_special<OP>(y, a); }
            }
            sum += x;
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

struct Args {
    double duration;
    int op;
    const char* op_name;
    long nops;
    const char* precision;
    unsigned long long ws;
    int iters;
    CommonOptions common;
};

template <typename T, int OP>
static int run(const Args& g) {
    constexpr int P = PACK_BYTES / sizeof(T);
    constexpr int V = SLICES * P;
    // --values zero / const: a = 1, b = 0, so fma chains keep their values (as in fma)
    const bool still = g.common.values == VALUES_ZERO || g.common.values == VALUES_CONST;
    const T a = still ? (T)1 : (T)1.3, b = still ? (T)0 : (T)0.7, ai = (T)1 / a, bi = -b / a;
    const T d = (T)(1.0 / 1048576.0);                // 2^-20
    const T magic = (T)-12345.678;                   // sums are never negative
    const char* op_type = OP == OP_FMA ? "flop" : "op";
    const double ops_per_value = OP == OP_FMA ? 2.0 * g.nops : (double)g.nops;

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const unsigned cus = (unsigned)prop.multiProcessorCount;
    const unsigned blocks = grid_blocks(g.common, BLOCKS_PER_CU * cus);
    const unsigned packs = (unsigned)(g.ws / PACK_BYTES);    // 16-byte reads in the buffer
    const unsigned quarter = packs / SLICES;
    const unsigned nvals = (unsigned)(g.ws / sizeof(T));
    // bytes read per launch: blocks x threads x iterations x 4 reads x 16 B
    const double bytes_per_launch = (double)blocks * THREADS * g.iters * SLICES * PACK_BYTES;
    const double values_per_launch = bytes_per_launch / sizeof(T);
    fprintf(stderr, "read_compute: device %s (%s), op=%s ops_per_element=%ld precision=%s buffer=%llu B "
            "blocks=%u threads=%d iterations=%d values=%s, %.3f GB per launch\n",
            prop.name, pci, g.op_name, g.nops, g.precision, g.ws, blocks, THREADS, g.iters,
            value_mode_name(g.common.values), bytes_per_launch / 1e9);

    Pack<T>* d_buf;
    T* d_out;
    HIP_CHECK(hipMalloc(&d_buf, g.ws));
    HIP_CHECK(hipMalloc(&d_out, (THREADS + 1) * sizeof(T)));
    HIP_CHECK(hipMemset(d_out, 0, (THREADS + 1) * sizeof(T)));
    if (g.common.values == VALUES_DEFAULT) {
        hipLaunchKernelGGL(fill_kernel<T>, dim3(blocks), dim3(THREADS), 0, 0, (T*)d_buf, nvals);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    } else {
        fill_numbers<T>((T*)d_buf, nvals, g.common.values);
    }

    // Warmup (not part of the ROI)
    hipLaunchKernelGGL((read_compute<T, OP>), dim3(blocks), dim3(THREADS), 0, 0,
                       d_buf, quarter, g.iters, g.nops, a, b, ai, bi, d, magic, d_out);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launch until duration is reached, at least once ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL((read_compute<T, OP>), dim3(blocks), dim3(THREADS), 0, 0,
                           d_buf, quarter, g.iters, g.nops, a, b, ai, bi, d, magic, d_out);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        ++launches;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < g.duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification: block 0 against the host reference ----
    // Skipped (null) if the host would need too long. fma is exact (same fused
    // multiply-adds on both sides); special functions may differ by a few ulp.
    const char* verify = "null";
    if ((double)THREADS * V * (double)g.nops <= 2e9) {
        std::vector<T> h_out(THREADS);
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, THREADS * sizeof(T), hipMemcpyDeviceToHost));
        const double tol = sizeof(T) == 8 ? 1e-9 : 1e-4;
        bool ok = true;
        for (unsigned t = 0; t < (unsigned)THREADS && ok; ++t) {
            const double ref = (double)reference<T, OP>(t, quarter, g.iters, g.nops, a, b, ai, bi, d,
                                                                g.common.values);
            const double got = (double)h_out[t];
            ok = std::isfinite(got) && std::fabs(got - ref) <= tol * std::fabs(ref);
            if (!ok) fprintf(stderr, "read_compute: verification failed (thread %u: %.17g, expected %.17g)\n",
                             t, got, ref);
        }
        verify = ok ? "true" : "false";
    }

    // ---- results; GB = 10^9 byte. Bytes = bytes loaded by the threads ----
    const double a_gbyte = (double)launches * bytes_per_launch / 1e9;
    const double a_gflop = (double)launches * values_per_launch * ops_per_value / 1e9;
    const double a_intensity = a_gflop / a_gbyte;

    fprintf(stderr, "read_compute: %ld launches  %.3f s  %.1f GB/s  %.1f G%s/s  intensity %.3g  verify %s\n",
            launches, elapsed, a_gbyte / elapsed, a_gflop / elapsed, op_type, a_intensity, verify);
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"%s\", \"op\": \"%s\", "
           "\"e_ops_per_element\": %ld, \"e_working_set_bytes\": %llu, \"e_loop_iterations\": %d, "
           "\"e_blocks\": %u, \"e_threads\": %d, \"e_values\": \"%s\"}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           verify, g.precision, op_type, g.op_name,
           g.nops, g.ws, g.iters, blocks, THREADS, value_mode_name(g.common.values));
    fflush(stdout);

    HIP_CHECK(hipFree(d_buf));
    HIP_CHECK(hipFree(d_out));
    return strcmp(verify, "false") ? 0 : 3;     // contract section 7: 3 = verification failed
}

template <typename T>
static int run_op(const Args& g) {
    switch (g.op) {
        case OP_FMA:  return run<T, OP_FMA>(g);
        case OP_DIV:  return run<T, OP_DIV>(g);
        case OP_SQRT: return run<T, OP_SQRT>(g);
        case OP_EXP:  return run<T, OP_EXP>(g);
        case OP_SIN:  return run<T, OP_SIN>(g);
        default:      return run<T, OP_LOG>(g);
    }
}

int main(int argc, char** argv) {
    static const char* const OP_NAMES[] = {"fma", "div", "sqrt", "exp", "sin", "log"};
    Args g = {0, OP_FMA, "fma", 0, "fp64", 16384, 1000, CommonOptions()};
    g.common.allow_values = true;                    // --values (common/bench.h)
    unsigned long long iters_arg = 1000;
    bool check = false, have_duration = false, have_op = false, have_ops = false,
         have_prec = false, have_ws = false, have_iters = false;

    // ---- arguments (contract section 4) ----
    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "read_compute: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &g.duration) && g.duration > 0;
        } else if (!strcmp(key, "--op")) {
            seen = &have_op;
            valid = false;
            for (int k = 0; k < 6; ++k)
                if (!strcmp(val, OP_NAMES[k])) { g.op = k; g.op_name = OP_NAMES[k]; valid = true; }
        } else if (!strcmp(key, "--ops_per_element")) {
            seen = &have_ops;
            valid = parse_long(val, &g.nops) && g.nops >= 0 && g.nops <= MAX_OPS;
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            valid = !strcmp(val, "fp64") || !strcmp(val, "fp32");
            g.precision = val;
        } else if (!strcmp(key, "--working_set_bytes")) {
            seen = &have_ws;
            valid = parse_ull(val, &g.ws) && g.ws >= 16384 && g.ws <= (1ULL << 32) && (g.ws & (g.ws - 1)) == 0;
        } else if (!strcmp(key, "--iterations")) {
            seen = &have_iters;
            valid = parse_ull(val, &iters_arg) && iters_arg >= 1 && iters_arg <= 1000000000ULL;
        } else if (int r = common_option("read_compute", key, val, &g.common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "read_compute: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "read_compute: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "read_compute: invalid value for %s: '%s' (see: run_suite.sh --help read_compute)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "read_compute: --duration is required\n"); return 1; }
    if (check) return 0;                       // arguments valid, no GPU access
    g.iters = (int)iters_arg;

    if (!strcmp(g.precision, "fp64")) return run_op<double>(g);
    return run_op<float>(g);
}
