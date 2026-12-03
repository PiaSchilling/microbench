// ---- benchmark metadata ----
// benchmark=shared_conflict
// level=2
// component=GPU/Memory/LDS
// description=4-byte reads from the LDS (ds_read_b32) with a word stride between the lanes; the stride sets the degree of bank conflicts (1 = none, 2 = 2-way, ... 32 = 32-way, 0 = broadcast)
// tags=lds;bandwidth;bank-conflicts
// version=0.1.0
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.stride_words=1|0 ... 32|Distance in 4-byte words between the addresses of neighbouring lanes; conflict degree = gcd(stride, 32) (1, odd strides: none; 32: all 32 lanes of a half wavefront in one bank; 0: all lanes read the same word, broadcast)
// param.iterations=1000|>= 1|Loop iterations per thread and launch (4 reads of 4 B each); controls the launch length
// param.blocks=auto|auto or 1 ... 1048576|Number of thread blocks (256 threads each); auto = 128 per CU, fills the GPU. Fewer blocks leave wave slots or whole CUs idle (parallelism sweep; 228 = one block per CU on the MI300A)
//
// # Expectations (profile mode). To be confirmed with a disassembly (--save-temps).
// # expect_isa=ds_read2st64_b32
// expect_counters=SQ_LDS_BANK_CONFLICT
// ---- end metadata ----
//
// shared_conflict: bank conflicts in the LDS (Level 2, lever "LDS access quality").
// The LDS has 32 banks of 4 bytes; word w lies in bank w % 32, and one bank delivers
// one word per clock. Lane l of a wavefront reads word l x stride (plus a shift per
// iteration): with stride 1 the 32 lanes of a half wavefront hit 32 different banks,
// with stride 2 two lanes share a bank (2-way conflict, two clocks), with stride 32
// all of them (32-way). In general the degree is gcd(stride, 32); odd strides are
// conflict-free. Stride 0 is a broadcast: all lanes read the same word, which a bank
// delivers to all of them at once (no conflict).
// 4-byte reads instead of the 16-byte reads of shared_read: only then does one lane
// map to exactly one bank. Reference point is stride 1 of this benchmark.
// Every block fills 16 KiB of LDS (4096 words) once and then reads it in a loop:
// four independent reads per thread and iteration, 256 words apart (the same banks,
// so all four have the same conflict degree; constant offsets of one masked base); the shift by one word per iteration
// keeps the compiler from hoisting the reads. An empty asm statement marks the
// loaded values as used (no arithmetic).
// Source: own implementation; bank conflicts as in the AMD HIP performance
// guidelines and Eschweiler et al. (PDP 2011).
// Details: docs/benchmarks.md#shared_conflict
// Interface: docs/benchmark_contract.md

#include "common/bench.h"
#include <vector>

static const int THREADS = 256;          // threads per block, as in shared_read
static const int BLOCKS_PER_CU = 128;    // fixed grid, as in shared_read
static const int READS = 4;              // 4-byte reads per thread and iteration
static const int ELEMS = 4096;           // 4096 x 4 B = 16 KiB LDS per block (4 blocks per CU, as shared_read)
static const unsigned BASE_MASK = 2047;  // base in [0, 2048); + 3 x 256 stays below 4096
static const unsigned MAX_STRIDE = 32;   // 63 x 32 = 2016 < 2048: no two lanes wrap onto the same word
static const unsigned MAGIC = 0x9E3779B9u;   // value that (almost) never occurs; keeps the loop alive

// Fill pattern of LDS word j (also computed on the host for verification)
__host__ __device__ inline unsigned fill(unsigned j) {
    return (j + 1u) * 2654435761u;
}

// Index of read k of lane `lane` in iteration `it`. The base is masked once per
// iteration (2048 % 32 = 0, so the wrap-around does not change the bank); the four
// reads then use constant offsets, which the hardware adds for free.
__host__ __device__ inline unsigned lds_index(unsigned lane, unsigned stride, unsigned it, unsigned k) {
    return ((lane * stride + it) & BASE_MASK) + k * THREADS;
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

__global__ void lds_conflict(unsigned* out, int iters, unsigned stride)
{
    __shared__ unsigned buf[ELEMS];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % 64;          // position in the wavefront

    for (unsigned j = tid; j < ELEMS; j += THREADS) buf[j] = fill(j);
    __syncthreads();

    unsigned a = 0, b = 0, c = 0, d = 0;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        // four reads, 256 words apart: 256 % 32 = 0, so the same banks as read 0
        const unsigned base = lds_index(lane, stride, (unsigned)it, 0);
        a = buf[base];
        b = buf[base + THREADS];
        c = buf[base + 2 * THREADS];
        d = buf[base + 3 * THREADS];
        // empty asm that "uses" the four values: every read stays in the loop,
        // no instruction is emitted. "v" = VGPR, only valid in the device compilation.
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" :: "v"(a), "v"(b), "v"(c), "v"(d));
#endif
    }
    // the values of the last iteration
    const unsigned r = a ^ b ^ c ^ d;
    // Block 0 writes its results for the verification; all other blocks only
    // store if the result equals MAGIC, so the loop is needed in every block.
    if (blockIdx.x == 0) out[tid] = r;
    else if (r == MAGIC) out[THREADS] = r;
}

// Host reference of r for thread tid: xor of the four words read in the last iteration
static unsigned reference(unsigned tid, int iters, unsigned stride) {
    const unsigned lane = tid % 64;
    unsigned r = 0;
    for (unsigned k = 0; k < (unsigned)READS; ++k) r ^= fill(lds_index(lane, stride, (unsigned)(iters - 1), k));
    return r;
}

// Conflict degree for the log and the JSON: gcd(stride, 32); broadcast (0) = 1
static unsigned conflict_degree(unsigned stride) {
    if (stride == 0) return 1;
    unsigned x = stride, y = 32;
    while (y) { const unsigned t = x % y; x = y; y = t; }
    return x;
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long iters_arg = 1000, stride_arg = 1;
    bool check = false, have_duration = false, have_iters = false, have_stride = false;
    CommonOptions common;                          // --blocks etc. (common/bench.h)

    // ---- arguments (contract section 4) ----
    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "shared_conflict: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--stride_words")) {
            seen = &have_stride;
            valid = parse_ull(val, &stride_arg) && stride_arg <= MAX_STRIDE;
        } else if (!strcmp(key, "--iterations")) {
            seen = &have_iters;
            valid = parse_ull(val, &iters_arg) && iters_arg >= 1 && iters_arg <= 1000000000ULL;
        } else if (int r = common_option("shared_conflict", key, val, &common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "shared_conflict: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "shared_conflict: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "shared_conflict: invalid value for %s: '%s' (see: run_suite.sh --help shared_conflict)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "shared_conflict: --duration is required\n"); return 1; }
    if (check) return 0;                       // arguments valid, no GPU access
    const int iters = (int)iters_arg;
    const unsigned stride = (unsigned)stride_arg;
    const unsigned degree = conflict_degree(stride);

    // ---- setup ----
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const unsigned cus = (unsigned)prop.multiProcessorCount;
    const unsigned blocks = grid_blocks(common, BLOCKS_PER_CU * cus);
    // useful LDS bytes read per launch: blocks x threads x iterations x 4 reads x 4 B
    const double bytes_per_launch = (double)blocks * THREADS * iters * READS * 4.0;
    fprintf(stderr, "shared_conflict: device %s (%s), stride=%u words (conflict degree %u%s) blocks=%u threads=%d "
            "iterations=%d, %.3f GB per launch\n",
            prop.name, pci, stride, degree, stride == 0 ? ", broadcast" : "", blocks, THREADS, iters,
            bytes_per_launch / 1e9);

    unsigned* d_out;
    HIP_CHECK(hipMalloc(&d_out, (THREADS + 1) * sizeof(unsigned)));
    HIP_CHECK(hipMemset(d_out, 0, (THREADS + 1) * sizeof(unsigned)));

    // Warmup (not part of the ROI)
    hipLaunchKernelGGL(lds_conflict, dim3(blocks), dim3(THREADS), 0, 0, d_out, iters, stride);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launch until duration is reached, at least once ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL(lds_conflict, dim3(blocks), dim3(THREADS), 0, 0, d_out, iters, stride);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        ++launches;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification: results of block 0 against the host reference ----
    std::vector<unsigned> h_out(THREADS);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, THREADS * sizeof(unsigned), hipMemcpyDeviceToHost));
    bool ok = true;
    for (unsigned t = 0; t < (unsigned)THREADS && ok; ++t) ok = (h_out[t] == reference(t, iters, stride));
    if (!ok) fprintf(stderr, "shared_conflict: verification failed\n");

    // ---- results; GB = 10^9 byte. Bytes are useful LDS bytes (4 B per read) ----
    const double a_gbyte = (double)launches * bytes_per_launch / 1e9;
    const double a_gflop = 0.0;
    const double a_intensity = a_gflop / a_gbyte;   // 0
    const double peak_2100 = 128.0 * cus * 2.1;    // GB/s at 2100 MHz (log only)

    fprintf(stderr, "shared_conflict: %ld launches  %.3f s  %.1f GB/s  (%.1f %% of %.0f GB/s at 2100 MHz)  verify %s\n",
            launches, elapsed, a_gbyte / elapsed, 100.0 * a_gbyte / elapsed / peak_2100, peak_2100,
            ok ? "ok" : "FAILED");
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"e_stride_words\": %u, \"e_conflict_degree\": %u, "
           "\"e_lds_bytes_per_block\": %d, \"e_loop_iterations\": %d, \"e_blocks\": %u, \"e_threads\": %d}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", stride, degree, ELEMS * 4, iters, blocks, THREADS);
    fflush(stdout);

    HIP_CHECK(hipFree(d_out));
    return ok ? 0 : 3;                          // contract section 7: 3 = verification failed
}
