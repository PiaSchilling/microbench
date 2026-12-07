// ---- benchmark metadata ----
// benchmark=shared_copy
// level=1
// component=GPU/Memory/LDS
// description=Copy inside the LDS: 16-byte reads (ds_read_b128) and 16-byte writes (ds_write_b128), consecutive addresses per wavefront, no bank conflicts; LDS bandwidth with mixed read and write traffic
// tags=lds;bandwidth;read-write
// version=0.1.0
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.iterations=1000|>= 1|Loop iterations per thread and launch (2 reads and 2 writes of 16 B each); controls the launch length
// param.blocks=auto|auto or 1 ... 1048576|Number of thread blocks (256 threads each); auto = 128 per CU, fills the GPU (Level 1). Fewer blocks leave wave slots or whole CUs idle (Level 2 parallelism sweep; 228 = one block per CU on the MI300A)
//
// # Expectations (profile mode). To be confirmed with a disassembly (--save-temps).
// # expect_isa=ds_read_b128;ds_write_b128
// expect_counters=
// ---- end metadata ----
//
// shared_copy: LDS counterpart of copy (same access pattern on both sides, mixed
// read and write traffic on one path = Level 1). Every block uses 16 KiB of LDS:
// a source of 8 KiB (filled once) and a destination of 8 KiB. Per iteration every
// thread reads two 16-byte elements of the source, as in shared_read (consecutive
// lanes read consecutive elements, the start element moves by one wavefront per
// iteration, so the reads cannot be hoisted), and writes them to its own two
// elements of the destination, as in shared_write (fixed addresses: every
// destination element is only written by one thread, so the final content is
// defined). An empty asm statement with a memory clobber after the writes keeps
// every read and write of every iteration; it emits no instruction.
// 16 KiB per block as in shared_read (4 blocks per CU). Bytes counted: read + written.
// Source: own implementation, combines shared_read and shared_write.
// Details: docs/benchmarks.md#shared_copy
// Interface: docs/benchmark_contract.md

#include "common/bench.h"
#include <vector>

static const int THREADS = 256;          // threads per block, as in shared_read
static const int BLOCKS_PER_CU = 128;    // fixed grid, as in shared_read
static const int SLICES = 2;             // 16-byte reads (and writes) per thread and iteration
static const int ELEMS = THREADS * SLICES;   // 512 x 16 B = 8 KiB source, 8 KiB destination
static const int SHIFT = 64;             // read start element moves by one wavefront per iteration
static const unsigned MAGIC = 0x9E3779B9u;   // value that (almost) never occurs; keeps the result alive

// Fill pattern of source element j, component c (as in shared_read; also on the host)
__host__ __device__ inline unsigned fill(unsigned j, unsigned c) {
    return (j * 4u + c + 1u) * 2654435761u;
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

__global__ void lds_copy(unsigned* out, int iters)
{
    __shared__ uint4 src[ELEMS];
    __shared__ uint4 dst[ELEMS];
    const unsigned tid = threadIdx.x;

    #pragma unroll
    for (int s = 0; s < SLICES; ++s) {
        const unsigned j = tid + s * THREADS;
        src[j] = make_uint4(fill(j, 0), fill(j, 1), fill(j, 2), fill(j, 3));
    }
    __syncthreads();

    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        // read as in shared_read: base in [0, 256), slices at constant offsets
        const unsigned base = (tid + (unsigned)it * SHIFT) & (THREADS - 1);
        const uint4 a = src[base];
        const uint4 b = src[base + THREADS];
        // write as in shared_write: fixed own elements
        dst[tid] = a;
        dst[tid + THREADS] = b;
        // empty asm with a memory clobber: every read and write of every iteration
        // stays (the compiler must assume memory is read and changed here)
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" ::: "memory");
#endif
    }
    __syncthreads();

    // read back the two destination elements this thread wrote in the last iteration
    unsigned r = 0;
    #pragma unroll
    for (int s = 0; s < SLICES; ++s) {
        const uint4 v = dst[tid + s * THREADS];
        r ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Block 0 writes its results for the verification; all other blocks only
    // store if the result equals MAGIC.
    if (blockIdx.x == 0) out[tid] = r;
    else if (r == MAGIC) out[THREADS] = r;
}

// Host reference of r for thread tid: the source elements read in the last iteration
static unsigned reference(unsigned tid, int iters) {
    const unsigned base = (tid + (unsigned)(iters - 1) * SHIFT) & (THREADS - 1);
    unsigned r = 0;
    for (int s = 0; s < SLICES; ++s)
        for (unsigned c = 0; c < 4; ++c) r ^= fill(base + s * THREADS, c);
    return r;
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long iters_arg = 1000;
    bool check = false, have_duration = false, have_iters = false;
    CommonOptions common;                          // --blocks etc. (common/bench.h)

    // ---- arguments (contract section 4) ----
    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "shared_copy: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--iterations")) {
            seen = &have_iters;
            valid = parse_ull(val, &iters_arg) && iters_arg >= 1 && iters_arg <= 1000000000ULL;
        } else if (int r = common_option("shared_copy", key, val, &common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "shared_copy: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "shared_copy: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "shared_copy: invalid value for %s: '%s' (see: run_suite.sh --help shared_copy)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "shared_copy: --duration is required\n"); return 1; }
    if (check) return 0;                       // arguments valid, no GPU access
    const int iters = (int)iters_arg;

    // ---- setup ----
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const unsigned cus = (unsigned)prop.multiProcessorCount;
    const unsigned blocks = grid_blocks(common, BLOCKS_PER_CU * cus);
    // LDS bytes read + written per launch: blocks x threads x iterations x (2 + 2) x 16 B
    const double bytes_per_launch = (double)blocks * THREADS * iters * 2 * SLICES * 16.0;
    fprintf(stderr, "shared_copy: device %s (%s), blocks=%u threads=%d iterations=%d lds_per_block=%d B, %.3f GB per launch\n",
            prop.name, pci, blocks, THREADS, iters, 2 * ELEMS * 16, bytes_per_launch / 1e9);

    unsigned* d_out;
    HIP_CHECK(hipMalloc(&d_out, (THREADS + 1) * sizeof(unsigned)));
    HIP_CHECK(hipMemset(d_out, 0, (THREADS + 1) * sizeof(unsigned)));

    // Warmup (not part of the ROI)
    hipLaunchKernelGGL(lds_copy, dim3(blocks), dim3(THREADS), 0, 0, d_out, iters);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launch until duration is reached, at least once ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL(lds_copy, dim3(blocks), dim3(THREADS), 0, 0, d_out, iters);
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
    for (unsigned t = 0; t < (unsigned)THREADS && ok; ++t) ok = (h_out[t] == reference(t, iters));
    if (!ok) fprintf(stderr, "shared_copy: verification failed\n");

    // ---- results; GB = 10^9 byte. Bytes are LDS bytes read + written ----
    const double a_gbyte = (double)launches * bytes_per_launch / 1e9;
    const double a_gflop = 0.0;
    const double a_intensity = a_gflop / a_gbyte;   // 0
    const double peak_2100 = 128.0 * cus * 2.1;    // GB/s at 2100 MHz (log only)

    fprintf(stderr, "shared_copy: %ld launches  %.3f s  %.1f GB/s  (%.1f %% of %.0f GB/s at 2100 MHz)  verify %s\n",
            launches, elapsed, a_gbyte / elapsed, 100.0 * a_gbyte / elapsed / peak_2100, peak_2100,
            ok ? "ok" : "FAILED");
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"e_lds_bytes_per_block\": %d, \"e_loop_iterations\": %d, \"e_blocks\": %u, \"e_threads\": %d}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", 2 * ELEMS * 16, iters, blocks, THREADS);
    fflush(stdout);

    HIP_CHECK(hipFree(d_out));
    return ok ? 0 : 3;                          // contract section 7: 3 = verification failed
}
