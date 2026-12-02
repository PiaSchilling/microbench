// ---- benchmark metadata ----
// benchmark=shared_write
// level=1
// component=GPU/Memory/LDS
// description=Independent 16-byte writes to the LDS (ds_write_b128), consecutive addresses per wavefront, no bank conflicts; LDS write bandwidth
// tags=lds;bandwidth;write-only
// version=0.2.0
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.iterations=1000|>= 1|Loop iterations per thread and launch (4 writes of 16 B each); controls the launch length
// param.blocks=auto|auto or 1 ... 1048576|Number of thread blocks (256 threads each); auto = 128 per CU, fills the GPU (Level 1). Fewer blocks leave wave slots or whole CUs idle (Level 2 parallelism sweep; 228 = one block per CU on the MI300A)
//
// # Expectations (profile mode). To be confirmed with a disassembly (--save-temps).
// # expect_isa=ds_write_b128
// expect_counters=
// ---- end metadata ----
//
// shared_write: write counterpart of shared_read. Every block writes 16 KiB of LDS
// per iteration with 16-byte stores: every thread writes four elements, one in each
// 4 KiB quarter, consecutive lanes write consecutive elements (no bank conflicts).
// Unlike shared_read the addresses stay the same in every iteration: every element
// is only written by one thread, so the final content is defined (with moving
// addresses, wavefronts at different iterations would race for the same element).
// The written value changes in every iteration (four adds per thread and
// iteration), so the stored bits keep changing; two register sets are written in
// turn, so the adds never change registers that pending writes still read. An
// empty asm statement with a memory clobber after the stores keeps the compiler
// from dropping or merging stores that are never read inside the loop; it emits
// no instruction.
// After the loop every thread reads back its four elements of the last iteration
// for the verification. Theoretical peak 128 B per clock and CU, as for reads.
// Source: own implementation, counterpart of shared_read.
// Details: docs/benchmarks.md#shared_write
// Interface: docs/benchmark_contract.md

#include "common/bench.h"
#include <vector>

static const int THREADS = 256;          // threads per block, as in shared_read
static const int BLOCKS_PER_CU = 128;    // fixed grid, as in shared_read
static const int SLICES = 4;             // 16-byte writes per thread and iteration
static const int ELEMS = THREADS * SLICES;   // 1024 x 16 B = 16 KiB LDS per block (4 blocks per CU)
static const unsigned MAGIC = 0x9E3779B9u;   // value that (almost) never occurs; keeps the result alive

// Value written by thread t in iteration it (0-based); also computed on the host.
// Start value per thread, plus (it + 1) times a constant increment per component.
__host__ __device__ inline uint4 start_value(unsigned t) {
    return make_uint4(t * 2654435761u, t ^ 0xA5A5A5A5u, ~t, t + 0x01234567u);
}
static const unsigned INC0 = 0x9E3779B1u, INC1 = 0x85EBCA77u, INC2 = 0xC2B2AE3Du, INC3 = 0x27D4EB2Fu;

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

__global__ void lds_write(unsigned* out, int iters)
{
    __shared__ uint4 buf[ELEMS];
    const unsigned tid = threadIdx.x;
    // Iteration it writes start + (it + 1) x increment. Two register sets in turn
    // (ping-pong): wa for even, wb for odd iterations, each advanced by two
    // increments. While the writes of one set still read its registers, the adds
    // change the other set; with one set the adds of the next iteration had to
    // wait until the four writes had taken their data (LDS only 61 % busy).
    const uint4 s0 = start_value(tid);
    uint4 wa = make_uint4(s0.x + INC0, s0.y + INC1, s0.z + INC2, s0.w + INC3);
    uint4 wb = make_uint4(wa.x + INC0, wa.y + INC1, wa.z + INC2, wa.w + INC3);
    const unsigned D0 = 2 * INC0, D1 = 2 * INC1, D2 = 2 * INC2, D3 = 2 * INC3;

    #pragma unroll 1
    for (int it = 0; it + 1 < iters; it += 2) {
        // four writes at constant offsets (0, 4, 8, 12 KiB); a wavefront writes 64
        // consecutive elements per slice
        buf[tid] = wa;
        buf[tid + THREADS] = wa;
        buf[tid + 2 * THREADS] = wa;
        buf[tid + 3 * THREADS] = wa;
        // empty asm with a memory clobber: the compiler must assume that memory is
        // read here, so every store of every iteration stays; no instruction emitted.
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" ::: "memory");
#endif
        wa.x += D0; wa.y += D1; wa.z += D2; wa.w += D3;
        buf[tid] = wb;
        buf[tid + THREADS] = wb;
        buf[tid + 2 * THREADS] = wb;
        buf[tid + 3 * THREADS] = wb;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" ::: "memory");
#endif
        wb.x += D0; wb.y += D1; wb.z += D2; wb.w += D3;
    }
    if (iters & 1) {                 // odd count: the last iteration writes wa
        buf[tid] = wa;
        buf[tid + THREADS] = wa;
        buf[tid + 2 * THREADS] = wa;
        buf[tid + 3 * THREADS] = wa;
    }
    __syncthreads();

    // read back the four elements this thread wrote in the last iteration
    unsigned r = 0;
    #pragma unroll
    for (int s = 0; s < SLICES; ++s) {
        const uint4 v = buf[tid + s * THREADS];
        r ^= v.x ^ v.y ^ v.z ^ v.w ^ (unsigned)s;
    }
    // Block 0 writes its results for the verification; all other blocks only
    // store if the result equals MAGIC.
    if (blockIdx.x == 0) out[tid] = r;
    else if (r == MAGIC) out[THREADS] = r;
}

// Host reference of r for thread tid: the value of its last iteration, in all four slices
static unsigned reference(unsigned tid, int iters) {
    uint4 w = start_value(tid);
    w.x += INC0 * (unsigned)iters; w.y += INC1 * (unsigned)iters;
    w.z += INC2 * (unsigned)iters; w.w += INC3 * (unsigned)iters;
    unsigned r = 0;
    for (int s = 0; s < SLICES; ++s) r ^= w.x ^ w.y ^ w.z ^ w.w ^ (unsigned)s;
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
        if (i + 1 >= argc) { fprintf(stderr, "shared_write: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--iterations")) {
            seen = &have_iters;
            valid = parse_ull(val, &iters_arg) && iters_arg >= 1 && iters_arg <= 1000000000ULL;
        } else if (int r = common_option("shared_write", key, val, &common)) {
            if (r < 0) return 1;
            continue;
        } else {
            fprintf(stderr, "shared_write: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "shared_write: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "shared_write: invalid value for %s: '%s' (see: run_suite.sh --help shared_write)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "shared_write: --duration is required\n"); return 1; }
    if (check) return 0;                       // arguments valid, no GPU access
    const int iters = (int)iters_arg;

    // ---- setup ----
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const unsigned cus = (unsigned)prop.multiProcessorCount;
    const unsigned blocks = grid_blocks(common, BLOCKS_PER_CU * cus);
    // LDS bytes written per launch: blocks x threads x iterations x 4 writes x 16 B
    const double bytes_per_launch = (double)blocks * THREADS * iters * SLICES * 16.0;
    fprintf(stderr, "shared_write: device %s (%s), blocks=%u threads=%d iterations=%d lds_per_block=%d B, %.3f GB per launch\n",
            prop.name, pci, blocks, THREADS, iters, ELEMS * 16, bytes_per_launch / 1e9);

    unsigned* d_out;
    HIP_CHECK(hipMalloc(&d_out, (THREADS + 1) * sizeof(unsigned)));
    HIP_CHECK(hipMemset(d_out, 0, (THREADS + 1) * sizeof(unsigned)));

    // Warmup (not part of the ROI)
    hipLaunchKernelGGL(lds_write, dim3(blocks), dim3(THREADS), 0, 0, d_out, iters);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launch until duration is reached, at least once ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL(lds_write, dim3(blocks), dim3(THREADS), 0, 0, d_out, iters);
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
    if (!ok) fprintf(stderr, "shared_write: verification failed\n");

    // ---- results; GB = 10^9 byte. Bytes are LDS bytes (no HBM traffic) ----
    const double a_gbyte = (double)launches * bytes_per_launch / 1e9;
    const double a_gflop = 0.0;                     // integer adds only
    const double a_intensity = a_gflop / a_gbyte;   // 0
    const double peak_2100 = 128.0 * cus * 2.1;    // GB/s at 2100 MHz (log only)

    fprintf(stderr, "shared_write: %ld launches  %.3f s  %.1f GB/s  (%.1f %% of %.0f GB/s at 2100 MHz)  verify %s\n",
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
           ok ? "true" : "false", ELEMS * 16, iters, blocks, THREADS);
    fflush(stdout);

    HIP_CHECK(hipFree(d_out));
    return ok ? 0 : 3;                          // contract section 7: 3 = verification failed
}
