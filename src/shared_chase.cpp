// ---- benchmark metadata ----
// benchmark=shared_chase
// level=1
// component=GPU/Memory/Latency
// description=Pointer chasing in the LDS: one thread follows a random chain (j = lds[j]); LDS load latency
// tags=lds;latency;single-thread
// version=0.1.0
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.nodes=4096|2 ... 16384|Length of the chain (4 B per node, at most 64 KiB, the LDS of one block)
// param.accesses=1000000|>= 1|Accesses per kernel launch
//
// # Expectations (profile mode). To be confirmed with a disassembly (--save-temps).
// # expect_isa=ds_read_b32
// expect_counters=
// ---- end metadata ----
//
// shared_chase: LDS counterpart of chase. One block of 256 threads copies a random
// chain (a single cycle through all nodes, Sattolo) from global memory into the
// LDS; then one thread follows it (j = lds[j]). Every load depends on the previous
// one, so nothing overlaps: the time per access is the LDS load latency. The chain
// stores byte offsets, so the loaded value is directly the next address. The LDS has no cache lines, so the nodes are plain
// consecutive 4-byte words; the random order only keeps the compiler from
// predicting the addresses. The copy into the LDS is part of every launch but
// small (at most 64 KiB) compared with the chase (default 10^6 accesses).
// Reference value of Level 1, like the latency of chase.
// Source: own implementation, pointer chasing as in chase (Mei & Chu 2017).
// Details: docs/benchmarks.md#shared_chase
// Interface: docs/benchmark_contract.md

#include "common/bench.h"
#include <numeric>
#include <random>
#include <vector>

static const int THREADS = 256;          // threads that copy the chain into the LDS
static const unsigned MAX_NODES = 16384; // 64 KiB of LDS per block

__global__ void lds_chase(const unsigned* next, unsigned nodes, long accesses, unsigned* out)
{
    __shared__ unsigned lds[MAX_NODES];
    for (unsigned i = threadIdx.x; i < nodes; i += blockDim.x) lds[i] = next[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        // the chain holds byte offsets: the loaded value is the next address,
        // no shift between two loads
        unsigned j = 0;
        for (long i = 0; i < accesses; i++) j = *(const unsigned*)((const char*)lds + j);
        out[0] = j;                      // prevents dead-code elimination; verification
    }
}

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long nodes_arg = 4096, accesses_arg = 1000000;
    bool check = false, have_duration = false, have_nodes = false, have_acc = false;

    // ---- arguments (contract section 4) ----
    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "shared_chase: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--nodes")) {
            seen = &have_nodes;
            valid = parse_ull(val, &nodes_arg) && nodes_arg >= 2 && nodes_arg <= MAX_NODES;
        } else if (!strcmp(key, "--accesses")) {
            seen = &have_acc;
            valid = parse_ull(val, &accesses_arg) && accesses_arg > 0 && accesses_arg <= 0x7FFFFFFFFFFFFFFFull;
        } else {
            fprintf(stderr, "shared_chase: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "shared_chase: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "shared_chase: invalid value for %s: '%s' (see: run_suite.sh --help shared_chase)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "shared_chase: --duration is required\n"); return 1; }
    if (check) return 0;                              // arguments valid, no GPU access
    const unsigned nodes = (unsigned)nodes_arg;
    const long accesses = (long)accesses_arg;

    // ---- setup ----
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);

    // Random cycle through all nodes (Sattolo), as in chase
    std::vector<unsigned> p(nodes);
    std::iota(p.begin(), p.end(), 0u);
    std::mt19937_64 rng(12345);
    for (size_t i = nodes - 1; i >= 1; --i) {
        size_t j = rng() % i;                         // j in [0, i-1]
        std::swap(p[i], p[j]);
    }
    // the chain must be a single cycle through all nodes
    size_t len = 0;
    unsigned pos = 0;
    do { pos = p[pos]; ++len; } while (pos != 0 && len <= nodes);
    if (len != nodes) { fprintf(stderr, "shared_chase: chain is not a single cycle through all nodes\n"); return 1; }

    fprintf(stderr, "shared_chase: device %s (%s), nodes=%u (%u B of LDS) accesses=%ld\n",
            prop.name, pci, nodes, nodes * 4u, accesses);

    // in the LDS: byte offset of the next node
    std::vector<unsigned> h(nodes);
    for (unsigned i = 0; i < nodes; ++i) h[i] = p[i] * 4u;

    unsigned *d_next, *d_out;
    HIP_CHECK(hipMalloc(&d_next, nodes * sizeof(unsigned)));
    HIP_CHECK(hipMalloc(&d_out, sizeof(unsigned)));
    HIP_CHECK(hipMemcpy(d_next, h.data(), nodes * sizeof(unsigned), hipMemcpyHostToDevice));

    // Warmup (not part of the ROI)
    hipLaunchKernelGGL(lds_chase, dim3(1), dim3(THREADS), 0, 0, d_next, nodes, accesses, d_out);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: launch until duration is reached, at least once ----
    long launches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        hipLaunchKernelGGL(lds_chase, dim3(1), dim3(THREADS), 0, 0, d_next, nodes, accesses, d_out);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        ++launches;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI): final node after `accesses` steps ----
    unsigned expected = 0;                            // node index
    for (long k = 0; k < accesses % (long)nodes; ++k) expected = p[expected];
    expected *= 4u;                                   // as byte offset
    unsigned got = 0;
    HIP_CHECK(hipMemcpy(&got, d_out, sizeof(unsigned), hipMemcpyDeviceToHost));
    const bool ok = (got == expected);
    if (!ok) fprintf(stderr, "shared_chase: verification failed: GPU=%u, expected %u\n", got, expected);

    // ---- results; GB = 10^9 byte ----
    const double total_accesses = (double)launches * accesses;
    const double a_gflop = 0.0;
    const double a_gbyte = total_accesses * sizeof(unsigned) / 1e9;   // logical: 4 B per access
    const double a_intensity = a_gflop / a_gbyte;                     // 0
    const double d_ns_per_access = elapsed / total_accesses * 1e9;

    fprintf(stderr, "shared_chase: nodes=%u  %ld launches  %.3f s  %.2f ns per access  verify %s\n",
            nodes, launches, elapsed, d_ns_per_access, ok ? "ok" : "FAILED");
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"a_accesses\": %.0f, \"d_ns_per_access\": %.6f, "
           "\"e_nodes\": %u, \"e_lds_bytes\": %u}\n",
           elapsed, launches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", total_accesses, d_ns_per_access, nodes, nodes * 4u);
    fflush(stdout);

    HIP_CHECK(hipFree(d_next));
    HIP_CHECK(hipFree(d_out));
    return ok ? 0 : 3;                          // contract section 7: 3 = verification failed
}
