// ---- benchmark metadata ----
// benchmark=bfs
// level=3
// component=GPU/Memory/Latency
// description=Breadth-first search on a random graph, level by level, one thread per node (Berkeley dwarf Graph Traversal, application as in OpenDwarfs/Rodinia); two kernels and a host check per level
// tags=bfs;graph;dwarf;irregular;divergence;launch-bound
// version=0.1.0
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.nodes=33554432|1024 ... 134217728|Number of nodes; every node adds 2 ... 4 random edges in both directions (about 6 edges per node, as Rodinia graphgen); default 2^25 nodes, 1.3 GB, about 5x the Infinity Cache
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// bfs: breadth-first search, the application OpenDwarfs (Feng et al. 2012; OpenDwarfs
// 2025, Ropero et al.) uses for the Graph Traversal dwarf, ported there from Rodinia
// (Che et al. 2009); algorithm of Harish and Narayanan, "Accelerating Large Graph
// Algorithms on the GPU using CUDA", HiPC 2007. Written from scratch after the
// algorithm; no code taken over.
//
// Result: cost[v] = number of edges on the shortest path from the source to v
// (-1 if not reachable). One iteration of the timed loop = one complete search:
//   reset    cost = -1, masks cleared; source: cost 0, in the frontier, visited
//   per level, until no node is added:
//     bfs1   every node in the frontier (mask) leaves it and marks all unvisited
//            neighbours: cost = own cost + 1, updating_mask = 1
//     bfs2   every marked node (updating_mask) joins the new frontier and becomes
//            visited; a flag tells the host that something changed
//     host   reads the flag (one copy per level, as the original)
// One thread per node, 512 threads per block (as the original). Two threads may mark
// the same neighbour in one level; both write the same cost, so the result is unique.
//
// Graph: generated like Rodinia/OpenDwarfs graphgen: every node draws 2 ... 4 edges
// to uniformly random nodes, each stored in both directions (about 6 edges per node
// on average; self-loops and duplicates possible, as in the original; the graph need
// not be connected). Adjacency stored as in the original: per node (starting,
// no_of_edges) into one edge list. Random numbers from the suite's fixed-seed hash
// instead of rand() / time(); the source node is drawn from the same hash.
// Validation against the Rodinia original: tools/bfs_compare.cpp runs this kernel and
// Rodinia's OpenMP traversal on the same graph (docs/benchmarks.md#bfs).
// Source: from scratch by Claude (Opus 5.5).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <algorithm>
#include <vector>

static const int BFS_THREADS = 512;   // threads per block (Rodinia MAX_THREADS_PER_BLOCK)
static const int MAX_LEVELS = 100000; // safety limit for the level loop

struct GNode { int starting, no_of_edges; };

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void bfs_reset_kernel(int n, int source, int* __restrict__ cost, char* __restrict__ mask,
                                 char* __restrict__ updating, char* __restrict__ visited) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        const bool s = tid == source;
        cost[tid] = s ? 0 : -1;
        mask[tid] = s;
        visited[tid] = s;
        updating[tid] = 0;
    }
}

__global__ void bfs1_kernel(int n, const GNode* __restrict__ nodes, const int* __restrict__ edges,
                            char* __restrict__ mask, char* __restrict__ updating,
                            const char* __restrict__ visited, int* __restrict__ cost) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n && mask[tid]) {
        mask[tid] = 0;
        const int start = nodes[tid].starting, end = start + nodes[tid].no_of_edges;
        const int next = cost[tid] + 1;
        for (int i = start; i < end; i++) {
            const int id = edges[i];
            if (!visited[id]) {
                cost[id] = next;
                updating[id] = 1;
            }
        }
    }
}

__global__ void bfs2_kernel(int n, char* __restrict__ mask, char* __restrict__ updating,
                            char* __restrict__ visited, int* __restrict__ over) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n && updating[tid]) {
        mask[tid] = 1;
        visited[tid] = 1;
        *over = 1;
        updating[tid] = 0;
    }
}

// ---------------------------------------------------------------------------
// Graph generation on the host (setup), like Rodinia/OpenDwarfs graphgen
// ---------------------------------------------------------------------------

struct GraphHost {
    int n = 0, source = 0;
    std::vector<GNode> nodes;
    std::vector<int> edges;
};

static inline unsigned long long ghash(unsigned long long s, unsigned long long i) {
    return value_hash(s * 0x9E3779B97F4A7C15ull + i);
}

static GraphHost generate_graph(int n) {
    GraphHost g;
    g.n = n;
    // edges drawn per node: 2 ... 4 to uniformly random nodes
    std::vector<int> nedges(n);
    size_t total = 0;
    for (int i = 0; i < n; ++i) { nedges[i] = 2 + (int)(ghash(1, i) % 3); total += nedges[i]; }
    std::vector<int> src(total), dst(total);
    size_t e = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < nedges[i]; ++j, ++e) { src[e] = i; dst[e] = (int)(ghash(2, e) % (unsigned long long)n); }
    // adjacency in both directions, in generation order (as graphgen's push_back)
    std::vector<int> deg(n, 0);
    for (size_t k = 0; k < total; ++k) { deg[src[k]]++; deg[dst[k]]++; }
    g.nodes.resize(n);
    long long run = 0;
    for (int i = 0; i < n; ++i) { g.nodes[i].starting = (int)run; g.nodes[i].no_of_edges = deg[i]; run += deg[i]; }
    g.edges.resize((size_t)run);
    std::vector<int> fill(n, 0);
    for (size_t k = 0; k < total; ++k) {
        const int a = src[k], b = dst[k];
        g.edges[(size_t)g.nodes[a].starting + fill[a]++] = b;
        g.edges[(size_t)g.nodes[b].starting + fill[b]++] = a;
    }
    g.source = (int)(ghash(3, 0) % (unsigned long long)n);
    return g;
}

// Host reference: queue-based BFS (independent of the level-synchronous GPU scheme)
static std::vector<int> host_bfs(const GraphHost& g) {
    std::vector<int> cost(g.n, -1), queue;
    queue.reserve(g.n);
    cost[g.source] = 0;
    queue.push_back(g.source);
    for (size_t h = 0; h < queue.size(); ++h) {
        const int v = queue[h];
        for (int i = g.nodes[v].starting; i < g.nodes[v].starting + g.nodes[v].no_of_edges; ++i) {
            const int w = g.edges[i];
            if (cost[w] < 0) { cost[w] = cost[v] + 1; queue.push_back(w); }
        }
    }
    return cost;
}

struct GraphDevice {
    int n = 0, source = 0;
    GNode* nodes = nullptr;
    int *edges = nullptr, *cost = nullptr, *over = nullptr;
    char *mask = nullptr, *updating = nullptr, *visited = nullptr;
};

static GraphDevice to_device(const GraphHost& g) {
    GraphDevice d;
    d.n = g.n;
    d.source = g.source;
    HIP_CHECK(hipMalloc(&d.nodes, g.nodes.size() * sizeof(GNode)));
    HIP_CHECK(hipMalloc(&d.edges, g.edges.size() * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.cost, g.n * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.mask, g.n));
    HIP_CHECK(hipMalloc(&d.updating, g.n));
    HIP_CHECK(hipMalloc(&d.visited, g.n));
    HIP_CHECK(hipMalloc(&d.over, sizeof(int)));
    HIP_CHECK(hipMemcpy(d.nodes, g.nodes.data(), g.nodes.size() * sizeof(GNode), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.edges, g.edges.data(), g.edges.size() * sizeof(int), hipMemcpyHostToDevice));
    return d;
}

static void free_device(GraphDevice& d) {
    HIP_CHECK(hipFree(d.nodes)); HIP_CHECK(hipFree(d.edges)); HIP_CHECK(hipFree(d.cost));
    HIP_CHECK(hipFree(d.mask)); HIP_CHECK(hipFree(d.updating)); HIP_CHECK(hipFree(d.visited));
    HIP_CHECK(hipFree(d.over));
}

// One complete search on the GPU; returns the number of levels (iterations of the
// level loop, including the last one that finds nothing)
static int gpu_bfs(const GraphDevice& d) {
    const dim3 grid((d.n + BFS_THREADS - 1) / BFS_THREADS), block(BFS_THREADS);
    hipLaunchKernelGGL(bfs_reset_kernel, grid, block, 0, 0, d.n, d.source, d.cost, d.mask, d.updating, d.visited);
    int levels = 0, over;
    do {
        over = 0;
        HIP_CHECK(hipMemcpy(d.over, &over, sizeof(int), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(bfs1_kernel, grid, block, 0, 0, d.n, d.nodes, d.edges, d.mask, d.updating, d.visited, d.cost);
        hipLaunchKernelGGL(bfs2_kernel, grid, block, 0, 0, d.n, d.mask, d.updating, d.visited, d.over);
        HIP_CHECK(hipMemcpy(&over, d.over, sizeof(int), hipMemcpyDeviceToHost));
        ++levels;
    } while (over && levels < MAX_LEVELS);
    HIP_CHECK(hipGetLastError());
    return levels;
}

#ifndef BFS_NO_MAIN
// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

static int run(double duration, int n) {
    const GraphHost g = generate_graph(n);
    const size_t m = g.edges.size();

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const double bytes_graph = (double)n * (sizeof(GNode) + sizeof(int) + 3) + (double)m * sizeof(int);
    fprintf(stderr, "bfs: device %s (%s), %d nodes, %zu edge entries (%.2f per node), source %d, %.2f GiB\n",
            prop.name, pci, n, m, (double)m / n, g.source, bytes_graph / (1 << 30));

    // ---- setup (not part of the ROI) ----
    GraphDevice d = to_device(g);

    // ---- warmup (not part of the ROI) ----
    const int levels = gpu_bfs(d);
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: complete searches until duration is reached (contract) ----
    long searches = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        gpu_bfs(d);
        ++searches;
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI): every node's cost against a queue-based host BFS ----
    std::vector<int> cost(n);
    HIP_CHECK(hipMemcpy(cost.data(), d.cost, n * sizeof(int), hipMemcpyDeviceToHost));
    const std::vector<int> ref = host_bfs(g);
    bool ok = true;
    long reached = 0;
    int depth = 0;
    for (int v = 0; v < n; ++v) {
        if (ref[v] >= 0) { ++reached; depth = std::max(depth, ref[v]); }
        if (ok && cost[v] != ref[v]) {
            fprintf(stderr, "bfs: verification failed at node %d: cost %d vs. %d\n", v, cost[v], ref[v]);
            ok = false;
        }
    }

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    // Bytes the algorithm needs per search (level-synchronous scheme of the original):
    // per level the frontier and update flag of every node (2 B per node and level);
    // once per node its (starting, no_of_edges) record and its cost (12 B); per edge
    // entry its target (4 B) and the target's visited flag (1 B). No floating point.
    // TEPS (traversed edges per second, as in Graph500): edge entries of the reached
    // nodes per second.
    const double a_gbyte = (double)searches * (2.0 * n * levels + 12.0 * n + 5.0 * m) / 1e9;
    size_t traversed = 0;
    for (int v = 0; v < n; ++v) if (ref[v] >= 0) traversed += g.nodes[v].no_of_edges;
    const double gteps = (double)searches * traversed / elapsed / 1e9;
    fprintf(stderr, "bfs: %ld searches  %.3f s  %.3f ms per search  %d levels (depth %d)  %ld nodes reached  %.2f GTEPS  verify %s\n",
            searches, elapsed, 1e3 * elapsed / searches, levels, depth, reached, gteps, ok ? "ok" : "FAILED");

    // contract: exactly one flat JSON line on stdout with the required fields
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": 0, \"a_gbyte\": %.9g, \"a_intensity\": 0, "
           "\"d_gflop_per_s\": 0, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"op_type\": \"none\", \"d_gteps\": %.9g, "
           "\"e_nodes\": %d, \"e_edge_entries\": %zu, \"e_levels\": %d, \"e_depth\": %d, \"e_reached\": %ld, "
           "\"e_blocks\": %d, \"e_threads\": %d}\n",
           elapsed, searches, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gbyte, a_gbyte / elapsed, ok ? "true" : "false", gteps,
           n, m, levels, depth, reached, (n + BFS_THREADS - 1) / BFS_THREADS, BFS_THREADS);
    fflush(stdout);

    free_device(d);
    return ok ? 0 : 3;                                  // contract: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4): --key value pairs, --check
// (tools/bfs_compare.cpp includes this file with BFS_NO_MAIN to reuse the kernels)
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long nodes = 1ull << 25;
    bool check = false, have_duration = false, have_nodes = false;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "bfs: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--nodes")) {
            seen = &have_nodes;
            valid = parse_ull(val, &nodes) && nodes >= 1024 && nodes <= (1ull << 27);
        } else {
            fprintf(stderr, "bfs: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "bfs: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "bfs: invalid value for %s: '%s' (see: run_suite.sh --help bfs)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "bfs: --duration is required\n"); return 1; }
    if (check) return 0;                                // contract: --check never touches the GPU
    return run(duration, (int)nodes);
}
#endif  // BFS_NO_MAIN
