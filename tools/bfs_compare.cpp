// bfs_compare - validation of src/bfs.cpp against the Rodinia original
//
// Runs the suite's BFS kernels (src/bfs.cpp) and Rodinia's OpenMP traversal on the same
// graph and compares the cost (distance from the source) of every node. The costs are
// integers: the comparison is exact, no tolerance.
//
// Graph: either a file in the Rodinia/OpenDwarfs graph format (as written by
// graphgen: number of nodes; per node "starting no_of_edges"; source; number of edge
// entries; per entry "target weight"), or the suite's own generator with <nodes>.
//
// Rodinia code below: the traversal loop of openmp/bfs/bfs.cpp (BFSGraph), code lines
// unchanged; Copyright (c) 2008-2011 University of Virginia, BSD-style licence of the
// Rodinia suite (notice kept). Source: Rodinia 3.1, openmp/bfs (mirror
// github.com/yuhc/gpu-rodinia, commit 9c10d3e).
//
// Build (from the suite directory; -fopenmp optional):
//   hipcc -O3 -std=c++17 --offload-arch=gfx942 -fopenmp tools/bfs_compare.cpp -o build/bfs_compare
// Use:
//   build/bfs_compare --file <graph.txt>      graph from Rodinia/OpenDwarfs graphgen
//   build/bfs_compare --nodes <n>             graph from the suite's generator
// Full procedure: docs/benchmarks.md#bfs (validation against Rodinia)

#define BFS_NO_MAIN
#include "../src/bfs.cpp"
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#define OPEN
#endif

// Rodinia/OpenDwarfs graph file
static bool read_rodinia_graph(const char* path, GraphHost& g) {
    FILE* f = fopen(path, "r");
    if (!f) { perror(path); return false; }
    int n, m, s;
    bool ok = fscanf(f, "%d", &n) == 1 && n > 0;
    if (ok) {
        g.n = n;
        g.nodes.resize(n);
        for (int i = 0; ok && i < n; ++i) ok = fscanf(f, "%d %d", &g.nodes[i].starting, &g.nodes[i].no_of_edges) == 2;
        ok = ok && fscanf(f, "%d", &s) == 1 && fscanf(f, "%d", &m) == 1 && m >= 0;
        if (ok) {
            g.source = s;
            g.edges.resize(m);
            int w;
            for (int i = 0; ok && i < m; ++i) ok = fscanf(f, "%d %d", &g.edges[i], &w) == 2;
        }
    }
    fclose(f);
    if (!ok) fprintf(stderr, "bfs_compare: %s is not a Rodinia graph file\n", path);
    return ok;
}

// ---- Rodinia openmp/bfs (see the licence note above) ----
struct Node
{
	int starting;
	int no_of_edges;
};

static void rodinia_traversal(int no_of_nodes, Node* h_graph_nodes, int* h_graph_edges, bool* h_graph_mask,
                              bool* h_updating_graph_mask, bool* h_graph_visited, int* h_cost)
{
	int k=0;
	bool stop;
	do
        {
            //if no thread changes this value then the loop stops
            stop=false;

#ifdef OPEN
            //omp_set_num_threads(num_omp_threads);
    #ifdef OMP_OFFLOAD
    #pragma omp target
    #endif
    #pragma omp parallel for 
#endif 
            for(int tid = 0; tid < no_of_nodes; tid++ )
            {
                if (h_graph_mask[tid] == true){ 
                    h_graph_mask[tid]=false;
                    for(int i=h_graph_nodes[tid].starting; i<(h_graph_nodes[tid].no_of_edges + h_graph_nodes[tid].starting); i++)
                    {
                        int id = h_graph_edges[i];
                        if(!h_graph_visited[id])
                        {
                            h_cost[id]=h_cost[tid]+1;
                            h_updating_graph_mask[id]=true;
                        }
                    }
                }
            }

#ifdef OPEN
    #ifdef OMP_OFFLOAD
    #pragma omp target map(stop)
    #endif
    #pragma omp parallel for
#endif
            for(int tid=0; tid< no_of_nodes ; tid++ )
            {
                if (h_updating_graph_mask[tid] == true){
                    h_graph_mask[tid]=true;
                    h_graph_visited[tid]=true;
                    stop=true;
                    h_updating_graph_mask[tid]=false;
                }
            }
            k++;
        }
	while(stop);
}
// ---- end of the Rodinia code ----

int main(int argc, char** argv) {
    GraphHost g;
    if (argc == 3 && !strcmp(argv[1], "--file")) {
        if (!read_rodinia_graph(argv[2], g)) return 1;
    } else if (argc == 3 && !strcmp(argv[1], "--nodes")) {
        const long n = atol(argv[2]);
        if (n < 1024 || n > (1l << 27)) { fprintf(stderr, "bfs_compare: --nodes 1024 ... 2^27\n"); return 1; }
        g = generate_graph((int)n);
    } else {
        fprintf(stderr, "usage: %s --file <graph.txt> | --nodes <n>\n", argv[0]);
        return 1;
    }
    const int n = g.n;

    // reference: Rodinia's traversal, initialised as in its BFSGraph
    std::vector<Node> nodes(n);
    for (int i = 0; i < n; ++i) { nodes[i].starting = g.nodes[i].starting; nodes[i].no_of_edges = g.nodes[i].no_of_edges; }
    std::vector<int> edges(g.edges);
    bool* mask = new bool[n]();
    bool* updating = new bool[n]();
    bool* visited = new bool[n]();
    std::vector<int> ref(n, -1);
    mask[g.source] = true;
    visited[g.source] = true;
    ref[g.source] = 0;
    rodinia_traversal(n, nodes.data(), edges.data(), mask, updating, visited, ref.data());
    delete[] mask; delete[] updating; delete[] visited;

    // suite kernels on the GPU, same graph and source
    GraphDevice d = to_device(g);
    const int levels = gpu_bfs(d);
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<int> gpu(n);
    HIP_CHECK(hipMemcpy(gpu.data(), d.cost, n * sizeof(int), hipMemcpyDeviceToHost));
    free_device(d);

    // exact comparison
    long equal = 0, reached = 0;
    int depth = 0, first_bad = -1;
    for (int v = 0; v < n; ++v) {
        if (gpu[v] == ref[v]) ++equal; else if (first_bad < 0) first_bad = v;
        if (ref[v] >= 0) { ++reached; depth = std::max(depth, ref[v]); }
    }
    printf("\ngraph             %d nodes, %zu edge entries, source %d\n", n, g.edges.size(), g.source);
    printf("reached           %ld nodes, depth %d, GPU levels %d\n", reached, depth, levels);
    printf("costs equal       %ld of %d\n", equal, n);
    if (first_bad >= 0) printf("first difference  node %d: %d (Rodinia) vs. %d (suite)\n", first_bad, ref[first_bad], gpu[first_bad]);
    printf("%s\n", equal == n ? "PASS" : "FAIL");
    return equal == n ? 0 : 1;
}
