// ---- benchmark metadata ----
// benchmark=cfd
// level=3
// component=GPU/Memory/Bandwidth
// description=Finite volume solver for the 3D Euler equations on an unstructured tetrahedral mesh (Berkeley dwarf Unstructured Grids, application cfd of OpenDwarfs, ported there from Rodinia): neighbours through an index list, flux computation per face, 3-stage Runge-Kutta
// tags=cfd;dwarf;unstructured-grid;indirect;memory-bound;experimental
// version=0.1.0
// precisions=fp32,fp64
// extra_build_flags=
//
// # param.<name>=<default>|<valid values>|<effect>
// param.duration=required|> 0 (seconds)|Length of the timed loop
// param.cubes=110|24 ... 160|Mesh: cubes^3 cubes of 6 tetrahedra each, minus obstacles on a lattice; default 110: 7.9 M cells, ~1 GB in fp32, above the 256 MiB Infinity Cache
// param.order=ordered|ordered, random|Numbering of the cells: ordered = as generated (cube by cube, neighbours mostly close in memory), random = randomly renumbered (fixed seed; neighbours anywhere)
// param.precision=fp32|see precisions|Data type (Rodinia: fp32 and fp64 versions)
//
// # Expectations (profile mode)
// expect_counters=
// ---- end metadata ----
//
// cfd: the Unstructured Grids application of OpenDwarfs (Feng et al. 2012; OpenDwarfs
// 2025, Ropero et al.), ported there from Rodinia (Che et al. 2009): the finite volume
// solver for the three-dimensional Euler equations of compressible flow by Corrigan et
// al. (AIAA 2009-4001). The suite follows the original, Rodinia (CUDA version
// euler3d.cu). Written from scratch after the algorithm; no code taken over.
//
// State per cell: density, momentum (x, y, z), energy density, stored as in Rodinia as
// structure of arrays, value v of cell i at [i + v * nel]. Per cell 4 faces: the index
// of the neighbour cell (or -1 = wall of the obstacle, -2 = far field) and the face
// normal (pointing into the cell, length = face area). One iteration (as in Rodinia):
//   copy             old state = state (device-to-device copy, as Rodinia)
//   step_factor      per cell 0.5 / (sqrt(volume) (|v| + c))
//   3 x (Runge-Kutta stages j = 0, 1, 2)
//     flux           per cell: own flux contribution; per face the neighbour's state
//                    (indirect load), artificial viscosity and the mean of both flux
//                    contributions times the normal; wall: pressure times normal;
//                    far field: free-stream values instead of the neighbour
//     time_step      state = old state + step_factor / (3 + 1 - j) * flux
// One thread per cell, 192 threads per block (Rodinia CUDA). Constants as in Rodinia:
// gamma 1.4, Mach 1.2, angle of attack 0, smoothing coefficient 0.2, free stream
// density 1.4 and pressure 1. Differences to Rodinia: bounds check instead of padding the
// cell count to a multiple of the block size; the free-stream values are a kernel
// argument (Rodinia: __constant__ memory).
//
// Mesh (Rodinia reads a mesh file, e.g. fvcorr.domn.097K around a wing; the suite
// generates its inputs itself): a box of cubes^3 cubes of edge 1/4, each cube split
// into 6 tetrahedra along its main diagonal (Freudenthal/Kuhn subdivision, conforming
// between cubes); obstacles of 3^3 cubes on a lattice of spacing 12 cubes (faces to them:
// wall, -1), so that the flow is disturbed everywhere; faces on the outside of the box:
// far field (-2). Numbering ordered or random (--order).
// Window: the state starts uniform at the free stream as in Rodinia. On this mesh the
// scheme becomes unstable after about 450-700 iterations (inf/NaN; Rodinia's own CPU
// code on the same mesh as well, tools/cfd_compare.cpp), so the benchmark repeats a fixed
// window of the flow: setup runs CFD_WINDOW (100) iterations from the uniform start
// (about 70 % of the cells then differ from the free stream) and saves the state; the
// timed loop restores this state every CFD_WINDOW iterations (one device copy per 100
// iterations, not counted). Every run thus computes iterations 100-200 of the flow.
//
// Validation against the Rodinia original: tools/cfd_compare.cpp writes the mesh in
// Rodinia's file format, reads it with Rodinia's code and runs Rodinia's CPU functions
// and these kernels on the same state (docs/benchmarks.md#cfd).
// Source: from scratch by Claude (Opus 5.5).
// Interface: docs/benchmark_contract.md, guide: docs/adding_a_benchmark.md

#include "common/bench.h"
#include <vector>

static const int CFD_NV = 5;             // variables per cell
static const int CFD_NF = 4;             // faces per cell
static const int CFD_STAGES = 3;         // Runge-Kutta stages
static const int CFD_THREADS = 192;      // threads per block (Rodinia CUDA)
static const double CFD_GAMMA_ = 1.4;
static const double CFD_MACH = 1.2;
static const double CFD_SMOOTH = 0.2;
static const double CFD_EDGE = 0.25;     // edge length of a cube
static const int CFD_WINDOW = 100;       // setup iterations = iterations per window (see above)
static const int STEPS_PER_CHECK = 4;

// free-stream values and flux contributions (Rodinia: ff_variable, ff_flux_contribution_*)
template <typename T>
struct FarField {
    T var[CFD_NV];
    T fmx[3], fmy[3], fmz[3], fde[3];
};

// ---------------------------------------------------------------------------
// Device helpers: the formulas of the solver
// ---------------------------------------------------------------------------

// square root for T (device and host) and long double (host reference)
template <typename T>
__host__ __device__ inline T xsqrt(T x) { return sqrt(x); }
template <>
inline long double xsqrt<long double>(long double x) { return sqrtl(x); }

template <typename T>
struct CellState {
    T rho, mx, my, mz, e;       // conserved variables
    T vx, vy, vz, s2, p, c;     // velocity, speed squared, pressure, speed of sound
    T fmx[3], fmy[3], fmz[3], fde[3];   // flux contributions (momentum x/y/z, energy)
};

template <typename T>
__host__ __device__ inline void derive(CellState<T>& s) {
    const T g = (T)CFD_GAMMA_;
    s.vx = s.mx / s.rho; s.vy = s.my / s.rho; s.vz = s.mz / s.rho;
    s.s2 = s.vx * s.vx + s.vy * s.vy + s.vz * s.vz;
    s.p = (g - (T)1) * (s.e - (T)0.5 * s.rho * s.s2);
    s.c = xsqrt(g * s.p / s.rho);
}

template <typename T>
__host__ __device__ inline void contributions(CellState<T>& s) {
    s.fmx[0] = s.vx * s.mx + s.p; s.fmx[1] = s.vx * s.my; s.fmx[2] = s.vx * s.mz;
    s.fmy[0] = s.fmx[1]; s.fmy[1] = s.vy * s.my + s.p; s.fmy[2] = s.vy * s.mz;
    s.fmz[0] = s.fmx[2]; s.fmz[1] = s.fmy[2]; s.fmz[2] = s.vz * s.mz + s.p;
    const T ep = s.e + s.p;
    s.fde[0] = s.vx * ep; s.fde[1] = s.vy * ep; s.fde[2] = s.vz * ep;
}

template <typename T>
__host__ __device__ inline CellState<T> load_state(const T* __restrict__ var, int i, int nel) {
    CellState<T> s;
    s.rho = var[i]; s.mx = var[i + nel]; s.my = var[i + 2 * nel]; s.mz = var[i + 3 * nel]; s.e = var[i + 4 * nel];
    derive(s);
    contributions(s);
    return s;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

template <typename T>
__global__ void cfd_step_factor_kernel(int nel, const T* __restrict__ var, const T* __restrict__ vol,
                                       T* __restrict__ step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nel) return;
    CellState<T> s;
    s.rho = var[i]; s.mx = var[i + nel]; s.my = var[i + 2 * nel]; s.mz = var[i + 3 * nel]; s.e = var[i + 4 * nel];
    derive(s);
    step[i] = (T)0.5 / (sqrt(vol[i]) * (sqrt(s.s2) + s.c));
}

template <typename T>
__global__ void cfd_flux_kernel(int nel, const int* __restrict__ nb, const T* __restrict__ nrm,
                                const T* __restrict__ var, T* __restrict__ flux, FarField<T> ff) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nel) return;
    const CellState<T> a = load_state(var, i, nel);
    const T speed_a = sqrt(a.s2);
    T f_rho = 0, f_mx = 0, f_my = 0, f_mz = 0, f_e = 0;
    for (int j = 0; j < CFD_NF; ++j) {
        const int n = nb[i + j * nel];
        const T nx = nrm[i + (j + 0 * CFD_NF) * nel];
        const T ny = nrm[i + (j + 1 * CFD_NF) * nel];
        const T nz = nrm[i + (j + 2 * CFD_NF) * nel];
        const T nlen = sqrt(nx * nx + ny * ny + nz * nz);
        if (n >= 0) {                                         // neighbour cell
            const CellState<T> b = load_state(var, n, nel);
            // artificial viscosity
            T fac = -nlen * (T)CFD_SMOOTH * (T)0.5 * (speed_a + sqrt(b.s2) + a.c + b.c);
            f_rho += fac * (a.rho - b.rho);
            f_e += fac * (a.e - b.e);
            f_mx += fac * (a.mx - b.mx);
            f_my += fac * (a.my - b.my);
            f_mz += fac * (a.mz - b.mz);
            // mean of the flux contributions times the normal, per direction d
            const T nd[3] = {nx, ny, nz};
            const T ma[3] = {a.mx, a.my, a.mz}, mb[3] = {b.mx, b.my, b.mz};
            for (int d = 0; d < 3; ++d) {
                fac = (T)0.5 * nd[d];
                f_rho += fac * (mb[d] + ma[d]);
                f_e += fac * (b.fde[d] + a.fde[d]);
                f_mx += fac * (b.fmx[d] + a.fmx[d]);
                f_my += fac * (b.fmy[d] + a.fmy[d]);
                f_mz += fac * (b.fmz[d] + a.fmz[d]);
            }
        } else if (n == -1) {                                 // wall: pressure only
            f_mx += nx * a.p;
            f_my += ny * a.p;
            f_mz += nz * a.p;
        } else if (n == -2) {                                 // far field: free stream as neighbour
            const T nd[3] = {nx, ny, nz};
            const T ma[3] = {a.mx, a.my, a.mz};
            for (int d = 0; d < 3; ++d) {
                const T fac = (T)0.5 * nd[d];
                f_rho += fac * (ff.var[1 + d] + ma[d]);
                f_e += fac * (ff.fde[d] + a.fde[d]);
                f_mx += fac * (ff.fmx[d] + a.fmx[d]);
                f_my += fac * (ff.fmy[d] + a.fmy[d]);
                f_mz += fac * (ff.fmz[d] + a.fmz[d]);
            }
        }
    }
    flux[i] = f_rho; flux[i + nel] = f_mx; flux[i + 2 * nel] = f_my; flux[i + 3 * nel] = f_mz; flux[i + 4 * nel] = f_e;
}

template <typename T>
__global__ void cfd_time_step_kernel(int j, int nel, const T* __restrict__ old_var, T* __restrict__ var,
                                     const T* __restrict__ step, const T* __restrict__ flux) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nel) return;
    const T fac = step[i] / (T)(CFD_STAGES + 1 - j);
    for (int v = 0; v < CFD_NV; ++v) var[i + v * nel] = old_var[i + v * nel] + fac * flux[i + v * nel];
}

// ---------------------------------------------------------------------------
// Mesh generation (setup)
// ---------------------------------------------------------------------------

struct MeshHost {
    int cubes = 0, nel = 0;
    std::vector<double> vol;      // [nel]
    std::vector<int> nb;          // [i + j * nel]
    std::vector<double> nrm;      // [i + (j + k * 4) * nel]
};

// the 6 orders of the axes; tetrahedron p of a cube with corner o: o, o + e_a,
// o + e_a + e_b, o + (1,1,1) for (a, b, c) = PERM[p]
static const int PERM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
static inline int perm_index(int a, int b, int c) {
    for (int p = 0; p < 6; ++p) if (PERM[p][0] == a && PERM[p][1] == b && PERM[p][2] == c) return p;
    return -1;
}

static MeshHost make_mesh(int n, bool random_order) {
    MeshHost m;
    m.cubes = n;
    // obstacles: blocks of 3^3 cubes on a lattice of spacing 12 cubes, at least 6 cubes
    // from the outside of the box
    auto in_obst = [&](int c) { const int r = c % 12; return c >= 6 && c < n - 6 && r >= 5 && r < 8; };
    auto solid = [&](int x, int y, int z) { return in_obst(x) && in_obst(y) && in_obst(z); };
    auto inside = [&](int x, int y, int z) { return x >= 0 && y >= 0 && z >= 0 && x < n && y < n && z < n; };
    const size_t ncubes = (size_t)n * n * n;
    std::vector<int> id(ncubes * 6, -1);
    int cnt = 0;
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                if (!solid(x, y, z))
                    for (int p = 0; p < 6; ++p) id[(((size_t)z * n + y) * n + x) * 6 + p] = cnt++;
    m.nel = cnt;
    if (random_order) {                                                // Fisher-Yates, fixed seed
        std::vector<int> perm(cnt);
        for (int k = 0; k < cnt; ++k) perm[k] = k;
        for (int k = cnt - 1; k > 0; --k) {
            const int r = (int)(value_hash(0xCFD00000ull + (unsigned long long)k) % (unsigned long long)(k + 1));
            std::swap(perm[k], perm[r]);
        }
        for (int& v : id) if (v >= 0) v = perm[v];
    }
    const int nel = m.nel;
    m.vol.assign(nel, CFD_EDGE * CFD_EDGE * CFD_EDGE / 6.0);           // every tetrahedron: 1/6 cube
    m.nb.assign((size_t)CFD_NF * nel, 0);
    m.nrm.assign((size_t)3 * CFD_NF * nel, 0.0);
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                if (solid(x, y, z)) continue;
                const int o[3] = {x, y, z};
                for (int p = 0; p < 6; ++p) {
                    const int a = PERM[p][0], b = PERM[p][1], c = PERM[p][2];
                    const int i = id[(((size_t)z * n + y) * n + x) * 6 + p];
                    double V[4][3];
                    for (int d = 0; d < 3; ++d) {
                        V[0][d] = o[d];
                        V[1][d] = o[d] + (d == a);
                        V[2][d] = o[d] + (d == a) + (d == b);
                        V[3][d] = o[d] + 1;
                    }
                    for (int k = 0; k < 4; ++k) {
                        // neighbour across the face opposite vertex k
                        int q[3] = {x, y, z}, pn;
                        if (k == 3)      { q[c] -= 1; pn = perm_index(c, a, b); }
                        else if (k == 0) { q[a] += 1; pn = perm_index(b, c, a); }
                        else if (k == 1) { pn = perm_index(b, a, c); }
                        else             { pn = perm_index(a, c, b); }
                        int nbv;
                        if (!inside(q[0], q[1], q[2])) nbv = -2;
                        else if (solid(q[0], q[1], q[2])) nbv = -1;
                        else nbv = id[(((size_t)q[2] * n + q[1]) * n + q[0]) * 6 + pn];
                        m.nb[i + (size_t)k * nel] = nbv;
                        // face normal pointing into the cell, length = face area
                        const double* A = V[(k + 1) % 4]; const double* B = V[(k + 2) % 4]; const double* C = V[(k + 3) % 4];
                        const double u[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
                        const double v[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
                        double nn[3] = {0.5 * (u[1] * v[2] - u[2] * v[1]), 0.5 * (u[2] * v[0] - u[0] * v[2]),
                                        0.5 * (u[0] * v[1] - u[1] * v[0])};
                        const double t = nn[0] * (V[k][0] - A[0]) + nn[1] * (V[k][1] - A[1]) + nn[2] * (V[k][2] - A[2]);
                        const double sgn = t < 0 ? -1.0 : 1.0;
                        for (int d = 0; d < 3; ++d) m.nrm[i + (size_t)(k + d * CFD_NF) * nel] = sgn * nn[d] * CFD_EDGE * CFD_EDGE;
                    }
                }
            }
    return m;
}

// free stream (Rodinia: far field conditions, angle of attack 0)
template <typename T>
static FarField<T> make_far_field() {
    FarField<T> f;
    const T rho = (T)1.4, p = (T)1;
    const T c = xsqrt((T)CFD_GAMMA_ * p / rho);
    const T speed = (T)CFD_MACH * c;
    f.var[0] = rho; f.var[1] = rho * speed; f.var[2] = 0; f.var[3] = 0;
    f.var[4] = rho * ((T)0.5 * (speed * speed)) + p / ((T)CFD_GAMMA_ - (T)1);
    CellState<T> s;
    s.rho = f.var[0]; s.mx = f.var[1]; s.my = f.var[2]; s.mz = f.var[3]; s.e = f.var[4];
    derive(s);
    s.p = p;                                               // Rodinia uses ff_pressure here
    contributions(s);
    for (int d = 0; d < 3; ++d) { f.fmx[d] = s.fmx[d]; f.fmy[d] = s.fmy[d]; f.fmz[d] = s.fmz[d]; f.fde[d] = s.fde[d]; }
    return f;
}

// ---------------------------------------------------------------------------
// Device state and one iteration
// ---------------------------------------------------------------------------

template <typename T>
struct CfdDevice {
    int nel = 0;
    int* nb = nullptr;
    T *nrm = nullptr, *vol = nullptr, *var = nullptr, *old = nullptr, *flux = nullptr, *step = nullptr;
    FarField<T> ff;
};

template <typename T>
static CfdDevice<T> to_device(const MeshHost& m) {
    CfdDevice<T> d;
    d.nel = m.nel;
    const size_t nel = m.nel;
    d.ff = make_far_field<T>();
    std::vector<T> nrm(m.nrm.size()), vol(nel), var(CFD_NV * nel);
    for (size_t k = 0; k < nrm.size(); ++k) nrm[k] = (T)m.nrm[k];
    for (size_t k = 0; k < nel; ++k) vol[k] = (T)m.vol[k];
    for (int v = 0; v < CFD_NV; ++v) for (size_t k = 0; k < nel; ++k) var[k + v * nel] = d.ff.var[v];   // uniform start
    HIP_CHECK(hipMalloc(&d.nb, m.nb.size() * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.nrm, nrm.size() * sizeof(T)));
    HIP_CHECK(hipMalloc(&d.vol, nel * sizeof(T)));
    HIP_CHECK(hipMalloc(&d.var, CFD_NV * nel * sizeof(T)));
    HIP_CHECK(hipMalloc(&d.old, CFD_NV * nel * sizeof(T)));
    HIP_CHECK(hipMalloc(&d.flux, CFD_NV * nel * sizeof(T)));
    HIP_CHECK(hipMalloc(&d.step, nel * sizeof(T)));
    HIP_CHECK(hipMemcpy(d.nb, m.nb.data(), m.nb.size() * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.nrm, nrm.data(), nrm.size() * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.vol, vol.data(), nel * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.var, var.data(), CFD_NV * nel * sizeof(T), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d.flux, 0, CFD_NV * nel * sizeof(T)));
    return d;
}

template <typename T>
static void free_device(CfdDevice<T>& d) {
    HIP_CHECK(hipFree(d.nb)); HIP_CHECK(hipFree(d.nrm)); HIP_CHECK(hipFree(d.vol)); HIP_CHECK(hipFree(d.var));
    HIP_CHECK(hipFree(d.old)); HIP_CHECK(hipFree(d.flux)); HIP_CHECK(hipFree(d.step));
}

template <typename T>
static void launch_flux(const CfdDevice<T>& d) {
    const dim3 g((d.nel + CFD_THREADS - 1) / CFD_THREADS);
    hipLaunchKernelGGL(cfd_flux_kernel<T>, g, dim3(CFD_THREADS), 0, 0, d.nel, d.nb, d.nrm, d.var, d.flux, d.ff);
}

template <typename T>
static void iteration(const CfdDevice<T>& d) {
    const dim3 g((d.nel + CFD_THREADS - 1) / CFD_THREADS);
    HIP_CHECK(hipMemcpyAsync(d.old, d.var, (size_t)CFD_NV * d.nel * sizeof(T), hipMemcpyDeviceToDevice, 0));
    hipLaunchKernelGGL(cfd_step_factor_kernel<T>, g, dim3(CFD_THREADS), 0, 0, d.nel, d.var, d.vol, d.step);
    for (int j = 0; j < CFD_STAGES; ++j) {
        launch_flux(d);
        hipLaunchKernelGGL(cfd_time_step_kernel<T>, g, dim3(CFD_THREADS), 0, 0, j, d.nel, d.old, d.var, d.step, d.flux);
    }
}

// ---------------------------------------------------------------------------
// Host reference of the flux (long double) with the sum of |terms| per result
// ---------------------------------------------------------------------------

typedef long double LD;

template <typename T>
static void flux_ref(int i, int nel, const int* nb, const T* nrm, const T* var, const FarField<T>& ff,
                     LD ref[CFD_NV], LD abs_sum[CFD_NV], int* n_terms) {
    CellState<LD> a;
    a.rho = var[i]; a.mx = var[i + nel]; a.my = var[i + 2 * nel]; a.mz = var[i + 3 * nel]; a.e = var[i + 4 * nel];
    derive(a); contributions(a);
    const LD speed_a = sqrtl(a.s2);
    for (int v = 0; v < CFD_NV; ++v) { ref[v] = 0; abs_sum[v] = 0; }
    int nt = 0;
    auto add = [&](int v, LD t) { ref[v] += t; abs_sum[v] += fabsl(t); };
    for (int j = 0; j < CFD_NF; ++j) {
        const int n = nb[i + j * nel];
        const LD nd[3] = {(LD)nrm[i + (j + 0 * CFD_NF) * nel], (LD)nrm[i + (j + 1 * CFD_NF) * nel], (LD)nrm[i + (j + 2 * CFD_NF) * nel]};
        const LD nlen = sqrtl(nd[0] * nd[0] + nd[1] * nd[1] + nd[2] * nd[2]);
        const LD ma[3] = {a.mx, a.my, a.mz};
        if (n >= 0) {
            CellState<LD> b;
            b.rho = var[n]; b.mx = var[n + nel]; b.my = var[n + 2 * nel]; b.mz = var[n + 3 * nel]; b.e = var[n + 4 * nel];
            derive(b); contributions(b);
            const LD fac = -nlen * (LD)(T)CFD_SMOOTH * 0.5L * (speed_a + sqrtl(b.s2) + a.c + b.c);
            add(0, fac * (a.rho - b.rho)); add(4, fac * (a.e - b.e));
            add(1, fac * (a.mx - b.mx)); add(2, fac * (a.my - b.my)); add(3, fac * (a.mz - b.mz));
            const LD mb[3] = {b.mx, b.my, b.mz};
            for (int d = 0; d < 3; ++d) {
                const LD f = 0.5L * nd[d];
                add(0, f * (mb[d] + ma[d])); add(4, f * (b.fde[d] + a.fde[d]));
                add(1, f * (b.fmx[d] + a.fmx[d])); add(2, f * (b.fmy[d] + a.fmy[d])); add(3, f * (b.fmz[d] + a.fmz[d]));
            }
            nt += 4;
        } else if (n == -1) {
            add(1, nd[0] * a.p); add(2, nd[1] * a.p); add(3, nd[2] * a.p);
            nt += 1;
        } else if (n == -2) {
            for (int d = 0; d < 3; ++d) {
                const LD f = 0.5L * nd[d];
                add(0, f * ((LD)ff.var[1 + d] + ma[d])); add(4, f * ((LD)ff.fde[d] + a.fde[d]));
                add(1, f * ((LD)ff.fmx[d] + a.fmx[d])); add(2, f * ((LD)ff.fmy[d] + a.fmy[d])); add(3, f * ((LD)ff.fmz[d] + a.fmz[d]));
            }
            nt += 3;
        }
    }
    *n_terms = nt;
}

// Tolerance of one flux result (fixed before the comparison): the result is a sum of
// n_terms terms; recursive summation adds at most gamma_n * sum|terms| (Higham,
// Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 4.2). Each term is
// computed from the state with about 20 rounded operations (velocity, pressure, speed
// of sound with a square root, flux contribution, products); the pressure
// p = 0.4 (E - rho |v|^2 / 2) loses about a factor 1.4 to cancellation at Mach 1.2.
// 32 u per term covers this (an estimate per term, not a derived bound).
static inline double cfd_tolerance(int n_terms, double abs_sum, double u) {
    const double nu = (double)n_terms * u;
    return (nu / (1.0 - nu) + 32.0 * u) * abs_sum;
}

// FLOP per cell and iteration, counted per operation in the kernels (division and
// square root counted as 1): own cell in flux 29; per face: normal length 6, plus
// neighbour 98 (state 28, viscosity 22, three directions 48), wall 6, far field 48;
// step factor 20; time step 11 per stage.
static double flop_per_iteration(const MeshHost& m) {
    double f = 0;
    for (int i = 0; i < m.nel; ++i) {
        double fl = 29;
        for (int j = 0; j < CFD_NF; ++j) {
            const int n = m.nb[i + (size_t)j * m.nel];
            fl += 6 + (n >= 0 ? 98 : n == -1 ? 6 : 48);
        }
        f += 20 + CFD_STAGES * (fl + 11);
    }
    return f;
}

#ifndef CFD_NO_MAIN
// ---------------------------------------------------------------------------
// Host: setup, timed loop, verification, output
// ---------------------------------------------------------------------------

template <typename T>
static int run(double duration, int cubes, bool random_order, const char* precision) {
    const MeshHost m = make_mesh(cubes, random_order);
    const size_t nel = m.nel;
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));                     // contract: always device 0
    char pci[32];
    pci_bus_id(prop, pci, sizeof pci);
    const double bytes_iter = (double)nel * (131.0 * sizeof(T) + 12.0 * sizeof(int));
    fprintf(stderr, "cfd: device %s (%s), %d^3 cubes, %zu cells, order=%s, precision=%s, %.1f MiB of data\n",
            prop.name, pci, cubes, nel, random_order ? "random" : "ordered", precision,
            (double)nel * ((3 * CFD_NV + 2 + 3 * CFD_NF) * sizeof(T) + CFD_NF * sizeof(int)) / 1048576.0);

    // ---- setup (not part of the ROI): mesh, uniform start, iterations until the
    // disturbance of the obstacle has spread ----
    CfdDevice<T> d = to_device<T>(m);
    for (int k = 0; k < CFD_WINDOW; ++k) iteration<T>(d);
    T* snap = nullptr;                                               // start of the window
    HIP_CHECK(hipMalloc(&snap, (size_t)CFD_NV * nel * sizeof(T)));
    HIP_CHECK(hipMemcpy(snap, d.var, (size_t)CFD_NV * nel * sizeof(T), hipMemcpyDeviceToDevice));
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    // ---- timed loop = ROI: iterations until duration is reached (contract) ----
    long iters = 0;
    const unix_clock::time_point u0 = unix_clock::now();
    const mono_clock::time_point t0 = mono_clock::now();
    mono_clock::time_point t1;
    double elapsed;
    do {
        for (int s = 0; s < STEPS_PER_CHECK; ++s) iteration<T>(d);
        iters += STEPS_PER_CHECK;
        if (iters % CFD_WINDOW == 0)                                 // back to the start of the window
            HIP_CHECK(hipMemcpyAsync(d.var, snap, (size_t)CFD_NV * nel * sizeof(T), hipMemcpyDeviceToDevice, 0));
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        t1 = mono_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
    } while (elapsed < duration);
    const unix_clock::time_point u1 = unix_clock::now();

    // ---- verification (after the ROI): one flux evaluation of the final state,
    // 64 cells spread over the mesh plus 16 at the wall and 16 at the far field,
    // against the host reference in long double ----
    std::vector<T> var(CFD_NV * nel), flux(CFD_NV * nel), nrm(m.nrm.size());
    for (size_t k = 0; k < nrm.size(); ++k) nrm[k] = (T)m.nrm[k];
    launch_flux<T>(d);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(var.data(), d.var, CFD_NV * nel * sizeof(T), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(flux.data(), d.flux, CFD_NV * nel * sizeof(T), hipMemcpyDeviceToHost));
    std::vector<int> cells;
    for (int s = 0; s < 64; ++s) cells.push_back((int)((long long)s * (nel - 1) / 63));
    int nw = 0, nf = 0;
    for (size_t i = 0; i < nel && (nw < 16 || nf < 16); ++i)
        for (int j = 0; j < CFD_NF; ++j) {
            const int n = m.nb[i + (size_t)j * nel];
            if (n == -1 && nw < 16) { cells.push_back((int)i); ++nw; break; }
            if (n == -2 && nf < 16 && (i % 97) == 0) { cells.push_back((int)i); ++nf; break; }
        }
    const double u = sizeof(T) == 8 ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    bool ok = true, finite = true;
    double worst = 0;                                  // largest |difference| / tolerance
    for (size_t k = 0; k < var.size(); ++k) finite = finite && std::isfinite((double)var[k]);
    if (!finite) { fprintf(stderr, "cfd: state contains inf or NaN\n"); ok = false; }
    for (size_t s = 0; s < cells.size() && ok; ++s) {
        const int i = cells[s];
        LD ref[CFD_NV], as[CFD_NV];
        int nt;
        flux_ref<T>(i, (int)nel, m.nb.data(), nrm.data(), var.data(), d.ff, ref, as, &nt);
        for (int v = 0; v < CFD_NV && ok; ++v) {
            const double tol = cfd_tolerance(nt, (double)as[v], u);
            const double diff = std::fabs((double)flux[i + v * nel] - (double)ref[v]);
            if (tol > 0) worst = std::max(worst, diff / tol);
            if (!(diff <= tol)) {
                fprintf(stderr, "cfd: verification failed at cell %d variable %d: %.10g vs. %.10g (tolerance %.3g)\n",
                        i, v, (double)flux[i + v * nel], (double)ref[v], tol);
                ok = false;
            }
        }
    }

    // ---- results: a_ = from formulas, d_ = a_ / runtime; GB = 10^9 byte ----
    // Bytes the algorithm needs per cell and iteration (every array element once, the
    // neighbours' states not counted: ideal reuse): copy 10, step factor 7, per stage
    // flux 22 + 4 indices and time step 16 -> 131 values and 12 indices.
    const double a_gflop = (double)iters * flop_per_iteration(m) / 1e9;
    const double a_gbyte = (double)iters * bytes_iter / 1e9;
    const double a_intensity = a_gflop / a_gbyte;
    fprintf(stderr, "cfd: %ld iterations  %.3f s  %.1f GFLOP/s  %.1f GB/s  %.3f ms per iteration  verify %s (worst %.3g of tolerance)\n",
            iters, elapsed, a_gflop / elapsed, a_gbyte / elapsed, 1e3 * elapsed / iters, ok ? "ok" : "FAILED", worst);

    // contract: exactly one flat JSON line on stdout with the required fields
    printf("{\"runtime_s\": %.9f, \"iterations\": %ld, "
           "\"roi_start_unix\": %.6f, \"roi_end_unix\": %.6f, "
           "\"roi_start_mono_ns\": %lld, \"roi_end_mono_ns\": %lld, "
           "\"e_pci_bus_id\": \"%s\", "
           "\"a_gflop\": %.9g, \"a_gbyte\": %.9g, \"a_intensity\": %.9g, "
           "\"d_gflop_per_s\": %.9g, \"d_gbyte_per_s\": %.9g, "
           "\"verify_ok\": %s, "
           "\"precision\": \"%s\", \"op_type\": \"flop\", "
           "\"e_cubes\": %d, \"e_cells\": %zu, \"e_window\": %d, \"e_order\": \"%s\", \"e_verify_worst_of_tol\": %.6g, "
           "\"e_blocks\": %zu, \"e_threads\": %d}\n",
           elapsed, iters, unix_s(u0), unix_s(u1), mono_ns(t0), mono_ns(t1), pci,
           a_gflop, a_gbyte, a_intensity, a_gflop / elapsed, a_gbyte / elapsed,
           ok ? "true" : "false", precision, cubes, nel, CFD_WINDOW, random_order ? "random" : "ordered", worst,
           (nel + CFD_THREADS - 1) / CFD_THREADS, CFD_THREADS);
    fflush(stdout);

    HIP_CHECK(hipFree(snap));
    free_device(d);
    return ok ? 0 : 3;                                  // contract: 3 = verification failed
}

// ---------------------------------------------------------------------------
// Arguments (contract section 4): --key value pairs, --check
// (tools/cfd_compare.cpp includes this file with CFD_NO_MAIN to reuse the kernels)
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    double duration = 0;
    unsigned long long cubes = 110;
    const char* precision = "fp32";
    const char* order = "ordered";
    bool check = false, have_duration = false, have_cubes = false, have_prec = false, have_order = false;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        if (!strcmp(key, "--check")) { check = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "cfd: option %s requires a value\n", key); return 1; }
        const char* val = argv[++i];
        bool* seen;
        bool valid;
        if (!strcmp(key, "--duration")) {
            seen = &have_duration;
            valid = parse_double(val, &duration) && duration > 0;
        } else if (!strcmp(key, "--cubes")) {
            seen = &have_cubes;
            valid = parse_ull(val, &cubes) && cubes >= 24 && cubes <= 160;
        } else if (!strcmp(key, "--order")) {
            seen = &have_order;
            order = val;
            valid = !strcmp(val, "ordered") || !strcmp(val, "random");
        } else if (!strcmp(key, "--precision")) {
            seen = &have_prec;
            precision = val;
            valid = !strcmp(val, "fp32") || !strcmp(val, "fp64");
        } else {
            fprintf(stderr, "cfd: unknown option %s\n", key);
            return 1;
        }
        if (*seen) { fprintf(stderr, "cfd: %s given twice\n", key); return 1; }
        *seen = true;
        if (!valid) {
            fprintf(stderr, "cfd: invalid value for %s: '%s' (see: run_suite.sh --help cfd)\n", key, val);
            return 1;
        }
    }
    if (!have_duration) { fprintf(stderr, "cfd: --duration is required\n"); return 1; }
    if (check) return 0;                                // contract: --check never touches the GPU

    const bool rnd = !strcmp(order, "random");
    if (!strcmp(precision, "fp64")) return run<double>(duration, (int)cubes, rnd, "fp64");
    return run<float>(duration, (int)cubes, rnd, "fp32");
}
#endif  // CFD_NO_MAIN
