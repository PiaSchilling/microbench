// bench.h - helpers shared by all benchmarks
//
// Error checking, clocks, argument parsing, device information, the options
// every benchmark accepts, and the setup kernels that fill input data for
// --values. The measured kernels stay in the benchmark files; the fill kernels
// here only run before the timed region.
// Interface of the benchmarks: docs/benchmark_contract.md

#pragma once

#include <hip/hip_runtime.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------

#define HIP_CHECK(call)                                                        \
    do {                                                                       \
        hipError_t e_ = (call);                                                \
        if (e_ != hipSuccess) {                                                \
            fprintf(stderr, "HIP error: %s (%s:%d)\n",                         \
                    hipGetErrorString(e_), __FILE__, __LINE__);                \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Clocks
// ---------------------------------------------------------------------------

using mono_clock = std::chrono::steady_clock;  // CLOCK_MONOTONIC on Linux
using unix_clock = std::chrono::system_clock;  // Unix time

static inline long long mono_ns(mono_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
static inline double unix_s(unix_clock::time_point t) {
    return std::chrono::duration<double>(t.time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Number parsing: the whole string must be a valid number
// ---------------------------------------------------------------------------

static inline bool parse_double(const char* s, double* out) {
    char* end;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || end == s || *end != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

static inline bool parse_ull(const char* s, unsigned long long* out) {
    char* end;
    errno = 0;
    if (*s == '-') return false;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end != '\0') return false;
    *out = v;
    return true;
}

static inline bool parse_long(const char* s, long* out) {
    char* end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end != '\0') return false;
    *out = v;
    return true;
}

// ---------------------------------------------------------------------------
// Device information
// ---------------------------------------------------------------------------

// PCI address of the device in the form dddd:bb:dd.0 (JSON field e_pci_bus_id)
static inline void pci_bus_id(const hipDeviceProp_t& prop, char* buf, size_t n) {
    snprintf(buf, n, "%04x:%02x:%02x.0",
             (unsigned)prop.pciDomainID, (unsigned)prop.pciBusID, (unsigned)prop.pciDeviceID);
}

// ---------------------------------------------------------------------------
// Common options
// ---------------------------------------------------------------------------
// Options that only change the launch configuration or the input data, not the
// kernel code. Every benchmark that supports one of them handles it here, so
// name, valid values and error messages are the same everywhere. Each benchmark
// documents the option in its own metadata (param.<name>), including what "auto"
// means for it.
//
//   --blocks auto|N   number of thread blocks; auto = the benchmark's own grid
//                     (fills the GPU), N = 1 ... 1048576
//   --block_size auto|N
//                     threads per block (1 ... 1024); auto = the benchmark's own
//                     (256). The total number of threads stays that of the Level 1
//                     grid: the block count is scaled (blocks = level1 blocks x 256 /
//                     N, rounded up), so only the grouping changes. Sizes that are
//                     not a multiple of 64 leave lanes of the last wavefront of each
//                     block idle. Only accepted by benchmarks that set
//                     CommonOptions::allow_block_size (kernels that use blockDim,
//                     not a fixed block size).
//   --values default|zero|const|random
//                     input data values (bit toggle rate of the data);
//                     default = the benchmark's own values (unchanged Level 1
//                     behaviour). Only accepted by benchmarks that set
//                     CommonOptions::allow_values before parsing, i.e. those
//                     whose input data come from memory filled before the
//                     timed region (not write, mfma, chase).

static const unsigned long long MAX_BLOCKS = 1ULL << 20;

enum ValueMode { VALUES_DEFAULT = 0, VALUES_ZERO, VALUES_CONST, VALUES_RANDOM };

static inline const char* value_mode_name(ValueMode m) {
    switch (m) {
        case VALUES_ZERO:   return "zero";
        case VALUES_CONST:  return "const";
        case VALUES_RANDOM: return "random";
        default:            return "default";
    }
}

struct CommonOptions {
    unsigned long long blocks = 0;   // 0 = auto
    bool have_blocks = false;
    unsigned block_size = 0;         // 0 = auto (the benchmark's own block size)
    bool have_block_size = false;
    bool allow_block_size = false;   // set by the benchmark if it supports --block_size
    bool allow_values = false;       // set by the benchmark if it supports --values
    ValueMode values = VALUES_DEFAULT;
    bool have_values = false;
};

// --blocks: "auto" (stored as 0) or a block count
static inline bool parse_blocks(const char* s, unsigned long long* out) {
    if (!strcmp(s, "auto")) { *out = 0; return true; }
    unsigned long long v;
    if (!parse_ull(s, &v) || v < 1 || v > MAX_BLOCKS) return false;
    *out = v;
    return true;
}

// Handles one common option of the argument loop.
// Returns 0 if key is not a common option, 1 if it was accepted and -1 on an
// error (message already printed, prefixed with the benchmark name).
static inline int common_option(const char* bench, const char* key, const char* val,
                                CommonOptions* o) {
    if (!strcmp(key, "--blocks")) {
        if (o->have_blocks) { fprintf(stderr, "%s: --blocks given twice\n", bench); return -1; }
        o->have_blocks = true;
        if (!parse_blocks(val, &o->blocks)) {
            fprintf(stderr, "%s: --blocks must be auto or an integer between 1 and %llu (got '%s')\n",
                    bench, MAX_BLOCKS, val);
            return -1;
        }
        return 1;
    }
    if (o->allow_block_size && !strcmp(key, "--block_size")) {
        if (o->have_block_size) { fprintf(stderr, "%s: --block_size given twice\n", bench); return -1; }
        o->have_block_size = true;
        unsigned long long v;
        if (!strcmp(val, "auto")) o->block_size = 0;
        else if (parse_ull(val, &v) && v >= 1 && v <= 1024) o->block_size = (unsigned)v;
        else {
            fprintf(stderr, "%s: --block_size must be auto or an integer between 1 and 1024 (got '%s')\n",
                    bench, val);
            return -1;
        }
        return 1;
    }
    if (o->allow_values && !strcmp(key, "--values")) {
        if (o->have_values) { fprintf(stderr, "%s: --values given twice\n", bench); return -1; }
        o->have_values = true;
        if      (!strcmp(val, "default")) o->values = VALUES_DEFAULT;
        else if (!strcmp(val, "zero"))    o->values = VALUES_ZERO;
        else if (!strcmp(val, "const"))   o->values = VALUES_CONST;
        else if (!strcmp(val, "random"))  o->values = VALUES_RANDOM;
        else {
            fprintf(stderr, "%s: --values must be default, zero, const or random (got '%s')\n",
                    bench, val);
            return -1;
        }
        return 1;
    }
    return 0;
}

// Threads per block: the value of --block_size, or the benchmark's own (level1_threads).
static inline unsigned block_threads(const CommonOptions& o, unsigned level1_threads = 256) {
    return o.block_size ? o.block_size : level1_threads;
}

// Number of blocks to launch: the value of --blocks, or the benchmark's own grid
// (level1_blocks of level1_threads each) for auto. With --block_size the auto grid
// keeps the total number of threads: level1_blocks x level1_threads / block size,
// rounded up.
static inline unsigned grid_blocks(const CommonOptions& o, unsigned level1_blocks,
                                   unsigned level1_threads = 256) {
    if (o.blocks) return (unsigned)o.blocks;
    const unsigned t = block_threads(o, level1_threads);
    return (unsigned)(((unsigned long long)level1_blocks * level1_threads + t - 1) / t);
}

// ---------------------------------------------------------------------------
// Input data for --values (setup only, before the timed region)
// ---------------------------------------------------------------------------
// The same definition in every benchmark:
//   zero    all bits 0
//   const   every element the same value, not 0 (no bit changes between
//           elements; raw memory: byte 0xA5, numbers: 1)
//   random  pseudo-random per element (fixed seed, reproducible)
// Raw memory (bandwidth benchmarks): fill_bytes. Numbers that are computed with
// (fma, read_compute): fill_numbers<T>; random floats are drawn from [0.5, 1.5)
// so that no inf, NaN or subnormal values appear (random bit patterns would
// give them, and they change the power on their own, see docs/benchmarks.md#fma).
// VALUES_DEFAULT is handled by the benchmark itself (its own fill).

// splitmix64: pseudo-random 64-bit value of an index
__host__ __device__ inline unsigned long long value_hash(unsigned long long i) {
    unsigned long long z = i + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__global__ void fill_random_words(unsigned long long* p, size_t n) {
    const size_t g = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += g)
        p[i] = value_hash(i);
}

// Raw memory: bytes must be a multiple of 8 (all buffers here are multiples of 16 B)
static inline void fill_bytes(void* p, size_t bytes, ValueMode m) {
    if (m == VALUES_ZERO)  { HIP_CHECK(hipMemset(p, 0x00, bytes)); }
    if (m == VALUES_CONST) { HIP_CHECK(hipMemset(p, 0xA5, bytes)); }
    if (m == VALUES_RANDOM) {
        hipLaunchKernelGGL(fill_random_words, dim3(4096), dim3(256), 0, 0,
                           (unsigned long long*)p, bytes / 8);
        HIP_CHECK(hipGetLastError());
    }
    HIP_CHECK(hipDeviceSynchronize());
}

// Value of element i of a number array (host and device, so benchmarks can
// verify their results against it)
template <typename T>
__host__ __device__ inline T number_value(size_t i, ValueMode m) {
    if (m == VALUES_ZERO)  return (T)0;
    if (m == VALUES_CONST) return (T)1;
    const unsigned long long h = value_hash(i);
    if constexpr (std::is_integral<T>::value) return (T)h;
    else return (T)(0.5 + (double)(h >> 11) * (1.0 / 9007199254740992.0));  // [0.5, 1.5)
}

template <typename T>
__global__ void fill_numbers_kernel(T* p, size_t n, ValueMode m) {
    const size_t g = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += g)
        p[i] = number_value<T>(i, m);
}

template <typename T>
static inline void fill_numbers(T* p, size_t n, ValueMode m) {
    hipLaunchKernelGGL(fill_numbers_kernel<T>, dim3(4096), dim3(256), 0, 0, p, n, m);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
}
