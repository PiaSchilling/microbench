// bench.h - host-side helpers shared by all benchmarks
//
// Contains only host code: error checking, clocks, argument parsing, device
// information and the options every benchmark accepts. Kernels stay in the
// benchmark files; including this header does not change any device code.
// Interface of the benchmarks: docs/benchmark_contract.md

#pragma once

#include <hip/hip_runtime.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

static const unsigned long long MAX_BLOCKS = 1ULL << 20;

struct CommonOptions {
    unsigned long long blocks = 0;   // 0 = auto
    bool have_blocks = false;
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
    return 0;
}

// Number of blocks to launch: the value of --blocks, or the benchmark's own
// grid (level1_blocks) for auto.
static inline unsigned grid_blocks(const CommonOptions& o, unsigned level1_blocks) {
    return o.blocks ? (unsigned)o.blocks : level1_blocks;
}
