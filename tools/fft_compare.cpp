// fft_compare - validation of src/fft.cpp against the SHOC original
//
// Runs the suite's FFT kernel (src/fft.cpp, HIP) and SHOC's kernel fft1D_512 (OpenCL,
// SHOC's file src/opencl/level1/fft/fft.cl read unchanged from a SHOC checkout) on the
// same input and compares the results.
//
// Tolerance (fixed before the comparison, docs/benchmarks.md#fft): per FFT the normwise
// error bound of the Cooley-Tukey FFT (Higham, Theorem 24.2), tol = fft_tolerance(u)
// of src/fft.cpp. Both results lie within tol of the exact DFT, so they may differ
// from each other by at most 2 tol (relative to ||X||):
//   (1) every FFT:  ||X_suite - X_shoc|| <= 2 tol / (1 - tol) * ||X_shoc||
//   (2) 64 FFTs spread over the buffer: suite and SHOC each against the direct DFT in
//       long double: relative error <= tol
// SHOC build options as in SHOC (fftlib.cpp): -cl-mad-enable and -DSINGLE_PRECISION
// or -DK_DOUBLE_PRECISION. Launch as in SHOC: 64 work-items per FFT, in place.
//
// Build (from the suite directory):
//   hipcc -O3 -std=c++17 --offload-arch=gfx942 tools/fft_compare.cpp -lOpenCL -o build/fft_compare
//   (if CL/cl.h or libOpenCL is not found: -I/opt/rocm/include -L/opt/rocm/lib)
// Use:
//   build/fft_compare --shoc-kernel <shoc>/src/opencl/level1/fft/fft.cl [--ffts 2048] [--precision fp32|fp64]
// Full procedure: docs/benchmarks.md#fft (validation against SHOC)

#define FFT_NO_MAIN
#include "../src/fft.cpp"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <string>
#include <fstream>
#include <sstream>

#define CL_CHECK(call)                                                                   \
    do {                                                                                 \
        cl_int e_ = (call);                                                              \
        if (e_ != CL_SUCCESS) { fprintf(stderr, "OpenCL error %d (%s:%d)\n", e_, __FILE__, __LINE__); exit(1); } \
    } while (0)

// SHOC's fft1D_512 on the first OpenCL GPU, in place on x
template <typename T>
static void run_shoc(const std::string& src, std::vector<Cplx<T>>& x, size_t nffts) {
    cl_platform_id plats[8];
    cl_uint np = 0;
    CL_CHECK(clGetPlatformIDs(8, plats, &np));
    cl_device_id dev = nullptr;
    for (cl_uint p = 0; p < np && !dev; ++p)
        if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) dev = nullptr;
    if (!dev) { fprintf(stderr, "fft_compare: no OpenCL GPU found\n"); exit(1); }
    char name[256] = "";
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr);
    fprintf(stderr, "fft_compare: SHOC kernel on OpenCL device %s\n", name);

    cl_int err;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    CL_CHECK(err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    CL_CHECK(err);
    const char* s = src.c_str();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &s, nullptr, &err);
    CL_CHECK(err);
    const char* opts = sizeof(T) == 8 ? "-cl-mad-enable -DK_DOUBLE_PRECISION" : "-cl-mad-enable -DSINGLE_PRECISION";
    if (clBuildProgram(prog, 1, &dev, opts, nullptr, nullptr) != CL_SUCCESS) {
        size_t n = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, ' ');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        fprintf(stderr, "fft_compare: build of the SHOC kernel failed:\n%s\n", log.c_str());
        exit(1);
    }
    cl_kernel k = clCreateKernel(prog, "fft1D_512", &err);
    CL_CHECK(err);
    const size_t bytes = x.size() * sizeof(Cplx<T>);
    cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes, x.data(), &err);
    CL_CHECK(err);
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &buf));
    const size_t local = 64, global = 64 * nffts;                     // as SHOC transform()
    CL_CHECK(clEnqueueNDRangeKernel(q, k, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(q, buf, CL_TRUE, 0, bytes, x.data(), 0, nullptr, nullptr));
    clReleaseMemObject(buf);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
}

template <typename T>
static int compare(const std::string& src, size_t nffts) {
    const size_t npts = nffts * FFT_N;
    std::vector<Cplx<T>> x(npts);
    for (size_t i = 0; i < npts; ++i) x[i] = Cplx<T>{(T)input_part(2 * i), (T)input_part(2 * i + 1)};

    // suite kernel (HIP)
    std::vector<Cplx<T>> a(npts);
    Cplx<T> *d_in, *d_out;
    HIP_CHECK(hipMalloc(&d_in, npts * sizeof(Cplx<T>)));
    HIP_CHECK(hipMalloc(&d_out, npts * sizeof(Cplx<T>)));
    HIP_CHECK(hipMemcpy(d_in, x.data(), npts * sizeof(Cplx<T>), hipMemcpyHostToDevice));
    launch<T>(d_in, d_out, nffts);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(a.data(), d_out, npts * sizeof(Cplx<T>), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));

    // SHOC kernel (OpenCL), in place on a copy of the input
    std::vector<Cplx<T>> b = x;
    run_shoc<T>(src, b, nffts);

    const double u = sizeof(T) == 8 ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    const double tol = fft_tolerance(u);
    const double tol_pair = 2.0 * tol / (1.0 - tol);

    // (1) every FFT: suite against SHOC
    size_t bitwise = 0, fail1 = 0, worst_f = 0;
    double worst1 = 0;
    for (size_t f = 0; f < nffts; ++f) {
        long double d = 0, nb = 0;
        for (int k = 0; k < FFT_N; ++k) {
            const size_t i = f * FFT_N + k;
            const long double dr = (long double)a[i].x - b[i].x, di = (long double)a[i].y - b[i].y;
            d += dr * dr + di * di;
            nb += (long double)b[i].x * b[i].x + (long double)b[i].y * b[i].y;
            bitwise += (a[i].x == b[i].x) && (a[i].y == b[i].y);
        }
        const double r = (double)sqrtl(d / nb);
        if (r > worst1) { worst1 = r; worst_f = f; }
        if (!(r <= tol_pair)) ++fail1;
    }

    // (2) sample: both against the long double DFT
    std::vector<long double> re(FFT_N), im(FFT_N);
    double worst_a = 0, worst_b = 0;
    size_t fail2 = 0;
    const size_t nsample = std::min<size_t>(64, nffts);
    for (size_t s = 0; s < nsample; ++s) {
        const size_t f = nsample > 1 ? s * (nffts - 1) / (nsample - 1) : 0;
        dft_ref(&x[f * FFT_N], re.data(), im.data());
        const double ea = rel_error(&a[f * FFT_N], re.data(), im.data());
        const double eb = rel_error(&b[f * FFT_N], re.data(), im.data());
        worst_a = std::max(worst_a, ea);
        worst_b = std::max(worst_b, eb);
        if (!(ea <= tol) || !(eb <= tol)) ++fail2;
    }

    printf("FFTs: %zu of %d points (%zu values), precision %s\n", nffts, FFT_N, npts, sizeof(T) == 8 ? "fp64" : "fp32");
    printf("bitwise equal values (suite vs. SHOC): %zu of %zu (%.1f %%)\n", bitwise, npts, 100.0 * bitwise / npts);
    printf("(1) suite vs. SHOC, every FFT: max relative difference %.3g (FFT %zu), allowed %.3g (2 tol); %.1f %% of allowed; failures %zu\n",
           worst1, worst_f, tol_pair, 100.0 * worst1 / tol_pair, fail1);
    printf("(2) %zu FFTs vs. long double DFT: suite max %.3g, SHOC max %.3g, tol %.3g; failures %zu\n",
           nsample, worst_a, worst_b, tol, fail2);
    const bool ok = fail1 == 0 && fail2 == 0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    const char* kernel_path = nullptr;
    unsigned long long nffts = 2048;
    const char* precision = "fp32";
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--shoc-kernel")) kernel_path = argv[i + 1];
        else if (!strcmp(argv[i], "--ffts")) { if (!parse_ull(argv[i + 1], &nffts) || nffts < 1 || nffts > (1ull << 20)) { fprintf(stderr, "invalid --ffts\n"); return 2; } }
        else if (!strcmp(argv[i], "--precision")) precision = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!kernel_path) {
        fprintf(stderr, "usage: fft_compare --shoc-kernel <shoc>/src/opencl/level1/fft/fft.cl [--ffts N] [--precision fp32|fp64]\n");
        return 2;
    }
    std::ifstream f(kernel_path);
    if (!f) { perror(kernel_path); return 2; }
    std::stringstream ss;
    ss << f.rdbuf();
    if (!strcmp(precision, "fp64")) return compare<double>(ss.str(), (size_t)nffts);
    if (!strcmp(precision, "fp32")) return compare<float>(ss.str(), (size_t)nffts);
    fprintf(stderr, "invalid --precision\n");
    return 2;
}
