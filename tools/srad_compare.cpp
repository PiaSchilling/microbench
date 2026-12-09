// srad_compare - validation of src/srad.cpp against the OpenDwarfs original
//
// Runs the srad kernels of the suite (src/srad.cpp, fp32) on exactly the input the
// OpenDwarfs srad generates (srand(7), I = rand() / RAND_MAX, J = exp(I), row by
// row) and writes the image after <steps> steps in the format of OpenDwarfs'
// srad_out.txt. Region of interest 0..127 x 0..127 as in the OpenDwarfs inputs.
// tools/compare_srad.py then compares both images pixel by pixel.
//
// Build (from the suite directory):
//   hipcc -O3 -std=c++17 -ffp-contract=fast --offload-arch=gfx942 tools/srad_compare.cpp -o build/srad_compare
// Use:
//   build/srad_compare <rows> <cols> <lambda> <steps> <output file>
//   e.g. build/srad_compare 256 256 0.5 10 suite_out.txt
// OpenDwarfs (same machine, so that rand() gives the same sequence):
//   srad -t 1 -- <rows> <cols> 0 127 0 127 <lambda> <steps> -o -B 16   -> srad_out.txt
// Full procedure: docs/benchmarks.md#srad (validation against OpenDwarfs)

#define SRAD_NO_MAIN
#include "../src/srad.cpp"
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <rows> <cols> <lambda> <steps> <output file>\n", argv[0]);
        return 1;
    }
    const int rows = atoi(argv[1]), cols = atoi(argv[2]), steps = atoi(argv[4]);
    const float lambda = (float)atof(argv[3]);
    if (rows < 128 || cols < 128 || steps < 1 || !(lambda > 0)) {
        fprintf(stderr, "srad_compare: rows and cols >= 128 (region 0..127), steps >= 1, lambda > 0\n");
        return 1;
    }
    const size_t npx = (size_t)rows * cols;

    // input exactly as in OpenDwarfs srad.c: random_matrix() and J = exp(I)
    std::vector<float> J(npx);
    srand(7);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) J[(size_t)i * cols + j] = rand() / (float)RAND_MAX;
    for (size_t k = 0; k < npx; ++k) J[k] = (float)exp(J[k]);

    Image<float> im = alloc_image<float>(rows, cols);
    HIP_CHECK(hipMemcpy(im.J, J.data(), npx * sizeof(float), hipMemcpyHostToDevice));
    for (int s = 0; s < steps; ++s) step<float>(im, lambda);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(J.data(), im.J, npx * sizeof(float), hipMemcpyDeviceToHost));
    free_image(im);

    // output in the format of OpenDwarfs' srad_out.txt, with more digits
    FILE* f = fopen(argv[5], "w");
    if (!f) { perror(argv[5]); return 1; }
    if (rows == cols) fprintf(f, "%d\n", rows);
    else fprintf(f, "%d\n%d\n", rows, cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) fprintf(f, "%.8f ", J[(size_t)i * cols + j]);
        fprintf(f, "\n");
    }
    fclose(f);
    fprintf(stderr, "srad_compare: %d x %d, %d steps, lambda %g -> %s\n", rows, cols, steps, (double)lambda, argv[5]);
    return 0;
}
