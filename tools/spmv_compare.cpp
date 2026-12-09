// spmv_compare - validation of src/spmv.cpp against the OpenDwarfs original
//
// Reads a matrix file written by OpenDwarfs' createcsr, builds x and y exactly as the
// OpenDwarfs csr program does (rand() without srand: x[i] = rand() / (RAND_MAX + 1.0)
// for all columns, then y[i] = rand() / (RAND_MAX + 2.0) for all rows), runs the
// suite kernel (src/spmv.cpp, fp32) on the GPU and the serial reference of the
// original (spmv_csr_cpu from OpenDwarfs csr.c, copied unchanged below) on the host,
// and compares the results row by row.
//
// Tolerance, fixed before the comparison: both compute each row as a float sum in
// the same order; they may differ in rounding (fused multiply-add on the GPU). By
// the error bound of recursive summation (Higham, Accuracy and Stability of
// Numerical Algorithms, 2nd ed., sec. 4.2) each result is within gamma_n * sum|terms|
// of the exact value, gamma_n = n u / (1 - n u), u = 2^-24, n = terms in the row;
// two results therefore differ by at most 2 gamma_n * sum|terms| (row_tolerance in
// src/spmv.cpp). A row outside this bound is an error, not rounding.
//
// Build (from the suite directory):
//   hipcc -O3 -std=c++17 -ffp-contract=fast --offload-arch=gfx942 tools/spmv_compare.cpp -o build/spmv_compare
// Use:
//   createcsr -n 16384 -d 5000 -f matrix.txt          (OpenDwarfs; -R for a fixed seed)
//   build/spmv_compare matrix.txt
// Full procedure: docs/benchmarks.md#spmv (validation against OpenDwarfs)

#define SPMV_NO_MAIN
#include "../src/spmv.cpp"
#include <cstdlib>

// ---- reference: OpenDwarfs csr.c, spmv_csr_cpu (unchanged; Apache License 2.0,
// sparse-linear-algebra/SPMV of github.com/uva-trasgo/OpenDwarfs2025, code by
// N. Bell and M. Garland, NVIDIA). Only the struct is reduced to the fields used. ----
typedef struct csr_matrix {
    unsigned int num_rows, num_cols, num_nonzeros;
    unsigned int* Ap;
    unsigned int* Aj;
    float* Ax;
} csr_matrix;

void spmv_csr_cpu(const csr_matrix* csr, const float* x, const float* y, float* out)
{
	unsigned int row,row_start,row_end,jj;
	float sum = 0;
	for(row=0; row < csr->num_rows; row++)
	{
		sum = y[row];
		row_start = csr->Ap[row];
		row_end   = csr->Ap[row+1];

		for (jj = row_start; jj < row_end; jj++){
			sum += csr->Ax[jj] * x[csr->Aj[jj]];
		}
		out[row] = sum;
	}
}
// ---- end of the OpenDwarfs code ----

// Matrix file of createcsr (write_csr): number of matrices, then per matrix rows, cols,
// non-zeros, density_ppm, density_perc, nz_per_row, stddev, Ap (rows + 1), Aj, Ax.
// Only the first matrix is used.
static bool read_createcsr(const char* path, unsigned& rows, unsigned& cols, std::vector<unsigned>& Ap,
                           std::vector<unsigned>& Aj, std::vector<float>& Ax) {
    FILE* f = fopen(path, "r");
    if (!f) { perror(path); return false; }
    unsigned nm, nnz, ppm;
    double perc, npr, sd;
    bool ok = fscanf(f, "%u", &nm) == 1 && nm >= 1 &&
              fscanf(f, "%u %u %u %u %lf %lf %lf", &rows, &cols, &nnz, &ppm, &perc, &npr, &sd) == 7;
    if (ok) {
        Ap.resize(rows + 1);
        Aj.resize(nnz);
        Ax.resize(nnz);
        for (unsigned i = 0; ok && i <= rows; ++i) ok = fscanf(f, "%u", &Ap[i]) == 1;
        for (unsigned i = 0; ok && i < nnz; ++i) ok = fscanf(f, "%u", &Aj[i]) == 1;
        for (unsigned i = 0; ok && i < nnz; ++i) ok = fscanf(f, "%f", &Ax[i]) == 1;
        ok = ok && Ap[rows] == nnz;
    }
    fclose(f);
    if (!ok) fprintf(stderr, "spmv_compare: %s is not a createcsr matrix file\n", path);
    return ok;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <createcsr matrix file>\n", argv[0]);
        return 1;
    }
    unsigned rows, cols;
    std::vector<unsigned> Ap, Aj;
    std::vector<float> Ax;
    if (!read_createcsr(argv[1], rows, cols, Ap, Aj, Ax)) return 1;

    // x and y as in OpenDwarfs csr.c (rand() without srand)
    std::vector<float> x(cols), y(rows), ref(rows);
    for (unsigned i = 0; i < cols; ++i) x[i] = rand() / (RAND_MAX + 1.0);
    for (unsigned i = 0; i < rows; ++i) y[i] = rand() / (RAND_MAX + 2.0);

    // reference: original serial code
    csr_matrix csr{rows, cols, (unsigned)Aj.size(), Ap.data(), Aj.data(), Ax.data()};
    spmv_csr_cpu(&csr, x.data(), y.data(), ref.data());

    // suite kernel on the GPU, same data
    CsrHost m;
    m.num_rows = rows;
    m.num_cols = cols;
    m.Ap = Ap;
    m.Aj = Aj;
    m.Ax.assign(Ax.begin(), Ax.end());
    m.x.assign(x.begin(), x.end());
    m.y.assign(y.begin(), y.end());
    CsrDevice<float> d = to_device<float>(m);
    spmv<float>(rows, d.Ap, d.Aj, d.Ax, d.x, d.y, d.out);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> gpu(rows);
    HIP_CHECK(hipMemcpy(gpu.data(), d.out, rows * sizeof(float), hipMemcpyDeviceToHost));
    free_device(d);

    // compare row by row
    const double u = std::ldexp(1.0, -24);
    double max_diff = 0, max_ratio = 0, sum_diff = 0;
    unsigned worst = 0, above = 0, equal = 0;
    for (unsigned r = 0; r < rows; ++r) {
        double abs_sum = std::fabs((double)y[r]);
        for (unsigned jj = Ap[r]; jj < Ap[r + 1]; ++jj) abs_sum += std::fabs((double)Ax[jj] * x[Aj[jj]]);
        const double diff = std::fabs((double)gpu[r] - (double)ref[r]);
        const double tol = row_tolerance(Ap[r + 1] - Ap[r], abs_sum, u);
        sum_diff += diff;
        if (gpu[r] == ref[r]) ++equal;
        if (diff > tol) ++above;
        if (tol > 0 && diff / tol > max_ratio) max_ratio = diff / tol;
        if (diff > max_diff) { max_diff = diff; worst = r; }
    }
    printf("matrix              %s: %u x %u, %zu non-zeros\n", argv[1], rows, cols, Aj.size());
    printf("rows bitwise equal  %u of %u\n", equal, rows);
    printf("max |difference|    %.3g at row %u (%.9g vs. %.9g)\n", max_diff, worst, (double)ref[worst], (double)gpu[worst]);
    printf("mean |difference|   %.3g\n", sum_diff / rows);
    printf("largest share of the row tolerance  %.3g\n", max_ratio);
    printf("rows above tolerance %u\n", above);
    printf("%s\n", above == 0 ? "PASS" : "FAIL");
    return above == 0 ? 0 : 1;
}
