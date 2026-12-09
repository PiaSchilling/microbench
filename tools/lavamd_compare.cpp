// lavamd_compare - validation of src/lavamd.cpp against the Rodinia original
//
// Builds the boxes with the loop of Rodinia's lavaMD main.c, fills positions, v and
// charges with the suite's input (src/lavamd.cpp), runs the suite kernel (fp64) on the
// GPU and Rodinia's serial/OpenMP reference kernel_cpu on the host, and compares the
// four results (v, x, y, z) of every particle.
//
// Tolerance, fixed before the comparison (lmd_tolerance in src/lavamd.cpp): per particle
// and component, twice the error bound of recursive summation (Higham, Accuracy and
// Stability of Numerical Algorithms, 2nd ed., sec. 4.2) over the terms of the sum, plus
// 12 units in the last place per term for exp() (GPU math library vs. host libm) and the
// products in the term.
//
// Rodinia code below (structs of main.h, the box loop of main.c, kernel_cpu of
// openmp/lavaMD/kernel/kernel_cpu.c): Copyright (c) 2008-2011 University of Virginia,
// BSD-style licence of the Rodinia suite (redistribution with this notice). Code lines
// unchanged; banner comments removed. Source: Rodinia 3.1, openmp/lavaMD (mirror
// github.com/yuhc/gpu-rodinia, commit 9c10d3e).
//
// Build (from the suite directory; -fopenmp optional, only speeds up the reference):
//   hipcc -O3 -std=c++17 -ffp-contract=fast --offload-arch=gfx942 -fopenmp tools/lavamd_compare.cpp -o build/lavamd_compare
// Use:
//   build/lavamd_compare [boxes1d]        (default 10, as in Rodinia's run script)
// Full procedure: docs/benchmarks.md#lavamd (validation against Rodinia)

#define LAVAMD_NO_MAIN
#include "../src/lavamd.cpp"
#include <cstdlib>
#include <sys/time.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline void omp_set_num_threads(int) {}
#endif

// ---- Rodinia lavaMD (see the licence note above) ----
#define fp double
#define NUMBER_PAR_PER_BOX 100
#define DOT(A,B) ((A.x)*(B.x)+(A.y)*(B.y)+(A.z)*(B.z))

typedef struct
{
	fp x, y, z;
} THREE_VECTOR;

typedef struct
{
	fp v, x, y, z;
} FOUR_VECTOR;

typedef struct nei_str
{
	int x, y, z;
	int number;
	long offset;
} nei_str;

typedef struct box_str
{
	int x, y, z;
	int number;
	long offset;
	int nn;
	nei_str nei[26];
} box_str;

typedef struct par_str
{
	fp alpha;
} par_str;

typedef struct dim_str
{
	int cur_arg;
	int arch_arg;
	int cores_arg;
	int boxes1d_arg;
	long number_boxes;
	long box_mem;
	long space_elem;
	long space_mem;
	long space_mem2;
} dim_str;

long long get_time() {
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return (tv.tv_sec * 1000000) + tv.tv_usec;
}

static void build_boxes(dim_str dim_cpu, box_str* box_cpu)
{
	int i, j, k, l, m, n, nh;
	// initialize number of home boxes
	nh = 0;

	// home boxes in z direction
	for(i=0; i<dim_cpu.boxes1d_arg; i++){
		// home boxes in y direction
		for(j=0; j<dim_cpu.boxes1d_arg; j++){
			// home boxes in x direction
			for(k=0; k<dim_cpu.boxes1d_arg; k++){

				// current home box
				box_cpu[nh].x = k;
				box_cpu[nh].y = j;
				box_cpu[nh].z = i;
				box_cpu[nh].number = nh;
				box_cpu[nh].offset = nh * NUMBER_PAR_PER_BOX;

				// initialize number of neighbor boxes
				box_cpu[nh].nn = 0;

				// neighbor boxes in z direction
				for(l=-1; l<2; l++){
					// neighbor boxes in y direction
					for(m=-1; m<2; m++){
						// neighbor boxes in x direction
						for(n=-1; n<2; n++){

							// check if (this neighbor exists) and (it is not the same as home box)
							if(		(((i+l)>=0 && (j+m)>=0 && (k+n)>=0)==true && ((i+l)<dim_cpu.boxes1d_arg && (j+m)<dim_cpu.boxes1d_arg && (k+n)<dim_cpu.boxes1d_arg)==true)	&&
									(l==0 && m==0 && n==0)==false	){

								// current neighbor box
								box_cpu[nh].nei[box_cpu[nh].nn].x = (k+n);
								box_cpu[nh].nei[box_cpu[nh].nn].y = (j+m);
								box_cpu[nh].nei[box_cpu[nh].nn].z = (i+l);
								box_cpu[nh].nei[box_cpu[nh].nn].number =	(box_cpu[nh].nei[box_cpu[nh].nn].z * dim_cpu.boxes1d_arg * dim_cpu.boxes1d_arg) + 
																			(box_cpu[nh].nei[box_cpu[nh].nn].y * dim_cpu.boxes1d_arg) + 
																			 box_cpu[nh].nei[box_cpu[nh].nn].x;
								box_cpu[nh].nei[box_cpu[nh].nn].offset = box_cpu[nh].nei[box_cpu[nh].nn].number * NUMBER_PAR_PER_BOX;

								// increment neighbor box
								box_cpu[nh].nn = box_cpu[nh].nn + 1;

							}

						} // neighbor boxes in x direction
					} // neighbor boxes in y direction
				} // neighbor boxes in z direction

				// increment home box
				nh = nh + 1;

			} // home boxes in x direction
		} // home boxes in y direction
	} // home boxes in z direction
}

void  kernel_cpu(	par_str par, 
					dim_str dim,
					box_str* box,
					FOUR_VECTOR* rv,
					fp* qv,
					FOUR_VECTOR* fv)
{

	long long time0;

	time0 = get_time();

	long long time1;
	long long time2;
	long long time3;
	long long time4;

	fp alpha;
	fp a2;

	int i, j, k, l;

	long first_i;
	FOUR_VECTOR* rA;
	FOUR_VECTOR* fA;

	int pointer;
	long first_j; 
	FOUR_VECTOR* rB;
	fp* qB;

	fp r2; 
	fp u2;
	fp fs;
	fp vij;
	fp fxij,fyij,fzij;
	THREE_VECTOR d;

	time1 = get_time();

	omp_set_num_threads(dim.cores_arg);

	time2 = get_time();

	alpha = par.alpha;
	a2 = 2.0*alpha*alpha;

	time3 = get_time();

	#pragma omp	parallel for \
				private(i, j, k) \
				private(first_i, rA, fA) \
				private(pointer, first_j, rB, qB) \
				private(r2, u2, fs, vij, fxij, fyij, fzij, d)
	for(l=0; l<dim.number_boxes; l=l+1){

		first_i = box[l].offset;												// offset to common arrays

		rA = &rv[first_i];
		fA = &fv[first_i];

		for (k=0; k<(1+box[l].nn); k++) 
		{

			if(k==0){
				pointer = l;													// set first box to be processed to home box
			}
			else{
				pointer = box[l].nei[k-1].number;							// remaining boxes are neighbor boxes
			}

			first_j = box[pointer].offset; 

			rB = &rv[first_j];
			qB = &qv[first_j];

			for (i=0; i<NUMBER_PAR_PER_BOX; i=i+1){

				for (j=0; j<NUMBER_PAR_PER_BOX; j=j+1){

					r2 = rA[i].v + rB[j].v - DOT(rA[i],rB[j]); 
					u2 = a2*r2;
					vij= exp(-u2);
					fs = 2.*vij;
					d.x = rA[i].x  - rB[j].x; 
					d.y = rA[i].y  - rB[j].y; 
					d.z = rA[i].z  - rB[j].z; 
					fxij=fs*d.x;
					fyij=fs*d.y;
					fzij=fs*d.z;

					fA[i].v +=  qB[j]*vij;
					fA[i].x +=  qB[j]*fxij;
					fA[i].y +=  qB[j]*fyij;
					fA[i].z +=  qB[j]*fzij;

				} // for j

			} // for i

		} // for k

	} // for l

	time4 = get_time();

	printf("Time spent in different stages of CPU/MCPU KERNEL:\n");

	printf("%15.12f s, %15.12f % : CPU/MCPU: VARIABLES\n",				(float) (time1-time0) / 1000000, (float) (time1-time0) / (float) (time4-time0) * 100);
	printf("%15.12f s, %15.12f % : MCPU: SET DEVICE\n",					(float) (time2-time1) / 1000000, (float) (time2-time1) / (float) (time4-time0) * 100);
	printf("%15.12f s, %15.12f % : CPU/MCPU: INPUTS\n", 				(float) (time3-time2) / 1000000, (float) (time3-time2) / (float) (time4-time0) * 100);
	printf("%15.12f s, %15.12f % : CPU/MCPU: KERNEL\n",					(float) (time4-time3) / 1000000, (float) (time4-time3) / (float) (time4-time0) * 100);

	printf("Total time:\n");
	printf("%.12f s\n", 												(float) (time4-time0) / 1000000);

} // main
// ---- end of the Rodinia code ----

int main(int argc, char** argv) {
    const int boxes1d = argc > 1 ? atoi(argv[1]) : 10;
    if (boxes1d < 2 || boxes1d > 64) { fprintf(stderr, "usage: %s [boxes1d 2 ... 64]\n", argv[0]); return 1; }

    // dimensions and boxes as in Rodinia main.c
    dim_str dim_cpu{};
    dim_cpu.boxes1d_arg = boxes1d;
#ifdef _OPENMP
    dim_cpu.cores_arg = omp_get_num_procs();
#else
    dim_cpu.cores_arg = 1;
#endif
    dim_cpu.number_boxes = (long)boxes1d * boxes1d * boxes1d;
    dim_cpu.space_elem = dim_cpu.number_boxes * NUMBER_PAR_PER_BOX;
    std::vector<box_str> box_cpu(dim_cpu.number_boxes);
    build_boxes(dim_cpu, box_cpu.data());
    par_str par_cpu;
    par_cpu.alpha = 0.5;

    // input: the suite's values, copied into Rodinia's layout
    const size_t npar = (size_t)dim_cpu.space_elem;
    std::vector<double> r4, q;
    make_input(npar, r4, q);
    std::vector<FOUR_VECTOR> rv_cpu(npar), fv_cpu(npar);
    std::vector<fp> qv_cpu(npar);
    for (size_t i = 0; i < npar; ++i) {
        rv_cpu[i].v = r4[4 * i]; rv_cpu[i].x = r4[4 * i + 1]; rv_cpu[i].y = r4[4 * i + 2]; rv_cpu[i].z = r4[4 * i + 3];
        qv_cpu[i] = q[i];
        fv_cpu[i].v = fv_cpu[i].x = fv_cpu[i].y = fv_cpu[i].z = 0;
    }

    // reference: Rodinia kernel_cpu
    kernel_cpu(par_cpu, dim_cpu, box_cpu.data(), rv_cpu.data(), qv_cpu.data(), fv_cpu.data());

    // suite kernel on the GPU, fp64, same input (boxes built by the suite's own code)
    const Boxes b = make_boxes(boxes1d);
    LmdDevice<double> d = to_device<double>(b, r4, q);
    launch<double>(d);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<Vec4<double>> gpu(npar);
    HIP_CHECK(hipMemcpy(gpu.data(), d.fv, npar * sizeof(Vec4<double>), hipMemcpyDeviceToHost));
    free_device(d);

    // compare every particle and component
    const double u = std::ldexp(1.0, -53), a2 = 2.0 * 0.5 * 0.5;
    double max_diff = 0, max_ratio = 0;
    size_t worst = 0, above = 0, equal = 0;
    int worst_c = 0;
    for (long l = 0; l < dim_cpu.number_boxes; ++l) {
        for (int i = 0; i < NUMBER_PAR_PER_BOX; ++i) {
            const size_t pi = (size_t)l * NUMBER_PAR_PER_BOX + i;
            const FOUR_VECTOR a = rv_cpu[pi];
            double abs_sum[4] = {0, 0, 0, 0};
            for (int k = 0; k < 1 + box_cpu[l].nn; ++k) {
                const int pointer = k == 0 ? (int)l : box_cpu[l].nei[k - 1].number;
                for (int j = 0; j < NUMBER_PAR_PER_BOX; ++j) {
                    const size_t pj = (size_t)pointer * NUMBER_PAR_PER_BOX + j;
                    const FOUR_VECTOR bb = rv_cpu[pj];
                    const double vij = std::exp(-a2 * (a.v + bb.v - DOT(a, bb))), qj = qv_cpu[pj];
                    abs_sum[0] += std::fabs(qj * vij);
                    abs_sum[1] += std::fabs(qj * 2 * vij * (a.x - bb.x));
                    abs_sum[2] += std::fabs(qj * 2 * vij * (a.y - bb.y));
                    abs_sum[3] += std::fabs(qj * 2 * vij * (a.z - bb.z));
                }
            }
            const double ref[4] = {fv_cpu[pi].v, fv_cpu[pi].x, fv_cpu[pi].y, fv_cpu[pi].z};
            const double got[4] = {gpu[pi].v, gpu[pi].x, gpu[pi].y, gpu[pi].z};
            const size_t n_terms = (size_t)(1 + box_cpu[l].nn) * NUMBER_PAR_PER_BOX;
            for (int c = 0; c < 4; ++c) {
                const double diff = std::fabs(got[c] - ref[c]);
                const double tol = lmd_tolerance(n_terms, abs_sum[c], u);
                if (got[c] == ref[c]) ++equal;
                if (diff > tol) ++above;
                if (tol > 0 && diff / tol > max_ratio) max_ratio = diff / tol;
                if (diff > max_diff) { max_diff = diff; worst = pi; worst_c = c; }
            }
        }
    }
    const char* comp = "vxyz";
    const double rw[4] = {fv_cpu[worst].v, fv_cpu[worst].x, fv_cpu[worst].y, fv_cpu[worst].z};
    const double gw[4] = {gpu[worst].v, gpu[worst].x, gpu[worst].y, gpu[worst].z};
    printf("\nboxes               %d^3 = %ld boxes, %zu particles, 4 results each\n", boxes1d, dim_cpu.number_boxes, npar);
    printf("results bitwise equal  %zu of %zu\n", equal, 4 * npar);
    printf("max |difference|    %.3g at particle %zu, component %c (%.15g vs. %.15g)\n", max_diff, worst, comp[worst_c], rw[worst_c], gw[worst_c]);
    printf("largest share of the tolerance  %.3g\n", max_ratio);
    printf("results above tolerance %zu\n", above);
    printf("%s\n", above == 0 ? "PASS" : "FAIL");
    return above == 0 ? 0 : 1;
}
