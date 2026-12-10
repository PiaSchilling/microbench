// cfd_compare - validation of src/experimental/cfd.cpp against the Rodinia original
//
// Runs the suite's cfd kernels (src/experimental/cfd.cpp, fp32) and Rodinia's CPU solver on the same
// mesh and state and compares the results.
//
// Rodinia code below (namespace rodinia): openmp/cfd/euler3d_cpu.cpp of Rodinia 3.1
// (mirror github.com/yuhc/gpu-rodinia, commit 9c10d3e): lines 17-368 (types, constants,
// solver functions) unchanged; the far-field setup and the mesh reading of main()
// (lines 381-459) unchanged, wrapped in the function setup(). Copyright 2009, Andrew
// Corrigan (notice of the original kept below); Rodinia licence.
//
// Procedure (tolerances fixed before the comparison, docs/benchmarks.md#cfd):
//   0. the suite's mesh (--cubes, --order) is written in Rodinia's file format and read
//      back with Rodinia's code; the mesh read must equal the suite's (format check)
//   1. from the uniform start, Rodinia (CPU) and the suite (GPU) run K iterations each
//      (--iters, default 100); the largest relative difference is reported only
//      (rounding differences grow over the nonlinear iterations; no bound derived)
//   2. from Rodinia's state after K iterations, each kernel once in both, same input:
//      flux         |suite - Rodinia| <= 2 tol, tol = cfd_tolerance() of src/experimental/cfd.cpp;
//                   additionally both within tol of the long double reference
//      step factor  relative difference <= 32 u (16 u per implementation: about 16
//                   rounded operations, square roots and divisions)
//      time step    |difference| <= 2 * 3 u * (|old| + |factor * flux|) (3 roundings)
//   PASS = 0 and 2 hold for every cell and variable.
//
// Build (from the suite directory; -fopenmp optional):
//   hipcc -O3 -std=c++17 --offload-arch=gfx942 tools/cfd_compare.cpp -o build/cfd_compare
// Use:
//   build/cfd_compare [--cubes 24] [--order ordered|random] [--iters 100] [--mesh <file>]
//   --mesh: Rodinia mesh file (e.g. fvcorr.domn.097K) instead of the suite's mesh;
//   steps 1 and 2 then run on that mesh (step 0 skipped)
// Full procedure: docs/benchmarks.md#cfd (validation against Rodinia)

#define CFD_NO_MAIN
#include "../src/experimental/cfd.cpp"
#include <iostream>
#include <fstream>
#include <string>

#ifndef block_length
#define block_length 1
#endif

namespace rodinia {
// ---- Rodinia openmp/cfd/euler3d_cpu.cpp, lines 1-2 (notice) ----
// Copyright 2009, Andrew Corrigan, acorriga@gmu.edu
// This code is from the AIAA-2009-4001 paper
// ---- lines 17-368, unchanged ----
struct float3 { float x, y, z; };

#ifndef block_length
	#ifdef _OPENMP
	#error "you need to define block_length"
	#else
	#define block_length 1
	#endif
#endif

/*
 * Options
 *
 */
#define GAMMA 1.4
#define iterations 2000

#define NDIM 3
#define NNB 4

#define RK 3	// 3rd order RK
#define ff_mach 1.2
#define deg_angle_of_attack 0.0f

/*
 * not options
 */
#define VAR_DENSITY 0
#define VAR_MOMENTUM  1
#define VAR_DENSITY_ENERGY (VAR_MOMENTUM+NDIM)
#define NVAR (VAR_DENSITY_ENERGY+1)


#ifdef restrict
#define __restrict restrict
#else
#define __restrict 
#endif

/*
 * Generic functions
 */
template <typename T>
T* alloc(int N)
{
	return new T[N];
}

template <typename T>
void dealloc(T* array)
{
	delete[] array;
}

#ifdef OMP_OFFLOAD
#pragma omp declare target
#endif
template <typename T>
void copy(T* dst, T* src, int N)
{
	#pragma omp parallel for default(shared) schedule(static)
	for(int i = 0; i < N; i++)
	{
		dst[i] = src[i];
	}
}
#ifdef OMP_OFFLOAD
#pragma omp end declare target
#endif


void dump(float* variables, int nel, int nelr)
{


	{
		std::ofstream file("density");
		file << nel << " " << nelr << std::endl;
		for(int i = 0; i < nel; i++) file << variables[i + VAR_DENSITY*nelr] << std::endl;
	}


	{
		std::ofstream file("momentum");
		file << nel << " " << nelr << std::endl;
		for(int i = 0; i < nel; i++)
		{
			for(int j = 0; j != NDIM; j++) file << variables[i + (VAR_MOMENTUM+j)*nelr] << " ";
			file << std::endl;
		}
	}

	{
		std::ofstream file("density_energy");
		file << nel << " " << nelr << std::endl;
		for(int i = 0; i < nel; i++) file << variables[i + VAR_DENSITY_ENERGY*nelr] << std::endl;
	}

}

void initialize_variables(int nelr, float* variables, float* ff_variable)
{
	#pragma omp parallel for default(shared) schedule(static)
	for(int i = 0; i < nelr; i++)
	{
		for(int j = 0; j < NVAR; j++) variables[i + j*nelr] = ff_variable[j];
	}
}

#ifdef OMP_OFFLOAD
#pragma omp declare target
#endif
inline void compute_flux_contribution(float& density, float3& momentum, float& density_energy, float& pressure, float3& velocity, float3& fc_momentum_x, float3& fc_momentum_y, float3& fc_momentum_z, float3& fc_density_energy)
{
	fc_momentum_x.x = velocity.x*momentum.x + pressure;
	fc_momentum_x.y = velocity.x*momentum.y;
	fc_momentum_x.z = velocity.x*momentum.z;

	fc_momentum_y.x = fc_momentum_x.y;
	fc_momentum_y.y = velocity.y*momentum.y + pressure;
	fc_momentum_y.z = velocity.y*momentum.z;

	fc_momentum_z.x = fc_momentum_x.z;
	fc_momentum_z.y = fc_momentum_y.z;
	fc_momentum_z.z = velocity.z*momentum.z + pressure;

	float de_p = density_energy+pressure;
	fc_density_energy.x = velocity.x*de_p;
	fc_density_energy.y = velocity.y*de_p;
	fc_density_energy.z = velocity.z*de_p;
}

inline void compute_velocity(float& density, float3& momentum, float3& velocity)
{
	velocity.x = momentum.x / density;
	velocity.y = momentum.y / density;
	velocity.z = momentum.z / density;
}

inline float compute_speed_sqd(float3& velocity)
{
	return velocity.x*velocity.x + velocity.y*velocity.y + velocity.z*velocity.z;
}

inline float compute_pressure(float& density, float& density_energy, float& speed_sqd)
{
	return (float(GAMMA)-float(1.0f))*(density_energy - float(0.5f)*density*speed_sqd);
}

inline float compute_speed_of_sound(float& density, float& pressure)
{
	return std::sqrt(float(GAMMA)*pressure/density);
}


void compute_step_factor(int nelr, float* __restrict variables, float* areas, float* __restrict step_factors)
{
	#pragma omp parallel for default(shared) schedule(auto)
        for(int blk = 0; blk < nelr/block_length; ++blk)
        {
            int b_start = blk*block_length;
            int b_end = (blk+1)*block_length > nelr ? nelr : (blk+1)*block_length;
#pragma omp simd
	for(int i = b_start; i < b_end; i++)
	{
		float density = variables[i + VAR_DENSITY*nelr];

		float3 momentum;
		momentum.x = variables[i + (VAR_MOMENTUM+0)*nelr];
		momentum.y = variables[i + (VAR_MOMENTUM+1)*nelr];
		momentum.z = variables[i + (VAR_MOMENTUM+2)*nelr];

		float density_energy = variables[i + VAR_DENSITY_ENERGY*nelr];
		float3 velocity;	   compute_velocity(density, momentum, velocity);
		float speed_sqd      = compute_speed_sqd(velocity);
		float pressure       = compute_pressure(density, density_energy, speed_sqd);
		float speed_of_sound = compute_speed_of_sound(density, pressure);

		// dt = float(0.5f) * std::sqrt(areas[i]) /  (||v|| + c).... but when we do time stepping, this later would need to be divided by the area, so we just do it all at once
		step_factors[i] = float(0.5f) / (std::sqrt(areas[i]) * (std::sqrt(speed_sqd) + speed_of_sound));
	}
        }
}


/*
 *
 *
*/

void compute_flux(int nelr, int* elements_surrounding_elements, float* normals, float* variables, float* fluxes, float* ff_variable, float3 ff_flux_contribution_momentum_x, float3 ff_flux_contribution_momentum_y, float3 ff_flux_contribution_momentum_z, float3 ff_flux_contribution_density_energy)
{
	const float smoothing_coefficient = float(0.2f);

	#pragma omp parallel for default(shared) schedule(auto)
        for(int blk = 0; blk < nelr/block_length; ++blk)
        {
            int b_start = blk*block_length;
            int b_end = (blk+1)*block_length > nelr ? nelr : (blk+1)*block_length;
#pragma omp simd
	for(int i = b_start; i < b_end; ++i)
	{
                float density_i = variables[i + VAR_DENSITY*nelr];
		float3 momentum_i;
		momentum_i.x = variables[i + (VAR_MOMENTUM+0)*nelr];
		momentum_i.y = variables[i + (VAR_MOMENTUM+1)*nelr];
		momentum_i.z = variables[i + (VAR_MOMENTUM+2)*nelr];

		float density_energy_i = variables[i + VAR_DENSITY_ENERGY*nelr];

		float3 velocity_i;             				 compute_velocity(density_i, momentum_i, velocity_i);
		float speed_sqd_i                          = compute_speed_sqd(velocity_i);
		float speed_i                              = std::sqrt(speed_sqd_i);
		float pressure_i                           = compute_pressure(density_i, density_energy_i, speed_sqd_i);
		float speed_of_sound_i                     = compute_speed_of_sound(density_i, pressure_i);
		float3 flux_contribution_i_momentum_x, flux_contribution_i_momentum_y, flux_contribution_i_momentum_z;
		float3 flux_contribution_i_density_energy;
		compute_flux_contribution(density_i, momentum_i, density_energy_i, pressure_i, velocity_i, flux_contribution_i_momentum_x, flux_contribution_i_momentum_y, flux_contribution_i_momentum_z, flux_contribution_i_density_energy);

		float flux_i_density = float(0.0f);
		float3 flux_i_momentum;
		flux_i_momentum.x = float(0.0f);
		flux_i_momentum.y = float(0.0f);
		flux_i_momentum.z = float(0.0f);
		float flux_i_density_energy = float(0.0f);

		float3 velocity_nb;
		float density_nb, density_energy_nb;
		float3 momentum_nb;
		float3 flux_contribution_nb_momentum_x, flux_contribution_nb_momentum_y, flux_contribution_nb_momentum_z;
		float3 flux_contribution_nb_density_energy;
		float speed_sqd_nb, speed_of_sound_nb, pressure_nb;
#pragma unroll
		for(int j = 0; j < NNB; j++)
		{
                        float3 normal; float normal_len;
		        float factor;

			int nb = elements_surrounding_elements[i + j*nelr];
			normal.x = normals[i + (j + 0*NNB)*nelr];
			normal.y = normals[i + (j + 1*NNB)*nelr];
			normal.z = normals[i + (j + 2*NNB)*nelr];
			normal_len = std::sqrt(normal.x*normal.x + normal.y*normal.y + normal.z*normal.z);

			if(nb >= 0) 	// a legitimate neighbor
			{
				density_nb =        variables[nb + VAR_DENSITY*nelr];
				momentum_nb.x =     variables[nb + (VAR_MOMENTUM+0)*nelr];
				momentum_nb.y =     variables[nb + (VAR_MOMENTUM+1)*nelr];
				momentum_nb.z =     variables[nb + (VAR_MOMENTUM+2)*nelr];
				density_energy_nb = variables[nb + VAR_DENSITY_ENERGY*nelr];
													compute_velocity(density_nb, momentum_nb, velocity_nb);
				speed_sqd_nb                      = compute_speed_sqd(velocity_nb);
				pressure_nb                       = compute_pressure(density_nb, density_energy_nb, speed_sqd_nb);
				speed_of_sound_nb                 = compute_speed_of_sound(density_nb, pressure_nb);
													compute_flux_contribution(density_nb, momentum_nb, density_energy_nb, pressure_nb, velocity_nb, flux_contribution_nb_momentum_x, flux_contribution_nb_momentum_y, flux_contribution_nb_momentum_z, flux_contribution_nb_density_energy);

				// artificial viscosity
				factor = -normal_len*smoothing_coefficient*float(0.5f)*(speed_i + std::sqrt(speed_sqd_nb) + speed_of_sound_i + speed_of_sound_nb);
				flux_i_density += factor*(density_i-density_nb);
				flux_i_density_energy += factor*(density_energy_i-density_energy_nb);
				flux_i_momentum.x += factor*(momentum_i.x-momentum_nb.x);
				flux_i_momentum.y += factor*(momentum_i.y-momentum_nb.y);
				flux_i_momentum.z += factor*(momentum_i.z-momentum_nb.z);

				// accumulate cell-centered fluxes
				factor = float(0.5f)*normal.x;
				flux_i_density += factor*(momentum_nb.x+momentum_i.x);
				flux_i_density_energy += factor*(flux_contribution_nb_density_energy.x+flux_contribution_i_density_energy.x);
				flux_i_momentum.x += factor*(flux_contribution_nb_momentum_x.x+flux_contribution_i_momentum_x.x);
				flux_i_momentum.y += factor*(flux_contribution_nb_momentum_y.x+flux_contribution_i_momentum_y.x);
				flux_i_momentum.z += factor*(flux_contribution_nb_momentum_z.x+flux_contribution_i_momentum_z.x);

				factor = float(0.5f)*normal.y;
				flux_i_density += factor*(momentum_nb.y+momentum_i.y);
				flux_i_density_energy += factor*(flux_contribution_nb_density_energy.y+flux_contribution_i_density_energy.y);
				flux_i_momentum.x += factor*(flux_contribution_nb_momentum_x.y+flux_contribution_i_momentum_x.y);
				flux_i_momentum.y += factor*(flux_contribution_nb_momentum_y.y+flux_contribution_i_momentum_y.y);
				flux_i_momentum.z += factor*(flux_contribution_nb_momentum_z.y+flux_contribution_i_momentum_z.y);

				factor = float(0.5f)*normal.z;
				flux_i_density += factor*(momentum_nb.z+momentum_i.z);
				flux_i_density_energy += factor*(flux_contribution_nb_density_energy.z+flux_contribution_i_density_energy.z);
				flux_i_momentum.x += factor*(flux_contribution_nb_momentum_x.z+flux_contribution_i_momentum_x.z);
				flux_i_momentum.y += factor*(flux_contribution_nb_momentum_y.z+flux_contribution_i_momentum_y.z);
				flux_i_momentum.z += factor*(flux_contribution_nb_momentum_z.z+flux_contribution_i_momentum_z.z);
			}
			else if(nb == -1)	// a wing boundary
			{
				flux_i_momentum.x += normal.x*pressure_i;
				flux_i_momentum.y += normal.y*pressure_i;
				flux_i_momentum.z += normal.z*pressure_i;
			}
			else if(nb == -2) // a far field boundary
			{
				factor = float(0.5f)*normal.x;
				flux_i_density += factor*(ff_variable[VAR_MOMENTUM+0]+momentum_i.x);
				flux_i_density_energy += factor*(ff_flux_contribution_density_energy.x+flux_contribution_i_density_energy.x);
				flux_i_momentum.x += factor*(ff_flux_contribution_momentum_x.x + flux_contribution_i_momentum_x.x);
				flux_i_momentum.y += factor*(ff_flux_contribution_momentum_y.x + flux_contribution_i_momentum_y.x);
				flux_i_momentum.z += factor*(ff_flux_contribution_momentum_z.x + flux_contribution_i_momentum_z.x);

				factor = float(0.5f)*normal.y;
				flux_i_density += factor*(ff_variable[VAR_MOMENTUM+1]+momentum_i.y);
				flux_i_density_energy += factor*(ff_flux_contribution_density_energy.y+flux_contribution_i_density_energy.y);
				flux_i_momentum.x += factor*(ff_flux_contribution_momentum_x.y + flux_contribution_i_momentum_x.y);
				flux_i_momentum.y += factor*(ff_flux_contribution_momentum_y.y + flux_contribution_i_momentum_y.y);
				flux_i_momentum.z += factor*(ff_flux_contribution_momentum_z.y + flux_contribution_i_momentum_z.y);

				factor = float(0.5f)*normal.z;
				flux_i_density += factor*(ff_variable[VAR_MOMENTUM+2]+momentum_i.z);
				flux_i_density_energy += factor*(ff_flux_contribution_density_energy.z+flux_contribution_i_density_energy.z);
				flux_i_momentum.x += factor*(ff_flux_contribution_momentum_x.z + flux_contribution_i_momentum_x.z);
				flux_i_momentum.y += factor*(ff_flux_contribution_momentum_y.z + flux_contribution_i_momentum_y.z);
				flux_i_momentum.z += factor*(ff_flux_contribution_momentum_z.z + flux_contribution_i_momentum_z.z);

			}
                }
		fluxes[i + VAR_DENSITY*nelr] = flux_i_density;
		fluxes[i + (VAR_MOMENTUM+0)*nelr] = flux_i_momentum.x;
		fluxes[i + (VAR_MOMENTUM+1)*nelr] = flux_i_momentum.y;
		fluxes[i + (VAR_MOMENTUM+2)*nelr] = flux_i_momentum.z;
		fluxes[i + VAR_DENSITY_ENERGY*nelr] = flux_i_density_energy;
                
	}
        }
}

void time_step(int j, int nelr, float* old_variables, float* variables, float* step_factors, float* fluxes)
{
    #pragma omp parallel for  default(shared) schedule(auto)
    for(int blk = 0; blk < nelr/block_length; ++blk)
    {
        int b_start = blk*block_length;
        int b_end = (blk+1)*block_length > nelr ? nelr : (blk+1)*block_length;
        #pragma omp simd
        for(int i = b_start; i < b_end; ++i)
        {
            float factor = step_factors[i]/float(RK+1-j);

            variables[i + VAR_DENSITY*nelr] = old_variables[i + VAR_DENSITY*nelr] + factor*fluxes[i + VAR_DENSITY*nelr];
            variables[i + (VAR_MOMENTUM+0)*nelr] = old_variables[i + (VAR_MOMENTUM+0)*nelr] + factor*fluxes[i + (VAR_MOMENTUM+0)*nelr];
            variables[i + (VAR_MOMENTUM+1)*nelr] = old_variables[i + (VAR_MOMENTUM+1)*nelr] + factor*fluxes[i + (VAR_MOMENTUM+1)*nelr];
            variables[i + (VAR_MOMENTUM+2)*nelr] = old_variables[i + (VAR_MOMENTUM+2)*nelr] + factor*fluxes[i + (VAR_MOMENTUM+2)*nelr];
            variables[i + VAR_DENSITY_ENERGY*nelr] = old_variables[i + VAR_DENSITY_ENERGY*nelr] + factor*fluxes[i + VAR_DENSITY_ENERGY*nelr];

        }
    }
}
#ifdef OMP_OFFLOAD
#pragma omp end declare target
#endif
// ---- main(), lines 381-459, unchanged, wrapped in setup() ----
struct Setup {
    float ff_variable[NVAR];
    float3 ff_flux_contribution_momentum_x, ff_flux_contribution_momentum_y, ff_flux_contribution_momentum_z, ff_flux_contribution_density_energy;
    int nel, nelr;
    float* areas;
    int* elements_surrounding_elements;
    float* normals;
};
static void setup(const char* data_file_name, Setup& S)
{
        float ff_variable[NVAR];
        float3 ff_flux_contribution_momentum_x, ff_flux_contribution_momentum_y, ff_flux_contribution_momentum_z, ff_flux_contribution_density_energy;

	// set far field conditions
	{
		const float angle_of_attack = float(3.1415926535897931 / 180.0f) * float(deg_angle_of_attack);

		ff_variable[VAR_DENSITY] = float(1.4);

		float ff_pressure = float(1.0f);
		float ff_speed_of_sound = sqrt(GAMMA*ff_pressure / ff_variable[VAR_DENSITY]);
		float ff_speed = float(ff_mach)*ff_speed_of_sound;

		float3 ff_velocity;
		ff_velocity.x = ff_speed*float(cos((float)angle_of_attack));
		ff_velocity.y = ff_speed*float(sin((float)angle_of_attack));
		ff_velocity.z = 0.0f;

		ff_variable[VAR_MOMENTUM+0] = ff_variable[VAR_DENSITY] * ff_velocity.x;
		ff_variable[VAR_MOMENTUM+1] = ff_variable[VAR_DENSITY] * ff_velocity.y;
		ff_variable[VAR_MOMENTUM+2] = ff_variable[VAR_DENSITY] * ff_velocity.z;

		ff_variable[VAR_DENSITY_ENERGY] = ff_variable[VAR_DENSITY]*(float(0.5f)*(ff_speed*ff_speed)) + (ff_pressure / float(GAMMA-1.0f));

		float3 ff_momentum;
		ff_momentum.x = *(ff_variable+VAR_MOMENTUM+0);
		ff_momentum.y = *(ff_variable+VAR_MOMENTUM+1);
		ff_momentum.z = *(ff_variable+VAR_MOMENTUM+2);
		compute_flux_contribution(ff_variable[VAR_DENSITY], ff_momentum, ff_variable[VAR_DENSITY_ENERGY], ff_pressure, ff_velocity, ff_flux_contribution_momentum_x, ff_flux_contribution_momentum_y, ff_flux_contribution_momentum_z, ff_flux_contribution_density_energy);
	}
	int nel;
	int nelr;


	// read in domain geometry
	float* areas;
	int* elements_surrounding_elements;
	float* normals;
	{
		std::ifstream file(data_file_name);

		file >> nel;
		nelr = block_length*((nel / block_length )+ std::min(1, nel % block_length));

		areas = new float[nelr];
		elements_surrounding_elements = new int[nelr*NNB];
		normals = new float[NDIM*NNB*nelr];

		// read in data
		for(int i = 0; i < nel; i++)
		{
			file >> areas[i];
			for(int j = 0; j < NNB; j++)
			{
				file >> elements_surrounding_elements[i + j*nelr];
				if(elements_surrounding_elements[i+j*nelr] < 0) elements_surrounding_elements[i+j*nelr] = -1;
				elements_surrounding_elements[i + j*nelr]--; //it's coming in with Fortran numbering

				for(int k = 0; k < NDIM; k++)
				{
					file >>  normals[i + (j + k*NNB)*nelr];
					normals[i + (j + k*NNB)*nelr] = -normals[i + (j + k*NNB)*nelr];
				}
			}
		}

		// fill in remaining data
		int last = nel-1;
		for(int i = nel; i < nelr; i++)
		{
			areas[i] = areas[last];
			for(int j = 0; j < NNB; j++)
			{
				// duplicate the last element
				elements_surrounding_elements[i + j*nelr] = elements_surrounding_elements[last + j*nelr];
				for(int k = 0; k < NDIM; k++) normals[i + (j + k*NNB)*nelr] = normals[last + (j + k*NNB)*nelr];
			}
		}
	}
	for(int v = 0; v < NVAR; v++) S.ff_variable[v] = ff_variable[v];
	S.ff_flux_contribution_momentum_x = ff_flux_contribution_momentum_x;
	S.ff_flux_contribution_momentum_y = ff_flux_contribution_momentum_y;
	S.ff_flux_contribution_momentum_z = ff_flux_contribution_momentum_z;
	S.ff_flux_contribution_density_energy = ff_flux_contribution_density_energy;
	S.nel = nel; S.nelr = nelr; S.areas = areas; S.elements_surrounding_elements = elements_surrounding_elements; S.normals = normals;
}
// one iteration of Rodinia's main loop: the loop body, lines 480-489, unchanged
static void rodinia_iteration(Setup& S, float* variables, float* old_variables, float* fluxes, float* step_factors)
{
	const int nelr = S.nelr;
	float* areas = S.areas;
	int* elements_surrounding_elements = S.elements_surrounding_elements;
	float* normals = S.normals;
	float* ff_variable = S.ff_variable;
	float3 ff_flux_contribution_momentum_x = S.ff_flux_contribution_momentum_x, ff_flux_contribution_momentum_y = S.ff_flux_contribution_momentum_y, ff_flux_contribution_momentum_z = S.ff_flux_contribution_momentum_z, ff_flux_contribution_density_energy = S.ff_flux_contribution_density_energy;
                copy<float>(old_variables, variables, nelr*NVAR);

		// for the first iteration we compute the time step
		compute_step_factor(nelr, variables, areas, step_factors);

		for(int j = 0; j < RK; j++)
		{
			compute_flux(nelr, elements_surrounding_elements, normals, variables, fluxes, ff_variable, ff_flux_contribution_momentum_x, ff_flux_contribution_momentum_y, ff_flux_contribution_momentum_z, ff_flux_contribution_density_energy);
			time_step(j, nelr, old_variables, variables, step_factors, fluxes);
		}
}
}  // namespace rodinia

// ---------------------------------------------------------------------------
// Comparison (suite code below this line)
// ---------------------------------------------------------------------------

// Mesh in Rodinia's file format: number of cells; per cell its volume ("area"), then
// per face the neighbour (Fortran numbering: cell + 1; 0 = wall, -1 = far field) and the
// face normal with Rodinia's sign (Rodinia negates it when reading)
static void write_rodinia_mesh(const MeshHost& m, const char* path) {
    FILE* f = fopen(path, "w");
    if (!f) { perror(path); exit(2); }
    const size_t nel = m.nel;
    fprintf(f, "%d\n", m.nel);
    for (size_t i = 0; i < nel; ++i) {
        fprintf(f, "%.9g", (double)(float)m.vol[i]);
        for (int j = 0; j < CFD_NF; ++j) {
            const int n = m.nb[i + j * nel];
            fprintf(f, " %d", n >= 0 ? n + 1 : n == -1 ? 0 : -1);
            for (int k = 0; k < 3; ++k) fprintf(f, " %.9g", -(double)(float)m.nrm[i + (j + k * CFD_NF) * nel]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
}

static FarField<float> far_field_of(const rodinia::Setup& S) {
    FarField<float> f;
    for (int v = 0; v < CFD_NV; ++v) f.var[v] = S.ff_variable[v];
    const rodinia::float3* src[4] = {&S.ff_flux_contribution_momentum_x, &S.ff_flux_contribution_momentum_y,
                                     &S.ff_flux_contribution_momentum_z, &S.ff_flux_contribution_density_energy};
    float* dst[4] = {f.fmx, f.fmy, f.fmz, f.fde};
    for (int k = 0; k < 4; ++k) { dst[k][0] = src[k]->x; dst[k][1] = src[k]->y; dst[k][2] = src[k]->z; }
    return f;
}

int main(int argc, char** argv) {
    unsigned long long cubes = 24, K = 100;
    const char* order = "ordered";
    const char* mesh_file = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--cubes")) { if (!parse_ull(argv[i + 1], &cubes) || cubes < 8 || cubes > 160) { fprintf(stderr, "invalid --cubes\n"); return 2; } }
        else if (!strcmp(argv[i], "--iters")) { if (!parse_ull(argv[i + 1], &K) || K > 100000) { fprintf(stderr, "invalid --iters\n"); return 2; } }
        else if (!strcmp(argv[i], "--order")) order = argv[i + 1];
        else if (!strcmp(argv[i], "--mesh")) mesh_file = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    const double u = std::ldexp(1.0, -24);
    bool ok = true;

    // ---- step 0: mesh ----
    MeshHost m;
    rodinia::Setup S;
    if (!mesh_file) {
        m = make_mesh((int)cubes, !strcmp(order, "random"));
        const char* path = "cfd_compare_mesh.txt";
        write_rodinia_mesh(m, path);
        rodinia::setup(path, S);
        size_t diff = (S.nel != m.nel);
        for (size_t i = 0; !diff && i < (size_t)m.nel; ++i) {
            diff += S.areas[i] != (float)m.vol[i];
            for (int j = 0; j < CFD_NF; ++j) {
                diff += S.elements_surrounding_elements[i + j * (size_t)m.nel] != m.nb[i + j * (size_t)m.nel];
                for (int k = 0; k < 3; ++k) diff += S.normals[i + (j + k * CFD_NF) * (size_t)m.nel] != (float)m.nrm[i + (j + k * CFD_NF) * (size_t)m.nel];
            }
        }
        printf("mesh: %llu^3 cubes, order %s, %d cells; written in Rodinia's format and read with Rodinia's code: %s\n",
               cubes, order, m.nel, diff ? "DIFFERENT" : "identical");
        ok = ok && diff == 0;
    } else {
        rodinia::setup(mesh_file, S);
        m.nel = S.nel;
        const size_t nel = S.nel;
        m.vol.assign(S.areas, S.areas + nel);
        m.nb.assign(S.elements_surrounding_elements, S.elements_surrounding_elements + CFD_NF * nel);
        m.nrm.assign(S.normals, S.normals + 3 * CFD_NF * nel);
        printf("mesh: Rodinia file %s, %d cells\n", mesh_file, S.nel);
    }
    const int nel = m.nel;
    const size_t nv = (size_t)CFD_NV * nel;
    const FarField<float> ffS = far_field_of(S);

    // ---- step 1: K iterations from the uniform start in both ----
    std::vector<float> var_r(nv), old_r(nv), flux_r(nv), step_r(nel);
    for (int v = 0; v < CFD_NV; ++v) for (int i = 0; i < nel; ++i) var_r[i + (size_t)v * nel] = S.ff_variable[v];
    CfdDevice<float> d = to_device<float>(m);
    d.ff = ffS;
    HIP_CHECK(hipMemcpy(d.var, var_r.data(), nv * sizeof(float), hipMemcpyHostToDevice));
    for (unsigned long long k = 0; k < K; ++k) {
        rodinia::rodinia_iteration(S, var_r.data(), old_r.data(), flux_r.data(), step_r.data());
        iteration<float>(d);
    }
    HIP_CHECK(hipGetLastError());
    std::vector<float> var_g(nv);
    HIP_CHECK(hipMemcpy(var_g.data(), d.var, nv * sizeof(float), hipMemcpyDeviceToHost));
    {
        double worst_rel = 0;                          // largest |difference| / largest |value|, per variable
        int finite_r = 1, finite_g = 1;
        printf("(1) after %llu iterations from the uniform start, suite vs. Rodinia (reported only):\n", K);
        const char* names[5] = {"density", "momentum x", "momentum y", "momentum z", "energy"};
        for (int v = 0; v < CFD_NV; ++v) {
            long double dd = 0, nr = 0;
            double vmax = 0, dmax = 0;
            for (int i = 0; i < nel; ++i) {
                const float r = var_r[i + (size_t)v * nel], g = var_g[i + (size_t)v * nel];
                finite_r &= std::isfinite(r); finite_g &= std::isfinite(g);
                dd += (long double)(g - r) * (g - r); nr += (long double)r * r;
                vmax = std::max(vmax, (double)std::fabs(r));
                dmax = std::max(dmax, (double)std::fabs(g - r));
            }
            if (vmax > 0) worst_rel = std::max(worst_rel, dmax / vmax);
            printf("    %-11s normwise relative difference %.3g\n", names[v], (double)sqrtl(dd / std::max(nr, (long double)1e-300)));
        }
        printf("    largest difference relative to the largest value of its variable %.3g; finite: Rodinia %d, suite %d\n", worst_rel, finite_r, finite_g);
        if (!finite_r || !finite_g) { printf("    state not finite: choose fewer iterations\n"); ok = false; }
    }

    // ---- step 2: each kernel once from Rodinia's state, same input ----
    const dim3 grid((nel + CFD_THREADS - 1) / CFD_THREADS), block(CFD_THREADS);
    std::vector<float> nrm_f(m.nrm.size());
    for (size_t k = 0; k < nrm_f.size(); ++k) nrm_f[k] = (float)m.nrm[k];
    HIP_CHECK(hipMemcpy(d.var, var_r.data(), nv * sizeof(float), hipMemcpyHostToDevice));

    // flux
    rodinia::compute_flux(nel, S.elements_surrounding_elements, S.normals, var_r.data(), flux_r.data(), S.ff_variable,
                          S.ff_flux_contribution_momentum_x, S.ff_flux_contribution_momentum_y,
                          S.ff_flux_contribution_momentum_z, S.ff_flux_contribution_density_energy);
    launch_flux<float>(d);
    HIP_CHECK(hipGetLastError());
    std::vector<float> flux_g(nv);
    HIP_CHECK(hipMemcpy(flux_g.data(), d.flux, nv * sizeof(float), hipMemcpyDeviceToHost));
    {
        double w_pair = 0, w_g = 0, w_r = 0;
        size_t fail = 0, bitwise = 0;
        for (int i = 0; i < nel; ++i) {
            LD ref[CFD_NV], as[CFD_NV];
            int nt;
            flux_ref<float>(i, nel, m.nb.data(), nrm_f.data(), var_r.data(), ffS, ref, as, &nt);
            for (int v = 0; v < CFD_NV; ++v) {
                const double tol = cfd_tolerance(nt, (double)as[v], u);
                const double g = flux_g[i + (size_t)v * nel], r = flux_r[i + (size_t)v * nel];
                bitwise += (g == r);
                const double dp = std::fabs(g - r), dg = std::fabs(g - (double)ref[v]), dr = std::fabs(r - (double)ref[v]);
                if (tol > 0) { w_pair = std::max(w_pair, dp / (2 * tol)); w_g = std::max(w_g, dg / tol); w_r = std::max(w_r, dr / tol); }
                if (!(dp <= 2 * tol) || !(dg <= tol) || !(dr <= tol)) ++fail;
            }
        }
        printf("(2) flux, %zu values: bitwise equal %zu (%.1f %%); suite vs. Rodinia %.1f %% of 2 tol; vs. long double: suite %.1f %%, Rodinia %.1f %% of tol; failures %zu\n",
               nv, bitwise, 100.0 * bitwise / nv, 100 * w_pair, 100 * w_g, 100 * w_r, fail);
        ok = ok && fail == 0;
    }

    // step factor
    rodinia::compute_step_factor(nel, var_r.data(), S.areas, step_r.data());
    hipLaunchKernelGGL(cfd_step_factor_kernel<float>, grid, block, 0, 0, nel, d.var, d.vol, d.step);
    HIP_CHECK(hipGetLastError());
    std::vector<float> step_g(nel);
    HIP_CHECK(hipMemcpy(step_g.data(), d.step, nel * sizeof(float), hipMemcpyDeviceToHost));
    {
        double worst = 0;
        size_t fail = 0;
        for (int i = 0; i < nel; ++i) {
            const double rel = std::fabs((double)step_g[i] - step_r[i]) / std::fabs((double)step_r[i]);
            worst = std::max(worst, rel);
            if (!(rel <= 32 * u)) ++fail;
        }
        printf("(2) step factor, %d values: largest relative difference %.3g (%.1f %% of 32 u); failures %zu\n",
               nel, worst, 100 * worst / (32 * u), fail);
        ok = ok && fail == 0;
    }

    // time step (stage 0), inputs: old = state, step and flux of Rodinia
    std::vector<float> out_r(nv);
    rodinia::time_step(0, nel, var_r.data(), out_r.data(), step_r.data(), flux_r.data());
    HIP_CHECK(hipMemcpy(d.old, var_r.data(), nv * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.step, step_r.data(), nel * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.flux, flux_r.data(), nv * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(cfd_time_step_kernel<float>, grid, block, 0, 0, 0, nel, d.old, d.var, d.step, d.flux);
    HIP_CHECK(hipGetLastError());
    std::vector<float> out_g(nv);
    HIP_CHECK(hipMemcpy(out_g.data(), d.var, nv * sizeof(float), hipMemcpyDeviceToHost));
    {
        double worst = 0;
        size_t fail = 0, bitwise = 0;
        for (int i = 0; i < nel; ++i) {
            const double fac = (double)step_r[i] / (CFD_STAGES + 1);
            for (int v = 0; v < CFD_NV; ++v) {
                const size_t k = i + (size_t)v * nel;
                const double tol = 2 * 3 * u * (std::fabs((double)var_r[k]) + std::fabs(fac * flux_r[k]));
                const double diff = std::fabs((double)out_g[k] - out_r[k]);
                bitwise += out_g[k] == out_r[k];
                if (tol > 0) worst = std::max(worst, diff / tol);
                if (!(diff <= tol)) ++fail;
            }
        }
        printf("(2) time step, %zu values: bitwise equal %zu (%.1f %%); largest difference %.1f %% of tolerance; failures %zu\n",
               nv, bitwise, 100.0 * bitwise / nv, 100 * worst, fail);
        ok = ok && fail == 0;
    }
    free_device(d);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
