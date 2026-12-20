// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include <span>
#include <omp.h>
#include <vector>
#include <format>
#include <cstdio>
#include <cstring>
#include <concepts>

#include "vtk.hpp"
#include "init.hpp"
#include "structs.hpp"
#include "physics.hpp"
#include "physics_gpu.hpp"
#include "higuera_cary.hpp"

template <std::floating_point T>
void simulate(const Parameters<T> &parameters, std::span<const Laser<T>> lasers, const std::string &output_directory) {
	int steps = parameters.steps, substeps = parameters.substeps;
	cuda::std::array<float, 3> diagnostics;
	bool use_gpu = parameters.use_gpu;
	T dt = parameters.tf / steps;
	
	std::string filename_diagnostics = std::format("{}/diagnostics.bin", output_directory);
	std::ofstream output_diagnostics(filename_diagnostics, std::ios::binary);
	if(!output_diagnostics) { std::fprintf(stderr, "Cannot open output diagnostics file!\n"); return; }
	
	DeviceLasers<T> device_lasers(lasers);
	Particles<T> particles_data(parameters, lasers.front());
	VectorField<T> e_data(parameters, lasers.front()), b_data(parameters, lasers.front()), j_data(parameters, lasers.front());
	ScalarField<T> lz_data(parameters, lasers.front()), rho_data(parameters, lasers.front()), rho0_data(parameters, lasers.front());
	DataVTK vtk_fields(e_data), vtk_particles(particles_data);
	
	if(use_gpu) {
		initialize_ebj_gpu(e_data, b_data, j_data, device_lasers, dt);
		cic_scatter_density_gpu(rho0_data, particles_data);
	} else {
		initialize_ebj(e_data, b_data, j_data, lasers, dt);
		cic_scatter_density(rho0_data, particles_data);
	}
	
	for(int step = 0; step < steps; step++) {
		if(use_gpu) {
			hc_push_gpu(particles_data, e_data, b_data, dt);
			ez_deposit_current_gpu(j_data, particles_data, dt);
			fdtd_update_b_gpu(b_data, e_data, dt);
			fdtd_update_e_gpu(e_data, b_data, j_data, dt);
		} else {
			hc_push(particles_data, e_data, b_data, dt);
			ez_deposit_current(j_data, particles_data, dt);
			fdtd_update_b(b_data, e_data, dt);
			fdtd_update_e(e_data, b_data, j_data, dt);
		}
		if(step % substeps == 0) {
			if(use_gpu) {
				cic_scatter_density_gpu(rho_data, particles_data);
				e_data.transfer_data_gpu_to_cpu(cudaStreamDefault);
				b_data.transfer_data_gpu_to_cpu(cudaStreamDefault);
				j_data.transfer_data_gpu_to_cpu(cudaStreamDefault);
				rho_data.transfer_data_gpu_to_cpu(cudaStreamDefault);
				particles_data.transfer_data_gpu_to_cpu(cudaStreamDefault);
				diagnostics[0] = gauss_law_gpu(e_data, rho_data, rho0_data);
				diagnostics[1] = electromagnetic_energy_gpu(e_data, b_data);
				diagnostics[2] = kinetic_energy_gpu(particles_data);
			} else {
				cic_scatter_density(rho_data, particles_data);
				diagnostics[0] = gauss_law(e_data, rho_data, rho0_data);
				diagnostics[1] = electromagnetic_energy(e_data, b_data);
				diagnostics[2] = kinetic_energy(particles_data);
			}
			
			output_diagnostics.write(reinterpret_cast<const char*>(diagnostics.data()), sizeof(float) * diagnostics.size());
			
			std::string filename_datas = std::format("{}/fields-{:04d}.vtk", output_directory, step / substeps);
			std::ofstream output_fields(filename_datas, std::ios::binary);
			if(!output_fields) { std::fprintf(stderr, "Cannot open output fields file!\n"); return; }
			
			std::string filename_particles_data = std::format("{}/particles-{:04d}.vtk", output_directory, step / substeps);
			std::ofstream output_particles_data(filename_particles_data, std::ios::binary);
			if(!output_particles_data) { std::fprintf(stderr, "Cannot open output particles file!\n"); return; }
			
			cudaDeviceSynchronize();
			output_vtk_header(output_fields, e_data);
			output_vtk_vector_field(output_fields, vtk_fields, e_data, "E");
			output_vtk_vector_field(output_fields, vtk_fields, b_data, "B");
			output_vtk_vector_field(output_fields, vtk_fields, j_data, "J");
			output_vtk_scalar_field(output_fields, vtk_fields, rho_data, "rho");
			output_vtk_particles(output_particles_data, vtk_particles, particles_data);
			std::printf("Computed step: %d/%d.\n", step, steps);
		}
	}
	if(use_gpu) {
		compute_lz_gpu(lz_data, particles_data);
		lz_data.transfer_data_gpu_to_cpu(cudaStreamDefault);
	} else compute_lz(lz_data, particles_data);
	
	std::string filename_lz = std::format("{}/lz.vtk", output_directory);
	std::ofstream output_lz(filename_lz, std::ios::binary);
	if(!output_lz) { std::fprintf(stderr, "Cannot open output Lz file!\n"); return; }
	
	cudaDeviceSynchronize();
	output_vtk_header(output_lz, lz_data);
	output_vtk_scalar_field(output_lz, vtk_fields, lz_data, "Lz");
}

template <std::floating_point T>
void start_simulation(const std::string &input_file, const std::string &input_laser, const std::string &output_directory) {
	Parameters<T> parameters;
	read_input_file(input_file, parameters);
	
	std::vector<Laser<T>> lasers;
	lasers.reserve(parameters.laser_count);
	read_lasers_file(input_laser, lasers, parameters);
	
	simulate<T>(parameters, lasers, output_directory);
}

int main(int argc, char **argv) {
	if(argc > 5) {
		std::fprintf(stderr, "%s Invalid arguments!\n", argv[0]);
		return 1;
	}
	double start_time = omp_get_wtime();
	std::printf("Simulation started.\n");
	
	if(!strcmp(argv[1], "--float"))
		start_simulation<float>(argv[2], argv[3], argv[4]);
	else
		start_simulation<double>(argv[1], argv[2], argv[3]);
	
	std::printf("Simulation ended.\n");
	std::printf("Time taken: %0.3lfs.\n", omp_get_wtime() - start_time);
	return 0;
}
