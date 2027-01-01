// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "init.hpp"

template <std::floating_point T>
void read_input_file(const std::string &parameters_filename, Parameters<T> &parameters) {
	T t_f, n_e;
	Vector3<T> max_dim_mult;
	VectorInt3 num;
	int i = 0, steps, substeps, ppc, laser_count, window_move_step, use_gpu;
	
	std::string current;
	std::ifstream input_param(parameters_filename);
	if(!input_param) {
		std::fprintf(stderr, "Cannot open input parameters file!\n"); std::exit(1);
	}
	while(input_param >> current) {
		if(current == "t_f") {
			if(input_param >> t_f) i++;
		} else if(current == "steps") {
			if(input_param >> steps) i++;
		} else if(current == "num_x") {
			if(input_param >> num[0]) i++;
		} else if(current == "num_y") {
			if(input_param >> num[1]) i++;
		} else if(current == "num_z") {
			if(input_param >> num[2]) i++;
		} else if(current == "use_gpu") {
			if(input_param >> use_gpu) i++;
		} else if(current == "substeps") {
			if(input_param >> substeps) i++;
		} else if(current == "laser_count") {
			if(input_param >> laser_count) i++;
		} else if(current == "max_dim_mult_x") {
			if(input_param >> max_dim_mult[0]) i++;
		} else if(current == "max_dim_mult_y") {
			if(input_param >> max_dim_mult[1]) i++;
		} else if(current == "max_dim_mult_z") {
			if(input_param >> max_dim_mult[2]) i++;
		} else if(current == "n_e") {
			if(input_param >> n_e) i++;
		} else if(current == "ppc") {
			if(input_param >> ppc) i++;
		}else if(current == "window_move_step") {
			if(input_param >> window_move_step) i++;
		}
	}
	if(i != input_file_count) {
		std::fprintf(stderr, "Invalid input parameters file!\n"); std::exit(1);
	}
	parameters = Parameters(t_f, n_e, num, steps, substeps, ppc, laser_count, window_move_step, max_dim_mult, static_cast<bool>(use_gpu));
}

template <std::floating_point T>
void read_lasers_file(const std::string &lasers_filename, std::vector<Laser<T>> &lasers, Parameters<T> &parameters) {
	Vector3<T> r0;
	int laser_count = parameters.laser_count, i = 0, j = 0, p, m;
	T a0, tau, psi, phi, theta, omega, w0_mult, zeta_x_real, zeta_x_imag, zeta_y_real, zeta_y_imag;
	
	std::string current;
	std::ifstream input_lasers(lasers_filename);
	if(!input_lasers) {
		std::fprintf(stderr, "Cannot open laser parameters file!\n"); std::exit(1);
	}
	while(input_lasers >> current) {
		if(current == "p") {
			if(input_lasers >> p) i++;
		} else if(current == "m") {
			if(input_lasers >> m) i++;
		} else if(current == "a0") {
			if(input_lasers >> a0) i++;
		} else if(current == "tau") {
			if(input_lasers >> tau) i++;
		} else if(current == "phi") {
			if(input_lasers >> phi) i++;
		} else if(current == "psi") {
			if(input_lasers >> psi) i++;
		} else if(current == "theta") {
			if(input_lasers >> theta) i++;
		} else if(current == "omega") {
			if(input_lasers >> omega) i++;
		} else if(current == "r0_x") {
			if(input_lasers >> r0[0]) i++;
		} else if(current == "r0_y") {
			if(input_lasers >> r0[1]) i++;
		} else if(current == "r0_z") {
			if(input_lasers >> r0[2]) i++;
		} else if(current == "w0_mult") {
			if(input_lasers >> w0_mult) i++;
		} else if(current == "zeta_x_real") {
			if(input_lasers >> zeta_x_real) i++;
		} else if(current == "zeta_x_imag") {
			if(input_lasers >> zeta_x_imag) i++;
		} else if(current == "zeta_y_real") {
			if(input_lasers >> zeta_y_real) i++;
		} else if(current == "zeta_y_imag") {
			if(input_lasers >> zeta_y_imag) i++;
		}
		if(i == input_laser_count) {
			i = 0; j++;
			cuda::std::complex<T> zeta_x(zeta_x_real, zeta_x_imag);
			cuda::std::complex<T> zeta_y(zeta_y_real, zeta_y_imag);
			lasers.push_back(Laser(p, m, a0, omega, w0_mult, tau, psi, zeta_x, zeta_y, r0, phi, theta));
			if(j == 1) {
				Vector3 r_max = parameters.max_dim_mult * lasers[0].w0;
				Vector3 dx = {
					T(2.0) * r_max[0] / static_cast<T>(parameters.num[0] - 1),
					T(2.0) * r_max[1] / static_cast<T>(parameters.num[1] - 1),
					T(2.0) * r_max[2] / static_cast<T>(parameters.num[2] - 1)
				};
				Vector3 inv_dx = { T(1.0) / dx[0], T(1.0) / dx[1], T(1.0) / dx[2] };
				parameters.set_domain(r_max, inv_dx, dx);
			}
		}
	}
	if(j != laser_count) {
		std::fprintf(stderr, "Invalid laser parameters file!\n"); std::exit(1);
	}
}

template void read_input_file(const std::string &parameters_filename, Parameters<double> &parameters);
template void read_lasers_file(const std::string &lasers_filename, std::vector<Laser<double>> &lasers, Parameters<double> &parameters);

template void read_input_file(const std::string &parameters_filename, Parameters<float> &parameters);
template void read_lasers_file(const std::string &lasers_filename, std::vector<Laser<float>> &lasers, Parameters<float> &parameters);
