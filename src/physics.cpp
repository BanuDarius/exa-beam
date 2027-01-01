// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include <omp.h>
#include <vector>

#include "physics.hpp"
#include "math_functions.hpp"
#include "laguerre_gauss.hpp"
#include "esirkepov_zigzag.hpp"

template <std::floating_point T>
void compute_lz(ScalarField<T> &lz_data, const Particles<T> &particles_data) noexcept {
	ScalarFieldView lz = lz_data.get_cpu_view();
	ParticlesView particles = particles_data.get_cpu_view();
	int nx = lz.num[0], ny = lz.num[1], nz = lz.num[2];
	
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 0; k < nz; k++)
		for(int j = 0; j < ny; j++)
			for(int i = 0; i < nx; i++) {
				std::size_t idx = grid_idx(i, j, k, nx, ny, nz);
				T w = particles.get_weight(idx);
				Vector3 r_vec = particles.get_position(idx);
				Vector3 u_vec = particles.get_velocity(idx);
				T x = r_vec[0], y = r_vec[1];
				T ux = u_vec[0], uy = u_vec[1];
				
				T lz_c = w * m_e<T> * (x * uy - y * ux);
				
				lz.set_field(lz_c, i, j, k);
			}
}

template <std::floating_point T>
void offset_fields(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, ScalarField<T> &rho0_data, const MovingWindow<T> &moving_window) noexcept {
	VectorFieldView e = e_data.get_cpu_view(), b = b_data.get_cpu_view(), J = j_data.get_cpu_view();
	ScalarFieldView	rho0 = rho0_data.get_cpu_view();
	int nx = e.num[0], ny = e.num[1], nz = e.num[2], cell_shift = moving_window.cell_shift;
	
	#pragma omp parallel
	{
	for(int k_start = 0; k_start < nz - cell_shift; k_start += cell_shift) {
		int k_end = std::min(k_start + cell_shift, nz - cell_shift);
		#pragma omp for simd collapse(3) schedule(static)
		for(int k = k_start; k < k_end; k++)
			for(int j = 0; j < ny; j++)
				for(int i = 0; i < nx; i++) {
					int k_c = k + cell_shift;
					
					e.set_x(e.get_x(i, j, k_c), i, j, k);
					e.set_y(e.get_y(i, j, k_c), i, j, k);
					e.set_z(e.get_z(i, j, k_c), i, j, k);
					
					b.set_x(b.get_x(i, j, k_c), i, j, k);
					b.set_y(b.get_y(i, j, k_c), i, j, k);
					b.set_z(b.get_z(i, j, k_c), i, j, k);
					
					J.set_x(J.get_x(i, j, k_c), i, j, k);
					J.set_y(J.get_y(i, j, k_c), i, j, k);
					J.set_z(J.get_z(i, j, k_c), i, j, k);
					
					if(k < nz - cell_shift - 1) rho0.set_field(rho0.get_field(i, j, k_c), i, j, k);
				}
	}
	#pragma omp for simd collapse(3) schedule(static)
	for(int k = nz - cell_shift; k < nz; k++)
		for(int j = 0; j < ny; j++)
			for(int i = 0; i < nx; i++) {
				e.set_x(T(0.0), i, j, k);
				e.set_y(T(0.0), i, j, k);
				e.set_z(T(0.0), i, j, k);
				
				b.set_x(T(0.0), i, j, k);
				b.set_y(T(0.0), i, j, k);
				b.set_z(T(0.0), i, j, k);
				
				J.set_x(T(0.0), i, j, k);
				J.set_y(T(0.0), i, j, k);
				J.set_z(T(0.0), i, j, k);
			}
	#pragma omp for simd collapse(2) schedule(static)
	for(int j = 0; j < ny; j++)
		for(int i = 0; i < nx; i++) {
			e.set_x(T(0.0), i, j, 0);
			e.set_y(T(0.0), i, j, 0);
		}
	}
}

template <std::floating_point T>
void offset_particles(Particles<T> &particles_data, const MovingWindow<T> &moving_window) noexcept {
	ParticlesView particles = particles_data.get_cpu_view();
	int nx = particles.num[0], ny = particles.num[1], nz = particles.num[2], cell_shift = moving_window.cell_shift, ppc = particles.ppc;
	T dx = particles.dx[0], dy = particles.dx[1], dz = particles.dx[2], n_e = particles.n_e, particle_weight = n_e * dx * dy * dz / ppc;
	T r_max_x = particles.r_max[0], r_max_y = particles.r_max[1], r_max_z = particles.r_max[2];
	Vector3 dz_vec = { T(0.0), T(0.0), moving_window.z_shift };
	std::size_t particle_num = particles.particle_num;
	std::size_t inject_num = static_cast<std::size_t>(nx - 1) * (ny - 1) * cell_shift * ppc;
	std::vector<std::size_t> free_counts(omp_get_max_threads(), 0);
	std::vector<std::size_t> free_offsets(omp_get_max_threads(), 0);
	
	#pragma omp parallel
	{
		int thread_idx = omp_get_thread_num();
		int threads_num = omp_get_num_threads();
		std::size_t chunk = (particle_num + threads_num - 1) / threads_num;
		std::size_t idx_start = chunk * thread_idx;
		std::size_t idx_end = std::min(idx_start + chunk, particle_num);
		std::size_t local_free = 0;
		
		for(std::size_t idx = idx_start; idx < idx_end; idx++) {
			T w = particles.get_weight(idx);
			if(w == T(0.0)) { local_free++; continue; }
			Vector3 r_vec = particles.get_position(idx);
			
			if(r_vec[0] < -r_max_x || r_vec[0] >= r_max_x || r_vec[1] < -r_max_y || r_vec[1] >= r_max_y || r_vec[2] < -r_max_z || r_vec[2] >= r_max_z) {
				particles.set_weight(T(0.0), idx); local_free++; continue;
			}
			r_vec -= dz_vec;
			if(r_vec[2] < -r_max_z) {
				particles.set_weight(T(0.0), idx); local_free++;
			} else particles.set_position(r_vec, idx);
		}
		free_counts[thread_idx] = local_free;
		
		#pragma omp barrier
		#pragma omp single
		{
			std::size_t acc = 0;
			for(int t = 0; t < threads_num; t++) {
				free_offsets[t] = acc;
				acc += free_counts[t];
			}
		}
		std::size_t s_start = std::min(free_offsets[thread_idx], inject_num);
		std::size_t s_end = std::min(free_offsets[thread_idx] + local_free, inject_num);
		std::size_t cursor = idx_start;
		
		for(std::size_t s = s_start; s < s_end; s++) {
			while(cursor < idx_end && particles.get_weight(cursor) != T(0.0)) cursor++;
			std::size_t rem = s;
			int p = static_cast<int>(rem % ppc); rem /= ppc;
			int i = static_cast<int>(rem % (nx - 1)); rem /= nx - 1;
			int j = static_cast<int>(rem % (ny - 1)); rem /= ny - 1;
			int k = nz - cell_shift - 1 + static_cast<int>(rem);
			Vector3 r_vec = {
				-r_max_x + static_cast<T>(i) * dx + dx * p / ppc,
				-r_max_y + static_cast<T>(j) * dy + dy * p / ppc,
				-r_max_z + static_cast<T>(k) * dz + dz * p / ppc
			};
			particles.set_gamma(T(1.0), cursor);
			particles.set_position(r_vec, cursor);
			particles.set_velocity(zero<T>, cursor);
			particles.set_weight(particle_weight, cursor);
			cursor++;
		}
	}
}

template <std::floating_point T>
void ez_deposit_current(VectorField<T> &j_data, const Particles<T> &particles_data, T dt) noexcept {
	VectorFieldView J = j_data.get_cpu_view();
	ParticlesView particles = particles_data.get_cpu_view();
	std::size_t particle_num = particles.particle_num;
	int nx = J.num[0], ny = J.num[1], nz = J.num[2];
	
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 0; k < nz; k++)
		for(int j = 0; j < ny; j++)
			for(int i = 0; i < nx; i++) {
				J.set_x(T(0.0), i, j, k);
				J.set_y(T(0.0), i, j, k);
				J.set_z(T(0.0), i, j, k);
			}
	
	#pragma omp parallel for schedule(static)
	for(std::size_t idx = 0; idx < particle_num; idx++) {
		T w = particles.get_weight(idx);
		if(w == T(0.0)) continue;
		Vector3 r_new = particles.get_position(idx);
		Vector3 u_vec = particles.get_velocity(idx);
		T gamma = particles.get_gamma(idx);
		
		Vector3 dr = u_vec * (dt / gamma);
		Vector3 r_old = r_new - dr;
		
		Vector3 xi_old = (r_old + J.r_max) * J.inv_dx;
		Vector3 xi_new = (r_new + J.r_max) * J.inv_dx;
		
		Vector3 index_old = { std::floor(xi_old[0]), std::floor(xi_old[1]), std::floor(xi_old[2]) };
		Vector3 index_new = { std::floor(xi_new[0]), std::floor(xi_new[1]), std::floor(xi_new[2]) };
		
		Vector3 xi_relay = {
			(index_old[0] == index_new[0]) ? xi_new[0] : std::max(index_old[0], index_new[0]),
			(index_old[1] == index_new[1]) ? xi_new[1] : std::max(index_old[1], index_new[1]),
			(index_old[2] == index_new[2]) ? xi_new[2] : std::max(index_old[2], index_new[2])
		};
		
		Vector3 S_old = one<T> - (xi_old - index_old);
		Vector3 S_old_relay = one<T> - (xi_relay - index_old);
		Vector3 dxi_old = xi_relay - xi_old;
		
		Vector3 S_new = one<T> - (xi_new - index_new);
		Vector3 S_new_relay = one<T> - (xi_relay - index_new);
		Vector3 dxi_new = xi_new - xi_relay;
		
		T q_dt = w * e_0<T> / dt;
		Mat2x2<T> Wx1{}, Wy1{}, Wz1{}, Jx1{}, Jy1{}, Jz1{};
		ez_segment_w(Wx1, Wy1, Wz1, S_old, S_old_relay, dxi_old);
		ez_segment_j(Jx1, Jy1, Jz1, Wx1, Wy1, Wz1, dxi_old, J.inv_dx, q_dt);
		ez_sum_j(J, Jx1, Jy1, Jz1, index_old, dxi_old);
		
		if(index_old[0] != index_new[0] || index_old[1] != index_new[1] || index_old[2] != index_new[2]) {
			Mat2x2<T> Wx2{}, Wy2{}, Wz2{}, Jx2{}, Jy2{}, Jz2{};
			ez_segment_w(Wx2, Wy2, Wz2, S_new_relay, S_new, dxi_new);
			ez_segment_j(Jx2, Jy2, Jz2, Wx2, Wy2, Wz2, dxi_new, J.inv_dx, q_dt);
			ez_sum_j(J, Jx2, Jy2, Jz2, index_new, dxi_new);
		}
	}
}

template <std::floating_point T>
void cic_scatter_density(ScalarField<T> &rho_data, const Particles<T> &particles_data) noexcept {
	ScalarFieldView rho = rho_data.get_cpu_view();
	ParticlesView particles = particles_data.get_cpu_view();
	int nx = rho.num[0], ny = rho.num[1], nz = rho.num[2];
	T qdV = e_0<T> * rho.inv_dx[0] * rho.inv_dx[1] * rho.inv_dx[2];
	std::size_t particle_num = particles.particle_num;
	
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 0; k < nz; k++)
		for(int j = 0; j < ny; j++)
			for(int i = 0; i < nx; i++)
				rho.set_field(T(0.0), i, j, k);
	
	#pragma omp parallel for schedule(static)
	for(std::size_t idx = 0; idx < particle_num; idx++) {
		T w = particles.get_weight(idx);
		if(w == T(0.0)) continue;
		
		Vector3 r_vec = particles.get_position(idx);
		Vector3 xi = (r_vec + rho.r_max) * rho.inv_dx;
		if(xi[0] < T(0.0) || xi[0] >= static_cast<T>(nx - 1)
			|| xi[1] < T(0.0) || xi[1] >= static_cast<T>(ny - 1)
			|| xi[2] < T(0.0) || xi[2] >= static_cast<T>(nz - 1)) continue;
		Vector3 base_index = { std::floor(xi[0]), std::floor(xi[1]), std::floor(xi[2]) };
		
		Vector3 one = { T(1.0), T(1.0), T(1.0) };
		Vector3 delta = xi - base_index;
		Vector3 w0 = one - delta;
		Vector3 w1 = delta;
		
		T f00 = w0[1] * w0[2];
		T f10 = w1[1] * w0[2];
		T f01 = w0[1] * w1[2];
		T f11 = w1[1] * w1[2];
		
		T rho_w = w * qdV;
		T w000 = rho_w * w0[0] * f00, w001 = rho_w * w0[0] * f01;
		T w010 = rho_w * w0[0] * f10, w011 = rho_w * w0[0] * f11;
		T w100 = rho_w * w1[0] * f00, w101 = rho_w * w1[0] * f01;
		T w110 = rho_w * w1[0] * f10, w111 = rho_w * w1[0] * f11;
		
		int i0 = static_cast<int>(base_index[0]);
		int j0 = static_cast<int>(base_index[1]);
		int k0 = static_cast<int>(base_index[2]);
		
		
		rho.atomic_add(w000, i0, j0, k0);
		rho.atomic_add(w100, i0 + 1, j0, k0);
		rho.atomic_add(w010, i0, j0 + 1, k0);
		rho.atomic_add(w110, i0 + 1, j0 + 1, k0);
		rho.atomic_add(w001, i0, j0, k0 + 1);
		rho.atomic_add(w101, i0 + 1, j0, k0 + 1);
		rho.atomic_add(w011, i0, j0 + 1, k0 + 1);
		rho.atomic_add(w111, i0 + 1, j0 + 1, k0 + 1);
	}
}

template <std::floating_point T>
T electromagnetic_energy(const VectorField<T> &e_data, const VectorField<T> &b_data) noexcept {
	VectorFieldView e = e_data.get_cpu_view(), b = b_data.get_cpu_view();
	
	T energy_em = T(0.0);
	T dV = e.dx[0] * e.dx[1] * e.dx[2];
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];
	
	#pragma omp parallel for simd collapse(3) schedule(static) reduction(+:energy_em)
	for(int k = 0; k < nz; k++)
		for(int j = 0; j < ny; j++)
			for(int i = 0; i < nx; i++) {
				Vector3 e_vec = e.get_vector(i, j, k), b_vec = b.get_vector(i, j, k);
				energy_em += T(0.5) * (dot(e_vec, e_vec) + c2<T> * dot(b_vec, b_vec));
			}
	return energy_em * dV / (T(4.0) * pi<T>);
}

template <std::floating_point T>
T kinetic_energy(const Particles<T> &particle_data) noexcept {
	ParticlesView particles = particle_data.get_cpu_view();
	
	T energy_kin = T(0.0);
	std::size_t particle_num = particles.particle_num;
	
	#pragma omp parallel for simd schedule(static) reduction(+:energy_kin)
	for(std::size_t idx = 0; idx < particle_num; idx++) {
		T w = particles.get_weight(idx);
		T gamma = particles.get_gamma(idx);
		energy_kin += w * (gamma - T(1.0)) * m_e<T> * c2<T>;
	}
	return energy_kin;
}

template <std::floating_point T>
T gauss_law(const VectorField<T> &e_data, const ScalarField<T> &rho_data, const ScalarField<T> &rho0_data) noexcept {
	VectorFieldView e = e_data.get_cpu_view();
	ScalarFieldView rho = rho_data.get_cpu_view(), rho0 = rho0_data.get_cpu_view();
	
	T sum = T(0.0);
	int nx = e.num[0], ny = e.num[1], nz = e.num[2], num_points = (nx - 2) * (ny - 2) * (nz - 2);
	T inv_dx = e.inv_dx[0], inv_dy = e.inv_dx[1], inv_dz = e.inv_dx[2];
	
	#pragma omp parallel for simd collapse(3) schedule(static) reduction(+:sum)
	for(int k = 1; k < nz - 1; k++)
		for(int j = 1; j < ny - 1; j++)
			for(int i = 1; i < nx - 1; i++) {
				T e_x = e.get_x(i, j, k);
				T e_y = e.get_y(i, j, k);
				T e_z = e.get_z(i, j, k);
				
				T dxEx = inv_dx * (e_x - e.get_x(i - 1, j, k));
				T dyEy = inv_dy * (e_y - e.get_y(i, j - 1, k));
				T dzEz = inv_dz * (e_z - e.get_z(i, j, k - 1));
				
				T divE = dxEx + dyEy + dzEz;
				T rho_c = T(4.0) * pi<T> * (rho.get_field(i, j, k) - rho0.get_field(i, j, k));
				T diff = divE - rho_c;
				sum += diff * diff;
			}
	return std::sqrt(sum / static_cast<T>(num_points));
}

template <std::floating_point T>
void initialize_ebj(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, std::span<const Laser<T>> lasers, T dt) noexcept {
	VectorFieldView e = e_data.get_cpu_view(), b = b_data.get_cpu_view(), J = j_data.get_cpu_view();
	
	T dx = e.dx[0], dy = e.dx[1], dz = e.dx[2];
	T r_max_x = e.r_max[0], r_max_y = e.r_max[1], r_max_z = e.r_max[2];
	int nx = e.num[0], ny = e.num[1], nz = e.num[2], num_lasers = lasers.size();
	
	#pragma omp parallel for collapse(3) schedule(static)
	for(int k = 0; k < nz; k++)
		for(int j = 0; j < ny; j++)
			for(int i = 0; i < nx; i++) {
				T x = -r_max_x + static_cast<T>(i) * dx;
				T y = -r_max_y + static_cast<T>(j) * dy;
				T z = -r_max_z + static_cast<T>(k) * dz;
				
				Vector3 r_vec_global = { x + dx * T(0.5), y, z };
				T e_x = T(0.0);
				if(i < nx - 1 && j < ny - 1 && j > 0 && k < nz - 1 && k > 0)
					for(int q = 0; q < num_lasers; q++) {
						Vector3 r_vec_local = lasers[q].pos_global_to_local(r_vec_global);
						Vector3 e_vec_local = lg_compute_e(lasers[q], r_vec_local, T(0.0));
						e_x += lasers[q].vec_local_to_global(e_vec_local)[0];
					}
				e.set_x(e_x, i, j, k);
				J.set_x(T(0.0), i, j, k);
				
				r_vec_global = { x, y + dy * T(0.5), z };
				T e_y = T(0.0);
				if(i < nx - 1 && i > 0 && j < ny - 1 && k < nz - 1 && k > 0)
					for(int q = 0; q < num_lasers; q++) {
						Vector3 r_vec_local = lasers[q].pos_global_to_local(r_vec_global);
						Vector3 e_vec_local = lg_compute_e(lasers[q], r_vec_local, T(0.0));
						e_y += lasers[q].vec_local_to_global(e_vec_local)[1];
					}
				e.set_y(e_y, i, j, k);
				J.set_y(T(0.0), i, j, k);
				
				r_vec_global = { x, y, z + dz * T(0.5) };
				T e_z = T(0.0);
				if(i < nx - 1 && i > 0 && j < ny - 1 && j > 0 && k < nz - 1)
					for(int q = 0; q < num_lasers; q++) {
						Vector3 r_vec_local = lasers[q].pos_global_to_local(r_vec_global);
						Vector3 e_vec_local = lg_compute_e(lasers[q], r_vec_local, T(0.0));
						e_z += lasers[q].vec_local_to_global(e_vec_local)[2];
					}
				e.set_z(e_z, i, j, k);
				J.set_z(T(0.0), i, j, k);
				
				r_vec_global = { x, y + dy * T(0.5), z + dz * T(0.5) };
				T b_x = T(0.0);
				if(i < nx - 1 && i > 0 && j < ny - 1 && k < nz - 1)
					for(int q = 0; q < num_lasers; q++) {
						Vector3 r_vec_local = lasers[q].pos_global_to_local(r_vec_global);
						Vector3 b_vec_local = lg_compute_b(lasers[q], r_vec_local, -T(0.5) * dt);
						b_x += lasers[q].vec_local_to_global(b_vec_local)[0];
					}
				b.set_x(b_x, i, j, k);
				
				r_vec_global = { x + dx * T(0.5), y, z + dz * T(0.5) };
				T b_y = T(0.0);
				if(i < nx - 1 && j < ny - 1 && j > 0 && k < nz - 1)
					for(int q = 0; q < num_lasers; q++) {
						Vector3 r_vec_local = lasers[q].pos_global_to_local(r_vec_global);
						Vector3 b_vec_local = lg_compute_b(lasers[q], r_vec_local, -T(0.5) * dt);
						b_y += lasers[q].vec_local_to_global(b_vec_local)[1];
					}
				b.set_y(b_y, i, j, k);
				
				r_vec_global = { x + dx * T(0.5), y + dy * T(0.5), z };
				T b_z = T(0.0);
				if(i < nx - 1 && j < ny - 1 && k < nz - 1 && k > 0)
					for(int q = 0; q < num_lasers; q++) {
						Vector3 r_vec_local = lasers[q].pos_global_to_local(r_vec_global);
						Vector3 b_vec_local = lg_compute_b(lasers[q], r_vec_local, -T(0.5) * dt);
						b_z += lasers[q].vec_local_to_global(b_vec_local)[2];
					}
				b.set_z(b_z, i, j, k);
			}
}

template void compute_lz(ScalarField<double> &lz_field, const Particles<double> &particles) noexcept;
template void offset_fields(VectorField<double> &e_data, VectorField<double> &b_data, VectorField<double> &j_data, ScalarField<double> &rho0_data, const MovingWindow<double> &moving_window) noexcept;
template void offset_particles(Particles<double> &particles_data, const MovingWindow<double> &moving_window) noexcept;
template void ez_deposit_current(VectorField<double> &j_data, const Particles<double> &particles_data, double dt) noexcept;
template void cic_scatter_density(ScalarField<double> &rho_data, const Particles<double> &particles_data) noexcept;
template double electromagnetic_energy(const VectorField<double> &e_data, const VectorField<double> &b_data) noexcept;
template double kinetic_energy(const Particles<double> &particle_data) noexcept;
template double gauss_law(const VectorField<double> &e_data, const ScalarField<double> &rho_data, const ScalarField<double> &rho0_data) noexcept;
template void initialize_ebj(VectorField<double> &e_data, VectorField<double> &b_data, VectorField<double> &j_data, std::span<const Laser<double>> lasers, double dt) noexcept;

template void compute_lz(ScalarField<float> &lz_field, const Particles<float> &particles) noexcept;
template void offset_fields(VectorField<float> &e_data, VectorField<float> &b_data, VectorField<float> &j_data, ScalarField<float> &rho0_data, const MovingWindow<float> &moving_window) noexcept;
template void offset_particles(Particles<float> &particles_data, const MovingWindow<float> &moving_window) noexcept;
template void ez_deposit_current(VectorField<float> &j_data, const Particles<float> &particles_data, float dt) noexcept;
template void cic_scatter_density(ScalarField<float> &rho_data, const Particles<float> &particles_data) noexcept;
template float electromagnetic_energy(const VectorField<float> &e_data, const VectorField<float> &b_data) noexcept;
template float kinetic_energy(const Particles<float> &particle_data) noexcept;
template float gauss_law(const VectorField<float> &e_data, const ScalarField<float> &rho_data, const ScalarField<float> &rho0_data) noexcept;
template void initialize_ebj(VectorField<float> &e_data, VectorField<float> &b_data, VectorField<float> &j_data, std::span<const Laser<float>> lasers, float dt) noexcept;
