// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/algorithm>

#include "physics_gpu.hpp"
#include "math_functions.hpp"
#include "laguerre_gauss.hpp"
#include "esirkepov_zigzag.hpp"

template <std::floating_point T>
__global__ void compute_lz_gpu_kernel(ScalarFieldView<T> lz, const ParticlesView<T> particles) {
	std::size_t field_size = lz.field_size;
	std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	
	if(idx < field_size) {
		T w = particles.get_weight(idx);
		Vector3 r_vec = particles.get_position(idx);
		Vector3 u_vec = particles.get_velocity(idx);
		T x = r_vec[0], y = r_vec[1];
		T ux = u_vec[0], uy = u_vec[1];
		
		T lz_c = w * m_e<T> * (x * uy - y * ux);
		
		lz.set_field(lz_c, idx);
	}
}

template <std::floating_point T>
__global__ void offset_fields_gpu_kernel(VectorFieldView<T> e, VectorFieldView<T> b, VectorFieldView<T> J, ScalarFieldView<T> rho0, int cell_shift) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];
	
	if(i < nx && j < ny) {
		for(int k = 0; k < nz - cell_shift; k++) {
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
		for(int k = nz - cell_shift; k < nz; k++) {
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
		e.set_x(T(0.0), i, j, 0);
		e.set_y(T(0.0), i, j, 0);
	}
}

template <std::floating_point T>
__global__ void offset_particles_shift_count_gpu_kernel(ParticlesView<T> particles, std::size_t *block_counts, T z_shift) {
	extern __shared__ char s_mem[];
	std::size_t *shared_mem = reinterpret_cast<std::size_t*>(s_mem);
	
	int local_idx = threadIdx.x;
	int block_size = blockDim.x;
	std::size_t particle_num = particles.particle_num;
	std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	T r_max_x = particles.r_max[0], r_max_y = particles.r_max[1], r_max_z = particles.r_max[2];
	Vector3<T> dz_vec = { T(0.0), T(0.0), z_shift };
	
	std::size_t is_free = 0;
	if(idx < particle_num) {
		T w = particles.get_weight(idx);
		if(w == T(0.0)) is_free = 1;
		else {
			Vector3<T> r_vec = particles.get_position(idx);
			if(r_vec[0] < -r_max_x || r_vec[0] >= r_max_x || r_vec[1] < -r_max_y || r_vec[1] >= r_max_y || r_vec[2] < -r_max_z || r_vec[2] >= r_max_z) {
				particles.set_weight(T(0.0), idx); is_free = 1;
			} else {
				r_vec -= dz_vec;
				if(r_vec[2] < -r_max_z) {
					particles.set_weight(T(0.0), idx); is_free = 1;
				} else particles.set_position(r_vec, idx);
			}
		}
	}
	shared_mem[local_idx] = is_free;
	__syncthreads();
	
	for(int iter_idx = block_size / 2; iter_idx > 0; iter_idx /= 2) {
		if(local_idx < iter_idx) shared_mem[local_idx] += shared_mem[local_idx + iter_idx];
		__syncthreads();
	}
	
	if(local_idx == 0)
		block_counts[blockIdx.x] = shared_mem[0];
}

__global__ void offset_particles_scan_blocks_gpu_kernel(std::size_t *block_counts, std::size_t *block_offsets, std::size_t num_blocks) {
	extern __shared__ char s_mem[];
	std::size_t *shared_mem = reinterpret_cast<std::size_t*>(s_mem);
	
	int local_idx = threadIdx.x;
	int block_size = blockDim.x;
	std::size_t acc = 0;
	
	for(std::size_t base = 0; base < num_blocks; base += block_size) {
		std::size_t b = base + local_idx;
		std::size_t val = (b < num_blocks) ? block_counts[b] : 0;
		shared_mem[local_idx] = val;
		__syncthreads();
		
		for(int offset = 1; offset < block_size; offset *= 2) {
			std::size_t add = (local_idx >= offset) ? shared_mem[local_idx - offset] : 0;
			__syncthreads();
			shared_mem[local_idx] += add;
			__syncthreads();
		}
		
		if(b < num_blocks)
			block_offsets[b] = acc + shared_mem[local_idx] - val;
		acc += shared_mem[block_size - 1];
		__syncthreads();
	}
}

template <std::floating_point T>
__global__ void offset_particles_fill_gpu_kernel(ParticlesView<T> particles, std::size_t *block_offsets, int cell_shift) {
	extern __shared__ char s_mem[];
	std::size_t *shared_mem = reinterpret_cast<std::size_t*>(s_mem);
	
	std::size_t block_offset = block_offsets[blockIdx.x];
	int nx = particles.num[0], ny = particles.num[1], nz = particles.num[2], ppc = particles.ppc;
	std::size_t inject_num = static_cast<std::size_t>(nx - 1) * (ny - 1) * cell_shift * ppc;
	if(block_offset >= inject_num) return;
	
	int local_idx = threadIdx.x;
	int block_size = blockDim.x;
	std::size_t particle_num = particles.particle_num;
	std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	
	std::size_t is_free = (idx < particle_num && particles.get_weight(idx) == T(0.0)) ? 1 : 0;
	shared_mem[local_idx] = is_free;
	__syncthreads();
	
	for(int offset = 1; offset < block_size; offset *= 2) {
		std::size_t add = (local_idx >= offset) ? shared_mem[local_idx - offset] : 0;
		__syncthreads();
		shared_mem[local_idx] += add;
		__syncthreads();
	}
	
	std::size_t s = block_offset + shared_mem[local_idx] - is_free;
	if(is_free && s < inject_num) {
		T dx = particles.dx[0], dy = particles.dx[1], dz = particles.dx[2];
		T n_e = particles.n_e, particle_weight = n_e * dx * dy * dz / ppc;
		T r_max_x = particles.r_max[0], r_max_y = particles.r_max[1], r_max_z = particles.r_max[2];
		
		std::size_t rem = s;
		int p = static_cast<int>(rem % ppc); rem /= ppc;
		int i = static_cast<int>(rem % (nx - 1)); rem /= nx - 1;
		int j = static_cast<int>(rem % (ny - 1)); rem /= ny - 1;
		int k = nz - cell_shift - 1 + static_cast<int>(rem);
		Vector3<T> r_vec = {
			-r_max_x + static_cast<T>(i) * dx + dx * p / ppc,
			-r_max_y + static_cast<T>(j) * dy + dy * p / ppc,
			-r_max_z + static_cast<T>(k) * dz + dz * p / ppc
		};
		particles.set_gamma(T(1.0), idx);
		particles.set_position(r_vec, idx);
		particles.set_velocity(zero<T>, idx);
		particles.set_weight(particle_weight, idx);
	}
}

template <std::floating_point T>
__global__ void ez_deposit_current_gpu_kernel(VectorFieldView<T> J, const ParticlesView<T> particles, T dt) {
	std::size_t particle_num = particles.particle_num;
	std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	
	if(idx < particle_num) {
		T w = particles.get_weight(idx);
		if(w == T(0.0)) return;
		Vector3 r_new = particles.get_position(idx);
		Vector3 u_vec = particles.get_velocity(idx);
		T gamma = particles.get_gamma(idx);
		
		Vector3<T> dr = u_vec * (dt / gamma);
		Vector3<T> r_old = r_new - dr;
		
		Vector3<T> xi_old = (r_old + J.r_max) * J.inv_dx;
		Vector3<T> xi_new = (r_new + J.r_max) * J.inv_dx;
		
		Vector3<T> index_old = { cuda::std::floor(xi_old[0]), cuda::std::floor(xi_old[1]), cuda::std::floor(xi_old[2]) };
		Vector3<T> index_new = { cuda::std::floor(xi_new[0]), cuda::std::floor(xi_new[1]), cuda::std::floor(xi_new[2]) };
		
		Vector3<T> xi_relay = {
			(index_old[0] == index_new[0]) ? xi_new[0] : cuda::std::max(index_old[0], index_new[0]),
			(index_old[1] == index_new[1]) ? xi_new[1] : cuda::std::max(index_old[1], index_new[1]),
			(index_old[2] == index_new[2]) ? xi_new[2] : cuda::std::max(index_old[2], index_new[2])
		};
		
		Vector3<T> one = { T(1.0), T(1.0), T(1.0) };
		
		Vector3<T> S_old = one - (xi_old - index_old);
		Vector3<T> S_old_relay = one - (xi_relay - index_old);
		Vector3<T> dxi_old = xi_relay - xi_old;
		
		Vector3<T> S_new = one - (xi_new - index_new);
		Vector3<T> S_new_relay = one - (xi_relay - index_new);
		Vector3<T> dxi_new = xi_new - xi_relay;
		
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
__global__ void cic_scatter_density_gpu_kernel(ScalarFieldView<T> rho, const ParticlesView<T> particles) {
	std::size_t particle_num = particles.particle_num;
	std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	int nx = rho.num[0], ny = rho.num[1], nz = rho.num[2];
	T qdV = e_0<T> * rho.inv_dx[0] * rho.inv_dx[1] * rho.inv_dx[2];
	
	if(idx < particle_num) {
		T w = particles.get_weight(idx);
		if(w == T(0.0)) return;
		
		Vector3<T> r_vec = particles.get_position(idx);
		Vector3<T> xi = (r_vec + rho.r_max) * rho.inv_dx;
		if(xi[0] < T(0.0) || xi[0] >= static_cast<T>(nx - 1)
			|| xi[1] < T(0.0) || xi[1] >= static_cast<T>(ny - 1)
			|| xi[2] < T(0.0) || xi[2] >= static_cast<T>(nz - 1)) return;
		Vector3<T> base_index = { cuda::std::floor(xi[0]), cuda::std::floor(xi[1]), cuda::std::floor(xi[2]) };
		
		Vector3<T> one = { T(1.0), T(1.0), T(1.0) };
		Vector3<T> delta = xi - base_index;
		Vector3<T> w0 = one - delta;
		Vector3<T> w1 = delta;
		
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
__global__ void electromagnetic_energy_gpu_kernel(const VectorFieldView<T> e, const VectorFieldView<T> b, T *d_energy) {
	extern __shared__ char s_mem[];
	T *shared_mem = reinterpret_cast<T*>(s_mem);
	
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int k = blockIdx.z * blockDim.z + threadIdx.z;
	int block_size = blockDim.x * blockDim.y * blockDim.z;
	int local_idx = grid_idx(threadIdx.x, threadIdx.y, threadIdx.z, blockDim.x, blockDim.y, blockDim.z);
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];
	
	T energy = T(0.0);
	if(i < nx && j < ny && k < nz) {
		Vector3 e_vec = e.get_vector(i, j, k), b_vec = b.get_vector(i, j, k);
		energy = T(0.5) * (dot(e_vec, e_vec) + c2<T> * dot(b_vec, b_vec));
	}
	shared_mem[local_idx] = energy;
	__syncthreads();
	
	for(int iter_idx = block_size / 2; iter_idx > 0; iter_idx /= 2) {
		if(local_idx < iter_idx) shared_mem[local_idx] += shared_mem[local_idx + iter_idx];
		__syncthreads();
	}
	
	if(local_idx == 0)
		atomicAdd(d_energy, shared_mem[0]);
}

template <std::floating_point T>
__global__ void kinetic_energy_gpu_kernel(const ParticlesView<T> particles, T *d_energy) {
	extern __shared__ char s_mem[];
	T *shared_mem = reinterpret_cast<T*>(s_mem);
	
	int local_idx = threadIdx.x;
	int block_size = blockDim.x;
	std::size_t particle_num = particles.particle_num;
	std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	
	T energy_kin = T(0.0);
	if(idx < particle_num) {
		T w = particles.get_weight(idx);
		T gamma = particles.get_gamma(idx);
		energy_kin = w * (gamma - T(1.0)) * m_e<T> * c2<T>;
	}
	shared_mem[local_idx] = energy_kin;
	__syncthreads();
	
	for(int iter_idx = block_size / 2; iter_idx > 0; iter_idx /= 2) {
		if(local_idx < iter_idx) shared_mem[local_idx] += shared_mem[local_idx + iter_idx];
		__syncthreads();
	}
	
	if(local_idx == 0)
		atomicAdd(d_energy, shared_mem[0]);
}

template <std::floating_point T>
__global__ void gauss_law_gpu_kernel(const VectorFieldView<T> e, const ScalarFieldView<T> rho, const ScalarFieldView<T> rho0, T *d_sum) {
	extern __shared__ char s_mem[];
	T *shared_mem = reinterpret_cast<T*>(s_mem);
	
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int k = blockIdx.z * blockDim.z + threadIdx.z;
	int block_size = blockDim.x * blockDim.y * blockDim.z;
	int local_idx = grid_idx(threadIdx.x, threadIdx.y, threadIdx.z, blockDim.x, blockDim.y, blockDim.z);
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];
	T inv_dx = e.inv_dx[0], inv_dy = e.inv_dx[1], inv_dz = e.inv_dx[2];
	
	T sum = T(0.0);
	if(i < nx - 1 && i > 0 && j < ny - 1 && j > 0 && k < nz - 1 && k > 0) {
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
	shared_mem[local_idx] = sum;
	__syncthreads();
	
	for(int iter_idx = block_size / 2; iter_idx > 0; iter_idx /= 2) {
		if(local_idx < iter_idx) shared_mem[local_idx] += shared_mem[local_idx + iter_idx];
		__syncthreads();
	}
	
	if(local_idx == 0)
		atomicAdd(d_sum, shared_mem[0]);
}

template <std::floating_point T>
__global__ void initialize_ebj_gpu_kernel(VectorFieldView<T> e, VectorFieldView<T> b, VectorFieldView<T> J, __grid_constant__ const DeviceLasers<T> lasers, T dt) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int k = blockIdx.z * blockDim.z + threadIdx.z;
	int nx = e.num[0], ny = e.num[1], nz = e.num[2], num_lasers = lasers.laser_count;
	T r_max_x = e.r_max[0], r_max_y = e.r_max[1], r_max_z = e.r_max[2];
	T dx = T(2.0) * r_max_x / (nx - 1), dy = T(2.0) * r_max_y / (ny - 1), dz = T(2.0) * r_max_z / (nz - 1);
	
	if(i < nx && j < ny && k < nz) {
		T x = -r_max_x + static_cast<T>(i) * dx;
		T y = -r_max_y + static_cast<T>(j) * dy;
		T z = -r_max_z + static_cast<T>(k) * dz;
		
		Vector3<T> r_vec_global = { x + dx * T(0.5), y, z };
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

template <std::floating_point T>
void compute_lz_gpu(ScalarField<T> &lz_data, const Particles<T> &particles_data) noexcept {
	ScalarFieldView lz = lz_data.get_gpu_view();
	ParticlesView particles = particles_data.get_gpu_view();
	std::size_t particle_num = particles.particle_num;
	dim3 threads(threads_1d_nx);
	dim3 blocks((particle_num + threads.x - 1) / threads.x);
	
	compute_lz_gpu_kernel<<<blocks, threads>>>(lz, particles);
	CUDA_CHECK(cudaGetLastError());
}

template <std::floating_point T>
void offset_fields_gpu(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, ScalarField<T> &rho0_data, const MovingWindow<T> &moving_window) noexcept {
	VectorFieldView e = e_data.get_gpu_view(), b = b_data.get_gpu_view(), J = j_data.get_gpu_view();
	ScalarFieldView rho0 = rho0_data.get_gpu_view();
	int nx = e.num[0], ny = e.num[1], cell_shift = moving_window.cell_shift;
	dim3 threads(threads_3d_nx, threads_3d_ny);
	dim3 blocks(
		(nx + threads.x - 1) / threads.x,
		(ny + threads.y - 1) / threads.y
	);
	
	offset_fields_gpu_kernel<<<blocks, threads>>>(e, b, J, rho0, cell_shift);
	CUDA_CHECK(cudaGetLastError());
}

template <std::floating_point T>
void offset_particles_gpu(Particles<T> &particles_data, const MovingWindow<T> &moving_window) noexcept {
	ParticlesView particles = particles_data.get_gpu_view();
	std::size_t particle_num = particles.particle_num;
	T z_shift = moving_window.z_shift;
	int cell_shift = moving_window.cell_shift;
	
	dim3 threads(threads_1d_nx);
	dim3 blocks((particle_num + threads.x - 1) / threads.x);
	int shared_memory = threads.x * sizeof(std::size_t);
	
	std::size_t *d_block_counts = nullptr, *d_block_offsets = nullptr;
	CUDA_CHECK(cudaMalloc(&d_block_counts, blocks.x * sizeof(std::size_t)));
	CUDA_CHECK(cudaMalloc(&d_block_offsets, blocks.x * sizeof(std::size_t)));
	
	offset_particles_shift_count_gpu_kernel<<<blocks, threads, shared_memory>>>(particles, d_block_counts, z_shift);
	CUDA_CHECK(cudaGetLastError());
	
	offset_particles_scan_blocks_gpu_kernel<<<1, threads, shared_memory>>>(d_block_counts, d_block_offsets, blocks.x);
	CUDA_CHECK(cudaGetLastError());
	
	offset_particles_fill_gpu_kernel<<<blocks, threads, shared_memory>>>(particles, d_block_offsets, cell_shift);
	CUDA_CHECK(cudaGetLastError());
	
	CUDA_CHECK(cudaFree(d_block_counts));
	CUDA_CHECK(cudaFree(d_block_offsets));
}

template <std::floating_point T>
void ez_deposit_current_gpu(VectorField<T> &j_data, const Particles<T> &particles_data, T dt) noexcept {
	VectorFieldView J = j_data.get_gpu_view();
	ParticlesView particles = particles_data.get_gpu_view();
	std::size_t particle_num = particles.particle_num, field_size = J.field_size;
	dim3 threads(threads_1d_nx);
	dim3 blocks((particle_num + threads.x - 1) / threads.x);
	
	CUDA_CHECK(cudaMemsetAsync(J.x, 0, field_size * sizeof(T), cudaStreamDefault));
	CUDA_CHECK(cudaMemsetAsync(J.y, 0, field_size * sizeof(T), cudaStreamDefault));
	CUDA_CHECK(cudaMemsetAsync(J.z, 0, field_size * sizeof(T), cudaStreamDefault));
	ez_deposit_current_gpu_kernel<<<blocks, threads>>>(J, particles, dt);
	CUDA_CHECK(cudaGetLastError());
}

template <std::floating_point T>
void cic_scatter_density_gpu(ScalarField<T> &rho_data, const Particles<T> &particles_data) noexcept {
	ScalarFieldView rho = rho_data.get_gpu_view();
	ParticlesView particles = particles_data.get_gpu_view();
	std::size_t particle_num = particles.particle_num, field_size = rho.field_size;
	dim3 threads(threads_1d_nx);
	dim3 blocks((particle_num + threads.x - 1) / threads.x);
	
	CUDA_CHECK(cudaMemsetAsync(rho.v, 0, field_size * sizeof(T), cudaStreamDefault));
	cic_scatter_density_gpu_kernel<<<blocks, threads>>>(rho, particles);
	CUDA_CHECK(cudaGetLastError());
}

template <std::floating_point T>
T electromagnetic_energy_gpu(const VectorField<T> &e_data, const VectorField<T> &b_data) noexcept {
	VectorFieldView b = b_data.get_gpu_view(), e = e_data.get_gpu_view();
	T dV = e.dx[0] * e.dx[1] * e.dx[2];
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];
	
	dim3 threads(threads_3d_nx, threads_3d_ny, threads_3d_nz);
	int shared_memory = threads.x * threads.y * threads.z * sizeof(T);
	dim3 blocks(
		(nx + threads.x - 1) / threads.x,
		(ny + threads.y - 1) / threads.y,
		(nz + threads.z - 1) / threads.z
	);
	
	T *d_energy = nullptr, h_energy;
	CUDA_CHECK(cudaMalloc(&d_energy, sizeof(T)));
	CUDA_CHECK(cudaMemset(d_energy, 0, sizeof(T)));
	
	electromagnetic_energy_gpu_kernel<<<blocks, threads, shared_memory>>>(e, b, d_energy);
	CUDA_CHECK(cudaGetLastError());
	
	CUDA_CHECK(cudaMemcpy(&h_energy, d_energy, sizeof(T), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaFree(d_energy));
	return h_energy * dV / (T(4.0) * pi<T>);
}

template <std::floating_point T>
T kinetic_energy_gpu(const Particles<T> &particles_data) noexcept {
	ParticlesView particles = particles_data.get_gpu_view();
	std::size_t particle_num = particles.particle_num;
	dim3 threads(threads_1d_nx);
	int shared_memory = threads.x * sizeof(T);
	dim3 blocks((particle_num + threads.x - 1) / threads.x);
	
	T *d_energy = nullptr, h_energy;
	CUDA_CHECK(cudaMalloc(&d_energy, sizeof(T)));
	CUDA_CHECK(cudaMemset(d_energy, 0, sizeof(T)));
	
	kinetic_energy_gpu_kernel<<<blocks, threads, shared_memory>>>(particles, d_energy);
	CUDA_CHECK(cudaGetLastError());
	
	CUDA_CHECK(cudaMemcpy(&h_energy, d_energy, sizeof(T), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaFree(d_energy));
	return h_energy;
}

template <std::floating_point T>
T gauss_law_gpu(const VectorField<T> &e_data, const ScalarField<T> &rho_data, const ScalarField<T> &rho0_data) noexcept {
	VectorFieldView e = e_data.get_gpu_view();
	ScalarFieldView rho = rho_data.get_gpu_view(), rho0 = rho0_data.get_gpu_view();
	int nx = e.num[0], ny = e.num[1], nz = e.num[2], num_points = (nx - 2) * (ny - 2) * (nz - 2);
	
	dim3 threads(threads_3d_nx, threads_3d_ny, threads_3d_nz);
	int shared_memory = threads.x * threads.y * threads.z * sizeof(T);
	dim3 blocks(
		(nx + threads.x - 1) / threads.x,
		(ny + threads.y - 1) / threads.y,
		(nz + threads.z - 1) / threads.z
	);
	
	T *d_sum, h_sum;
	CUDA_CHECK(cudaMalloc(&d_sum, sizeof(T)));
	CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(T)));
	
	gauss_law_gpu_kernel<<<blocks, threads, shared_memory>>>(e, rho, rho0, d_sum);
	CUDA_CHECK(cudaGetLastError());
	
	CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(T), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaFree(d_sum));
	return cuda::std::sqrt(h_sum / static_cast<T>(num_points));
}

template <std::floating_point T>
void initialize_ebj_gpu(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, const DeviceLasers<T> &lasers, T dt) noexcept {
	VectorFieldView e = e_data.get_gpu_view(), b = b_data.get_gpu_view(), J = j_data.get_gpu_view();
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];

	dim3 threads(threads_3d_nx, threads_3d_ny, threads_3d_nz);
	dim3 blocks(
		(nx + threads.x - 1) / threads.x,
		(ny + threads.y - 1) / threads.y,
		(nz + threads.z - 1) / threads.z
	);
	
	initialize_ebj_gpu_kernel<<<blocks, threads>>>(e, b, J, lasers, dt);
	CUDA_CHECK(cudaGetLastError());
}

template void compute_lz_gpu(ScalarField<double> &lz_data, const Particles<double> &particles) noexcept;
template void offset_fields_gpu(VectorField<double> &e_data, VectorField<double> &b_data, VectorField<double> &j_data, ScalarField<double> &rho0_data, const MovingWindow<double> &moving_window) noexcept;
template void offset_particles_gpu(Particles<double> &particles_data, const MovingWindow<double> &moving_window) noexcept;
template void ez_deposit_current_gpu(VectorField<double> &j_data, const Particles<double> &particles_data, double dt) noexcept;
template void cic_scatter_density_gpu(ScalarField<double> &rho_data, const Particles<double> &particles_data) noexcept;
template double electromagnetic_energy_gpu(const VectorField<double> &e_data, const VectorField<double> &b_data) noexcept;
template double kinetic_energy_gpu(const Particles<double> &particles_data) noexcept;
template double gauss_law_gpu(const VectorField<double> &e_data, const ScalarField<double> &rho_data, const ScalarField<double> &rho0_data) noexcept;
template void initialize_ebj_gpu(VectorField<double> &e_data, VectorField<double> &b_data, VectorField<double> &j_data, const DeviceLasers<double> &lasers, double dt) noexcept;

template void compute_lz_gpu(ScalarField<float> &lz_data, const Particles<float> &particles) noexcept;
template void offset_particles_gpu(Particles<float> &particles_data, const MovingWindow<float> &moving_window) noexcept;
template void offset_fields_gpu(VectorField<float> &e_data, VectorField<float> &b_data, VectorField<float> &j_data, ScalarField<float> &rho0_data, const MovingWindow<float> &moving_window) noexcept;
template void ez_deposit_current_gpu(VectorField<float> &j_data, const Particles<float> &particles_data, float dt) noexcept;
template void cic_scatter_density_gpu(ScalarField<float> &rho_data, const Particles<float> &particles_data) noexcept;
template float electromagnetic_energy_gpu(const VectorField<float> &e_data, const VectorField<float> &b_data) noexcept;
template float kinetic_energy_gpu(const Particles<float> &particles_data) noexcept;
template float gauss_law_gpu(const VectorField<float> &e_data, const ScalarField<float> &rho_data, const ScalarField<float> &rho0_data) noexcept;
template void initialize_ebj_gpu(VectorField<float> &e_data, VectorField<float> &b_data, VectorField<float> &j_data, const DeviceLasers<float> &lasers, float dt) noexcept;
