// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef STRUCTS_VIEW_H
#define STRUCTS_VIEW_H

#include "math_functions.hpp"

#include <memory>
#include <concepts>

#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/complex>

template <std::floating_point T>
struct ParticlesView {
	T *__restrict__ x, *__restrict__ y, *__restrict__ z;
	T *__restrict__ ux, *__restrict__ uy, *__restrict__ uz, *__restrict__ gamma, *__restrict__ w;
	VectorInt3 num;
	Vector3<T> r_max, inv_dx, dx;
	std::size_t particle_num;
	T n_e;
	int ppc;
	__device__ __host__ inline T get_gamma(std::size_t idx) const noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_gamma = std::assume_aligned<mem_align>(gamma);
			return ptr_gamma[idx];
		#else
			return gamma[idx];
		#endif
	}
	__device__ __host__ inline T get_weight(std::size_t idx) const noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_w = std::assume_aligned<mem_align>(w);
			return ptr_w[idx];
		#else
			return w[idx];
		#endif
	}
	__device__ __host__ inline Vector3<T> get_position(std::size_t idx) const noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
			T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
			T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
			return { ptr_x[idx], ptr_y[idx], ptr_z[idx] };
		#else
			return { x[idx], y[idx], z[idx] };
		#endif
	}
	__device__ __host__ inline Vector3<T> get_velocity(std::size_t idx) const noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_ux = std::assume_aligned<mem_align>(ux);
			T *__restrict__ ptr_uy = std::assume_aligned<mem_align>(uy);
			T *__restrict__ ptr_uz = std::assume_aligned<mem_align>(uz);
			return { ptr_ux[idx], ptr_uy[idx], ptr_uz[idx] };
		#else
			return { ux[idx], uy[idx], uz[idx] };
		#endif
	}
	__device__ __host__ inline void set_gamma(T gamma_v, std::size_t idx) noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_gamma = std::assume_aligned<mem_align>(gamma);
			ptr_gamma[idx] = gamma_v;
		#else
			gamma[idx] = gamma_v;
		#endif
	}
	__device__ __host__ inline void set_weight(T w_v, std::size_t idx) noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_w = std::assume_aligned<mem_align>(w);
			ptr_w[idx] = w_v;
		#else
			w[idx] = w_v;
		#endif
	}
	__device__ __host__ inline void set_position(const Vector3<T> r_vec, std::size_t idx) noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
			T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
			T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
			ptr_x[idx] = r_vec[0]; ptr_y[idx] = r_vec[1]; ptr_z[idx] = r_vec[2];
		#else
			x[idx] = r_vec[0]; y[idx] = r_vec[1]; z[idx] = r_vec[2];
		#endif
	}
	__device__ __host__ inline void set_velocity(const Vector3<T> u_vec, std::size_t idx) noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_ux = std::assume_aligned<mem_align>(ux);
			T *__restrict__ ptr_uy = std::assume_aligned<mem_align>(uy);
			T *__restrict__ ptr_uz = std::assume_aligned<mem_align>(uz);
			ptr_ux[idx] = u_vec[0]; ptr_uy[idx] = u_vec[1]; ptr_uz[idx] = u_vec[2];
		#else
			ux[idx] = u_vec[0]; uy[idx] = u_vec[1]; uz[idx] = u_vec[2];
		#endif
	}
	ParticlesView(T *__restrict__ x_new, T *__restrict__ y_new, T *__restrict__ z_new, T *__restrict__ ux_new, T *__restrict__ uy_new, T *__restrict__ uz_new, T *__restrict__ gamma_new, T *__restrict__ w_new,
	VectorInt3 num_new, Vector3<T> r_max_new, Vector3<T> inv_dx_new, Vector3<T> dx_new, std::size_t particle_num_new, T n_e_new, int ppc_new)
		: x(x_new), y(y_new), z(z_new), ux(ux_new), uy(uy_new), uz(uz_new), gamma(gamma_new), w(w_new), num(num_new), r_max(r_max_new), inv_dx(inv_dx_new), dx(dx_new), particle_num(particle_num_new), n_e(n_e_new), ppc(ppc_new) {}
};

template <std::floating_point T>
struct ScalarFieldView {
	T *__restrict__ v;
	VectorInt3 num;
	Vector3<T> r_max, dx, inv_dx;;
	std::size_t field_size;
	__device__ __host__ inline T get_field(int i, int j, int k) const noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_v = std::assume_aligned<mem_align>(v);
			return ptr_v[idx];
		#else
			return v[idx];
		#endif
	}
	__device__ __host__ inline T get_field(std::size_t idx) const noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_v = std::assume_aligned<mem_align>(v);
			return ptr_v[idx];
		#else
			return v[idx];
		#endif
	}
	__device__ __host__ inline void set_field(T v_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_v = std::assume_aligned<mem_align>(v);
			ptr_v[idx] = v_new;
		#else
			v[idx] = v_new;
		#endif
	}
	__device__ __host__ inline void set_field(T v_new, std::size_t idx) noexcept {
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_v = std::assume_aligned<mem_align>(v);
			ptr_v[idx] = v_new;
		#else
			v[idx] = v_new;
		#endif
	}
	__device__ __host__ inline void atomic_add(T v_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_v = std::assume_aligned<mem_align>(v);
			#pragma omp atomic update
			ptr_v[idx] += v_new;
		#else
			atomicAdd(&v[idx], v_new);
		#endif
	}
	ScalarFieldView(T *__restrict__ v_new, VectorInt3 num_new, Vector3<T> r_max_new, Vector3<T> dx_new, Vector3<T> inv_dx_new, std::size_t field_size_new)
		: v(v_new), num(num_new), r_max(r_max_new), dx(dx_new), inv_dx(inv_dx_new), field_size(field_size_new) {}
};

template <std::floating_point T>
struct VectorFieldView {
	T *__restrict__ x, *__restrict__ y, *__restrict__ z;
	VectorInt3 num;
	Vector3<T> r_max, dx, inv_dx;
	std::size_t field_size;
	__device__ __host__ inline T get_x(int i, int j, int k) const noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
			return ptr_x[idx];
		#else
			return x[idx];
		#endif
	}
	__device__ __host__ inline T get_y(int i, int j, int k) const noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
			return ptr_y[idx];
		#else
			return y[idx];
		#endif
	}
	__device__ __host__ inline T get_z(int i, int j, int k) const noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
			return ptr_z[idx];
		#else
			return z[idx];
		#endif
	}
	__device__ __host__ inline Vector3<T> get_vector(int i, int j, int k) const noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
		T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
		T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
		T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
		return { ptr_x[idx], ptr_y[idx], ptr_z[idx] };
		#else
		return { x[idx], y[idx], z[idx] };
		#endif
	}
	__device__ __host__ inline void set_x(T x_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
			ptr_x[idx] = x_new;
		#else
			x[idx] = x_new;
		#endif
	}
	__device__ __host__ inline void set_y(T y_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
			ptr_y[idx] = y_new;
		#else
			y[idx] = y_new;
		#endif
	}
	__device__ __host__ inline void set_z(T z_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
			ptr_z[idx] = z_new;
		#else
			z[idx] = z_new;
		#endif
	}
	__device__ __host__ inline void set_vector(Vector3<T> vec, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
		T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
		T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
		T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
		ptr_x[idx] = vec[0]; ptr_y[idx] = vec[1]; ptr_z[idx] = vec[2];
		#else
		x[idx] = vec[0]; y[idx] = vec[1]; z[idx] = vec[2];
		#endif
	}
	__device__ __host__ inline void atomic_add_x(T x_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_x = std::assume_aligned<mem_align>(x);
			#pragma omp atomic update
			ptr_x[idx] += x_new;
		#else
			atomicAdd(&x[idx], x_new);
		#endif
	}
	__device__ __host__ inline void atomic_add_y(T y_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_y = std::assume_aligned<mem_align>(y);
			#pragma omp atomic update
			ptr_y[idx] += y_new;
		#else
			atomicAdd(&y[idx], y_new);
		#endif
	}
	__device__ __host__ inline void atomic_add_z(T z_new, int i, int j, int k) noexcept {
		std::size_t idx = grid_idx(i, j, k, num[0], num[1], num[2]);
		#if !defined(__CUDA_ARCH__)
			T *__restrict__ ptr_z = std::assume_aligned<mem_align>(z);
			#pragma omp atomic update
			ptr_z[idx] += z_new;
		#else
			atomicAdd(&z[idx], z_new);
		#endif
	}
	VectorFieldView(T *__restrict__ x_new, T *__restrict__ y_new, T *__restrict__ z_new, VectorInt3 num_new, Vector3<T> r_max_new, Vector3<T> dx_new,
	Vector3<T> inv_dx_new, std::size_t field_size_new)
		: x(x_new), y(y_new), z(z_new), num(num_new), r_max(r_max_new), dx(dx_new), inv_dx(inv_dx_new), field_size(field_size_new) {}
};

#endif
