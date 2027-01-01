// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef MATH_FUNCTIONS_H
#define MATH_FUNCTIONS_H

#include <concepts>

#include <cuda/std/array>

using VectorInt3 = cuda::std::array<int, 3>;
template <std::floating_point T> using Vector3 = cuda::std::array<T, 3>;
template <std::floating_point T> using Mat3x2 = cuda::std::array<cuda::std::array<T, 3>, 2>;
template <std::floating_point T> using Mat2x2 = cuda::std::array<cuda::std::array<T, 2>, 2>;
template <std::floating_point T> constexpr Vector3<T> one = { T(1.0), T(1.0), T(1.0) };
template <std::floating_point T> constexpr Vector3<T> zero = { T(0.0), T(0.0), T(0.0) };

__device__ __host__ inline std::size_t grid_idx(int i, int j, int k, int nx, int ny, int nz) noexcept {
	(void)nz;
	return (static_cast<std::size_t>(k) * nx * ny) + (static_cast<std::size_t>(j) * nx) + static_cast<std::size_t>(i);
}

__device__ __host__ inline std::size_t particle_idx(int i, int j, int k, int nx, int ny, int nz, int p, int ppc) noexcept {
	return grid_idx(i, j, k, nx, ny, nz) * ppc + p;
}

template <std::floating_point T>
__device__ __host__ inline T dot(Vector3<T> a, Vector3<T> b) noexcept {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <std::floating_point T>
__device__ __host__ inline T magnitude(Vector3<T> a) noexcept {
	return cuda::std::sqrt(dot(a, a));
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> cross(Vector3<T> a, Vector3<T> b) noexcept {
	return {
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0]
	};
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> operator+(Vector3<T> a, Vector3<T> b) noexcept {
	return { a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> operator-(Vector3<T> a, Vector3<T> b) noexcept {
	return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> &operator+=(Vector3<T> &a, Vector3<T> b) noexcept {
	a[0] += b[0]; a[1] += b[1]; a[2] += b[2];
	return a;
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> &operator-=(Vector3<T> &a, Vector3<T> b) noexcept {
	a[0] -= b[0]; a[1] -= b[1]; a[2] -= b[2];
	return a;
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> operator*(Vector3<T> a, T b) noexcept {
	return { a[0] * b, a[1] * b, a[2] * b };
}

template <std::floating_point T>
__device__ __host__ inline Vector3<T> operator*(Vector3<T> a, Vector3<T> b) noexcept {
	return { a[0] * b[0], a[1] * b[1], a[2] * b[2] };
}

#endif
