// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef MATH_FUNCTIONS_H
#define MATH_FUNCTIONS_H

#include <concepts>

#include <cuda_runtime.h>
#include <cuda/std/array>
#include <cuda/std/cmath>

template <std::floating_point T> using Mat3x2 = cuda::std::array<cuda::std::array<T, 3>, 2>;
template <std::floating_point T> using Mat2x2 = cuda::std::array<cuda::std::array<T, 2>, 2>;
template <std::floating_point T> using Vector3 = cuda::std::array<T, 3>;
template <std::floating_point T> using EBVector3 = cuda::std::array<Vector3<T>, 2>;

__device__ __host__ constexpr std::size_t grid_idx(int i, int j, int k, int nx, int ny, int nz) noexcept {
	(void)nz;
	return (static_cast<std::size_t>(k) * nx * ny) + (static_cast<std::size_t>(j) * nx) + static_cast<std::size_t>(i);
}

template <std::floating_point T>
__device__ __host__ inline T dot(Vector3<T> a, Vector3<T> b) noexcept {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <std::floating_point T>
__device__ __host__ inline T magnitude(Vector3<T> a) noexcept {
	return cuda::std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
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
