// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef PHYSICS_H
#define PHYSICS_H

#include <span>
#include <concepts>

#include "structs.hpp"

template <std::floating_point T> void compute_lz(ScalarField<T> &lz_data, const Particles<T> &particles) noexcept;
template <std::floating_point T> void fdtd_update_b(VectorField<T> &b_data, const VectorField<T> &e_data, T dt) noexcept;
template <std::floating_point T> void fdtd_update_e(VectorField<T> &e_data, const VectorField<T> &b_data, const VectorField<T> &j_data, T dt) noexcept;
template <std::floating_point T> void ez_deposit_current(VectorField<T> &j_data, const Particles<T> &particles_data, T dt) noexcept;
template <std::floating_point T> T total_energy(const VectorField<T> &e_data, const VectorField<T> &b_data) noexcept;
template <std::floating_point T> T divergence_e(const VectorField<T> &e_data) noexcept;
template <std::floating_point T> void initialize_ebj(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, std::span<const Laser<T>> lasers, T dt) noexcept;

template <std::floating_point T>
__device__ __host__ inline T cic_ez_weight(T u_a, T v_a, T u_b, T v_b) noexcept {
    return T(1.0) / T(3.0) * (u_b * v_b + u_a * v_a)  + T(1.0) / T(6.0) * (u_a * v_b + u_b * v_a);
}

template <std::floating_point T>
__device__ __host__ inline void segment_w(Vector3<T> S_a, Vector3<T> S_b, Vector3<T> dxi, Mat2x2<T> &Wx, Mat2x2<T> &Wy, Mat2x2<T> &Wz) noexcept {
    return;
}

#endif
