// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef PHYSICS_GPU_H
#define PHYSICS_GPU_H

#include <concepts>

#include "structs.hpp"

template <std::floating_point T> void compute_lz_gpu(ScalarField<T> &lz_field, const Particles<T> &particles) noexcept;
template <std::floating_point T> void fdtd_update_b_gpu(VectorField<T> &b_data, const VectorField<T> &e_data, T dt) noexcept;
template <std::floating_point T> void fdtd_update_e_gpu(VectorField<T> &e_data, const VectorField<T> &b_data, const VectorField<T> &j_data, T dt) noexcept;
template <std::floating_point T> void ez_deposit_current_gpu(VectorField<T> &j_data, const Particles<T> &particles_data, T dt) noexcept;
template <std::floating_point T> T total_energy_gpu(const VectorField<T> &e_data, const VectorField<T> &b_data) noexcept;
template <std::floating_point T> T gauss_law_gpu(const VectorField<T> &e_data, const ScalarField<T> &rho_data) noexcept;
template <std::floating_point T> void initialize_ebj_gpu(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, const DeviceLasers<T> &lasers, T dt) noexcept;

template <std::floating_point T>
__device__ __host__ inline T cic_ez_weight(T u_a, T v_a, T u_b, T v_b) noexcept {
    return T(1.0) / T(3.0) * (u_b * v_b + u_a * v_a)  + T(1.0) / T(6.0) * (u_a * v_b + u_b * v_a);
}

template <std::floating_point T>
__device__ __host__ inline void ez_segment_w(Mat2x2<T> &Wx, Mat2x2<T> &Wy, Mat2x2<T> &Wz, Vector3<T> S_a, Vector3<T> S_b, Vector3<T> dxi) noexcept {
    Vector3<T> one = { T(1.0), T(1.0), T(1.0) };
    Mat3x2<T> Sa = { S_a, one - S_a};
    Mat3x2<T> Sb = { S_b, one - S_b};
    
    if(dxi[0] != T(0.0))
        for(int i = 0; i < 2; i++)
            for(int j = 0; j < 2; j++)
                Wx[j][i] = -dxi[0] * cic_ez_weight(Sa[j][1], Sa[i][2], Sb[j][1], Sb[i][2]);
    
    if(dxi[1] != T(0.0))
        for(int i = 0; i < 2; i++)
            for(int j = 0; j < 2; j++)
                Wy[j][i] = -dxi[1] * cic_ez_weight(Sa[j][0], Sa[i][2], Sb[j][0], Sb[i][2]);
    
    if(dxi[2] != T(0.0))
        for(int i = 0; i < 2; i++)
            for(int j = 0; j < 2; j++)
                Wz[j][i] = -dxi[2] * cic_ez_weight(Sa[j][0], Sa[i][1], Sb[j][0], Sb[i][1]);
}

template <std::floating_point T>
__device__ __host__ inline void ez_segment_j(Mat2x2<T> &Jx, Mat2x2<T> &Jy, Mat2x2<T> &Jz, const Mat2x2<T> &Wx, const Mat2x2<T> &Wy, const Mat2x2<T> &Wz, const Vector3<T> dxi, const Vector3<T> inv_dx, T q_dt) noexcept {
    if(dxi[0] != T(0.0)) {
        T f_x = -q_dt * inv_dx[1] * inv_dx[2];
        for(int j = 0; j < 2; j++)
            for(int i = 0; i < 2; i++)
                Jx[j][i] = f_x * Wx[j][i];
    }
    if(dxi[1] != T(0.0)) {
        T f_y = -q_dt * inv_dx[0] * inv_dx[2];
        for(int j = 0; j < 2; j++)
            for(int i = 0; i < 2; i++)
                Jy[j][i] = f_y * Wy[j][i];
    }
    if(dxi[2] != T(0.0)) {
        T f_z = -q_dt * inv_dx[0] * inv_dx[1];
        for(int j = 0; j < 2; j++)
            for(int i = 0; i < 2; i++)
                Jz[j][i] = f_z * Wz[j][i];
    }
}

template <std::floating_point T>
__device__ __host__ inline void ez_sum_j(VectorFieldView<T> &J, const Mat2x2<T> &Jx, const Mat2x2<T> &Jy, const Mat2x2<T> &Jz, const Vector3<T> index, const Vector3<T> dxi) noexcept {
    int i0 = static_cast<int>(index[0]);
    int j0 = static_cast<int>(index[1]);
    int k0 = static_cast<int>(index[2]);
    if(i0 < 0 || i0 >= J.num[0] - 1 || j0 < 0 || j0 >= J.num[1] - 1 || k0 < 0 || k0 >= J.num[2] - 1)
        return;
    if(dxi[0] != T(0.0))
        for(int j = 0; j < 2; j++)
            for(int i = 0; i < 2; i++)
                J.atomic_add_x(Jx[j][i], i0, j0 + j, k0 + i);
    if(dxi[1] != T(0.0))
        for(int j = 0; j < 2; j++)
            for(int i = 0; i < 2; i++)
                J.atomic_add_y(Jy[j][i], i0 + j, j0, k0 + i);
    if(dxi[2] != T(0.0))
        for(int j = 0; j < 2; j++)
            for(int i = 0; i < 2; i++)
                J.atomic_add_z(Jz[j][i], i0 + j, j0 + i, k0);
}

#endif
