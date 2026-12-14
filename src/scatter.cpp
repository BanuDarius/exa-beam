// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include "scatter.hpp"
#include "math_functions.hpp"

template <std::floating_point T>
void cic_scatter_density(ScalarField<T> &rho_data, const Particles<T> &particles_data) noexcept {
    ScalarFieldView rho = rho_data.get_cpu_view();
    ParticlesView particles = particles_data.get_cpu_view();
    int nx = rho.num[0], ny = rho.num[1], nz = rho.num[2];
    T qdV = e_0<T> * rho.inv_dx[0] * rho.inv_dx[1] * rho.inv_dx[2];
    
    #pragma omp parallel for simd collapse(3) schedule(static)
    for(int k = 0; k < nz; k++)
        for(int j = 0; j < ny; j++)
            for(int i = 0; i < nx; i++)
                rho.set_field(T(0.0), i, j, k);
    
    #pragma omp parallel for schedule(static)
    for(std::size_t idx = 0; idx < particles.particle_num; idx++) {
        T w = particles.get_weight(idx);
        Vector3 r_vec = particles.get_position(idx);
        
        Vector3 xi = (r_vec + rho.r_max) * rho.inv_dx;
        Vector3 base_index = { cuda::std::floor(xi[0]), cuda::std::floor(xi[1]), cuda::std::floor(xi[2]) };
        if(base_index[0] < T(0.0) || base_index[0] >= static_cast<T>(nx - 1)
            || base_index[1] < T(0.0) || base_index[1] >= static_cast<T>(ny - 1)
            || base_index[2] < T(0.0) || base_index[2] >= static_cast<T>(nz - 1) || w == T(0.0)) continue;
        Vector3 delta = xi - base_index;
        
        Vector3 one = { T(1.0), T(1.0), T(1.0) };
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

template void cic_scatter_density<double>(ScalarField<double> &rho_data, const Particles<double> &particles_data) noexcept;

template void cic_scatter_density<float>(ScalarField<float> &rho_data, const Particles<float> &particles_data) noexcept;
