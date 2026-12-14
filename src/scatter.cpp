// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include "scatter.hpp"

template <std::floating_point T>
void cic_scatter_density(ScalarField<T> &rho_data, const Particles<T> &particles) noexcept {
    ScalarFieldView rho = rho_data.get_cpu_view();
    int nx = rho.num[0], ny = rho.num[1], nz = rho.num[2];
    T inv_dx = rho.inv_dx[0], inv_dy = rho.inv_dx[1], inv_dz = rho.inv_dx[2];
    
    #pragma omp parallel for simd collapse(3) schedule(static)
    for(int k = 0; k < nz; k++)
        for(int j = 0; j < ny; j++)
            for(int i = 0; i < nx; i++)
                rho.set_field(T(0.0), i, j, k);
}

template void cic_scatter_density<double>(ScalarField<double> &rho_data, const Particles<double> &particles) noexcept;

template void cic_scatter_density<float>(ScalarField<float> &rho_data, const Particles<float> &particles) noexcept;
