// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include "scatter.hpp"

template <std::floating_point T>
void cic_scatter_density(ScalarField<T> &rho_data, const Particles<T> &particles) noexcept {
    
}

template void cic_scatter_density<double>(ScalarField<double> &rho_data, const Particles<double> &particles) noexcept;

template void cic_scatter_density<float>(ScalarField<float> &rho_data, const Particles<float> &particles) noexcept;
