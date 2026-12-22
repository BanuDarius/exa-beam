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
template <std::floating_point T> void cic_scatter_density_gpu(ScalarField<T> &rho_data, const Particles<T> &particles_data) noexcept;
template <std::floating_point T> void check_escaped_domain_gpu(Particles<T> &particles_data) noexcept;
template <std::floating_point T> T electromagnetic_energy_gpu(const VectorField<T> &e_data, const VectorField<T> &b_data) noexcept;
template <std::floating_point T> T kinetic_energy_gpu(const Particles<T> &particles_data) noexcept;
template <std::floating_point T> T gauss_law_gpu(const VectorField<T> &e_data, const ScalarField<T> &rho_data, const ScalarField<T> &rho0_data) noexcept;
template <std::floating_point T> void initialize_ebj_gpu(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, const DeviceLasers<T> &lasers, T dt) noexcept;

#endif
