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
template <std::floating_point T> void cic_scatter_density(ScalarField<T> &rho_data, const Particles<T> &particles_data) noexcept;
template <std::floating_point T> void check_escaped_domain(Particles<T> &particles_data) noexcept;
template <std::floating_point T> T electromagnetic_energy(const VectorField<T> &e_data, const VectorField<T> &b_data) noexcept;
template <std::floating_point T> T kinetic_energy(const Particles<T> &particle_data) noexcept;
template <std::floating_point T> T gauss_law(const VectorField<T> &e_data, const ScalarField<T> &rho_data, const ScalarField<T> &rho0_data) noexcept;
template <std::floating_point T> void initialize_ebj(VectorField<T> &e_data, VectorField<T> &b_data, VectorField<T> &j_data, std::span<const Laser<T>> lasers, T dt) noexcept;

#endif
