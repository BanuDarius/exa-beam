// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef SCATTER_H
#define SCATTER_H

#include <concepts>

#include "structs.hpp"

template <std::floating_point T> void cic_scatter_density(ScalarField<T> &rho_data, const Particles<T> &particles_data) noexcept;

#endif
