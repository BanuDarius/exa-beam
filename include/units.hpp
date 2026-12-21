// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef UNITS_H
#define UNITS_H

#include <numbers>
#include <concepts>

constexpr int max_lasers = 16;
constexpr int input_file_count = 12;
constexpr int input_laser_count = 16;

template <std::floating_point T> constexpr T m_e = T(1.0);
template <std::floating_point T> constexpr T e_0 = T(-1.0);
template <std::floating_point T> constexpr T c = T(137.036);
template <std::floating_point T> constexpr T c2 = c<T> * c<T>;
template <std::floating_point T> constexpr T pi = std::numbers::pi_v<T>;

#endif
