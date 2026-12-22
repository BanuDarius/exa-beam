// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#ifndef RANDOM_H
#define RANDOM_H

#include <omp.h>
#include <cstdint>
#include <concepts>

inline std::uint64_t xorshift64() noexcept {
    thread_local std::uint64_t state = 1970 * (1 + omp_get_thread_num());
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

template <std::floating_point T>
inline T random(T min, T max) noexcept {
    T v = static_cast<T>(xorshift64()) * static_cast<T>(0x1.0p-64L);
    return min + (max - min) * v;
}

#endif
