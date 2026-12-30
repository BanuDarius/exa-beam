// Copyright (c) 2026 Banu Darius-Matei
// SPDX-License-Identifier: MIT

#include "fdtd.hpp"

template <std::floating_point T>
void fdtd_update_b(VectorField<T> &b_data, const VectorField<T> &e_data, T dt) noexcept {
	VectorFieldView b = b_data.get_cpu_view(), e = e_data.get_cpu_view();
	
	int nx = b.num[0], ny = b.num[1], nz = b.num[2];
	T inv_dx = b.inv_dx[0], inv_dy = b.inv_dx[1], inv_dz = b.inv_dx[2];
	
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 0; k < nz - 1; k++)
		for(int j = 0; j < ny - 1; j++)
			for(int i = 0; i < nx - 1; i++) {
				T e_x = e.get_x(i, j, k);
				T e_y = e.get_y(i, j, k);
				T e_z = e.get_z(i, j, k);
				
				T dzEy = inv_dz * (e.get_y(i, j, k + 1) - e_y);
				T dyEz = inv_dy * (e.get_z(i, j + 1, k) - e_z);
				
				T dxEz = inv_dx * (e.get_z(i + 1, j, k) - e_z);
				T dzEx = inv_dz * (e.get_x(i, j, k + 1) - e_x);
				
				T dyEx = inv_dy * (e.get_x(i, j + 1, k) - e_x);
				T dxEy = inv_dx * (e.get_y(i + 1, j, k) - e_y);
				
				T curl_Ex = dyEz - dzEy;
				T curl_Ey = dzEx - dxEz;
				T curl_Ez = dxEy - dyEx;
				
				b.set_x(b.get_x(i, j, k) - dt * curl_Ex, i, j, k);
				b.set_y(b.get_y(i, j, k) - dt * curl_Ey, i, j, k);
				b.set_z(b.get_z(i, j, k) - dt * curl_Ez, i, j, k);
			}
}

template <std::floating_point T>
void fdtd_update_e(VectorField<T> &e_data, const VectorField<T> &b_data, const VectorField<T> &j_data, T dt) noexcept {
	VectorFieldView e = e_data.get_cpu_view(), b = b_data.get_cpu_view(), J = j_data.get_cpu_view();
	
	int nx = e.num[0], ny = e.num[1], nz = e.num[2];
	T inv_dx = e.inv_dx[0], inv_dy = e.inv_dx[1], inv_dz = e.inv_dx[2];
	
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 1; k < nz - 1; k++)
		for(int j = 1; j < ny - 1; j++)
			for(int i = 0; i < nx - 1; i++) {
				T dyBz = inv_dy * (b.get_z(i, j, k) - b.get_z(i, j - 1, k));
				T dzBy = inv_dz * (b.get_y(i, j, k) - b.get_y(i, j, k - 1));
				T curl_Bx = dyBz - dzBy;
				T dtEx = c2<T> * curl_Bx - T(4.0) * pi<T> * J.get_x(i, j, k);
				
				e.set_x(e.get_x(i, j, k) + dt * dtEx, i, j, k);
			}
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 1; k < nz - 1; k++)
		for(int j = 0; j < ny - 1; j++)
			for(int i = 1; i < nx - 1; i++) {
				T dzBx = inv_dz * (b.get_x(i, j, k) - b.get_x(i, j, k - 1));
				T dxBz = inv_dx * (b.get_z(i, j, k) - b.get_z(i - 1, j, k));
				T curl_By = dzBx - dxBz;
				T dtEy = c2<T> * curl_By - T(4.0) * pi<T> * J.get_y(i, j, k);
				
				e.set_y(e.get_y(i, j, k) + dt * dtEy, i, j, k);
			}
	#pragma omp parallel for simd collapse(3) schedule(static)
	for(int k = 0; k < nz - 1; k++)
		for(int j = 1; j < ny - 1; j++)
			for(int i = 1; i < nx - 1; i++) {
				T dxBy = inv_dx * (b.get_y(i, j, k) - b.get_y(i - 1, j, k));
				T dyBx = inv_dy * (b.get_x(i, j, k) - b.get_x(i, j - 1, k));
				T curl_Bz = dxBy - dyBx;
				T dtEz = c2<T> * curl_Bz - T(4.0) * pi<T> * J.get_z(i, j, k);
				
				e.set_z(e.get_z(i, j, k) + dt * dtEz, i, j, k);
			}
}

template void fdtd_update_b(VectorField<double> &b_data, const VectorField<double> &e_data, double dt) noexcept;
template void fdtd_update_e(VectorField<double> &e_data, const VectorField<double> &b_data, const VectorField<double> &j_data, double dt) noexcept;

template void fdtd_update_b(VectorField<float> &b_data, const VectorField<float> &e_data, float dt) noexcept;
template void fdtd_update_e(VectorField<float> &e_data, const VectorField<float> &b_data, const VectorField<float> &j_data, float dt) noexcept;
