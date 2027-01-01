# Copyright (c) 2026 Banu Darius-Matei
# SPDX-License-Identifier: MIT

import subprocess
import numpy as np
from pathlib import Path

bohr_r = 5.291772109e-9
c = 137.036

MAIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MAIN_DIR.parent
BIN_DIR = PROJECT_ROOT / "bin"
OUTPUT_DIR = PROJECT_ROOT / "output"

def output_init_files(sim_parameters, lasers):
    input_file = sim_parameters.input_file
    laser_file = sim_parameters.input_laser
    laser_count = len(lasers)
    
    with open(input_file, "w") as file:
        file.write(f"t_f {sim_parameters.t_f}\n")
        file.write(f"ppc {sim_parameters.ppc}\n")
        file.write(f"n_e {sim_parameters.n_e * (bohr_r ** 3)}\n")
        file.write(f"num_x {sim_parameters.num[0]}\n")
        file.write(f"num_y {sim_parameters.num[1]}\n")
        file.write(f"num_z {sim_parameters.num[2]}\n")
        file.write(f"steps {sim_parameters.steps}\n")
        file.write(f"substeps {sim_parameters.substeps}\n")
        file.write(f"use_gpu {int(sim_parameters.use_gpu)}\n")
        file.write(f"max_dim_mult_x {sim_parameters.max_dim_mult[0]}\n")
        file.write(f"max_dim_mult_y {sim_parameters.max_dim_mult[1]}\n")
        file.write(f"max_dim_mult_z {sim_parameters.max_dim_mult[2]}\n")
        file.write(f"window_move_step {sim_parameters.window_move_step}\n")
        file.write(f"laser_count {laser_count}\n")
    
    with open(laser_file, "w") as file:
        for i in np.arange(laser_count):
            file.write(f"r0_x {lasers[i].r0[0]}\n")
            file.write(f"r0_y {lasers[i].r0[1]}\n")
            file.write(f"r0_z {lasers[i].r0[2]}\n")
            file.write(f"p {lasers[i].p}\n")
            file.write(f"m {lasers[i].m}\n")
            file.write(f"a0 {lasers[i].a0}\n")
            file.write(f"tau {lasers[i].tau}\n")
            file.write(f"psi {lasers[i].psi}\n")
            file.write(f"phi {lasers[i].phi}\n")
            file.write(f"theta {lasers[i].theta}\n")
            file.write(f"omega {lasers[i].omega}\n")
            file.write(f"w0_mult {lasers[i].w0_mult}\n")
            file.write(f"zeta_x_real {lasers[i].zeta_x[0]}\n")
            file.write(f"zeta_x_imag {lasers[i].zeta_x[1]}\n")
            file.write(f"zeta_y_real {lasers[i].zeta_y[0]}\n")
            file.write(f"zeta_y_imag {lasers[i].zeta_y[1]}\n")
            
def check_parameters(sim_parameters, lasers):
    lambda_0 = 2.0 * np.pi * c / lasers[0].omega
    r_max = np.array(sim_parameters.max_dim_mult) * np.array(lasers[0].w0_mult) * lambda_0
    dx = 2.0 * r_max / ( np.array(sim_parameters.num) - 1 )
    dt = sim_parameters.t_f / sim_parameters.steps 
    cfl = c * dt * np.sqrt(np.sum(dx ** (-2.0)))
    cells_per_lambda = lambda_0 / dx
    print("Parameters check:")
    print(f"CFL: {cfl:0.3f}")
    print(f"Cells per wavelength: {cells_per_lambda[0]:0.1f}, {cells_per_lambda[1]:0.1f}, {cells_per_lambda[2]:0.1f}")
    if(cfl > 0.9 or np.min(cells_per_lambda) < 4):
        print("Simulation will be physically incorrect, improve spatial or temporal resolution.")
        #exit(1)
    
def run_simulation(sim_parameters, lasers):
    output_init_files(sim_parameters, lasers)
    
    if(sim_parameters.use_floats == False):
        arguments = [BIN_DIR / "exa_beam", sim_parameters.input_file, sim_parameters.input_laser, sim_parameters.output_directory]
    else:
        arguments = [BIN_DIR / "exa_beam", "--float", sim_parameters.input_file, sim_parameters.input_laser, sim_parameters.output_directory]
    
    subprocess.run(arguments, text=True)
