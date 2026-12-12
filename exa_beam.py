# Copyright (c) 2026 Banu Darius-Matei
# SPDX-License-Identifier: MIT

import numpy as np
#import scripts.render as render
import scripts.sim_init as sim_init
import scripts.programs as programs
import scripts.plot as plot

use_gpu = True
use_floats = True
output_laser_fields = True

steps = 2000
substeps = 100
num = [ 128, 128, 256 ]
max_dim_mult = [ 3.0, 3.0, 6.0 ]

n_e_cm3 = 1.0e19
p = 0
m = 1
a0 = 0.02
tau = 4.0
omega = 0.057
w0_mult = 6.0

psi = -1.7 * np.pi * max_dim_mult[2] * w0_mult
tf = 3.0 * max_dim_mult[2] * w0_mult * 2.0 * np.pi / omega

phi = np.radians(0.0)
theta = np.radians(0.0)

r0 = [ 0.0, 0.0, 0.0 ]
zeta_x = [ 1.0, 0.0 ]
zeta_y = [ 0.0, 0.0 ]

if __name__ == "__main__":
    sim_parameters = sim_init.SimParameters(tf, n_e_cm3, steps, substeps, num, max_dim_mult, use_gpu, use_floats, output_laser_fields)
    
    lasers = [
        sim_init.Laser(zeta_x, zeta_y, phi, theta, r0, a0, p, m, w0_mult, omega, tau, psi),
        #sim_init.Laser(zeta_x, zeta_y, phi, np.radians(90.0), r0, a0, p, - m, w0_mult, omega, tau, psi)
    ]
    
    programs.run_simulation(sim_parameters, lasers)
    
    plot.plot_divergence()
    plot.plot_total_energy()
    #render.render_paraview()
    
    print("Exa-Beam finished!\a")
