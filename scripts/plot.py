# Copyright (c) 2026 Banu Darius-Matei
# SPDX-License-Identifier: MIT

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

def plot_gauss_law():
    filename = "output/diagnostics.bin"
    output = "output-image/divergence.png"
    data = np.fromfile(filename, dtype=np.float32).reshape(-1, 3)
    divergence = data[:, 0]
    
    plt.figure()
    plt.plot(divergence)
    plt.xlabel("Step / substep")
    plt.ylabel(r"$\sqrt{\frac{1}{N}\sum\left(\nabla \cdot \mathbf{E} - \rho / \epsilon_0 \right)^2}$")
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

def plot_total_energy():
    filename = "output/diagnostics.bin"
    output = "output-image/total_energy.png"
    data = np.fromfile(filename, dtype=np.float32).reshape(-1, 3)
    
    em_energy = data[:, 1]
    kin_energy = data[:, 2]
    total_energy = em_energy + kin_energy
    
    plt.figure()
    plt.plot(em_energy, label=r"$\int w_{em}dV$")
    plt.plot(kin_energy, label=r"$\sum w_{kin}$")
    plt.plot(total_energy, label="Total energy", linestyle="--")
    plt.xlabel("Step / substep")
    plt.ylabel("Energy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()
