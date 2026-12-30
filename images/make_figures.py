""" Make the figures of the README and the user guide

    Run from the main folder:  python3 images/make_figures.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Draw to files, without a window
import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(FOLDER))
from earthing import Network, Soil, apparent_resistivity, rectangle


def save(name, ax=None):
    """ Save the plot of the axes, or the last plot """
    figure = ax.figure if ax is not None else plt.gcf()
    figure.savefig(os.path.join(FOLDER, name), dpi=150)
    plt.close('all')


# --- Figures 1 to 5: grid with rods, case study 1 of ENA EREC S34 ---

xlim, ylim, zlim = (-5, 35), (-5, 25), (-5, 2)

network = Network(rho=75, Ig=1477)
network.add_mesh([0, 0, -0.6], Lx=30, Ly=20, Nx=2, Ny=4, w=0.02)
for x, y in ((0, 0), (10, 0), (20, 0), (30, 0), (0, 20), (10, 20), (20, 20), 
             (30, 20), (0, 10), (30, 10)):
    network.add_rod([x, y, -0.6], radius=0.008, length=3.6)

save('Figure_1.png', network.plot_geometry_3d(xlim=xlim, ylim=ylim, zlim=zlim, show=False))

network.generate_model()
network.solve_model()
network.solve_surface_potential_fast(grid=(100, 100), xlim=xlim, ylim=ylim)
save('Figure_2.png', network.plot_geometry_3d(xlim=xlim, ylim=ylim, zlim=zlim, ground=False, 
                                              ground_pot=True, current_distribution=True, show=False))
save('Figure_3.png', network.plot_surface_potential(xlim=xlim, ylim=ylim, grid_spacing=5, show=False))
network.mesh_voltage(rectangle((0, 0), 30, 20), plot=True, grid_spacing=5)
save('Figure_4.png')
network.step_voltage(rectangle((-1, -1), 32, 22), plot=True, grid_spacing=5)
save('Figure_5.png')

# --- Figure 6: voltages along a line through the middle of the left meshes ---

save('Figure_6.png', network.plot_voltages_along_line(start=(-10, 5), end=(40, 5), show=False))

# --- Figures 7 and 8: two layers, example of the two-layer notebook ---

spacing = [1, 2, 4, 8, 16, 32]  # m
resistance = [16.4, 9.2, 5.95, 4.35, 3.1, 1.94]  # ohm
resistivity = apparent_resistivity(spacing=spacing, resistance=resistance)
soil = Soil.from_measurements(spacing=spacing, resistivity=resistivity)
save('Figure_7.png', soil.plot_measurements(spacing=spacing, resistivity=resistivity, show=False))

network = Network(rho=soil.rho, Ig=500, rho_lower=soil.rho_lower, layer_depth=soil.layer_depth)
network.add_mesh([0, 0, -0.5], Lx=20, Ly=20, Nx=5, Ny=5, w=0.025)
for x in (0, 20):
    for y in (0, 20):
        network.add_rod([x, y, -0.5], radius=0.008, length=6)
save('Figure_8.png', network.plot_geometry_3d(xlim=(-3, 23), ylim=(-3, 23), zlim=(-8, 1), show=False))
