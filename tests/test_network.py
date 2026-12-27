# -*- coding: utf-8 -*-
"""Tests of the numerical solver (Network). The checks against the published
standards are in ``validation/``.

    python3 -m pytest tests
"""

import os
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")

import earthing as library  # noqa: E402


def _solved(build, size, rho=100):
    network = library.Network(rho, 1)
    build(network)
    network.generate_model_fast(size)
    network.solve_model()
    return network


def test_import_does_not_load_matplotlib():
    code = 'import sys; import earthing; assert "matplotlib" not in sys.modules'
    subprocess.run([sys.executable, '-c', code], check=True, cwd=_REPO_ROOT)


def test_points_in_polygon():
    points = [[.5, .5], [1, 1], [0, .5], [1.5, .5], [1.5, 1.5], [-1, 1]]
    corners = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    assert library.points_in_polygon(points, corners).tolist() == [True, True, True, True, False, False]


def test_plots_still_work():
    network = _solved(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05), .5)
    network.solve_surface_potential_fast((9, 9))
    network.plot_surface_potential()
    network.plot_geometry_3d(ground_pot=True, current_distribution=True, normal=True)
    network.mesh_voltage(library.rectangle((0, 0), 5, 5), mesh_no=4, plot=True)
