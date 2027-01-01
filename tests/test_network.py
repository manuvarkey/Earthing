# -*- coding: utf-8 -*-
"""Tests of the numerical solver (Network). The checks against the published
standards are in ``validation/``.

    python3 -m pytest tests
"""

import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")

import earthing as library  # noqa: E402


# Settings of the versions before 3.0: strips and rods as circular plates
DISCS = {'lines': False, 'min_pieces': None}


@pytest.fixture(autouse=True)
def close_plots():
    """Plots stay in memory until they are closed"""
    yield
    if 'matplotlib.pyplot' in sys.modules:
        sys.modules['matplotlib.pyplot'].close('all')


def _solved(build, size, rho=100):
    network = library.Network(rho, 1)
    build(network)
    network.generate_model_fast(size, **DISCS)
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


def test_plots_contain_all_electrodes_when_shown(monkeypatch):
    import matplotlib.pyplot as plt
    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(len(plt.gca().lines)))
    # Six subnets: more than the number of colours
    network = library.Network(100, 1)
    for x in (0, 3, 6, 9, 12):
        network.add_rod([x, 0, -.5], .008, 2)
        network.add_subnet(1)
    network.add_plate([15, 0, -1.5], 1, 2, n_cap=[0, 1, 0])
    network.generate_model()
    network.solve_model()
    network.solve_surface_potential_fast((5, 5))
    network.plot_geometry_3d()
    network.plot_surface_potential()
    assert shown == [6, 6]
    # The last outline is the plate: 1 m wide and 2 m high, and closed
    x, y, z = network.plot_geometry_3d(show=False).lines[-1].get_data_3d()
    assert len(shown) == 2
    assert (np.ptp(x), np.ptp(y), np.ptp(z)) == pytest.approx((1, 0, 2))
    assert (x[0], z[0]) == (x[-1], z[-1])


def test_plot_shows_where_the_soil_layers_meet():
    def surfaces(soil, **options):
        network = library.Network(100, 1, **soil)
        network.add_rod([0, 0, -.5], .008, 3)
        return len(network.plot_geometry_3d(show=False, **options).collections)
    two_layers = dict(rho_lower=500, layer_depth=2)
    assert surfaces({}) == 1  # Only the ground
    assert surfaces(two_layers) == 2
    assert surfaces(two_layers, layer=False) == 1
    assert surfaces(two_layers, zlim=(-1, 1)) == 1  # Below the plot


def _difference_from_model(formula, build, soil):
    """Resistance by a formula divided by that of the model"""
    model = library.Network(soil[0], 1, *soil[1:])
    build(model)
    model.generate_model()
    model.solve_model()
    return formula/model.V[0]


# Soils with the limits of the difference which are given in the comments
SOILS = [(100, 300, .04, .12), (300, 100, .04, .12), (100, 1000, .06, .30), (1000, 100, .06, .30)]


@pytest.mark.parametrize('rho, rho_lower, low, high', SOILS)
@pytest.mark.parametrize('depth', [1, 1.5, 3, 8])
def test_rod_formula_for_two_layers(rho, rho_lower, low, high, depth):
    soil = (rho, rho_lower, depth)
    for length in (1.5, 3, 10):
        for diameter, top in ((.016, 0), (.05, .3), (.016, .5)):
            ratio = _difference_from_model(
                library.resistance_pipe_two_layer(*soil, length, diameter, h=top),
                lambda n: n.add_rod([0, 0, -top], diameter/2, length), soil)
            assert 1 - low < ratio < 1 + high


@pytest.mark.parametrize('rho, rho_lower, high', [(100, 300, .07), (300, 100, .07), (100, 1000, .15), (1000, 100, .15)])
def test_grid_formula_for_two_layers(rho, rho_lower, high):
    for depth in (1, 5):
        for side, n in ((10, 3), (30, 6)):
            soil = (rho, rho_lower, depth)
            ratio = _difference_from_model(
                library.resistance_grid_two_layer(*soil, side**2, 2*n*side, side/(n - 1), .012),
                lambda network: network.add_mesh([0, 0, -.5], side, side, n, n, .024), soil)
            assert .96 < ratio < 1 + high


def test_formulas_for_two_layers_with_equal_layers():
    # A rod with its top at the surface: the same as in uniform soil
    rod = library.resistance_pipe_two_layer
    for depth in (2, 5):
        assert rod(100, 100, depth, 3, .016) == pytest.approx(library.resistance_pipe(100, 3, .016))
    # The result does not jump where the rod reaches the lower layer
    assert rod(100, 500, 2.999999, 3, .016) == pytest.approx(rod(100, 500, 3, 3, .016), rel=1e-4)
    # The resistivities may be equal or almost equal
    grid = library.resistance_grid_two_layer
    assert grid(100, 100, 3, 900, 360, 6, .012) == pytest.approx(grid(100, 100.001, 3, 900, 360, 6, .012), rel=1e-4)
    # Both must start in the upper layer
    with pytest.raises(ValueError):
        rod(100, 500, .5, 3, .016, h=.5)
    with pytest.raises(ValueError):
        grid(100, 500, .5, 900, 360, 6, .012)


def test_voltages_along_line():
    network = _solved(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05), .5)
    line = network.voltages_along_line((-2, 2), (4, 10), spacing=.25)
    assert line['distance'][[0, -1]] == pytest.approx([0, 10])
    assert np.diff(line['distance']) == pytest.approx(.25)
    assert (line['x'][-1], line['y'][-1]) == pytest.approx((4, 10))
    # Compare one point with the single calculations
    x, y = line['x'][12], line['y'][12]
    potential = network.surface_potential_points([x], [y])[0]
    assert line['potential'][12] == pytest.approx(potential)
    assert line['touch'][12] == pytest.approx(network.V[0] - potential)
    # Another calculation of the step voltage: 360 directions
    angles = np.radians(np.arange(360))
    around = network.surface_potential_points(x + np.cos(angles), y + np.sin(angles))
    exact = np.max(np.abs(around - potential))
    assert .97*exact < line['step'][12] <= exact*(1 + 1e-9)
    # Currents with a phase angle give the same voltages
    network.set_currents([1j*network.Ig[0]])
    turned = network.voltages_along_line((-2, 2), (4, 10), spacing=.25)
    assert turned['touch'] == pytest.approx(line['touch'])
    assert turned['step'] == pytest.approx(line['step'])
    ax = network.plot_voltages_along_line((-2, 2), (4, 10), spacing=.25, show=False)
    assert ax.lines[0].get_ydata() == pytest.approx(line['potential'])
    with pytest.raises(ValueError):
        network.voltages_along_line((1, 1), (1, 1))


@pytest.mark.parametrize('method', ['generate_model', 'generate_model_fast'])
def test_rows_are_the_potential_at_an_element(method):
    """Each row times the currents is the potential at that element, which is
    the voltage of its subnet"""
    network = library.Network(100, 1)
    network.add_strip([0, 0, -.5], [4, 0, -.5], .05)
    network.add_plate([6, 0, -1.5], 1, 1)
    getattr(network, method)(.5)
    network.solve_model()
    n = len(network.discrete_elements)
    # Elements of both kinds, so of different size
    for i in (0, n - 1):
        others = [j for j in range(n) if j != i]
        loc = network.discrete_elements[i].loc
        row = [network.discrete_elements[j].pot_coeff(loc)
               + network.discrete_elements[j].pot_coeff(loc, mirror=True) for j in others]
        assert network.A[i, others] == pytest.approx(row)


@pytest.mark.parametrize('method', ['generate_model', 'generate_model_fast'])
def test_turned_plate_has_the_same_resistance(method):
    results = []
    for angle in (0, 30, 45, 90):
        a = np.radians(angle)
        network = library.Network(100, 1)
        network.add_plate([0, 0, -1.5], 1.2, 1.2, n_cap=[np.cos(a), np.sin(a), 0])
        getattr(network, method)(.15)
        network.solve_model()
        results.append(network.V[0])
    assert results == pytest.approx([results[0]]*4, rel=1e-6)


def test_progress_can_stop_the_calculation():
    class Stop(Exception):
        pass

    def progress(part):
        raise Stop

    network = library.Network(100, 1)
    network.add_strip([0, 0, -.5], [10, 0, -.5], .05)
    with pytest.raises(Stop):
        network.generate_model_fast(.25, progress=progress, **DISCS)


def _disc_potential(element, loc):
    """The formula of the disc written out for one point, with the image"""
    total = 0
    for sign in (1, -1):
        flip = np.array([1, 1, sign])
        d, normal, a = loc - element.loc*flip, element.normal*flip, element.radius
        z = abs(d @ normal)
        A = d @ d - a**2
        alpha = np.sqrt(max((A + np.sqrt(A**2 + 4*a**2*z**2))/2, 0))
        total += element.rho/(4*np.pi*a)*np.arctan2(a, alpha)
    return total


def test_equations_and_potential_of_discs():
    network = library.Network(100, 1)
    network.add_strip([0, 0, -.5], [4, 1, -.8], .05)
    network.add_rod([6, 0, -.5], .008, 2)
    network.add_plate([8, 0, -1.5], 1, 1, n_cap=[1, 1, 1], h_cap=[1, -1, 0])
    network.generate_model(.25, **DISCS)
    elements = network.discrete_elements
    expected = [[_disc_potential(source, element.loc) for source in elements] for element in elements]
    n = len(elements)
    assert network.A[:n, :n] == pytest.approx(np.array(expected), rel=1e-9)
    # The disc itself: rho/(8a)
    assert elements[0].pot_coeff_self() == pytest.approx(100/(8*elements[0].radius))
    network.solve_model()
    loc = np.array([3., 2., -.1])
    assert network.get_point_potential(loc) == pytest.approx(
        sum(current*_disc_potential(source, loc) for current, source in zip(network.I, elements)))
    network.solve_surface_potential((3, 2), (0, 4), (1, 2))
    assert network.Vg.shape == (2, 3)
    assert network.Vg[1, 2] == pytest.approx(network.get_point_potential([4, 2, 0]))



def test_short_electrodes_have_an_element():
    assert _solved(lambda n: n.add_strip([0, 0, -.5], [.2, 0, -.5], .05), .25).V[0] > 0
    assert _solved(lambda n: n.add_plate([0, 0, -1.5], .6, .6), .4).V[0] > 0


def test_mesh_needs_two_conductors_in_each_direction():
    with pytest.raises(ValueError):
        library.Network(100, 1).add_mesh([0, 0, -.5], 10, 10, 1, 3, .05)


def test_element_size_of_one_electrode():
    network = library.Network(100, 1)
    network.add_strip([0, 0, -.5], [10, 0, -.5], .05, id='strip')
    network.add_rod([10, 0, -.5], .008, 3, size=.1, id='rod')
    network.mesh_geometry(.5, **DISCS)
    assert len(network.discrete_elements) == 20 + 30
    assert [element.id for element in network.elements[0]] == ['strip', 'rod']


@pytest.mark.parametrize('angle', [90, 45, 26.565, 10])
def test_crossing_strips(angle):
    """Crossing strips gave elements on top of each other: 0.224 Ohm at size
    0.4 and -642 Ohm at 0.22 for the right angle, in place of about 31"""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))

    def build(network):
        network.add_strip([-1, 0, -.5], [1, 0, -.5], .05)
        network.add_strip([-c, -s, -.5], [c, s, -.5], .05)

    results = [_solved(build, size).V[0] for size in (.4, .33, .25, .22, .2, .15, .1)]
    assert max(results)/min(results) < 1.2
    assert np.all(np.diff(results) < 0.02*results[0])   # settles from above


def test_mesh_at_any_spacing():
    for spacing in (0.7, 0.8, 1.0, 2.9, 3.9):
        results = [_solved(lambda n: n.add_mesh([0, 0, -.5], 2*spacing, 2*spacing, 3, 3, .05), size).V[0]
                   for size in (.25, .23, .21)]
        assert max(results)/min(results) < 1.03


def test_networks_that_touch_are_an_error():
    network = library.Network(100, 1)
    network.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05, id='mesh')
    network.add_subnet(0)
    network.add_rod([10, 5, 0], .008, 3, id='rod')
    with pytest.raises(library.ElectrodesTouchError) as info:
        network.generate_model_fast(.25, **DISCS)
    assert info.value.ids == ('mesh', 'rod')


def _two_networks():
    network = library.Network(100, 1)
    network.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05, id='mesh')
    network.add_subnet(0)
    network.add_rod([15, 5, -.5], .008, 3, size=.1, id='rod')
    network.generate_model_fast(.25, **DISCS)
    network.solve_model()
    return network


def test_resistance_matrix_and_superposition():
    network = _two_networks()
    r = network.resistance_matrix()
    assert r == pytest.approx(r.T)
    # A rod with no net current changes little: its resistance is that of the rod alone
    alone = _solved(lambda n: n.add_rod([15, 5, -.5], .008, 3), .1).V[0]
    assert r[1, 1] == pytest.approx(alone, rel=.02)
    # Any currents: the matrix gives what a solve with these currents gives
    network.set_currents([100, -30])
    direct = library.Network(100, 100)
    direct.elements, direct.Ig = network.elements, [100, -30]
    direct.generate_model_fast(.25, **DISCS)
    direct.solve_model()
    assert network.V == pytest.approx(direct.V)
    # Phasors
    network.set_currents([100j, -30j])
    assert np.abs(network.V) == pytest.approx(np.abs(direct.V))


def test_not_physical_solution_is_an_error():
    network = _solved(lambda n: n.add_strip([0, 0, -.5], [5, 0, -.5], .05), .5)
    network.A[:-1, :-1] *= -1
    with pytest.raises(ValueError):
        network.solve_model()


def test_step_map_agrees_with_step_voltage():
    network = _solved(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05), .25)
    network.set_currents([1000])
    corner = library.rectangle((-1, -1), 2, 2)
    _place, expected = network.step_voltage(corner, mesh_no=10)
    x = np.linspace(-1, 1, 21)
    assert network.step_voltage_map(x, x).max() == pytest.approx(expected, abs=.001)


def test_maps_agree_with_the_potential_at_points():
    network = _solved(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05), .25)
    x, y = np.array([-3., 2., 5.]), np.array([1., 7.])
    potential = network.surface_potential_map(x, y)
    assert potential.shape == (2, 3)
    assert potential[1, 0] == pytest.approx(network.get_point_potential(np.array([-3., 7., 0.])), rel=.01)
    assert network.surface_potential_points([-3.], [7.])[0] == pytest.approx(potential[1, 0])
    assert network.touch_voltage_map(x, y) == pytest.approx(network.V[0] - potential)
    # Any currents: the map is the sum of the maps of the subnets
    network = _two_networks()
    maps = []
    for currents in ([100, 0], [0, -30], [100, -30]):
        network.set_currents(currents)
        maps.append(network.surface_potential_map(x, y))
    assert maps[2] == pytest.approx(maps[0] + maps[1])


def _line_model(build, size, current=1):
    network = library.Network(100, current)
    build(network)
    network.generate_model_fast(size, lines=True, min_pieces=None)
    network.solve_model()
    return network


@pytest.mark.parametrize('diameter', [.016, .05, .1])
def test_line_sources_agree_with_the_rod_formula_at_any_size(diameter):
    expected = library.resistance_pipe(100, 3, diameter)
    for size in (1, .5, .25, .1, .05):
        network = _line_model(lambda n: n.add_rod([0, 0, 0], diameter/2, 3), size)
        assert network.V[0] == pytest.approx(expected, rel=.02)


def test_line_sources_agree_with_the_strip_formula():
    expected = library.resistance_strip(100, 20, .5, .05)
    for size in (1, .5, .25, .1):
        network = _line_model(lambda n: n.add_strip([0, 0, -.5], [20, 0, -.5], .05), size)
        assert network.V[0] == pytest.approx(expected, rel=.03)


def test_surface_potential_over_a_shallow_strip_is_even():
    """Long elements near the surface are lines on the map too"""
    network = _line_model(lambda n: n.add_strip([0, 0, -.1], [20, 0, -.1], .05), 1, 100)
    v = network.surface_potential_map(np.arange(8, 12, .1), [0.0])[0]
    assert v.max()/v.min() < 1.02
    assert v.max() < network.V[0]


def test_line_element_is_the_sum_of_points_along_it():
    element = library.DiscreteElementLine([1, 2, -3], 100, .01, [.3, .4, -.5], .001)
    s = (np.arange(20000) + .5)/20000 - .5
    for mirror in (False, True):
        flip = np.array([1, 1, -1 if mirror else 1])
        places = (element.loc + s[:, None]*element.delta_vec)*flip
        for point in ([1.1, 2, -3], [1.3, 2.4, -3.2], [3, 1, 0]):
            expected = np.mean(100/(4*np.pi*np.linalg.norm(places - point, axis=1)))
            assert element.pot_coeff(point, mirror) == pytest.approx(expected, rel=1e-6)


def test_line_and_plate_elements_in_one_model():
    def build(n):
        n.add_rod([0, 0, 0], .008, 3)
        n.add_plate([3, 0, -1], .6, .6)

    network = _line_model(build, .3)
    kinds = [type(element) for element in network.discrete_elements]
    assert kinds == [library.DiscreteElementLine]*10 + [library.DiscreteElementPlate]*4
    # The potential at an element is the voltage of the network
    for element in (network.discrete_elements[0], network.discrete_elements[-1]):
        assert network.get_point_potential(element.loc) == pytest.approx(network.V[0], rel=1e-9)
    # Close to a rod it is that of a model with much smaller elements
    coarse, fine = (_line_model(lambda n: n.add_rod([0, 0, 0], .008, 3), size) for size in (.3, .02))
    assert coarse.get_point_potential([.1, 0, 0]) == pytest.approx(fine.get_point_potential([.1, 0, 0]), rel=.01)


def test_mesh_data_by_electrode():
    data = _two_networks().get_mesh()
    assert set(data['id']) == {'mesh', 'rod'}
    assert data['id'].count('rod') == 30   # its own element size
    assert data['current'][data['subnet'] == 0].sum() == pytest.approx(1)
    assert data['current'][data['subnet'] == 1].sum() == pytest.approx(0)
    # Each element has the sides of its piece of the electrode
    for name, (along, across), radius in zip(data['id'], data['sides'], data['line_radius']):
        assert (across is None) == (name == 'rod')
        if across is not None:
            assert np.linalg.norm(across) == pytest.approx(.05) and along @ across == 0 and radius == .05/4


def test_voltages_for_negative_currents_and_phasors():
    """They have the size of those for a positive current"""
    network = _solved(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05), .5)
    corner = library.rectangle((-1, -1), 6, 6)
    results = []
    for current in (100, -100, 100j, 60 + 80j):
        network.set_currents([current])
        network.solve_surface_potential((3, 3))
        slow = network.Vg
        network.solve_surface_potential_fast((3, 3))
        results.append([network.mesh_voltage(corner, mesh_no=4)[1], network.step_voltage(corner, mesh_no=4)[1],
                        abs(slow[1, 1]), abs(network.Vg[1, 1])])
        network.plot_surface_potential()
        network.plot_geometry_3d(ground_pot=True, current_distribution=True)
    assert results[0][0] > 0
    for result in results[1:]:
        assert result == pytest.approx(results[0], abs=.002)


def test_mesh_voltage_of_a_subnet_below_the_ground_around_it():
    """A rod without a current near a mesh: the ground is at the higher voltage"""
    network = _two_networks()
    network.set_currents([1000, 0])
    value = network.mesh_voltage(library.rectangle((9, 4), 2, 2), mesh_no=4, subnet=1)[1]
    x, y = np.linspace(9, 11, 9), np.linspace(4.25, 6, 8)
    assert value == pytest.approx(network.touch_voltage_map(x, y, subnet=1).max(), rel=.02)


def test_current_density_of_each_electrode():
    def build(n):
        n.add_strip([0, 0, -.5], [10, 0, -.5], .04, id='strip')
        n.add_strip([0, 5, -.5], [10, 5, -.5], .04, id='round', is_round=True)
        n.add_rod([0, 10, -.5], .01, 3, id='rod')
        n.add_plate([10, 10, -1], .6, .5, id='plate')

    for lines in (False, True):
        network = library.Network(100, 100)
        build(network)
        network.generate_model(.25, lines=lines, min_pieces=None)
        network.solve_model()
        data = network.current_density()
        assert data['id'] == ['strip', 'round', 'rod', 'plate']
        assert data['current'].sum() == pytest.approx(100)
        # Both faces, or the round surface: the round conductor has a diameter of 20 mm
        assert data['surface'] == pytest.approx([2*.04*10, np.pi*.02*10, np.pi*.02*3, 2*.6*.5])
        assert data['density'] == pytest.approx(data['current']/data['surface'])
        assert np.all(data['highest'] >= data['density'])
        # The size of the current counts, also with a phase angle
        network.set_currents([-60 + 80j])
        assert network.current_density()['density'] == pytest.approx(data['density'])


def test_round_conductor_changes_the_surface_only():
    networks = [_line_model(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .02, is_round=is_round), .5)
                for is_round in (False, True)]
    assert networks[0].V == pytest.approx(networks[1].V, rel=1e-12)
    flat, curved = (network.current_density()['density'] for network in networks)
    assert curved == pytest.approx(flat*4/np.pi)


def test_current_density_of_an_electrode_on_another_one():
    def build(n):
        n.add_rod([0, 0, 0], .008, 3, id='first')
        n.add_rod([0, 0, 0], .008, 3, id='second')

    data = _line_model(build, .3).current_density()
    assert sorted(data['current']) == pytest.approx([0, 1])
    assert min(data['density']) == 0 and np.all(np.isfinite(data['highest']))


def test_least_number_of_elements_of_an_electrode():
    def build(n):
        n.add_plate([0, 0, -1.5], .6, .9, id='plate')
        n.add_rod([5, 0, -.5], .008, 3, id='rod')
        n.add_rod([5, 5, -.5], .008, 3, size=1, id='own size')
        n.add_strip([10, 0, -.5], [80, 0, -.5], .025, id='long strip')

    def count(**options):
        network = library.Network(100, 1)
        build(network)
        network.mesh_geometry(.5, **dict(DISCS, **options))
        names = network.get_mesh()['id']
        return [names.count(name) for name in ('plate', 'rod', 'own size', 'long strip')]

    assert count(lines=True) == [4, 6, 3, 140]
    assert count(lines=True, min_pieces=10) == [10*14, 10, 3, 140]
    # Plates have an even number of elements along each side
    assert count(lines=True, min_pieces=5) == [6*8, 6, 3, 140]
    # Strips and rods of circular plates do not change
    assert count(min_pieces=10) == [10*14, 6, 3, 140]
    with pytest.raises(ValueError):
        count(min_pieces=0)


def test_least_number_of_elements_of_a_mesh():
    network = library.Network(100, 1)
    network.add_mesh([0, 0, -.5], 4, 2, 2, 2, .02)
    network.mesh_geometry(.5, lines=True, min_pieces=10)
    # 0.2 m, from the shorter side, for all four conductors
    assert np.bincount(network.get_mesh()['electrode']).tolist() == [20, 20, 10, 10]


@pytest.mark.parametrize('build, coarse_error, error', [
    (lambda n: n.add_plate([0, 0, -1.5], .6, .6), .03, .005),
    (lambda n: n.add_strip([0, 0, -.5], [1, 0, -.5], .025), .04, .015)])
def test_least_number_of_elements_makes_short_electrodes_accurate(build, coarse_error, error):
    def resistance(size, **options):
        network = library.Network(100, 1)
        build(network)
        network.generate_model(size, **dict(DISCS, lines=True, **options))
        network.solve_model()
        return network.V[0]

    exact = resistance(.02)
    assert resistance(.5)/exact - 1 > coarse_error
    assert resistance(.5, min_pieces=10) == pytest.approx(exact, rel=error)


def test_permissible_touch_voltage_of_is3043():
    limit = library.touch_limit_is3043
    assert [limit(t) for t in (.1, .2, .5, 1, 3, 10, 100)] == [478, 428, 199, 104, 77, 75, 75]
    # Between two times: the next longer one, or a straight line on log scales
    assert limit(.3) == 199 and limit(.51) == 104 and limit(5) == 75
    assert limit(np.sqrt(.2*.5), 'log') == pytest.approx(np.sqrt(428*199))
    for t in (.1, .3, 1, 2, 20):
        assert limit(t) <= limit(t, 'log') + 1e-9
    with pytest.warns(UserWarning):
        assert limit(.05) == 478
    for arguments in ((0,), (-1,), (1, 'linear')):
        with pytest.raises(ValueError):
            limit(*arguments)


FENCE = [(-1, -1), (11, -1), (11, 11), (-1, 11), (-1, -1)]


def _mesh_and_fence_posts(n):
    """Mesh, with the posts of a fence 1 m outside it as a subnet without current"""
    n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .02)
    n.add_subnet(0)
    places = {(x, y) for x in range(-1, 12, 3) for y in (-1, 11)}
    for x, y in sorted(places | {(y, x) for x, y in places}):
        n.add_rod([x, y, -.05], .008, .6, size=.1)


def test_isolated_metal_against_its_posts():
    network = _line_model(lambda n: n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .02), .5, 400)
    exact = _line_model(_mesh_and_fence_posts, .5, 400)
    assert network.isolated_metal_voltage(FENCE) == pytest.approx(exact.V[1], rel=.05)
    place, value = network.isolated_touch_voltage(FENCE)
    # Highest value of the exact model within 1 m of the fence
    x = np.round(np.arange(-2, 12.01, .1), 6)
    xx, yy = np.meshgrid(x, x)
    from_fence = np.abs(np.maximum(np.abs(xx - 5), np.abs(yy - 5)) - 6)
    expected = exact.touch_voltage_map(x, x, subnet=1)[from_fence <= 1].max()
    assert value == pytest.approx(expected, rel=.07)
    assert np.max(np.abs(place - 5)) <= 7 + 1e-9


def test_isolated_metal_voltage_is_the_average_along_it():
    network = _line_model(lambda n: n.add_rod([0, 0, -.5], .008, 3), .3, 100)
    # A long and a short side count by their length
    points = [(1, 0), (9, 0), (9, 1)]
    long_side, short_side = (network.isolated_metal_voltage(part) for part in (points[:2], points[1:]))
    assert network.isolated_metal_voltage(points) == pytest.approx((8*long_side + short_side)/9)
    # The size of the voltage counts, also with a phase angle
    value = network.isolated_touch_voltage(points)[1]
    network.set_currents([60 - 80j])
    assert network.isolated_touch_voltage(points)[1] == pytest.approx(value, abs=.002)
    with pytest.raises(ValueError):
        network.isolated_metal_voltage([(1, 1), (1, 1)])


def test_isolated_equipment_has_nobody_inside():
    network = _line_model(lambda n: n.add_rod([1, 1, -.5], .008, 3), .3, 100)
    box = library.rectangle((0, 0), 2, 2)
    # The highest voltage is above the rod, in the middle of the box
    place, value = network.isolated_touch_voltage(box)
    assert place == pytest.approx([1, 1])
    place, outside = network.isolated_touch_voltage(box, stand_inside=False)
    assert outside < value
    assert np.any(place < 0) or np.any(place > 2)


def test_defaults():
    """Lines of 0.5 m with at least 10 for each electrode, also in mesh_geometry"""
    def build(n):
        n.add_mesh([0, 0, -.5], 10, 10, 3, 3, .02)
        n.add_rod([0, 0, -.5], .008, 3)
        n.add_plate([5, 5, -1.5], .6, .6)

    networks = [library.Network(100, 1) for _ in range(3)]
    for network in networks:
        build(network)
    networks[0].generate_model()
    networks[1].generate_model(.5, lines=True, min_pieces=10)
    networks[2].mesh_geometry()
    counts = [np.bincount(network.get_mesh()['electrode']).tolist() for network in networks]
    assert counts[0] == counts[1] == counts[2] == [20]*6 + [10, 100]
    for network in networks[:2]:
        network.solve_model()
    assert networks[0].V == pytest.approx(networks[1].V, rel=1e-12)
    # Soil without a surface layer is the default of the ENA TS 41-24 limits
    assert library.touch_limit_ts4124(.4) == 837
    assert library.step_limit_ts4124(1) == 17571


def test_short_and_thick_electrodes_keep_all_elements():
    """No element is lost as lying on top of its neighbour"""
    rod, strip = library.Network(100, 1), library.Network(100, 1)
    rod.add_rod([0, 0, 0], .1, .6)          # 0.2 m: twice the radius
    strip.add_strip([0, 0, -.5], [.4, 0, -.5], .1)  # 0.05 m: half the width
    for network, count in ((rod, 3), (strip, 8)):
        assert network.mesh_geometry() == count
        assert network.get_mesh()['surface'].sum() == pytest.approx(
            {3: 2*np.pi*.1*.6, 8: 2*.1*.4}[count])


@pytest.mark.parametrize('rho_backfill', [.12, 2.5, 60, 100])
@pytest.mark.parametrize('diameter', [.1, .25])
def test_backfill_agrees_with_the_formula_of_ieee_80(rho_backfill, diameter):
    """Eq. (58): rod of 3 m and 16 mm in a round shell"""
    network = library.Network(100, 1)
    network.add_rod([0, 0, 0], .008, 3, backfill_rho=rho_backfill, backfill_radius=diameter/2)
    network.generate_model()
    network.solve_model()
    expected = (rho_backfill*np.log(diameter/.016) + 100*(np.log(8*3/diameter) - 1))/(2*np.pi*3)
    assert network.V[0] == pytest.approx(expected, rel=.02)


def test_backfill_like_the_soil_changes_little():
    def resistance(**backfill):
        network = library.Network(100, 1)
        network.add_mesh([0, 0, -.5], 10, 10, 3, 3, .025, **backfill)
        network.generate_model()
        network.solve_model()
        return network.V[0]

    bare = resistance()
    radius = library.trench_radius(.3, .2)
    assert np.pi*radius**2 == pytest.approx(.3*.2)
    assert resistance(backfill_rho=100, backfill_radius=radius) == pytest.approx(bare, rel=.01)
    assert resistance(backfill_rho=2.5, backfill_radius=radius) < .95*bare


def test_backfill_surface_and_errors():
    network = library.Network(100, 1)
    network.add_rod([0, 0, 0], .008, 3, backfill_rho=2.5, backfill_radius=.1, id='rod')
    network.generate_model()
    network.solve_model()
    # The soil starts at the outside of the backfill
    assert network.current_density()['surface'] == pytest.approx([2*np.pi*.1*3])
    assert set(network.get_mesh()['backfill_radius']) == {.1}
    with pytest.raises(ValueError):
        network.generate_model(lines=False)
    for backfill in ({'backfill_rho': 2.5}, {'backfill_radius': .1}, {'backfill_rho': 0, 'backfill_radius': .1},
                     {'backfill_rho': 2.5, 'backfill_radius': .008}):
        with pytest.raises(ValueError):
            network.add_rod([5, 0, 0], .008, 3, **backfill)
    # The backfill of two subnets must not touch
    network.add_subnet(0)
    network.add_rod([.15, 0, 0], .008, 3, backfill_rho=2.5, backfill_radius=.1)
    with pytest.raises(library.ElectrodesTouchError):
        network.generate_model()


SOILS = [(100, 1000, 2), (300, 100, 4.6)]


def layered_network(rho, rho_lower, layer_depth, Ig=1):
    network = library.Network(rho, Ig, rho_lower, layer_depth)
    network.add_mesh([0, 0, -.5], 10, 10, 3, 3, .02)
    for loc in ([0, 0, -.5], [10, 0, -.5], [0, 10, -.5], [10, 10, -.5]):
        network.add_rod(loc, .008, 5, id='rod')
    return network


def solved(network, *args, **kwargs):
    network.generate_model(*args, **kwargs)
    network.solve_model()
    return network


def test_two_layers_with_equal_resistivity_are_uniform_soil():
    uniform = library.Network(100, 1)
    layered = library.Network(100, 1, 100, 2)
    for network in (uniform, layered):
        # Two rods, so that the elements are the same in both networks
        network.add_rod([0, 0, -.5], .008, 1.5)
        network.add_rod([0, 0, -2], .008, 1.5)
        solved(network, .5, min_pieces=None)
    assert layered.V[0] == pytest.approx(uniform.V[0], rel=1e-9)
    points = [[1, 0, 0], [1, 0, -1], [1, 0, -4]]
    assert layered.get_point_potential(points) == pytest.approx(uniform.get_point_potential(points), rel=1e-9)
    # A rod through both layers is one electrode
    network = library.Network(100, 1, 100, 2)
    network.add_rod([0, 0, -.5], .008, 3)
    solved(network, .5, min_pieces=None)
    assert network.V[0] == pytest.approx(uniform.V[0], rel=1e-9)
    assert len(network.current_density()['current']) == 1


def test_two_layers_approach_uniform_soil_at_the_limits():
    uniform = solved(layered_network(100, None, None)).V[0]
    assert solved(layered_network(100, 1000, 2000)).V[0] == pytest.approx(uniform, rel=.02)
    assert solved(layered_network(1000, 100, .005)).V[0] == pytest.approx(uniform, rel=.02)


@pytest.mark.parametrize('soil', SOILS)
def test_potential_and_current_where_the_layers_meet(soil):
    """The potential and the current density are the same on both sides, and no
    current leaves the surface"""
    rho, rho_lower, depth = soil
    network = solved(layered_network(*soil))
    small = .02  # Large compared with the small errors of the image series
    def potential(z):
        return network.get_point_potential([[12, 3, z], [20, 20, z]])
    above, below = potential(-depth), potential(-depth - 1e-9)
    assert above == pytest.approx(below, rel=1e-3)
    current_above = (potential(-depth + small) - above)/small/rho
    current_below = (below - potential(-depth - small))/small/rho_lower
    assert current_above == pytest.approx(current_below, rel=.05)
    current_surface = (potential(0) - potential(-small))/small/rho
    assert np.all(np.abs(current_surface) < .05*np.abs(current_above))
    # Far away only the lower layer counts
    assert network.get_point_potential([1e4, 0, 0]) == pytest.approx(rho_lower/(2*np.pi*1e4), rel=.02)


@pytest.mark.parametrize('soil', SOILS)
def test_two_layers_other_results(soil):
    network = solved(layered_network(*soil))
    x = np.arange(-2., 12.)
    fast = network.surface_potential_map(x, x)
    exact = network.get_point_potential(np.stack((*np.meshgrid(x, x), np.zeros((14, 14))), axis=-1))
    assert fast == pytest.approx(exact, rel=.02)
    # All elements are in one layer, and the result does not depend on the size
    for element in network.discrete_elements:
        ends = element.loc[2] + np.array([-.5, .5])*element.delta_vec[2] + soil[2]
        assert ends[0]*ends[1] > -1e-9
    assert solved(layered_network(*soil), .25).V[0] == pytest.approx(network.V[0], rel=.01)
    assert network.current_density()['current'].sum() == pytest.approx(1)


def test_two_layers_errors():
    for soil in ((100, 1, 50), (100, 1, None, 2), (100, 1, 0, 2), (100, 1, 50, 0)):
        with pytest.raises(ValueError):
            library.Network(*soil)
    with pytest.raises(ValueError):
        layered_network(100, 500, 2) + layered_network(100, 500, 3)
    joined = layered_network(100, 500, 2) + layered_network(100, 500, 2)
    assert (joined.soil.rho_lower, joined.soil.layer_depth) == (500, 2)
    assert library.Soil(100, 500, 2) == library.Soil(100, 500, 2) != library.Soil(100)
    assert library.Soil(100) != 100
    for soil in (library.Soil(100), library.Soil(100, 500, 2)):
        with pytest.raises(ValueError):
            soil.images(source_layer='upper', point_layer='Lower')
    # A plate which reaches both layers must have one horizontal side
    network = library.Network(100, 1, 500, 1.5)
    network.add_plate([0, 0, -1.5], 1, 1, n_cap=[0, 1, 0], h_cap=[1, 0, 1])
    with pytest.raises(ValueError):
        network.generate_model()
    network = library.Network(100, 1, 500, 2.5)
    network.add_plate([0, 0, -1.5], 1, 1)
    assert solved(network).V[0] > 0


@pytest.mark.parametrize('soil', SOILS + [(1000, 100, 2), (100, 100, 2)])
@pytest.mark.parametrize('position', [.05, .5, .99, 1.01, 2])
def test_soil_images_of_a_point_source(soil, position):
    """The three conditions for the images, for a source at position*depth"""
    rho, rho_lower, depth = soil
    z_source = -position*depth
    r = np.array([.05, .7, 3, 20, 100])  # Horizontal distance from the source
    source_layer = 'lower' if position > 1 else 'upper'
    images = {layer: library.Soil(*soil).images(source_layer=source_layer, point_layer=layer)
              for layer in ('upper', 'lower')}

    def potential_and_slope(z, layer):
        v = slope = 0
        for weight, mirror, shift in images[layer]:
            height = z - ((-z_source if mirror else z_source) + shift)
            distance = np.sqrt(r**2 + height**2)
            v = v + weight*rho/(4*np.pi*distance)
            slope = slope - weight*rho/(4*np.pi)*height/distance**3
        return v, slope

    # 1. No current through the surface
    v, slope = potential_and_slope(0, 'upper')
    assert np.all(np.abs(slope)*r < 1e-9*v)
    # 2 and 3. Same potential and current on both sides of the boundary
    v_upper, slope_upper = potential_and_slope(-depth, 'upper')
    v_lower, slope_lower = potential_and_slope(-depth, 'lower')
    assert v_upper == pytest.approx(v_lower, rel=5e-3)
    assert np.all(np.abs(slope_upper/rho - slope_lower/rho_lower) < 1e-3*v_lower/rho_lower/r)
    # No image inside the layer of the point, except the source itself
    for layer, layer_images in images.items():
        for weight, mirror, shift in layer_images:
            z = (-z_source if mirror else z_source) + shift
            if (mirror, shift) != (False, 0) and weight != 0:
                assert z >= -depth if layer == 'lower' else not -depth < z < 0


@pytest.mark.parametrize('soil', [(100, 500, 2), (500, 50, 1.5), (300, 100, 6)])
def test_soil_from_measurements(soil):
    spacing = np.array([.5, 1, 2, 3, 5, 8, 12, 20, 30])
    measured = library.Soil(*soil).predict_measurements(spacing)
    # Independent check with the series of the textbooks
    K = (soil[1] - soil[0])/(soil[1] + soil[0])
    n = np.arange(1, 400)[:, np.newaxis]
    x = 2*n*soil[2]/spacing
    series = np.sum(K**n*(1/np.sqrt(1 + x**2) - 1/np.sqrt(4 + x**2)), axis=0)
    assert measured == pytest.approx(soil[0]*(1 + 4*series), rel=1e-3)
    # The soil is found again, also if the measurements are not exact
    found = library.Soil.from_measurements(spacing, measured)
    assert (found.rho, found.rho_lower, found.layer_depth) == pytest.approx(soil, rel=1e-3)
    errors = np.array([1.03, .97, 1.02, .98, 1.03, 1, .97, 1.02, .99])
    found = library.Soil.from_measurements(spacing, measured*errors)
    assert (found.rho, found.rho_lower, found.layer_depth) == pytest.approx(soil, rel=.15)


@pytest.mark.parametrize('soil', [(100,), (100, 500, 2)])
def test_plot_of_measurements(soil):
    soil = library.Soil(*soil)
    spacing = [1, 2, 4, 8]
    measured = soil.predict_measurements(spacing=spacing)
    curve, points = soil.plot_measurements(spacing, measured, show=False).lines
    assert points.get_ydata() == pytest.approx(measured)
    # The curve passes through the points
    assert np.interp(spacing, *curve.get_data()) == pytest.approx(measured, rel=1e-3)


def test_measurements_in_uniform_soil_and_errors():
    spacing = [1, 2, 4, 8]
    assert library.Soil(100).predict_measurements(spacing) == pytest.approx([100]*4)
    assert library.Soil(100).predict_measurements(2) == pytest.approx(100)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # Two layers cannot be clear here
        found = library.Soil.from_measurements(spacing, [100]*4)
    assert (found.rho, found.rho_lower) == pytest.approx((100, 100), rel=.01)
    # Pins on the surface, and pins which are deep compared to their distance
    assert library.apparent_resistivity(2, 5) == pytest.approx(2*np.pi*2*5)
    assert library.apparent_resistivity(1, 5, 1000) == pytest.approx(4*np.pi*5, rel=.01)
    # Only the start of the change is seen, so the lower layer is not clear
    with pytest.warns(UserWarning):
        library.Soil.from_measurements([1, 2, 3], [100, 100, 1000])
    for a, rho in (([1, 2], [100, 90]), ([1, 2, 2], [100, 90, 90]), ([1, 2, 3], [100, 90]), 
                   ([1, 2, 3], [100, 90, 0]), ([0, 2, 3], [100, 90, 80])):
        with pytest.raises(ValueError):
            library.Soil.from_measurements(a, rho)


def test_rod_in_concrete():
    # Without a shell, or if the shell is like the soil, it is a plain rod
    bare = library.resistance_pipe(100, 3, .02)
    assert library.resistance_rod_backfill(100, 90, 3, .02, .02) == pytest.approx(bare)
    assert library.resistance_rod_backfill(100, 100, 3, .02, .15) == pytest.approx(bare)
    with pytest.raises(ValueError):
        library.resistance_rod_backfill(100, 90, 3, .02, .01)


def test_current_of_an_electrode_in_concrete():
    # Current x resistance at the lower end of each line of IEEE 80 Figure 26
    lines = {10: 131, 25: 207, 50: 311, 150: 452, 200: 588, 300: 806, 500: 1054, 750: 1314}
    for rho, voltage in lines.items():
        assert .7*voltage < library.max_current_concrete(rho, 1) < voltage
    # Eq. (57), and half of the current for twice the resistance
    assert library.max_current_concrete(100, 1, conductivity=.5, temp_rise=64) == pytest.approx(112)
    assert library.max_current_concrete(100, 2, .5, 64) == pytest.approx(56)
    with pytest.raises(ValueError):
        library.max_current_concrete(100, 1, conductivity=1)


def test_without_matplotlib():
    # None in sys.modules makes Python act as if the package is not installed
    code = """if True:
        import sys
        sys.modules['matplotlib'] = None
        import earthing
        network = earthing.Network(100, 1)
        network.add_rod([0, 0, 0], .008, 3)
        network.generate_model()
        network.solve_model()
        assert network.get_resistance()[0] > 0
        try:
            network.plot_geometry_3d()
        except ImportError as error:
            assert 'pip install matplotlib' in str(error)
        else:
            raise AssertionError('no message')"""
    subprocess.run([sys.executable, '-c', code], check=True, cwd=_REPO_ROOT)


def _plate_resistance(soil=(100, 1), loc=(0, 0, -1.5), **plate):
    network = library.Network(*soil)
    network.add_plate(loc, .6, .6, **plate)
    network.generate_model()
    network.solve_model()
    return network.V[0]


def test_plate_through_both_layers():
    # The position of the boundary must not matter if both layers are the same
    whole = _plate_resistance()
    for depth in (1.25, 1.5, 1.7999):
        assert _plate_resistance((100, 1, 100.001, depth)) == pytest.approx(whole, rel=.005)
    # The result changes smoothly while the boundary moves across the plate
    results = [_plate_resistance((100, 1, 500, depth)) for depth in np.linspace(1.1, 1.9, 17)]
    assert np.all(np.diff(results) < 0)
    # Lying plates and plates turned about the vertical axis
    flat = _plate_resistance((100, 1, 500, 1.5), n_cap=[0, 0, 1], h_cap=[1, 0, 0])
    assert flat > _plate_resistance(n_cap=[0, 0, 1], h_cap=[1, 0, 0])
    assert (_plate_resistance((100, 1, 500, 1.5), n_cap=[1, 1, 0])
            == pytest.approx(_plate_resistance((100, 1, 500, 1.5)), rel=1e-6))


@pytest.mark.parametrize('pit, depth', [((.9, .9, .3), 1.5), ((.9, .9, .3), .45), ((.9, 2, .9), 1)])
def test_plate_with_backfill(pit, depth):
    def resistance(rho):
        return _plate_resistance(loc=(0, 0, -depth), backfill_rho=rho, backfill_size=pit)

    # Backfill like the soil changes nothing. This also holds if the pit reaches the ground
    bare = _plate_resistance(loc=(0, 0, -depth))
    assert resistance(100) == pytest.approx(bare, rel=.005)
    assert resistance(2.5) < resistance(20) < bare < resistance(300)


def test_plate_with_almost_perfect_backfill():
    # The pit is then like a block of metal. A cube of 1 m has the resistance
    # rho/(4*pi*0.66068) deep in the soil
    result = _plate_resistance(loc=(0, 0, -1000), backfill_rho=1e-6, backfill_size=(1, 1, 1))
    assert result == pytest.approx(100/(4*np.pi*.66068), rel=.01)


def test_turned_plate_with_backfill():
    pit = {'backfill_rho': 5, 'backfill_size': (.9, 1.2, .3)}
    straight = _plate_resistance(**pit)
    assert _plate_resistance(n_cap=[1, 2, 0], **pit) == pytest.approx(straight, rel=1e-6)
    # Both layers in the pit
    assert straight < _plate_resistance((100, 1, 500, 1.5), **pit) < 5*straight


def test_electrodes_in_the_pit_of_a_plate():
    network = library.Network(100, 10)
    network.add_plate([0, 0, -1], .6, .6, id='plate', backfill_rho=5, backfill_size=(.9, 2, .9))
    network.generate_model()
    network.solve_model()
    alone = network.V[0]
    # The strip from the plate to the ground is inside the pit, so it adds nothing
    network.add_strip([0, 0, -1], [0, 0, 0], .05, id='riser')
    network.generate_model()
    network.solve_model()
    assert network.V[0] == pytest.approx(alone)
    data = network.current_density()
    assert data['current'] == pytest.approx([10, 0])
    # Five sides of the pit, as the top is at the ground, and both faces of the plate
    assert data['surface'][0] == pytest.approx(4*.9*2 + .9*.9)
    assert data['metal_surface'][0] == pytest.approx(2*.6*.6)
    assert data['metal_density'][0] == pytest.approx(10/.72)
    # The ground next to the pit has a lower voltage than the plate
    touch = network.touch_voltage_map(np.array([.46, 1, 2]), np.array([0]))[0]
    assert 0 < touch[0] < touch[1] < touch[2] < alone
    network.add_subnet(0)
    network.add_rod([.2, .2, -.8], .008, .5, id='rod')
    with pytest.raises(library.ElectrodesTouchError) as error:
        network.generate_model()
    assert error.value.ids == ('plate', 'rod')


def test_metal_surface_of_strips_and_rods():
    network = library.Network(100, 1)
    network.add_strip([0, 0, -.5], [5, 0, -.5], .04)
    network.add_strip([0, 5, -.5], [5, 5, -.5], .04, is_round=True)
    network.add_rod([0, 10, -.5], .01, 3)
    network.generate_model()
    network.solve_model()
    data = network.current_density()
    assert data['metal_surface'] == pytest.approx(data['surface'])
    assert data['metal_density'] == pytest.approx(data['density'])


def test_wrong_backfill_of_a_plate():
    for wrong in ({'backfill_rho': 5}, {'backfill_size': (1, 1, 1)},
                  {'backfill_rho': 0, 'backfill_size': (1, 1, 1)},
                  {'backfill_rho': 5, 'backfill_size': .3},
                  {'backfill_rho': 5, 'backfill_size': (1, 1)},
                  {'backfill_rho': 5, 'backfill_size': (.5, 1, 1)},
                  {'backfill_rho': 5, 'backfill_size': (1, 4, 1)}):
        with pytest.raises(ValueError):
            _plate_resistance(**wrong)


def test_very_small_elements_of_a_strip():
    # No element is left out, also if they are much shorter than the width
    def resistance(size):
        network = library.Network(100, 1)
        network.add_strip([0, 0, -.5], [2, 0, -.5], .05, size=size)
        network.generate_model()
        assert len(network.discrete_elements) == round(2/size)
        network.solve_model()
        return network.V[0]

    results = [resistance(size) for size in (.05, .02, .01)]
    assert results[0] > results[1] > results[2] > .99*results[0]


def test_current_density_in_each_layer():
    network = library.Network(1000, 50, 100, 3.14)
    network.add_rod([0, 0, -.5], .01, 3, id='both')
    network.add_strip([5, 0, -.5], [9, 0, -.5], .04, id='upper')
    network.add_rod([0, 5, -4], .01, 3, id='lower', backfill_rho=5, backfill_radius=.1)
    network.generate_model()
    network.solve_model()
    data = network.current_density()
    assert data['layer_current'].shape == (3, 2)
    assert data['layer_current'].sum(axis=1) == pytest.approx(data['current'])
    assert data['layer_surface'].sum(axis=1) == pytest.approx(data['surface'])
    # The rod goes from 0.5 to 3.5 m, so 0.36 m of it are in the lower layer
    assert data['layer_surface'][0] == pytest.approx([2*np.pi*.01*2.64, 2*np.pi*.01*.36])
    assert data['layer_density'][0] == pytest.approx(data['layer_current'][0]/data['layer_surface'][0])
    assert data['layer_density'][0, 1] > data['density'][0] > data['layer_density'][0, 0]
    # Electrodes which are in one layer only
    assert data['layer_density'][1] == pytest.approx([data['density'][1], 0])
    assert data['layer_density'][2] == pytest.approx([0, data['density'][2]])


def test_current_density_in_uniform_soil_counts_as_upper():
    data = _line_model(lambda n: n.add_rod([0, 0, 0], .008, 3), .3).current_density()
    assert data['layer_density'] == pytest.approx(np.array([[data['density'][0], 0]]))


def test_table_of_far_images():
    # The table must give the same as adding up all images at each point
    soil = library.Soil(100, 2000, 3.14)
    x = np.linspace(-100, 100, 2001)
    for depth in (.3, 2, 6):
        element = library.DiscreteElementLine([0, 0, -depth], 100, .025, [.25, 0, 0], .0125)
        for z in (0, -1, -5):
            points = np.column_stack((x, 0*x, 0*x + z))
            table = element.potential(points, soil)
            # One point at a time does not use a table
            single = [element.potential(point, soil) for point in points[::50]]
            assert table[::50] == pytest.approx(single, abs=2e-5*np.max(table))
        points = np.column_stack((x, 0*x, 0*x))
        single = [element.surface_potential(point[np.newaxis], soil)[0] for point in points[::50]]
        table = element.surface_potential(points, soil)
        assert table[::50] == pytest.approx(single, abs=2e-5*np.max(table))


def test_step_voltage_map_from_a_known_potential():
    network = library.Network(103, 100, 462, 3.14)
    network.add_mesh([0, 0, -.5], 10, 10, 3, 3, .05)
    network.generate_model()
    network.solve_model()
    x = np.arange(-3, 13.01, .25)
    steps = network.step_voltage_map(x, x, potential=network.surface_potential_map(x, x))
    # There are 4 points in one step, and points at the edge have no value
    assert np.all(np.isnan(steps[:4])) and np.all(np.isnan(steps[:, -4:]))
    assert steps[4:-4, 4:-4] == pytest.approx(network.step_voltage_map(x[4:-4], x[4:-4]))
    with pytest.raises(ValueError):
        network.step_voltage_map(x, x, potential=np.zeros((9, 9)))
