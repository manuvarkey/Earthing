# Earthing

[![PyPI](https://img.shields.io/pypi/v/earthing)](https://pypi.org/project/earthing/)
[![Release](https://img.shields.io/github/release/manuvarkey/Earthing.svg)](https://github.com/manuvarkey/Earthing/releases/latest)
[![License](https://img.shields.io/github/license/manuvarkey/Earthing)](https://github.com/manuvarkey/Earthing/blob/main/LICENSE)

A Python library for the design of earthing (grounding) systems of electrical substations. It has the formulas of IEEE 80, ENA EREC S34 and IS 3043 for quick design, and a numerical calculation for earth electrodes of any layout, in uniform or two-layer soil.

| | |
| :---: | :---: |
| ![Earth grid with rods](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_1.png)<br>Earth grid with rods | ![Surface potential](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_3.png)<br>Surface potential (V) |

## Features

**Design with formulas**

- Resistance of rods, strips, plates and grids
- Touch and step voltages of a grid, and their permissible limits
- Fault current, its division between cable sheath and earth, and electrode current density

**Numerical calculation**

- Any arrangement of rods, strips, plates and meshes, also as several separate earth networks
- Uniform or two-layer soil, which can be found from field measurements (Wenner method)
- Rods, strips and plates in bentonite, conductive compound or concrete
- Resistance, earth potential rise, touch and step voltages, and current density of each electrode
- 3D view of the electrodes, maps of the voltages, and voltages along a line

## Installation

```bash
python3 -m pip install earthing
```

Needs Python 3.6 or newer, NumPy and Matplotlib. A program that does not use the plots can [leave out Matplotlib](https://github.com/manuvarkey/Earthing/blob/main/docs/user-guide.md#1-installation).

> **Updating from version 2?** Some defaults changed in 3.0, so the same program can give different results. See the [changelog](https://github.com/manuvarkey/Earthing/blob/main/CHANGELOG.md#300---2026-12-30).

## Quick start

Check a grid with the formulas of IEEE 80:

```python
from earthing import resistance_grid_with_rods, e_mesh_step_grid, e_touch_70

# Grid of 70 m x 70 m with 11 x 11 conductors of 10 mm diameter at 0.5 m depth,
# and 20 rods of 7.5 m. Soil of 400 ohm-m. 1908 A flows to earth.
R = resistance_grid_with_rods(rho=400, A=70*70, L_E=1540, L_R=7.5, N=20, S=14,
                              d=0.016, w=None, b=0.01)
Em, Es = e_mesh_step_grid(rho=400, Lx=70, Ly=70, Lr=7.5, Nx=11, Ny=11, Nr=20,
                          d=0.01, h=0.5, Ig=1908)

# Limit for a person of 70 kg, 0.5 s, on 0.1 m of crushed rock of 2500 ohm-m
E_touch = e_touch_70(rho=400, rho_s=2500, h_s=0.102, t_s=0.5)

print(f'Resistance {R:.2f} ohm')
print(f'Touch voltage {Em:.0f} V, permissible {E_touch:.0f} V')
```

```text
Resistance 2.84 ohm
Touch voltage 749 V, permissible 841 V
```

Calculate a grid with rods in two-layer soil:

```python
from earthing import Network, rectangle

# 100 ohm-m down to 3 m, 450 ohm-m below. 500 A flows to earth.
network = Network(rho=100, Ig=500, rho_lower=450, layer_depth=3)
network.add_mesh([0, 0, -0.5], Lx=20, Ly=20, Nx=5, Ny=5, w=0.025)
for x, y in ((0, 0), (20, 0), (0, 20), (20, 20)):
    network.add_rod([x, y, -0.5], radius=0.008, length=6)
network.generate_model()
network.solve_model()

location, voltage = network.mesh_voltage(rectangle((0, 0), 20, 20))
print(f'Resistance {network.get_resistance()[0]:.2f} ohm')
print(f'Highest touch voltage {voltage:.0f} V')

network.plot_voltages_along_line(start=(-5, 2.5), end=(25, 2.5))
```

```text
Resistance 5.28 ohm
Highest touch voltage 266 V
```

## More screenshots

| | |
| :---: | :---: |
| ![Current of the elements and surface potential](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_2.png)<br>Current of each element (left scale, A) and surface potential (right scale, V) | ![Voltages along a line](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_6.png)<br>Voltages along a line across the grid |
| ![Soil measurements](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_7.png)<br>Two soil layers found from measurements | ![Grid in two soil layers](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_8.png)<br>Grid with rods in two soil layers |

## Documentation

- [User guide](https://github.com/manuvarkey/Earthing/blob/main/docs/user-guide.md): how to do each calculation, with examples
- [API reference](https://github.com/manuvarkey/Earthing/blob/main/docs/api-reference.md): all functions, their parameters, formulas and limits
- [Changelog](https://github.com/manuvarkey/Earthing/blob/main/CHANGELOG.md): changes in each version

Example notebooks:

- [Earth design using formula](https://github.com/manuvarkey/Earthing/blob/main/Earth%20design%20using%20formula.ipynb): three substations
- [Earth design simulation](https://github.com/manuvarkey/Earthing/blob/main/Earth%20design%20simulation.ipynb): a grid and a separate fence earth
- [Earth design in two-layer soil](https://github.com/manuvarkey/Earthing/blob/main/Earth%20design%20in%20two-layer%20soil.ipynb): from soil measurements to the voltages of the grid

## Standards and validation

| Calculation | Formulas from |
| --- | --- |
| Electrode resistance | IEEE 80, IEEE 142, ENA EREC S34 |
| Touch and step voltage | IEEE 80, ENA EREC S34 |
| Permissible voltages | IEEE 80, ENA TS 41-24, IS 3043:2026 |
| Electrode current density | ENA EREC S34, IS 3043, IEEE 142 |

The package is checked with 347 cases from these standards and published results. The numerical calculation agrees with the program CDEGS within 2 % for the resistance and touch voltage of the three grids of IEEE 80-2013 Annex H. The [validation page](https://github.com/manuvarkey/Earthing/blob/main/validation/README.md) lists all cases, and the few differences that are not explained yet.

The results are an aid to design. Check the inputs, and have the design reviewed by a competent engineer.

## Contributing

Report errors and suggest changes in the [issues](https://github.com/manuvarkey/Earthing/issues). Run these checks before a pull request:

```bash
python3 -m pytest tests
python3 validation/run_validation.py
```

## License

[GNU General Public License v3](https://github.com/manuvarkey/Earthing/blob/main/LICENSE)
