# Earthing

[![PyPI](https://img.shields.io/pypi/v/earthing)](https://pypi.org/project/earthing/)
[![Release](https://img.shields.io/github/release/manuvarkey/Earthing.svg)](https://github.com/manuvarkey/Earthing/releases/latest)
[![License](https://img.shields.io/github/license/manuvarkey/Earthing)](https://github.com/manuvarkey/Earthing/blob/main/LICENSE)

A python library for design of earthing networks in electrical substations. 

## Features

* Earth grid design as per IEEE 80 / ENA EREC S34.
* Electrode resistance by IEEE formulae where available, with ENA EREC S34 and IS 3043 alternatives:
  * grid (IEEE 80 Eq. 52) and grid with rods (Schwarz, IEEE 80 Eqs. 53-56; or ENA S34 R4-R6);
  * rod (IEEE 80 / ENA S34 R1), strip and plate (Dwight, IEEE 142; or ENA S34 R7, R2).
* Mesh and step voltage for rectangular, L-shaped and irregular grids (IEEE 80), with perimeter or interior rods.
* Permissible touch and step voltage: IEEE 80 (50 kg and 70 kg) and ENA TS 41-24 Tables 1 and 2. Permissible touch voltage of IS 3043:2026 / IS/IEC 61936-1.
* Surface, touch and step potential formulae of ENA EREC S34 (P1-P7).
* Electrode current density limits: ENA S34 C2 (default), IS 3043 and IEEE 142, and the current density of each electrode to compare with them.
* Numerical earth network calculations using boundary discretisation method, validated against the EPRI results of IEEE 80 Annex B Examples 1-4 and the CDEGS results of IEEE 80-2013 Annex H Grids 1 to 3.
* Soil with two layers, also from measurements with four pins (Wenner method). Quick formulas for a rod and a grid in two layers.
* Electrodes in bentonite, conductive compound or concrete.
* Several separate earth networks in one model, with the resistance of each and the effect of one on another.
* Change the currents without solving the model again. Currents can have a phase angle.
* Line or circular plate elements for strips and rods, with smaller elements for short electrodes.
* Surface potential, touch voltage and step voltage on a grid of points, for use in other programs.
* Touch voltage at metal without an earth connection, such as a fence (estimate).
* 3D plotting of electrode geometry used for design.
* 3D plotting of current density distribution for the earth network.
* 2D/3D plotting of surface potential distribution.
* Plotting and evaluation of mesh and step potentials.
* Surface potential, touch and step voltage along a line.
* Plot of soil measurements with the curve of the soil found.

## Screenshots

| | |
| :---: | :---: |
| ![Problem geometry](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_1.png)<br>1. Electrodes of a 30 m x 20 m grid with 10 rods | ![Problem geometry solved](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_2.png)<br>2. Current of each element (left scale, A) and surface potential (right scale, V) |
| ![Surface potential distribution](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_3.png)<br>3. Surface potential (V) | ![Mesh voltage profile](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_4.png)<br>4. Mesh voltage (V) |
| ![Step voltage profile](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_5.png)<br>5. Step voltage (V) | ![Voltages along a line](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_6.png)<br>6. Voltages along a line across the grid |
| ![Soil measurements](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_7.png)<br>7. Two soil layers found from measurements | ![Grid in two soil layers](https://github.com/manuvarkey/Earthing/raw/main/images/Figure_8.png)<br>8. Grid with rods in two soil layers |

Figures 1 to 6 are for case study 1 of ENA EREC S34. `images/make_figures.py` makes all of them.

## Documentation

- [User guide](https://github.com/manuvarkey/Earthing/blob/main/docs/user-guide.md): installation, units, workflows, and examples.
- [API reference](https://github.com/manuvarkey/Earthing/blob/main/docs/api-reference.md): exported functions, parameters, return values, and `Network` methods.
- [Validation](https://github.com/manuvarkey/Earthing/blob/main/validation/README.md): checks against IEEE Std 80-2000 and 80-2013, ENA EREC S34, ENA TS 41-24, IS 3043:2018 and 2026, and IEEE Std 142 worked examples and tables, with the latest [report](https://github.com/manuvarkey/Earthing/blob/main/validation/report.md).
- Example notebooks:
  - [Earth design using formula](https://github.com/manuvarkey/Earthing/blob/main/Earth%20design%20using%20formula.ipynb): fault current, resistance, and touch and step voltages of three substations.
  - [Earth design simulation](https://github.com/manuvarkey/Earthing/blob/main/Earth%20design%20simulation.ipynb): calculation of a grid and a separate fence earth.
  - [Earth design in two-layer soil](https://github.com/manuvarkey/Earthing/blob/main/Earth%20design%20in%20two-layer%20soil.ipynb): from soil measurements to the voltages of the grid.

## Usage

Package is available on PyPI for installation ([https://pypi.org/project/earthing](https://pypi.org/project/earthing/)). Use `python3 -m pip install earthing` to install.

Design with formulas:

```python
from earthing import resistance_grid_with_rods, e_mesh_step_grid, e_touch_70

# 70 m x 70 m grid, 11 x 11 conductors (d = 10 mm) at 0.5 m, 20 rods x 7.5 m
R = resistance_grid_with_rods(400, 4900, 1540, 7.5, 20, 14, 0.016, None, b=0.01)
Em, Es = e_mesh_step_grid(400, 70, 70, 7.5, 11, 11, 20, 0.01, 0.5, 1908)
print(R, Em, Es, e_touch_70(400, 2500, 0.102, 0.5))
```

Calculation of an earth network in soil with two layers:

```python
from earthing import Network, rectangle

# 100 ohm-m down to 3 m, 450 ohm-m below. 500 A flows to earth.
network = Network(rho=100, Ig=500, rho_lower=450, layer_depth=3)
network.add_mesh([0, 0, -0.5], Lx=20, Ly=20, Nx=5, Ny=5, w=0.025)
for x, y in ((0, 0), (20, 0), (0, 20), (20, 20)):
    network.add_rod([x, y, -0.5], radius=0.008, length=6)
network.generate_model()
network.solve_model()

print('Resistance (ohm):', network.get_resistance())
print('Mesh voltage (location, V):', network.mesh_voltage(rectangle((0, 0), 20, 20)))
print('Step voltage (location, V):', network.step_voltage(rectangle((-1, -1), 22, 22)))
network.plot_voltages_along_line(start=(-5, 2.5), end=(25, 2.5))
```

### Changes in 3.0

**Some defaults are new, so results change without a change to your program:**

| Function | Setting | Before | Now |
| --- | --- | --- | --- |
| `generate_model` | `lines` | `False` (circular plates) | `True` (lines) |
| `generate_model` | `desc_size` | 0.25 m | 0.5 m |
| `generate_model` | `min_pieces` | not available | 10 |
| `mesh_geometry` | the same three | 0.2 m, circular plates | as `generate_model` |
| `touch_limit_ts4124`, `step_limit_ts4124` | `surface` | `'shoes_chippings_75'` | `'shoes_soil'` |

- **Calculated voltages are mostly lower.** The earlier defaults gave a touch voltage that was 14 to 17 % too high for the two grids checked. A design that failed by a small margin can now pass.
- **The ENA TS 41-24 limits are lower**, for example 837 V instead of 944 V at 0.4 s. If the site has 75 mm of chippings, pass `surface='shoes_chippings_75'`.
- For the earlier element settings use `generate_model(0.25, lines=False, min_pieces=None)`.
- A program that passes only a size, such as `generate_model(0.1)`, now also uses lines.

Some results also change because the earlier ones were wrong:

- **Crossing strips:** two elements could lie on top of each other where strips cross. The solution then failed or gave a wrong value. The second element is now left out.
- **Plates at an angle to the x and y axes:** the distance to the plate was calculated wrongly.
- **Electrodes of different sizes in one network:** results change slightly, by 0.03 % or less in the validation examples.
- **Points on the edge of the polygon:** `mesh_voltage` and `step_voltage` now include all of them. Some were left out before, so the highest value can be slightly higher.
- **`mesh_voltage` with negative currents:** it now returns the size of the voltage.

`generate_model` is now as fast as `generate_model_fast`. Both names do the same calculation.

Two cases now give an error instead of a wrong result:

- `ElectrodesTouchError`: strips or rods of two subnets touch each other.
- `ValueError`: the solution is not physically possible, for example a negative resistance.

### Changes in 2.0

Some default formulae changed. Pass `method=` to keep the earlier behaviour:

| Function | New default | Earlier formula |
| --- | --- | --- |
| `resistance_grid_with_rods` | `'IEEE80'` (Schwarz) | `method='S34'` |
| `resistance_plate` | `'IEEE142'` (Dwight) | `method='S34'` |
| `resistance_strip` | `'IEEE142'` (Dwight) | IS 3043:1987 (removed); `method='S34'` for ENA S34 R7 / IS 3043:2018 |
| `max_current_density` | `'S34'` (Formula C2) | `method='IS3043'` |

`Descrete*` classes and `descretise()` are renamed `Discrete*` and `discretise()`; the old names still work with a `DeprecationWarning`.

## Validation

`validation/` checks the package against worked examples and tables of IEEE Std 80-2000 and 80-2013, ENA EREC S34, ENA TS 41-24, IS 3043:2018 and 2026, IEEE Std 142 and a paper on two soil layers (319 cases). Run:

```bash
python3 validation/run_validation.py
```

See [validation/README.md](https://github.com/manuvarkey/Earthing/blob/main/validation/README.md) for coverage, tolerances, solver step-size guidance and the issues found in the standards.


## Dependencies:

* Python 3
* Numpy
* Matplotlib (loaded only for plots)

