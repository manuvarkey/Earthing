# User guide

This guide introduces the `earthing` Python package and shows how to use its calculation functions and numerical network model.

> **Engineering notice:** Results are calculation aids, not a substitute for a competent earthing-system design review. Confirm the applicable edition and requirements of IEEE 80, ENA EREC S34, IS 3043, IEC 60909, and local regulations. Verify all inputs, assumptions, soil models, fault-current data, and safety limits independently before using results for a real installation.

## 1. Installation

The package is published on PyPI:

```bash
python3 -m pip install earthing
```

The package metadata declares Python 3.6 or newer, NumPy 1.22 or newer, and Matplotlib 3.5 or newer.

Matplotlib is only needed for the plots. A program that does not use them can leave it out, and all calculations still work:

- pip: `python3 -m pip install numpy`, then `python3 -m pip install --no-deps earthing`.
- uv: add `override-dependencies = ["matplotlib ; sys_platform == 'never'"]` under `[tool.uv]`.

Check the installation:

```python
import earthing

print(earthing.__all__)
```

The package's public exports are listed in [API reference](api-reference.md).

## 2. Units and input conventions

Use a consistent SI unit system unless a function's description explicitly specifies otherwise.

| Quantity | Expected unit |
| --- | --- |
| Soil resistivity (`rho`) | ohm-m |
| Length, depth, spacing, diameter | m |
| Area | m² |
| Current | A |
| Voltage | V |
| Time | s |
| Cable cross-sectional area in `current_ratio` | mm² |
| Cable length in `current_ratio` | km |
| System voltage in `current_ratio` | kV |
| Fault impedance in `fault_current` | ohm |

Coordinates passed to `Network` methods are three-dimensional `(x, y, z)` positions in metres. Use the same coordinate reference and sign convention throughout a model.

## 3. Quick calculation examples

Import the functions you need:

```python
from earthing import (
    resistance_grid,
    e_touch_70,
    e_step_70,
    fault_current,
)

# Illustrative inputs only
rho = 100.0       # soil resistivity, ohm-m
grid_area = 400.0 # m²
buried_length = 120.0 # m
grid_depth = 0.5  # m

r_grid = resistance_grid(rho, grid_area, buried_length, grid_depth)

# Prospective fault current: 11 kV line-to-line, voltage factor 1.1
# and a complex Thevenin impedance in ohms.
i_fault = fault_current(11_000, 1.1, 0.1 + 0.8j)

# Permissible touch and step limits (illustrative surface layer data)
e_touch = e_touch_70(rho, 3000.0, 0.15, 1.0)
e_step = e_step_70(rho, 3000.0, 0.15, 1.0)

print(r_grid, i_fault, e_touch, e_step)
```

Other calculations follow the same pattern:

- `e_touch_50` and `e_step_50` give the IEEE 80 limits for a 50 kg body.
- `touch_limit_ts4124` and `step_limit_ts4124` look up the ENA TS 41-24 permissible potentials by fault clearance time and surface type.
- `e_mesh_step` handles L-shaped and irregular grids. Pass `rods_on_perimeter=False` when rods are only inside the grid.
- `e_touch_external`, `e_touch_fence`, `surface_potential_rod`, `contour_distance` and related functions implement the ENA EREC S34 surface potential formulae.
- `resistance_grid_with_rods` defaults to Schwarz's equations (IEEE 80); `resistance_grid_schwarz` exposes them directly. Pass `method='S34'` for ENA EREC S34 Formulae R4–R6.
- `resistance_strip`, `resistance_plate` and `max_current_density` take a `method` argument. Strip and plate default to IEEE Std 142 (Dwight); current density defaults to ENA EREC S34 Formula C2, because the IEEE 142 limit is about 4.8 times less conservative. ENA S34, IS 3043 and IEEE 142 are options where available.

The functions return numerical values. The formulas and standard references are summarized in the API reference. Check the source and applicable standard before relying on a result.

## 4. Numerical earth-network workflow

The `Network` class models electrode geometry, discretises it into calculation elements, solves the network equations, and evaluates potentials.

A typical workflow is:

1. Create a network with soil resistivity and injected grid current.
2. Add electrode geometry (strips, rods, meshes, plates, or subnets).
3. Generate the numerical model.
4. Solve the model.
5. Read resistance and ground-potential-rise results.
6. Calculate point or surface potentials and, where required, mesh and step voltages.

### Example: rectangular grid

```python
from earthing import Network

soil_resistivity = 100.0  # ohm-m
grid_current = 1000.0     # A

network = Network(soil_resistivity, grid_current)

# Start point, X/Y dimensions, number of conductors in each direction,
# and conductor strip width (all dimensions in metres). For a round
# conductor, use twice its diameter as the width.
network.add_mesh(
    loc=(0.0, 0.0, -0.5),
    Lx=20.0,
    Ly=20.0,
    Nx=5,
    Ny=5,
    w=0.05,
)

# Divide the electrodes into elements and form the equations.
network.generate_model()
network.solve_model()

print("Grid resistance (ohm):", network.get_resistance())
print("Ground potential rise (V):", network.gpr())
```

The example demonstrates the call sequence; it is not a validated design or a recommended grid layout. Refine the discretisation and compare results for convergence before using a model.

The defaults suit most networks: strips and rods are divided into lines of about 0.5 m, and each electrode into at least 10 elements.

#### Element size

With the default `lines=True`, strips and rods are divided into lines. Each line gives off its current evenly along its length.

- The result settles to a fixed value as the elements are made smaller.
- 0.5 m to 1 m is enough for a grid.
- Do not give an electrode a `size` below the radius of the conductor.
- Plate electrodes are divided into circular plates.

One element size does not suit all electrodes. 0.5 m is fine for a large grid, but divides a 0.6 m plate into 4 pieces only. With the default `min_pieces=10`, each electrode is divided into at least 10 pieces along its length, or along the shorter side of a plate or mesh:

| Electrode, 100 Ω·m | 0.5 m, `min_pieces=None` | 0.5 m, `min_pieces=10` |
| --- | --- | --- |
| Plate 0.6 m × 0.6 m | +3.3 % | +0.2 % |
| Strip 1 m | +4.3 % | +1.1 % |
| Rod 3 m | +1.2 % | +0.7 % |

The table gives the error of the resistance, against a very fine division.

Results with line elements agree with the commercial program CDEGS within about 2 % for the two IEEE 80-2013 Annex H grids checked. For touch voltage, circular plates gave 6 to 7 % more for the same grids. See [Line elements](../validation/README.md#line-elements-linestrue).

Memory grows with the square of the number of elements. Use a larger `desc_size` for very large grids.

#### Circular plate elements

With `lines=False`, strips and rods are divided into circular plates, as in versions before 3.0. The result then depends on the element size, and gets worse if the elements are made too small:

- Rods: 3 to 4 rod diameters give the smallest error.
- Strips: 4 to 8 strip widths.

See [Choosing the solver step size](../validation/README.md#choosing-the-solver-step-size) for the measured errors. For the settings of earlier versions:

```python
network.generate_model(0.25, lines=False, min_pieces=None)
network.solve_model()
```

### Add individual electrodes

```python
from earthing import Network

network = Network(rho=100.0, Ig=500.0)

# Horizontal strip between two 3D coordinates.
network.add_strip(
    loc_start=(0.0, 0.0, -0.5),
    loc_end=(10.0, 0.0, -0.5),
    w=0.05,
)

# Vertical rod: loc is the top coordinate; length extends downwards.
network.add_rod(loc=(5.0, 5.0, 0.0), radius=0.0125, length=3.0)

# Plate: position, width, height; optional normal and height direction.
network.add_plate(loc=(2.0, 2.0, -1.0), w=0.6, h=0.6)

network.generate_model()
network.solve_model()
```

### Soil with two layers

Give the resistivity of the lower layer and the depth of the upper one:

```python
from earthing import Network

# 100 ohm-m down to 2 m, 500 ohm-m below.
network = Network(rho=100.0, Ig=500.0, rho_lower=500.0, layer_depth=2.0)
network.add_mesh((0.0, 0.0, -0.5), 10.0, 10.0, 3, 3, 0.05)
network.add_rod((0.0, 0.0, -0.5), 0.008, 3.0)
network.generate_model()
network.solve_model()
```

- Everything else is used as in uniform soil.
- `plot_geometry_3d()` also shows where the two layers meet, so you can see which electrodes reach the lower layer.
- Strips and rods may pass through both layers. So may a plate, if one of its sides is horizontal.
- The closed-form functions, such as `resistance_grid`, are for uniform soil only. For two layers there are two quick estimates: `resistance_pipe_two_layer` for one rod, and `resistance_grid_two_layer` for a grid that is roughly square and has no rods. See the API reference for their accuracy.
- The calculation takes longer than in uniform soil, above all if one layer has a much higher resistivity than the other. For about 1000 elements the model took 1 s with a ratio of 3, and 6 s with a ratio of 100. A ratio of 1000 needs ten times as many images again, so use it for small networks only.

### Find the soil layers from measurements

Measure with four pins at equal distances (Wenner method), for several distances:

```python
from earthing import Network, Soil, apparent_resistivity

spacing = [1, 2, 4, 8, 16, 32]                   # Between adjacent pins, m
resistance = [16.4, 9.2, 5.95, 4.35, 3.1, 1.94]  # Measured, ohm
resistivity = apparent_resistivity(spacing=spacing, resistance=resistance)

soil = Soil.from_measurements(spacing=spacing, resistivity=resistivity)
print(soil.rho, soil.rho_lower, soil.layer_depth)

# Compare the soil found with the measurements.
print(soil.predict_measurements(spacing=spacing) / resistivity)
soil.plot_measurements(spacing=spacing, resistivity=resistivity)

network = Network(rho=soil.rho, Ig=500.0, rho_lower=soil.rho_lower,
                  layer_depth=soil.layer_depth)
```

![Measurements and the curve of the soil found](../images/Figure_7.png)

- Always make the comparison. In the plot, the points must be close to the curve. If a value differs a lot, the measurement may be wrong, or the soil may have more than two layers.
- Keep the pins short: the spacing should be at least 10 times their depth. In a simulation with pins of 0.3 m, a spacing of 0.5 m gave a value 15 % too low.
- Use some spacings that are smaller than the depth of the upper layer, and some that are several times larger. Otherwise the result is not reliable.
- If both resistivities are almost equal, the soil is uniform and the depth has no meaning.
- Resistivity changes with the season. Measure in the dry season, or allow for it.

### Backfill around electrodes

A rod in a hole filled with bentonite, conductive compound or concrete has a lower resistance. Give the resistivity and the outer radius of the material:

```python
from earthing import Network, trench_radius

network = Network(rho=100.0, Ig=500.0)
# Hole of 150 mm diameter with bentonite (about 2.5 ohm-m).
network.add_rod((0.0, 0.0, -0.5), 0.008, 3.0, backfill_rho=2.5, backfill_radius=0.075)
# Trench of 300 mm x 200 mm.
network.add_strip((0.0, 0.0, -0.5), (10.0, 0.0, -0.5), 0.025,
                  backfill_rho=2.5, backfill_radius=trench_radius(0.3, 0.2))
network.generate_model()
network.solve_model()
```

A plate is placed in the middle of a pit. Give the size of the filled part: along the width of the plate, along its height, and the thickness:

```python
from earthing import Network

network = Network(rho=100.0, Ig=100.0)
# Standing plate of 600 mm x 600 mm in a pit of 900 mm x 900 mm x 300 mm.
network.add_plate((0.0, 0.0, -1.5), 0.6, 0.6, id="plate",
                  backfill_rho=2.5, backfill_size=(0.9, 0.9, 0.3))
network.generate_model()
network.solve_model()
print(network.get_resistance())  # About 21 ohm, and 39 ohm without the backfill
```

The method for plates is simple, and has been compared with a detailed model for pits from 0.15 to 1.2 m thick, also close to the ground and in two layers:

| Backfill | Result for the resistance |
| --- | --- |
| Better than the soil | 1 to 6 % too low |
| Like the soil, uniform soil | about 1 % off or less |
| Like one of two soil layers | up to 6 % too low |
| 3 times the resistivity of the soil | 3 to 10 % too high |

Allow for this if the result is close to a limit. A strip or pipe from the plate up to the ground can be added as usual. The part of it inside the pit is left out, as it adds nothing there.

- Place a horizontal trench in one soil layer. If the boundary of the layers passes through the trench itself, all of its backfill is counted in the layer of the conductor, and the result is less accurate. Rods and plates are divided at the boundary, together with their backfill.
- The size of the hole matters more than the material, as long as the material has a much lower resistivity than the soil.
- Use the resistivity that the material keeps over the years. IEEE 80 warns that bentonite can shrink away from the electrode in very dry soil.
- Salt and charcoal have no fixed resistivity, and salt is washed out over time. Use a measured value.
- The effect on a large grid is small.

### Check the current density of the electrodes

If the current density at an electrode is too high, the soil around it dries out during the fault and its resistance rises. `current_density()` gives the value of each electrode, and `max_current_density()` the limit:

```python
from earthing import Network, max_current_density

network = Network(rho=100.0, Ig=500.0)
# Round conductor of 10 mm: the width is twice the diameter.
network.add_mesh((0.0, 0.0, -0.5), 10.0, 10.0, 3, 3, 0.02, id="grid", is_round=True)
network.add_rod((0.0, 0.0, -0.5), 0.008, 3.0, id="rod")
network.generate_model()
network.solve_model()

limit = max_current_density(rho=100.0, t=1.0)
result = network.current_density()
for name, density in zip(result["id"], result["density"]):
    print(name, round(density, 1), "A/m2", "OK" if density <= limit else "too high")
```

The permissible touch voltage is given by `e_touch_50` and `e_touch_70` (IEEE 80), `touch_limit_ts4124` (ENA TS 41-24) and `touch_limit_is3043` (IS 3043:2026, IS/IEC 61936-1).

In soil with two layers, compare each part of an electrode with the limit for its own layer:

```python
from earthing import Network, max_current_density

network = Network(rho=1000.0, Ig=50.0, rho_lower=100.0, layer_depth=3.14)
network.add_rod((0.0, 0.0, -0.5), 0.01, 3.0, id="rod")
network.generate_model()
network.solve_model()

limits = [max_current_density(rho=rho, t=1.0) for rho in (1000.0, 100.0)]
result = network.current_density()
for name, densities in zip(result["id"], result["layer_density"]):
    for layer, density, limit in zip(("upper", "lower"), densities, limits):
        print(name, layer, round(density), "A/m2", "OK" if density <= limit else "too high")
```

Here only 0.36 m of the rod is in the lower layer, but it carries most of the current and is above its limit. The average over the whole rod does not show this. The standards give their limit for a whole electrode, so this check is stricter than they ask for.

If only a very short end of a rod is in the better layer, its density is very high and says little: the limits are averages for a whole electrode. The end face of a rod is not part of its surface, so parts shorter than about the diameter give a value which is far too high.

With backfill, `density` is the value where the soil starts. `metal_density` is the value at the metal inside it.

### Check backfill and concrete

With backfill, check the current density at two places. This follows ENA TS 41-24 clause 5.5.2:

- at the metal (`metal_density`), with the limit for the resistivity of the backfill
- where the soil starts (`density`), with the limit for the resistivity of the soil

```python
from earthing import Network, max_current_density

# Rod of 3 m x 16 mm in concrete of 150 mm diameter. The fault lasts 0.5 s.
network = Network(rho=100.0, Ig=50.0)
network.add_rod((0.0, 0.0, -0.5), 0.008, 3.0, id="rod",
                backfill_rho=90.0, backfill_radius=0.075)
network.generate_model()
network.solve_model()

result = network.current_density()
for place, density, rho in (("metal", result["metal_density"][0], 90.0),
                            ("soil", result["density"][0], 100.0)):
    limit = max_current_density(rho=rho, t=0.5, method="IS3043")
    print(place, round(density), "of", round(limit), "A/m2")
```

The metal often decides, as its surface is much smaller. 

In concrete, a very high current can turn the moisture into steam and split the concrete. IEEE 142-2007 Table 4-7 gives the current of reinforcing bars to avoid this. For concrete of 30 ohm-m, the limits of ENA EREC S34 and IS 3043 are about half of this table, so the check above is on the safe side. Do not use the method `'IEEE142'` for concrete. It is for rods in soil, and allows more than the table.

`max_current_concrete()` gives the highest current by IEEE 80 clause 14.6. It does not depend on the duration of the fault, as it comes from the current that can flow for an unlimited time. It is very strict for a fault which is cleared within seconds. Use it for a current which flows for a long time:

```python
from earthing import max_current_concrete, resistance_rod_backfill

R = resistance_rod_backfill(rho=100.0, backfill_rho=90.0, L=3.0, d=0.016, backfill_d=0.15)
print(max_current_concrete(rho=100.0, R=R))  # From Figure 26
print(max_current_concrete(rho=100.0, R=R, conductivity=1.0, temp_rise=60.0))  # Eq. (57)
```

The two results differ a lot; the [API reference](api-reference.md) explains why.

### Round conductors

Set `is_round=True` for round conductors. Without it, the surface of a flat strip is used, and the density comes out 21 % too low.

### Multiple current-injection subnets

Use `add_subnet(Ig)` to add another subnet and its current injection before adding that subnet's geometry. The `+` operator also combines two `Network` objects. Each subnet is assigned its own potential in the solved model.

`resistance_matrix()` gives the resistance of each subnet, and the voltage that a current in one subnet causes on another. Use `set_currents()` to change the currents after the model is solved. This is quick, as the model is not solved again:

```python
network = Network(rho=100.0, Ig=1.0)
network.add_mesh((0.0, 0.0, -0.5), 10.0, 10.0, 3, 3, 0.05, id="grid")
network.add_subnet(0.0)
network.add_rod((15.0, 5.0, -0.5), 0.008, 3.0, size=0.3, id="rod")
network.generate_model()
network.solve_model()

print(network.resistance_matrix())
network.set_currents([100.0, -30.0])
print(network.gpr())
```

Strips and rods of two subnets must not touch each other. If they do, the calculation stops with `ElectrodesTouchError`.

## 5. Potential calculations and plots

After `generate_model()` and `solve_model()`:

- `get_point_potential(loc)` evaluates potential at one coordinate.
- `solve_surface_potential(...)` calculates surface potentials on a regular grid.
- `solve_surface_potential_fast(...)` is a faster version which treats each element as a point.
- `surface_potential_map(x, y)`, `touch_voltage_map(x, y)` and `step_voltage_map(x, y)` return the values on a grid of points, for use in other programs.
- If you need touch and step voltage, calculate the potential once and pass it to both as `potential`.
- `voltages_along_line(start, end)` returns the surface potential, touch and step voltage along a straight line.
- `mesh_voltage(polygon_points, ...)` evaluates mesh voltage in a polygon.
- `step_voltage(polygon_points, ...)` evaluates step voltage in a polygon.
- `plot_surface_potential(...)` plots previously calculated surface-potential data.
- `plot_voltages_along_line(start, end)` plots the voltages along a straight line.
- `plot_geometry_3d(...)` displays the electrode geometry and optional solution information.

### Metal without an earth connection

A fence or a metal frame that stands on the ground, but is not connected to an electrode, still takes a voltage from the ground under it. This voltage is estimated as the average surface potential along the metal:

```python
from earthing import Network, rectangle

network = Network(rho=100.0, Ig=400.0)
network.add_mesh((0.0, 0.0, -0.5), 10.0, 10.0, 3, 3, 0.02)
network.generate_model()
network.solve_model()

fence = rectangle((-1.0, -1.0), 12.0, 12.0)   # 1 m outside the mesh
print(network.isolated_metal_voltage(fence))
location, voltage = network.isolated_touch_voltage(fence)
```

This is an estimate. Compared with models in which each fence post is an electrode, the touch voltage was between 4 % low and 14 % high. If the result is near the limit, add the posts as rods of a subnet without current, and use `touch_voltage_map(..., subnet=1)`.

Use it for metal that is connected over its whole length and stands on the ground at regular distances. Calculate insulated sections of a fence one by one. For equipment, set `stand_inside=False`.

### Plots

The plotting methods use Matplotlib. Surface-potential calculation methods populate data used by the plotting routines; see the API reference for arguments and defaults.

To change or save a plot, use `show=False`. The method returns the Matplotlib axes:

```python
from earthing import Network

network = Network(rho=100.0, Ig=400.0)
network.add_mesh((0.0, 0.0, -0.5), 10.0, 10.0, 3, 3, 0.02)

ax = network.plot_geometry_3d(xlim=(-2, 12), ylim=(-2, 12), zlim=(-3, 1), show=False)
ax.set_title('10 m grid')
ax.figure.savefig('grid.png')
```

For soil with two layers, the plot also shows the bottom of the upper layer. Use `layer=False` to leave it out:

![Grid with rods in two soil layers](../images/Figure_8.png)

After the model is solved, `ground_pot=True` shows the surface potential (right scale, V) and `current_distribution=True` the current of each element (left scale, A). Call `solve_surface_potential_fast()` first:

![Current of the elements and surface potential](../images/Figure_2.png)

`plot_surface_potential()` gives a plan, and so do `mesh_voltage()` and `step_voltage()` with `plot=True`:

![Surface potential](../images/Figure_3.png)

![Mesh voltage](../images/Figure_4.png)

![Step voltage](../images/Figure_5.png)

This plots the voltages along a line through the middle of the outer meshes, and adds a limit to compare with:

```python
network.generate_model()
network.solve_model()

ax = network.plot_voltages_along_line(start=(-3, 2.5), end=(13, 2.5), show=False)
ax.axhline(300, color='grey', linestyle='--')   # Permissible touch voltage, V
ax.figure.savefig('line.png')
```

This is such a plot for a larger grid, 30 m x 20 m with rods. The line crosses four conductors, at 10, 20, 30 and 40 m:

![Voltages along a line](../images/Figure_6.png)

For step voltages, use a spacing of a quarter of the step or less. The length of a step is rounded to whole points of the grid. In a test with a 20 m grid, the result was 4 to 5 % too high for a spacing of half a step, and within 0.5 % for a quarter.

```python
import numpy as np
from earthing import Network

network = Network(rho=100.0, Ig=500.0, rho_lower=500.0, layer_depth=2.0)
network.add_mesh((0.0, 0.0, -0.5), 20.0, 20.0, 5, 5, 0.05)
network.generate_model()
network.solve_model()

# The map starts 1 m outside the area, as a step needs a point on both sides.
x = np.arange(-3.0, 23.01, 0.25)
V = network.surface_potential_map(x, x)
touch = network.touch_voltage_map(x, x, potential=V)
step = network.step_voltage_map(x, x, step_size=1.0, potential=V)
print(round(np.nanmax(step)), "V")  # No value (nan) within 1 m of the edge
```

The touch voltage applies only where a person at that point can reach metal connected to the network. Far from the grid it is high, but there is nothing to touch.

## 6. Choosing a calculation method

- Use the standalone resistance and safety-limit functions for quick calculations based on their stated equations.
- Use `Network` when electrode geometry and spatial potential distribution matter.
- Draw a wide strip as one strip. If it is made of several strips in a row which are shorter than its width, their elements lie on top of each other and some are left out.
- `generate_model_fast()` and `generate_model()` do the same calculation.
- `solve_surface_potential_fast()` and the grid functions above treat each element as a point. This is less accurate very close to an electrode. Check such points with `get_point_potential()`.
- Use mesh and step voltage calculations to investigate local voltage gradients in the selected polygon.

## 7. Existing worked examples

The repository includes Jupyter notebooks that demonstrate formula-based substation calculations and numerical earth-network simulations. Open them from the repository:

- [Earth design using formula](../Earth%20design%20using%20formula.ipynb): fault current, resistance, and touch and step voltages of three substations.
- [Earth design simulation](../Earth%20design%20simulation.ipynb): calculation of a grid and a separate fence earth.
- [Earth design in two-layer soil](../Earth%20design%20in%20two-layer%20soil.ipynb): from soil measurements to the voltages of the grid.
- [Notebook and benchmark tests](../tests/)

The notebooks are useful examples, but review their assumptions and input data before reusing them.

## 8. Troubleshooting

- **Model generation reports no geometry:** add at least one electrode to the current subnet before calling `generate_model()`.
- **Solution requested before model generation:** call `generate_model()` before `solve_model()`.
- **Potential or plotting method reports model not solved:** call `solve_model()` first.
- **Unexpected or unstable values:** check units, coordinate positions, geometry dimensions, current injections, soil resistivity, and discretisation size. Compare results at more than one discretisation size.
- **"The plots need Matplotlib":** Matplotlib was left out of this installation. Install it with `python3 -m pip install matplotlib`.

## 9. API reference

See [API reference](api-reference.md) for the exported calculation functions, the `Network` class, method signatures, inputs, and return values.
