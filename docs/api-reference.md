# API reference

This reference documents the public names exported by `earthing` (the module's `__all__`) and the main methods of `Network`. Unless noted otherwise, dimensions are in metres, soil resistivity is in ohm-metres, current is in amperes, and voltage is in volts.

> **Important:** The equations are implemented in the package source and are associated with the standards named in the function docstrings. This reference describes software inputs and outputs; it does not certify compliance or validate a particular design.

## Public exports

```python
from earthing import (
    Network, Soil, apparent_resistivity,
    resistance_plate, resistance_pipe, resistance_pipe_two_layer,
    resistance_rod_backfill, resistance_strip,
    resistance_grid, resistance_grid_two_layer, resistance_grid_schwarz, resistance_grid_with_rods,
    e_step_50, e_touch_50, e_step_70, e_touch_70,
    e_mesh_step, e_mesh_step_grid,
    e_touch_external, e_touch_fence, e_touch_fence_peripheral,
    e_step_external, surface_potential_hemisphere,
    surface_potential_rod, surface_potential_grid,
    contour_distance, touch_limit_ts4124, step_limit_ts4124,
    touch_limit_is3043, trench_radius,
    fault_current, max_current_density, max_current_concrete, current_ratio,
    resistance_parallel, rectangle,
)
```

## Soil resistivity

### `apparent_resistivity(spacing, resistance, pin_depth=0)`

Apparent resistivity from a measurement with four pins at equal distances (Wenner method), IEEE Std 80 Eq. (44). With a `pin_depth` of 0 it is 2π·spacing·resistance, Eq. (45).

- `spacing`: distance between adjacent pins, m.
- `resistance`: measured resistance, ohms.
- `pin_depth`: depth of the pins, m. The equation takes a pin as a point at this depth. For driven pins 0 was closer in the cases checked.
- Returns: apparent resistivity, ohm-m. All inputs can be arrays.

### `Soil(rho, rho_lower=None, layer_depth=None)`

Uniform soil, or soil with two layers. The arguments are those of `Network`.

- `Soil.from_measurements(spacing, resistivity)`: finds the two layers which fit the measurements best. Needs at least 3 different spacings. The ratio of the resistivities is searched from 1/100 to 100, and the depth from half of the smallest spacing to the largest one. A warning is given if the best value is at such a limit. Returns a `Soil` with `rho`, `rho_lower` and `layer_depth`.
- `soil.predict_measurements(spacing)`: the apparent resistivity that a measurement would give in this soil. The pins are taken as points at the surface, which is close if the spacing is at least 10 times their depth.
- `soil.plot_measurements(spacing, resistivity, title='Soil measurements', show=True)`: plots measurements together with the curve expected for this soil. Returns the Matplotlib axes.

## Resistance calculations

### `resistance_plate(rho, A, h, method='IEEE142')`

Resistance of a buried horizontal plate.

- `rho` (`float`): soil resistivity, ohm-m.
- `A` (`float`): plate area (one face), m². A square plate is treated as a round plate of equal area, radius a = √(A/π).
- `h` (`float`): burial depth, m.
- `method` (`str`, optional):
  - `'IEEE142'` (default): Dwight's formula for a buried horizontal round plate, IEEE Std 142-2007 Table 4-5: ρ/(8a) + ρ/(4πs)·(1 − 7a²/(12s²) + 33a⁴/(40s⁴)), with s = 2h. It is a series form; use it for depths greater than about a/2.
  - `'S34'`: ENA EREC S34 Formula R2, ρ/(8a)·(1 + a/(2.5h + a)). Valid down to the surface.
- Returns: resistance, ohms (`float`).

### `resistance_pipe(rho, L, d)`

Pipe-electrode resistance calculation (IEEE 80).

- `rho` (`float`): soil resistivity, ohm-m.
- `L` (`float`): pipe length, m.
- `d` (`float`): pipe diameter, m.
- Returns: resistance, ohms (`float`).

### `resistance_rod_backfill(rho, backfill_rho, L, d, backfill_d)`

Vertical rod in a round shell of concrete or other backfill, IEEE Std 80-2000 Eq. (58): (ρc·ln(Dc/d) + ρ·(ln(8L/Dc) − 1))/(2πL).

- `rho`, `backfill_rho` (`float`): resistivity of the soil and of the backfill, ohm-m.
- `L`, `d` (`float`): length and diameter of the rod, m.
- `backfill_d` (`float`): outer diameter of the backfill, m.
- Returns: resistance, ohms (`float`).

### `resistance_pipe_two_layer(rho, rho_lower, layer_depth, L, d, h=0)`

Estimate for a vertical rod in soil with two layers. The top of the rod must be in the upper layer, otherwise a `ValueError` is raised. Source: Y. L. Chow, M. M. Elsherbiny and M. M. A. Salama, *Resistance Formulas of Grounding Systems in Two-Layer Earth*, IEEE Transactions on Power Delivery, vol. 11, no. 3, July 1996, Eqs. (5) to (8), (13) and (14) for one rod.

- `rho`, `rho_lower` (`float`): resistivity of the upper and lower layer, ohm-m.
- `layer_depth` (`float`): depth of the upper layer from the ground surface, m.
- `L`, `d` (`float`): length and diameter of the rod, m.
- `h` (`float`, optional): depth of the top of the rod, m.
- Returns: resistance, ohms (`float`).

The average difference from `Network` was about 3 %. It was up to 12 % if one resistivity is up to 3 times the other one, and up to 30 % for up to 10 times. The value is most too high if the lower layer is the better one and the rod only just reaches it.

### `resistance_strip(rho, L, w, t, method='IEEE142', thickness=0.0)`

Resistance of a straight horizontal strip or round conductor.

- `rho` (`float`): soil resistivity, ohm-m.
- `L` (`float`): strip length, m.
- `w` (`float`): burial depth, m.
- `t` (`float`): strip width, or twice the diameter for a round conductor, m.
- `method` (`str`, optional):
  - `'S34'`: ENA EREC S34 Formula R7 (identical to IS 3043:2018 clause 14.2.3), ρ/(2πL)·ln(2L/d) with d = t/2 (half-width of a tape or diameter of a round conductor). Ignores `w`; valid for burial depths of 0.5–0.6 m and L ≤ 60√ρ.
  - `'IEEE142'` (default): Dwight's formula for a buried horizontal strip, IEEE Std 142-2007 Table 4-5, with width `t` and thickness `thickness` at depth `w`. For a round conductor, `t` = 2 × diameter gives a thin strip of the same equivalent radius, within about 1 % of the Table 4-5 buried-wire formula.
- `thickness` (`float`, optional): strip thickness, m; used by `'IEEE142'` only (should be less than t/8).
- Returns: resistance, ohms (`float`).

### `resistance_grid(rho, A, L, h=0.5)`

Ground-grid resistance calculation (IEEE 80).

- `rho` (`float`): soil resistivity, ohm-m.
- `A` (`float`): area occupied by the grid, m².
- `L` (`float`): total buried conductor length, m.
- `h` (`float`, optional): grid burial depth, m; default `0.5`.
- Returns: resistance, ohms (`float`).

### `resistance_grid_two_layer(rho, rho_lower, layer_depth, A, L, D, d, h=0.5)`

Estimate for a grid without rods in soil with two layers. The grid must be in the upper layer, otherwise a `ValueError` is raised. Source: the same paper as for `resistance_pipe_two_layer`, Eqs. (1) to (4).

- `rho`, `rho_lower` (`float`): resistivity of the upper and lower layer, ohm-m.
- `layer_depth` (`float`): depth of the upper layer from the ground surface, m.
- `A` (`float`): area of the grid, m².
- `L` (`float`): total length of the grid conductors, m.
- `D` (`float`): spacing between parallel conductors, m. If it is different along x and y, use √(Dx·Dy).
- `d` (`float`): diameter of the grid conductor, m. For a strip use half of its width.
- `h` (`float`, optional): depth of the grid, m.
- Returns: resistance, ohms (`float`).

Use it for grids that are roughly square. Difference from `Network`, for resistivities that differ up to 10 times:

| Grid | Difference |
| --- | --- |
| Square, 10 to 60 m | −4 % to +15 % |
| 40 m × 20 m | −1 % to +16 % |
| 60 m × 20 m | +2 % to +21 % |
| 80 m × 10 m | +10 % to +41 % |

### `resistance_grid_schwarz(rho, A, Lc, h, d, Lr=0, nR=0, d_r=None, ratio=1.0, k1=None, k2=None)`

Grid resistance, with or without rods, by Schwarz's equations (IEEE 80 Eqs. 53–56).

- `rho` (`float`): soil resistivity, ohm-m.
- `A` (`float`): area covered by the grid, m².
- `Lc` (`float`): total length of grid conductors, m.
- `h` (`float`): grid depth, m; 0 for conductors on the surface.
- `d` (`float`): grid-conductor diameter, m.
- `Lr` (`float`, optional): length of each rod, m.
- `nR` (`int`, optional): number of rods in area A.
- `d_r` (`float`): rod diameter, m; required when `nR` > 0.
- `ratio` (`float`, optional): grid length-to-width ratio, used for k1 and k2.
- `k1`, `k2` (`float`, optional): override the coefficients. By default they come from the linear equations of IEEE 80 Figure 25: curves A (h = 0), B (h = √A/10) and C (h = √A/6), interpolated linearly in h and held at curve C for deeper grids.
- Returns: resistance, ohms (`float`).

### `resistance_grid_with_rods(rho, A, L_E, L_R, N, S, d, w, b=None, method='IEEE80', h=0.5, ratio=1.0)`

Grid resistance including vertical rods (ENA EREC S34).

- `rho` (`float`): soil resistivity, ohm-m.
- `A` (`float`): grid area, m².
- `L_E` (`float`): total horizontal-electrode length, m.
- `L_R` (`float`): rod length used by the equation, m.
- `N` (`int`): number of rods.
- `S` (`float`): rod separation, m.
- `d` (`float`): rod diameter, m.
- `w` (`float`): tape width, m. Used as b = w/π when `b` is not given.
- `b` (`float`, optional): equivalent diameter of the grid conductor, m. Overrides `w`.
- `method` (`str`, optional): `'IEEE80'` (default) uses Schwarz's equations through `resistance_grid_schwarz`, with `b` as the conductor diameter, depth `h` and length-to-width `ratio`; `S` is not used. `'S34'` uses ENA EREC S34 Formulae R4–R6.
- `h` (`float`, optional): grid depth, m; `'IEEE80'` only.
- `ratio` (`float`, optional): grid length-to-width ratio; `'IEEE80'` only.
- Returns: combined resistance, ohms (`float`).

ENA EREC S34 defines `b` inconsistently. Appendix B.1.7 prints b = w/π, which is the default. Appendix A and worked examples 6.1.1 and 6.5.1 use the conductor's equivalent diameter: b = d for a round conductor, or perimeter/π for a tape (as in Formula P1). Pass `b` to reproduce the worked examples.

With `method='S34'`, factor `k` is interpolated (monotone piecewise cubic) from points digitised from ENA EREC S34 Figure B.1, which covers 0–72 rods. For `N` greater than 72, `k` is held at the chart end value of 9.2 and a `UserWarning` is issued.

## Touch, step, and current calculations

### `e_step_50(rho, rho_s, h_s, t_s)` and `e_touch_50(rho, rho_s, h_s, t_s)`

Permissible step and touch potential for a 50 kg body (IEEE 80 Eqs. 29 and 32). Parameters are the same as `e_step_70`; C_s is from IEEE 80 Eq. 27. Returns the limit in volts (`float`).

### `e_step_70(rho, rho_s, h_s, t_s)`

Permissible step-potential calculation (IEEE 80).

- `rho` (`float`): soil resistivity, ohm-m.
- `rho_s` (`float`): surface-layer resistivity, ohm-m.
- `h_s` (`float`): surface-layer thickness, m.
- `t_s` (`float`): shock duration, s.
- Returns: step-potential limit, V (`float`).

### `e_touch_70(rho, rho_s, h_s, t_s)`

Permissible touch-potential calculation (IEEE 80). Parameters are the same as `e_step_70`; returns a touch-potential limit in volts (`float`).

### `e_mesh_step(rho, Lc, Lp, A, Lx, Ly, D, Lr, Nr, d, h, Ig, Dm=None, rods_on_perimeter=True)`

Mesh voltage and step voltage for square, rectangular, L-shaped and other irregular grids (IEEE 80 Eqs. 80–94).

- `rho` (`float`): soil resistivity, ohm-m.
- `Lc` (`float`): total length of horizontal grid conductor, m.
- `Lp` (`float`): peripheral length of the grid, m.
- `A` (`float`): grid area, m².
- `Lx`, `Ly` (`float`): maximum grid dimensions in X and Y, m.
- `D` (`float`): spacing between parallel conductors, m.
- `Lr` (`float`): length of each rod, m.
- `Nr` (`int`): number of rods.
- `d` (`float`): grid-conductor diameter, m.
- `h` (`float`): grid burial depth, m.
- `Ig` (`float`): grid current, A.
- `Dm` (`float`, optional): maximum distance between any two points on the grid, m. Defaults to √(Lx² + Ly²), so n_d = 1, as for square, rectangular and L-shaped grids.
- `rods_on_perimeter` (`bool`, optional): `True` (default) for rods in the corners and along the perimeter: K_ii = 1 and L_M from Eq. 91. `False` for no rods or a few rods inside the grid only: K_ii from Eq. 82 and L_M = L_C + L_R from Eq. 90.
- Returns: a two-item tuple `(Em, Es)`, mesh voltage and step voltage in volts.

### `e_mesh_step_grid(rho, Lx, Ly, Lr, Nx, Ny, Nr, d, h, Ig, rods_on_perimeter=True)`

Mesh voltage and step voltage of a rectangular grid (IEEE 80). Derives `Lc`, `Lp`, `A` and `D` from the grid dimensions and calls `e_mesh_step`.

- `rho` (`float`): soil resistivity, ohm-m.
- `Lx`, `Ly` (`float`): grid dimensions in X and Y, m.
- `Lr` (`float`): average rod length, m.
- `Nx`, `Ny` (`int`): number of grid conductors in the X and Y directions.
- `Nr` (`int`): number of earth rods.
- `d` (`float`): earth-conductor diameter, m.
- `h` (`float`): grid burial depth, m.
- `Ig` (`float`): grid current, A.
- `rods_on_perimeter` (`bool`, optional): see `e_mesh_step`.
- Returns: a two-item tuple `(Em, Es)`, mesh voltage and step voltage in volts.

## Surface potentials (ENA EREC S34 Appendix B.3)

Formula P4 of S34 is the IEEE 80 mesh voltage; use `e_mesh_step` or `e_mesh_step_grid`.

### `e_touch_external(rho, I_E, L_T, L_p, h, d, D, n_A, n_B)`

External touch potential 1 m beyond the edge of the grid electrode (Formula P1).

- `I_E` (`float`): current passing to ground through the electrode, A.
- `L_T` (`float`): total buried conductor length, including connected rods, m.
- `L_p` (`float`): perimeter conductor length, including connected rods, m.
- `h` (`float`): grid depth, m.
- `d` (`float`): equivalent conductor diameter (conductor perimeter / π), m.
- `D` (`float`): average spacing between parallel grid conductors, m.
- `n_A`, `n_B` (`int`): number of parallel grid conductors in each direction.
- Returns: touch potential, V.

### `e_touch_fence(rho, I_E, L_T, L_p, h, d, D, n_A, n_B)`

Touch potential at a separately earthed fence 2 m from the grid (Formula P2, k_f = 0.26·k_e). Parameters are the same as `e_touch_external`. The divisor is `L_T`, as in S34 worked example 6.1.5; Formula P2 as printed divides by `L_p`.

### `e_touch_fence_peripheral(rho, I_E, L_T, L_p, h, d, S)`

Touch potential at a fence with a buried peripheral conductor 1 m outside it (Formula P3, as printed). `S` is the distance between the outermost grid conductor and the next parallel conductor, m. S34 has no worked example for P3, so this function is not checked against a published value.

### `e_step_external(rho, I_E, R_E, x)`

Step potential over 1 m on the outside edge of a grid (Formula P5). `R_E` is the electrode resistance, ohms; `x` is the distance from the grid centre, m. Returns V.

### `surface_potential_hemisphere(rho, I, x)`, `surface_potential_rod(rho, I, L_R, x)`, `surface_potential_grid(rho, I, R_E, x)`

Surface potential at distance `x` (m) from a hemisphere, a vertical rod of length `L_R`, or a buried grid of resistance `R_E` (Formulae P6.1, P6.2, P6.3). `I` is the injected current, A. Returns V.

### `contour_distance(A, V_x, U_E)`

Distance from the edge of a grid of area `A` (m²) to the surface potential contour `V_x` (V), for an earth potential rise `U_E` (V) (Formula P7). Raises `ValueError` if `V_x` is not lower than `U_E`. Returns m.

## Permissible potentials (ENA TS 41-24)

### `touch_limit_ts4124(t, surface='shoes_soil', interpolate='conservative')`

Permissible touch potential from ENA TS 41-24 Table 1, V.

- `t` (`float`): fault clearance time, s.
- `surface` (`str`): `'bare_feet'`, `'shoes_soil'` (default: shoes on soil or outdoor concrete), `'shoes_chippings_75'`, `'shoes_chippings_150'` (or dry concrete), or `'hand_to_hand'`.
- `interpolate` (`str`): between tabulated times, `'conservative'` returns the value at the next longer tabulated time; `'linear'` interpolates linearly. Times of 10 s or more return the ≥10 s value. Times below 0.1 s return the 0.1 s value with a `UserWarning`.

### `step_limit_ts4124(t, surface='shoes_soil', interpolate='conservative')`

Permissible step potential from ENA TS 41-24 Table 2, V. Arguments as `touch_limit_ts4124`, except that `'hand_to_hand'` is not available. Returns `math.inf` where the table states the limit cannot foreseeably be exceeded (25 kV or more).

## Permissible touch voltage (IS 3043)

### `touch_limit_is3043(t, interpolate='conservative')`

Permissible touch voltage U_Tp from IS 3043:2026 Table 2, V. The table is calculated as per IS/IEC 61936-1 from the body current (curve c2) and body impedance of IS/IEC 60479-1.

- `t` (`float`): fault duration, s.
- `interpolate` (`str`): between tabulated times, `'conservative'` returns the value at the next longer tabulated time; `'log'` interpolates linearly in log(t) and log(U_Tp).

| Duration (s) | 0.1 | 0.2 | 0.5 | 1 | 3 | ≥ 10 |
| --- | --- | --- | --- | --- | --- | --- |
| U_Tp (V) | 478 | 428 | 199 | 104 | 77 | 75 |

The value for 10 s and more is not in the table. It is calculated with the same inputs. Times below 0.1 s return the 0.1 s value with a `UserWarning`.

The limit does not include the resistance of shoes or of the ground surface. It is a voltage across the body, while `Network` gives the voltage without a person, which is higher. The comparison is therefore on the safe side. The standard gives no limit for the step voltage.

## Fault current

### `fault_current(Un, c, Z)`

Fault-current calculation (IEC 60909).

- `Un` (`float`): nominal line-to-line voltage, V.
- `c` (`float`): voltage factor.
- `Z` (`complex`): complex impedance, ohms.
- Returns: fault-current magnitude, A (`float`).

### `max_current_density(rho, t, method='S34')`

Maximum electrode current density.

- `rho` (`float`): resistivity of the material at the surface which is checked, ohm-m. This is the soil, or the backfill or concrete at the metal inside it.
- `t` (`float`): loading time, s.
- `method` (`str`, optional):
  - `'S34'` (default): ENA EREC S34 Formula C2, 10³·√(57.7/(ρt)), as used for ENA TS 41-24 Table 8.
  - `'IS3043'`: IS 3043:2018 clause 15.3, 7.57×10³/√(ρt), 0.34 % lower.
  - `'IEEE142'`: IEEE Std 142-2007 Eq. 4.2, I = 1140·d/√(ρt) A per metre of rod (d in mm, ρ in Ω·cm), divided by the rod surface area per metre: 3.63×10⁴/√(ρt) with ρ in Ω·m. It is a limit against "smoking" rods and allows about 4.8 times the S34 current density. Do not use it for concrete: it allows more than Table 4-7 of the same standard, which is for reinforcing bars in concrete. IEEE 80 has no formula, only a conservative 200 A/m² for 1 s (clause 12.3).
- Returns: current density, A/m² (`float`).

### `max_current_concrete(rho, R, conductivity=None, temp_rise=None)`

Highest current of an electrode in concrete, IEEE Std 80-2000 clause 14.6. A higher current can turn the moisture in the concrete into steam and split it. IEEE 80 calls it a short-time current, but it is 1.4 times the current that can flow for an unlimited time. So it is very strict for a fault which is cleared within seconds. For such a fault, compare `metal_density` of `Network.current_density()` with `max_current_density()` for the resistivity of the concrete.

- `rho` (`float`): soil resistivity, ohm-m.
- `R` (`float`): resistance of this electrode alone, with its concrete, ohms. See `resistance_rod_backfill`, or use a `Network` with only this electrode.
- `conductivity` (`float`, optional): thermal conductivity of the soil, W/(m·°C).
- `temp_rise` (`float`, optional): rise from the soil temperature to the highest temperature at which the moisture does not evaporate suddenly, °C.
- Returns: current, A (`float`).

The standard gives two ways:

- **Figure 26**, used if only `rho` and `R` are given: 36·√ρ/R. The lines of the figure are at 37 to 48·√ρ/R, read from the printed page, so the result is below all of them. The figure is for soil of 10 to 750 ohm-m.
- **Eq. (57)**, used if `conductivity` and `temp_rise` are given: 1.4·√(2·conductivity·ρ·temp_rise)/R. The standard gives no values for the soil.

**The two do not agree.** For usual soils Eq. (57) gives a half or less of the current of Figure 26. For example, 1 W/(m·°C) and 60 °C give 15·√ρ/R. Use Eq. (57) for the safer value. Neither depends on the duration of the fault. IEEE 80 calls a margin of 20 to 25 % reasonable.

### `current_ratio(rho, R, C, Un, A, L)`

Current-ratio calculation using the C-factor method (ENA EREC S34).

- `rho` (`float`): soil resistivity, ohm-m.
- `R` (`float`): combined source and destination resistance, ohms.
- `C` (`float`): C factor.
- `Un` (`float`): system voltage, kV.
- `A` (`float`): cable cross-sectional area, mm².
- `L` (`float`): cable length, km.
- Returns: calculated current ratio (dimensionless `float`).

## Utility functions

### `resistance_parallel(*res)`

Calculates equivalent resistance for parallel resistances.

- `*res` (`float`): one or more resistance values in ohms.
- Returns: equivalent resistance in ohms (`float`).

### `rectangle(loc, x_l, y_l)`

Creates a closed rectangular polygon.

- `loc` (`tuple[float, float]`): starting `(x, y)` coordinate.
- `x_l` (`float`): rectangle length along X, m.
- `y_l` (`float`): rectangle width along Y, m.
- Returns: tuple of five `(x, y)` vertices; the final vertex repeats the first to close the polygon.

### `trench_radius(width, height)`

Radius of a round backfill with the same area as a rectangular trench, for use as `backfill_radius` of a strip. `width` and `height` are the size of the backfilled part, m. The result is slightly on the safe side.

### `points_in_polygon(points, polygon, tol=1e-9)`

Finds which points are inside a polygon or on its edge.

- `points` (array, m × 2): points to test, m.
- `polygon`: corner points, closed or not.
- Returns: boolean array of length m.

## Network class

### `Network(rho, Ig, rho_lower=None, layer_depth=None)`

Creates a numerical earth-network model.

- `rho` (`float`): soil resistivity, ohm-m. With two layers this is the upper one.
- `Ig` (`float` or sequence of current values): current injection for the first subnet, A.
- `rho_lower` (`float`): resistivity of the lower soil layer, ohm-m. `None`: uniform soil.
- `layer_depth` (`float`): depth of the upper soil layer, m. Give both or none. Strips and rods may pass through both layers, and so may a plate if one of its sides is horizontal. Otherwise a `ValueError` is raised.
- Returns: a `Network` instance.

### Geometry and model methods

| Method | Parameters | Purpose / result |
| --- | --- | --- |
| `clear_model()` | none | Clears discretised geometry, matrices, and calculated solution state. |
| `add_subnet(Ig)` | `Ig`: current injection, A | Adds a subnet with its own current injection. |
| `add_strip(loc_start, loc_end, w, size=None, id=None, is_round=False, backfill_rho=None, backfill_radius=None)` | start/end 3D coordinates; strip width `w`, m (twice the diameter for a round conductor); `size`, `id`, `is_round`, `backfill_...`: see below | Adds a horizontal or sloping strip electrode between two coordinates. |
| `add_rod(loc, radius, length, size=None, id=None, backfill_rho=None, backfill_radius=None)` | top coordinate; rod radius and length, m | Adds a vertical rod extending down from `loc`. |
| `add_mesh(loc, Lx, Ly, Nx, Ny, w, size=None, id=None, is_round=False, backfill_rho=None, backfill_radius=None)` | origin; X/Y dimensions; conductor counts (at least 2 each); strip width, m (twice the diameter for a round conductor) | Adds a uniform rectangular mesh. |
| `add_plate(loc, w, h, n_cap=[1,0,0], h_cap=[0,0,1], size=None, id=None, backfill_rho=None, backfill_size=None)` | position of the centre; width/height; optional normal and height direction vectors | Adds a plate electrode. |
| `mesh_geometry(desc_size=0.5, lines=True, min_pieces=10)` | element size, m; use line elements; least number of elements | Divides the electrodes into elements and returns the number of elements. Where two elements lie on top of each other, as at the crossing of two strips, only one is used. |
| `generate_model(desc_size=0.5, progress=None, lines=True, min_pieces=10)` | element size, m; progress function; use line elements; least number of elements | Builds the system of equations. |
| `generate_model_fast(...)` | as `generate_model` | Same as `generate_model`. The name is kept for existing programs. |
| `solve_model()` | none | Solves the generated system and stores the solution on the object. |
| `set_currents(Ig)` | one current for each subnet, A; complex numbers for currents with a phase angle | Changes the currents and updates the results. The model is not solved again. |

The geometry methods add elements to the current subnet. Call `add_subnet()` before adding elements that belong to another current-injection subnet.

- `size`: element size for this electrode, m. If not given, the element size of the model is used.
- `id`: a name for the electrode. It is shown in the results of `get_mesh()` and in errors.
- `is_round`: `True` if the strip stands for a round conductor. `w` is still twice the diameter. The current density is then found with the surface of the round conductor. Other results do not change.
- `backfill_rho`, `backfill_radius`: resistivity (ohm-m) and outer radius (m) of a material around the electrode, such as bentonite, conductive compound or concrete. Give both or none. It needs `lines=True`. The ends of the backfill are left out. Current density is given at the outside of the backfill, where the soil starts.
- `backfill_size`: for a plate, the size of the filled pit in place of the radius, m: (along the width of the plate, along its height, thickness). The plate is in the middle of the pit. The pit must not be above the ground, but it may reach it. Other electrodes of the same subnet are left out where they are inside the pit. The elements are on the sides of the pit, and all six sides count, except a top at the ground. See the [user guide](user-guide.md#backfill-around-electrodes) for the accuracy.
- `progress`: a function that is called during the calculation with the part done, from 0 to 1. To stop the calculation, raise an exception in it.
- `lines`: `True` (default) divides strips and rods into lines, `False` into circular plates. With lines, the result settles to a fixed value as the elements are made smaller. See [Choosing the solver step size](../validation/README.md#choosing-the-solver-step-size).
- `min_pieces`: least number of elements along an electrode, or along the shorter side of a plate or mesh. Short electrodes get smaller elements, long ones do not change. It is used for plates, and for strips and rods with `lines=True`. An electrode with its own `size` keeps it. It does not make an element shorter than twice the radius of the conductor. `None` uses `desc_size` for all electrodes.

### Results and potential methods

| Method | Parameters | Purpose / result |
| --- | --- | --- |
| `get_resistance()` | none | Returns the voltage divided by the current of each subnet, rounded to 3 decimal places. With more than one subnet, the voltage includes the effect of the other subnets. Use `resistance_matrix()` to get the resistance of each subnet alone. |
| `resistance_matrix()` | none | Returns the resistances as a matrix. `R[i, i]` is the resistance of subnet i to remote earth. `R[i, j]` is the voltage of subnet i when 1 A flows into subnet j (transfer resistance). |
| `get_mesh()` | none | Returns the position, current, electrode and shape of each element, for drawings or further calculations. The result is a dictionary with the items `loc`, `subnet`, `electrode`, `id`, `current`, `sides`, `line_radius`, `backfill_radius` and `surface`. |
| `current_density()` | none | Returns the current, the surface and the current density of each electrode, to compare with `max_current_density()`. The result is a dictionary with the items `subnet`, `electrode`, `id`, `current`, `surface`, `density`, `metal_surface`, `metal_density`, `layer_current`, `layer_surface`, `layer_density` and `highest`. `density` is the average over the electrode where the soil starts, A/m². `metal_density` is the average at the metal, which is higher if there is backfill. The three `layer_...` items are arrays with one row for each electrode and two columns, for its parts in the upper and the lower soil layer; uniform soil counts as upper. `highest` is the highest value of one element; it depends on the element size and is for information only. |
| `gpr()` | none | Returns ground potential rise for each subnet, rounded to 3 decimal places. |
| `get_point_potential(loc)` | `loc`: 3D coordinate, m | Calculates potential at the specified point. |
| `solve_surface_potential(grid=(20,20), xlim=(-20,20), ylim=(-20,20))` | grid point counts and X/Y limits, m | Calculates surface potential on a regular grid. |
| `solve_surface_potential_fast(grid=(20,20), xlim=(-20,20), ylim=(-20,20), save_results=True)` | grid point counts, X/Y limits, save flag | Faster approximate surface-potential calculation. |
| `surface_potential_map(x, y, progress=None)` | x coordinates of the grid columns and y coordinates of the grid rows, m | Returns the surface potential on a grid of points, as `V[row, column]`. |
| `surface_potential_points(x, y, progress=None)` | coordinates of the points, m | Returns the surface potential at any points. |
| `touch_voltage_map(x, y, subnet=0, potential=None)` | grid as above; number of the subnet; surface potential, if already calculated | Returns the voltage between the subnet and the ground surface. It is a touch voltage where a person at that point can touch metal connected to the subnet. |
| `isolated_metal_voltage(points, spacing=0.1)` | corner points (x, y) of the metal, m, with the first one repeated if it is closed; distance between calculation points, m | Estimates the voltage of metal that is not connected to an electrode, as the average surface potential along it. |
| `isolated_touch_voltage(points, reach=1, spacing=0.1, stand_inside=True)` | corner points as above; distance at which a person can stand, m; distance between calculation points, m; `False` if nobody can stand inside the corner points | Estimates the highest touch voltage at such metal. Returns the location and the voltage. |
| `step_voltage_map(x, y, step_size=1.0, progress=None, potential=None)` | grid as above, with equal spacing of not more than half a step; step size, m; surface potential, if already calculated | Returns the highest voltage between each point and the points one step away, in 16 directions. With `potential`, points less than one step from the edge have no value (`nan`). A spacing of a quarter of the step or less is more accurate. |
| `voltages_along_line(start, end, subnet=0, step_size=1, spacing=0.1, progress=None)` | ends of the line (x, y), m; number of the subnet for the touch voltage; step size, m; largest distance between points, m | Returns the voltages along a straight line on the ground. The result is a dictionary with the items `distance`, `x`, `y`, `potential`, `touch` and `step`. |
| `mesh_voltage(polygon_points, mesh_no=10, plot=False, plot_type='fill', levels=10, grid_spacing=1, subnet=0)` | polygon vertices; sampling density; plot controls; subnet index | Evaluates the highest mesh voltage within the polygon. |
| `step_voltage(polygon_points, mesh_no=14, step_size=1, plot=False, plot_type='fill', levels=10, grid_spacing=1)` | polygon vertices; sampling density; step size; plot controls | Evaluates step voltage within the polygon. |

Surface-potential methods calculate values on a grid and store plotting data on the object. The fast methods use an approximation; compare them with the standard methods for representative cases. Mesh and step voltage methods accept polygon corner coordinates in metres.

If the currents have a phase angle (complex numbers), the potentials are complex numbers also. Touch, mesh and step voltages and the plots always show the size of the voltage.

### Plotting methods

| Method | Purpose |
| --- | --- |
| `plot_surface_potential(xlim=(-20,20), ylim=(-20,20), plot_type='fill', levels=10, grid_spacing=1, plot_data=None, title='Surface potential distribution', show=True)` | Plots surface potential data, either stored on the object or supplied through `plot_data`. |
| `plot_voltages_along_line(start, end, subnet=0, step_size=1, spacing=0.1, title='Voltages along line', show=True)` | Plots the surface potential, touch and step voltage along a line. |
| `plot_geometry_3d(xlim=(-20,20), ylim=(-20,20), zlim=(-5,5), ground=True, ground_pot=False, current_distribution=False, normal=False, normal_scale=0.5, title='Problem geometry', layer=True, show=True)` | Displays 3D electrode geometry and optional ground-potential, soil-layer, current-distribution, or element-normal information. |

Plotting methods display a Matplotlib figure and return its axes. With `show=False` the figure is only drawn, so that it can be changed or saved first.

## Implementation classes

The following classes exist in `earthing.__init__` but are not included in the module's `__all__`. They are implementation details rather than the documented public interface:

- `DiscreteElement`, `DiscreteElementPlate`, `DiscreteElementLine`, `DiscreteElementCylindrical`: the elements into which electrodes are divided. Each one calculates the potential it causes at other points, in `pot_coeff()`, and `potential()` adds the effect of the ground surface and the soil layers. `DiscreteElementCylindrical` is not used by `Network`. The old spellings `Descrete*` are kept as deprecated aliases.
- `NetworkElement`, `NetworkElementPlate`, `NetworkElementConductor`, `NetworkElementStrip`, `NetworkElementPipe`: electrode primitives and their discretisation helpers. `NetworkElementConductor` is the common base of strips and rods.

Their methods may change without notice. Prefer the exported functions and `Network` class.

## Exceptions and calculation state

Several `Network` methods require a generated or solved model. Generate the model before solving it, and solve it before requesting resistance, GPR, point potential, or solution-dependent plots. The current implementation raises exceptions when required geometry or solution state is missing.

- `ElectrodesTouchError` (a `ValueError`): strips or rods of two subnets touch each other. They are then a single electrode and cannot have different voltages. The error gives the names (`ids`) and the location (`loc`).
- `ValueError` from `solve_model()`: the equations have no unique solution, or the solution is not physically possible. Change the element size, or check for electrodes on top of each other.

## References

- [Project README](../README.md)
- [User guide](user-guide.md)
- [Source module](../earthing/__init__.py)
- [Worked notebooks](../)
