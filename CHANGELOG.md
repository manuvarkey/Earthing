# Changelog

The full notes of each version are on the [releases page](https://github.com/manuvarkey/Earthing/releases).

## 3.3.0 - 2027-01-01

In soil with two layers, results can change by less than 0.01 %. Results in uniform soil do not change.

- Faster calculation in soil with two layers. Maps of the surface, touch and step voltage are up to 10 times faster, and large networks are solved up to 3 times faster.
- `step_voltage_map()` takes a surface potential which is known already (`potential`), as `touch_voltage_map()` does.
- The user guide explains the accuracy of step voltages on a coarse grid, wide strips in short segments, and the current density of very short parts.

## 3.2.0 - 2026-12-31

Earlier results change only for strips with elements shorter than about half of their width: half of these elements were left out by mistake. The resistance of a 2 m strip with elements of 10 mm is now 43.7 instead of 44.0 ohm.

- `add_plate()` takes backfill: `backfill_rho` and `backfill_size`, the size of the pit. The result is up to 6 % too low, see the user guide.
- A plate can reach both soil layers if one of its sides is horizontal.
- `current_density()` also gives the surface of the metal and the density there (`metal_surface`, `metal_density`), and the current, surface and density of the part in each soil layer (`layer_current`, `layer_surface`, `layer_density`).
- Inside the electrode classes, helper methods such as `distance_to` and `add_elements` are now private and start with an underscore. They were not documented.

## 3.1.0 - 2026-12-31

No earlier result changes.

- `max_current_concrete()`: highest current of an electrode in concrete before the concrete can split (IEEE 80-2000 clause 14.6).
- `resistance_rod_backfill()`: resistance of a rod in concrete or other backfill (IEEE 80-2000 Eq. 58).
- `ElectrodesTouchError` is now part of the public names.
- The plots give a clear message if Matplotlib is not installed. It is still installed by default; the user guide shows how a program can leave it out.

## 3.0.1

Documentation only. The calculations are the same as in 3.0.0.

- Shorter README. The changes of each version are now in this file.
- New and sharper figures, made by `images/make_figures.py`.

## 3.0.0 - 2026-12-30

### Changed results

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

### New features

**Soil**
- Soil with two layers: `Network(rho, Ig, rho_lower=..., layer_depth=...)`.
- `apparent_resistivity()` and `Soil.from_measurements()` find the two layers from measurements with four pins (Wenner method). `Soil.predict_measurements()` and `Soil.plot_measurements()` check the result.
- `resistance_pipe_two_layer()` and `resistance_grid_two_layer()`: quick estimates for one rod, and for a roughly square grid without rods (Chow, Elsherbiny and Salama, 1996). See the API reference for their accuracy.

**Electrodes**
- Line elements for strips and rods, now the default.
- Backfill around rods, strips and mesh conductors: `backfill_rho` and `backfill_radius`.
- `current_density()` of each electrode, to compare with `max_current_density()`.
- An element size and a name for each electrode.

**Results**
- `voltages_along_line()`, and maps with `surface_potential_map()`, `touch_voltage_map()` and `step_voltage_map()`.
- `resistance_matrix()` for several earth networks, and `set_currents()` to change the currents without solving again. Currents can have a phase angle.
- `isolated_touch_voltage()`: estimate for metal without an earth connection, such as a fence.
- `touch_limit_is3043()`: permissible touch voltage of IS 3043:2026.

**Plots**
- `plot_voltages_along_line()`, and the bottom of the upper soil layer in the 3D plot.
- All plots return their axes. With `show=False` they can be changed or saved first.
- Fixed: `plot_geometry_3d()` showed the window before it drew the electrodes, and the fifth and later subnets were not drawn.

## 2.0.3 - 2026-11-18

- `step_voltage` used a step slightly shorter than 1 m, so step voltages were about 2.5 % too low.

## 2.0.2 - 2026-11-18

- First version of the 2.0 series on PyPI. The calculations are the same as in 2.0.0.

## 2.0.0 - 2026-11-18

Some default formulae changed. Pass `method=` to keep the earlier behaviour:

| Function | New default | Earlier formula |
| --- | --- | --- |
| `resistance_grid_with_rods` | `'IEEE80'` (Schwarz) | `method='S34'` |
| `resistance_plate` | `'IEEE142'` (Dwight) | `method='S34'` |
| `resistance_strip` | `'IEEE142'` (Dwight) | IS 3043:1987 (removed); `method='S34'` for ENA S34 R7 / IS 3043:2018 |
| `max_current_density` | `'S34'` (Formula C2) | `method='IS3043'` |

`Descrete*` classes and `descretise()` are renamed `Discrete*` and `discretise()`; the old names still work with a `DeprecationWarning`.

- In `resistance_strip`, `t` is now the strip width, or twice the diameter of a round conductor.
- New formulas for irregular grids, a 50 kg person, the surface potentials of ENA EREC S34 and the limits of ENA TS 41-24.
- New validation against the standards.

## 1.1.0 - 2022-06-19

- Several separate earth networks in one model.
- Faster calculation.
