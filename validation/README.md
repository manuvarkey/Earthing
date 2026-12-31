# Validation

This folder checks the `earthing` package against worked examples, tables and formulas from published earthing standards.

**Current status:** 347 cases, 312 pass, 0 fail, 35 informational. See [report.md](report.md) for every case.

## Quick start

From the repository root, with `numpy` and `matplotlib` installed:

```bash
python3 validation/run_validation.py                      # all cases (about a minute, about 1 GB RAM)
python3 validation/run_validation.py --skip-numerical     # formula checks only, under a second
```

The pytest route runs the same cases; it needs `pytest` installed:

```bash
python3 -m pytest validation
python3 -m pytest validation -m "not numerical"
```

Use `python3`: on many Linux systems `python` is not on the PATH.

Other options for `run_validation.py`:

- `--only TEXT` runs only the cases whose id contains `TEXT`, for example `--only IEEE80-B4`.
- `--report PATH` also writes a Markdown report. Regenerate the committed report with `--report validation/report.md`.
- The runner exits with status 1 if any case fails.

## Standards used

| Short name | Document |
| --- | --- |
| IEEE 80 | IEEE Std 80-2000, *IEEE Guide for Safety in AC Substation Grounding* |
| IEEE 80-2013 | IEEE Std 80-2013, Annex H. The values were read from a published copy of its tables, see [Line elements](#line-elements-linestrue) |
| IEEE 142 | IEEE Std 142-2007, *Grounding of Industrial and Commercial Power Systems* (Table 4-5, Eq. 4.2) |
| ENA S34 | ENA EREC S34 Issue 2 (2018), *Assessing the rise of earth potential at electrical installations* |
| ENA TS 41-24 | ENA TS 41-24 Issue 2 (2018), *Main earthing systems in substations* |
| Chow et al. | Y. L. Chow, M. M. Elsherbiny, M. M. A. Salama, *Resistance Formulas of Grounding Systems in Two-Layer Earth*, IEEE Trans. Power Delivery, vol. 11, no. 3, July 1996. A paper, not a standard |
| IS 3043 | IS 3043:2018, *Code of Practice for Earthing* |
| IS 3043:2026 | IS 3043:2026, Table 2 only. The values are taken from the gElectrical database, not from the standard itself |

Reference values were copied from these documents. Each case in `cases.py` records its clause, equation and page. The PDFs are not needed to run the checks.

## Kinds of check

- **Worked example:** the package result is compared with a number printed in a standard.
- **Formula identity:** the package result is compared with the formula written out again independently in `cases.py`. Used where a standard gives a formula but no worked example.
- **Solver benchmark:** the numerical `Network` solver is compared with published computer results or closed-form formulas.
- **Informational:** the deviation is reported, but the case never passes or fails. Used to show differences between standards and sensitivities.

## What is checked

### Formula functions

| Area | Functions | Checked against |
| --- | --- | --- |
| Touch and step limits | `e_step_50`, `e_touch_50`, `e_step_70`, `e_touch_70` | IEEE 80 Annex B.1 and Clause 17; IS 3043 clause 10.3 |
| | `touch_limit_is3043` | Calculated again from the body current (curve c2) and body impedance of IS/IEC 60479-1, for 0.1, 0.2, 0.5, 1 and 10 s. The value for 3 s is not checked |
| | `touch_limit_ts4124`, `step_limit_ts4124` | ENA TS 41-24 Tables 1 and 2, including the values quoted in ENA S34 |
| Mesh and step voltage | `e_mesh_step_grid`, `e_mesh_step` | IEEE 80 Annex B Examples 1–4, including the L-shaped Example 4; interior-rod equations (82) and (90) |
| Grid resistance | `resistance_grid` | IEEE 80 Eq. (52), Annex B Examples 1–4 |
| | `resistance_grid_with_rods`, `resistance_grid_schwarz` | IEEE 80 Eqs. (53)–(56) (default); ENA S34 R4–R6 worked examples 6.1.1 and 6.5.1 (`method='S34'`); S34 Figure B.1 factor k for 4–72 rods |
| Electrode resistance | `resistance_pipe` | ENA S34 R1 worked examples; IEEE 80 Eq. (55) |
| | `resistance_rod_backfill` | IEEE 80 Eq. (58) |
| Electrode in concrete | `max_current_concrete` | IEEE 80 Eq. (57), and Figure 26 as read from the printed page. The figure and the equation do not agree with each other for usual soils; the function stays below the lines of the figure |
| | `resistance_pipe_two_layer` | Chow et al. Table I. Also compared with `Network` in `tests/test_network.py` |
| | `resistance_grid_two_layer` | The paper has no table for grids without rods. Compared with `Network` in `tests/test_network.py` |
| | `resistance_plate` | IEEE 142 Table 4-5 (default); ENA S34 R2 and its limits (`method='S34'`) |
| | `resistance_strip` | IEEE 142 Table 4-5 (default); ENA S34 R7 and IS 3043:2018 clause 14.2.3 (`method='S34'`) |
| | `resistance_parallel` | ENA S34 R10, worked example 6.5.6 |
| Soil measurements | `apparent_resistivity`, `Soil.predict_measurements`, `Soil.from_measurements` | IEEE 80 Annex E, Tables E.1 and E.2, two soils. The three shortest spacings of Table E.2 are too low: at 0.305 m it gives 57 Ω·m in soil with an upper layer of 100 Ω·m and a depth of 6.1 m. They are left out |
| Surface potentials | `e_touch_external`, `e_touch_fence`, `contour_distance`, `surface_potential_rod` | ENA S34 P1, P2, P7 and P6.2 worked examples |
| | `e_touch_fence_peripheral`, `e_step_external`, `surface_potential_hemisphere`, `surface_potential_grid` | ENA S34 P3, P5, P6.1 and P6.3, formula identities only |
| Current | `max_current_density` | ENA S34 C2 (default) and TS 41-24 Table 8 (96 ratings); IS 3043 clause 15.3; IEEE 142 Eq. (4.2) |
| | `fault_current`, `current_ratio` | IEEE 80 Annex B.1; ENA S34 Appendix D worked examples |

### Numerical solver (`Network`, `generate_model`)

#### How the solver checks work

1. **Solve.** The electrode geometry is split into segments of length Δ, and each segment is modelled as a circular plate of equal area, or as a line with `lines=True`. An image of each element above ground models the soil surface. The solver finds the current leaking from each element so that every element is at the same potential (the GPR) and the currents add up to the injected current Ig. Resistance is R = GPR / Ig.
2. **Surface potential.** The potential at a point on the ground surface is the sum of the element currents times their potential coefficients (direct and image).
3. **Touch (mesh) voltage** is GPR minus the surface potential, at a point inside a grid mesh. Two versions are checked:
   - *IEEE 80 definition:* at the centre of the corner mesh, computed with `get_point_potential`. This is how IEEE 80 and EPRI define it, so it is the like-for-like comparison.
   - *Worst case:* the largest value anywhere in the corner mesh, from `Network.mesh_voltage` (0.1 m sampling). This is higher than the centre value and is what a design check would use.
4. **Step voltage** is the potential difference over 1 m on the ground surface. Two versions are checked:
   - *IEEE 80 definition:* from the grid corner 1 m outward along the corner bisector.
   - *Worst case:* the largest 1 m difference in 8 directions around the grid corner, from `Network.step_voltage` (20 samples per metre).
5. **Compare** with the EPRI TR-100622 computer results quoted in IEEE 80 Annex B, or with closed-form formulas.

Model assumptions for the IEEE 80 examples: 10 mm round conductors are modelled as 20 mm strips (equal equivalent radius), rods are 16 mm (not stated by IEEE), Δ = 0.2 m. Rod positions for Examples 3 and 4 were read from Figures B.3 and B.4.

#### Results against EPRI (IEEE 80 Annex B)

| Example | Resistance | Touch, mesh centre | Touch, worst in mesh | Step, corner bisector | Step, worst at corner |
| --- | --- | --- | --- | --- | --- |
| 1: 70 m × 70 m grid, no rods | 2.675 Ω vs 2.67 (+0.2 %) | 993.2 V vs 984.3 (+0.9 %) | 1042.4 V (+5.9 %) | no EPRI value | no EPRI value |
| 2: same grid, 20 rods | 2.519 Ω vs 2.52 (0.0 %) | 759.3 V vs 756.2 (+0.4 %) | 780.4 V (+3.2 %) | 455.4 V vs 459.1 (−0.8 %) | 457.8 V (−0.3 %) |
| 3: 63 m × 84 m, 38 rods | 2.285 Ω vs 2.28 (+0.2 %) | 518.7 V vs 519.4 (−0.1 %) | 543.9 V (+4.7 %) | 365.8 V vs 349.7 (+4.6 %) | 367.5 V (+5.1 %) |
| 4: L-shaped, 24 rods | 2.345 Ω vs 2.34 (+0.2 %) | 742.3 V vs 742.9 (−0.1 %) | 778.5 V (+4.8 %) | 442.9 V vs 441.8 (+0.3 %) | 457.8 V (+3.6 %) |

For Example 4, IEEE 80 does not say which corner EPRI used, so the largest over the five outer corner meshes and corners is taken.

#### Other solver checks

| Case | Reference | Step | Deviation |
| --- | --- | --- | --- |
| Single rod, 3.6 m | ENA S34 R1 | 0.1 m | +1.9 % |
| Plate, 1 m × 1 m at 0.5 m | ENA S34 R2 / IEEE 142 | 0.2 m | −0.9 % / −1.8 % |
| Strip, 20 m at 0.5 m | IEEE 142 | 0.2 m | +1.7 % |
| Surface potential 1 m, 9 m, 50 m from a rod | ENA S34 P6.2 | 0.05 m | −2.6 %, −0.2 %, 0.0 % |
| Two sub-networks (`add_subnet`) | IEEE 142 two-rod formula | 0.05 m | −0.1 % |
| 3 m rod in concrete, 60 Ω·m, 250 mm | IEEE 80 Eq. (58) | default | −0.2 % |
| 3 m rod in bentonite, 2.5 Ω·m, 150 mm | IEEE 80 Eq. (58) | default | −1.0 % |
| 0.6 m plate in a pit of 0.9 × 0.9 × 0.3 m, 2.5 / 20 Ω·m | Detailed model | default | −2.5 % / −4.0 % |
| The same with 300 Ω·m, worse than the soil of 100 Ω·m | Detailed model | default | +9.6 % |
| 0.6 m plate through two layers, 100 / 500 and 500 / 100 Ω·m | Detailed model | default | +0.5 % / +0.6 % |
| 1 m cube of almost perfect backfill | Published capacitance of a cube | default | −0.4 % |

The detailed model is in [pit_model.py](pit_model.py). It takes the pit and the soil as two regions and solves for the current through each piece of the sides of the pit. `Network` uses one resistance for the whole backfill instead. For uniform soil the sign of the difference is always the same: too low for a good backfill, too high for a bad one. The detailed model itself is up to about 2 % too high for a very good backfill.

#### Line elements (`lines=True`)

The same checks, with strips and rods divided into lines instead of circular plates:

| Case | Reference | Step | Deviation |
| --- | --- | --- | --- |
| Single rod, 3.6 m | ENA S34 R1 | 0.5 m / 0.1 m / 0.025 m | 0.0 % / −0.6 % / −0.7 % |
| Strip, 20 m at 0.5 m | IEEE 142 | 1 m / 0.1 m | −1.5 % / −1.9 % |
| Surface potential 1 m, 9 m, 50 m from a rod | ENA S34 P6.2 | 0.5 m | −2.2 %, −0.2 %, 0.0 % |

The IEEE 80 Annex B examples compared with the EPRI results, with a step of 0.5 m:

| Example | Resistance | Touch, mesh centre | Step, corner bisector |
| --- | --- | --- | --- |
| 1 | −0.9 % | −6.4 % | no EPRI value |
| 2 | −1.2 % | −8.2 % | +0.3 % |
| 3 | −1.0 % | **−10.4 %** (informational) | +5.1 % |
| 4 | −1.0 % | −8.6 % | +2.0 % |

The touch voltages are 6 to 10 % below the EPRI values. The checks below show that line elements agree with other programs. The cause of the difference from EPRI is not known.

**1. Line elements agree with commercial programs.** IEEE 80-2013 Annex H gives results of several programs for two grids in uniform soil (70 m × 70 m, 14 m mesh, 2/0 copper, 140 Ω·m):

| | CDEGS | WinIGS | XGSLab | ETAP | Lines, 0.5 m | Circular plates, 0.2 m |
| --- | --- | --- | --- | --- | --- | --- |
| Grid 1, no rods: resistance (Ω) | 1.000 | 1.000 | 1.000 | 1.010 | 1.000 | 1.016 |
| Touch, mesh centre (V) | 194.9 | 196.3 | 198.9 | 200.9 | 195.6 | 207.9 |
| Touch, worst in mesh (V) | 202.7 | 203.4 | 207.2 | 209.0 | 203.3 | 216.3 |
| Step, corner (V) | 89.3 | 88.7 | 88.8 | 87.2 | 91.1 | 89.6 |
| Grid 2, 20 rods: resistance (Ω) | 0.917 | 0.919 | 0.920 | 0.920 | 0.917 | 0.927 |
| Touch, mesh centre (V) | 145.4 | 146.9 | 145.8 | 150.2 | 145.6 | 153.6 |
| Touch, worst in mesh (V) | 149.6 | 151.3 | 150.2 | 154.0 | 149.9 | 158.1 |
| Step, corner (V) | 70.7 | 71.5 | 72.4 | 79.3 | 70.7 | 69.4 |

The values of the programs were read from a [copy of the tables](https://www.easypower.com/resources/article/xgslab-ieee-std-80-benchmarks). The conductor is taken as 10.5 mm, the diameter IEEE 80 Annex B.1 gives for 2/0 stranded copper. The rods are taken as 16 mm in diameter, which is an assumption.

Grid 3 of Annex H is Grid 2 in soil with two layers, 300 Ω·m to a depth of 6.096 m and 100 Ω·m below:

| | CDEGS | WinIGS | XGSLab | ETAP | Lines, 0.5 m |
| --- | --- | --- | --- | --- | --- |
| Resistance (Ω) | 0.970 | 0.972 | 0.970 | 0.970 | 0.967 |
| Touch, mesh centre (V) | 261.0 | 264.5 | 264.5 | 268.5 | 261.9 |
| Touch, worst in mesh (V) | 262.5 | 266.2 | 266.7 | 269.7 | 263.4 |
| Step, corner (V) | 101.9 | 103.5 | 101.6 | 117.0 | 102.0 |

The other published example with two layers, IEEE 80 Annex B.5, does not agree: the resistance is 16 % below the EPRI result (1.138 Ω against 1.353 Ω) and the touch voltage at the mesh centre is 43.7 % of the grid voltage against 49.7 %. The cause is not known. The two cases are informational, because the same program agrees with CDEGS above, and the unit tests check that the potential and the current are the same on both sides of the place where the layers meet.

Chow et al. quote computer results of other authors for electrodes that pass through both layers. K = (ρ lower − ρ upper)/(ρ lower + ρ upper):

| Case | Published | Lines, 0.5 m |
| --- | --- | --- |
| 30 m rod, 1 Ω·m above 100 Ω·m, 10 % in the upper layer | 0.536 Ω | 0.535 Ω |
| The same, 50 % | 0.131 Ω | 0.131 Ω |
| The same, 90 % | 0.076 Ω | 0.077 Ω |
| 20 m grid with nine 10 m rods, K = 0 | 1.81 Ω | 1.78 Ω |
| The same, K = 0.9 | 7.78 Ω | 7.98 Ω |
| The same, K = 0.5 | 3.50 Ω | 3.48 Ω |
| The same, K = −0.9 | 0.164 Ω | 0.153 Ω |

The last case is 7 % lower and informational. The cause is not known. The result does not change with the element size.

ENA S34 also quotes computer results, for the 30 m × 20 m grid with ten rods of its case study 1. It does not name the program. Touch voltage in percent of the grid voltage:

| Location | S34 | Lines, 0.5 m |
| --- | --- | --- |
| Centre of the corner mesh | 30 % | 32.0 % |
| 1 m outside, middle of the long side | 24 % | 26.1 % |
| 1 m outside the corner, along the bisector | 33 % | 34.1 % |

Lines are slightly higher here, which is the safe side. The cases are informational, because S34 gives whole percentages only and does not say in which direction the 1 m is measured at the corner.

**2. Only the grid voltage differs from EPRI.** The surface potential at the mesh centre agrees within 0.5 % in all four Annex B examples. The grid voltage is about 1 % lower. Touch voltage is the small difference between the two, so this 1 % becomes 6 to 10 %. The grid voltage depends on the conductor diameter, but the surface potential hardly does.

**3. A smaller conductor gives the EPRI results for Examples 1 to 4.** Annex B states a conductor diameter of 10 mm, and does not state the rod diameter of these examples. With a 5 mm conductor and 10 mm rods, all four examples agree with EPRI (step 1 m):

| Example | Resistance | Touch, mesh centre | Step, corner bisector |
| --- | --- | --- | --- |
| 1 | +0.3 % | +1.8 % | no EPRI value |
| 2 | 0.0 % | +0.6 % | +0.8 % |
| 3 | +0.1 % | −0.5 % | +5.9 % |
| 4 | +0.2 % | +0.2 % | +0.3 % |

EPRI may have used a smaller conductor: the radius (5 mm) entered as the diameter, or the minimum copper size of 4.7 mm that Annex B.1 calculates first. This cannot be confirmed without the EPRI input data, and the next check does not support it.

**4. A smaller conductor does not explain exhibit B.6.** This is a 91.44 m square grid with unequal spacing and 25 rods:

| | EPRI | Lines, 0.5 m |
| --- | --- | --- |
| Resistance | 1.416 Ω | 1.462 Ω (+3.3 %) |
| Touch, centre of corner mesh (% of grid voltage) | 9.29 % | 8.58 % (−7.7 %) |
| Touch, centre of largest mesh (% of grid voltage) | 17.08 % | 15.39 % (−9.9 %) |

The resistance is above EPRI here, and a smaller conductor would raise it further. The plot of the EPRI result (Figure B.8) has a surface potential slightly above 100 % of the grid voltage, which is not possible, so the EPRI results are approximate.

**Circular plates agree with EPRI by coincidence.** They give a grid voltage that is too high at a step of 0.2 m, and it is still falling at that step. For Examples 1 to 4 this cancels the difference above. For the Annex H grids they are 6 to 7 % above CDEGS, which is on the safe side. Touch voltage of Example 3 (EPRI: 519.4 V):

| Step | Lines | Circular plates |
| --- | --- | --- |
| 1 m | 465.2 V | 816.6 V |
| 0.5 m | 465.4 V | 648.5 V |
| 0.3 m | | 565.9 V |
| 0.2 m | | 518.7 V |

Example 3 is outside the tolerance of ±10 %. The tolerance was not changed, and the case is listed as informational for the reasons above. `NUM-lines-settled` checks that the results with lines do not change with the step.

### Not checked

- Backfill (`backfill_rho`): the effect of its ends. IEEE 80 Eq. (58) leaves them out too.
- ENA S34 P3 and P5: S34 has no worked examples, so only the formulas as printed are checked.
- `e_mesh_step` for irregular grids other than L-shapes: IEEE 80 has no worked example.
- Solver step voltage for IEEE 80 Example 1: IEEE 80 gives no EPRI value for it.

## Tolerances

| Check | Tolerance |
| --- | --- |
| Worked examples | ±1 %, for rounding in the published values |
| Formula identities | 1e-9 (relative) |
| Figure B.1 factor k | ±0.05 where S34 states the value, ±0.15 where read from the chart |
| Solver resistance | ±5 % |
| Solver touch and step voltage | ±10 % |

A few cases have a wider tolerance, with the reason given in the case note: the IEEE 80 50 kg limits (±3 %, see issue 6 below) and the Example 4 step voltage (±1.5 %, because IEEE rounds Ks and Ki before substituting).

## Issues found in the standards

These are recorded so that results can be traced. No published amendments addressing them were found in November 2026.

1. **ENA S34 R6 defines `b` three ways.** Appendix B prints b = w/π; Appendix A and the worked examples use the conductor's equivalent diameter. With `method='S34'`, `resistance_grid_with_rods` uses w/π unless `b=` is passed; pass it to reproduce the worked examples (`b=0.01` gives 1.62 Ω, 1.43 Ω and 6.57 Ω).
2. **ENA S34 P2 prints L_p as the divisor, but worked example 6.1.5 uses L_T.** Only L_T reproduces the published 169 V (L_p gives 218 V). The package uses L_T for P2 and P3. Drafts of S34 from 2016 show the divisor as an undefined "L".
3. **ENA S34 P3 has no 1/π factor**, unlike P1. As printed it gives a higher touch voltage at the fence than at the grid edge, which is implausible. The package implements it as printed; use with caution.
4. **ENA S34 worked example 6.1.6 does not state the spacing D for P4.** The package gives 689 V against the published 657 V with D = 15 m; D = 12.5 m reproduces 657 V. Informational case.
5. **IEEE 80 Figure 25(b)** prints k2 = −0.05x + 4.40 for curve C, but the plotted curve rises with x. The package uses the printed equation. Curve C only applies to grids deeper than √A/10, so normal substation grids are not affected.
6. **IEEE 80 Clause 17** reads Cs = 0.62 from Figure 11, while Eq. (27) gives 0.6355. The package uses Eq. (27), so its 50 kg limits are about 2 % above the published 1995 V and 622 V.
7. **IS 3043:2018 clause 14.2.1** defines plate area as both sides, but its 1.2 m plate example (ρ/2.75) only works with one side.
8. **IS 3043:2018 clause 14.2.2** prints ln(2l/d) for a rod, while clause 16.4.1 of the same standard uses ln(4L/d). Probably a typo. The package does not use the IS 3043 rod formula.

## Differences between methods

The package offers more than one formula for some electrodes. Results differ:

| Electrode | Default | Alternative | Difference |
| --- | --- | --- | --- |
| Grid with rods (IEEE 80 Example 2) | Schwarz, 2.84 Ω | ENA S34 R4–R6, 2.71 Ω | Schwarz is 13–19 % above EPRI for Examples 2–4; S34 is 8 % above for Example 2 |
| Strip, 20 m × 25 mm at 0.5 m | IEEE 142, 8.45 Ω | ENA S34 R7, 6.42 Ω | R7 has no depth term; the solver gives 8.59 Ω |
| Plate, 1 m² at 0.5 m | IEEE 142, 29.30 Ω | ENA S34 R2, 29.05 Ω | Within 1 %; the solver gives 28.79 Ω |
| Current density, 16 mm rod, 100 Ω·m, 1 s | ENA S34 C2, 38 A/m | IEEE 142 Eq. 4.2, 182 A/m | IEEE 142 is about 4.8 times higher; IS 3043 is 0.3 % below S34 |

## Choosing the solver step size

With the default settings (0.5 m, `lines=True`, `min_pieces=10`) no choice is needed for most networks. The `NUM-defaults` cases check them.

With `lines=False`, each conductor segment is modelled as a circular plate. The error then depends on the step size Δ relative to the conductor size, and it does not keep falling as Δ gets smaller: below the best step it grows again.

| Electrode | Best step | Error at best step | Error at other steps |
| --- | --- | --- | --- |
| Rod | Δ ≈ 3–4 × rod diameter (0.05–0.065 m for a 16 mm rod) | under 1 % | +1 to +4 % at 6 d; +5 to +7 % at 1 d; +7 to +19 % at 12 d |
| Strip | Δ ≈ 4–8 × strip width (0.1–0.2 m for a 25 mm tape) | within 3 % | +10 to +14 % at 16 w |
| Plate | Δ ≤ side / 5 (0.2 m for a 1 m plate) | within 2 % | converges below side / 10 |

- The table does not apply to strips and rods with `lines=True`. Their result settles to a fixed value as Δ gets smaller. Rods are within about 3 % up to Δ = 50 × diameter, and strips within 1 % up to Δ = 40 × width. Do not make Δ smaller than the conductor radius.
- The step applies to all electrodes, except those with their own `size`. Choose it for the most sensitive electrode, usually the rods.
- Memory grows with the square of the number of elements. The IEEE 80 70 m × 70 m grid needs about 1 GB at Δ = 0.2 m; halving Δ needs about four times that.
- Large grids are less sensitive than single electrodes: the Annex B grids at Δ = 0.2 m (10 × strip width) still match EPRI resistance to within 0.2 %.
- When memory limits the step, check the result at two step sizes.

The full sweep tables (rods of 1.2–7.5 m and 12–25 mm, strips of 10–50 m, plates of 0.6–1.2 m) are printed by:

```bash
python3 validation/discretisation_sweep.py
```

## Package issues found and fixed

- Factor k in `resistance_grid_with_rods` (S34 method) diverged above 64 rods; it is now interpolated from Figure B.1 and held at the chart end value beyond 72 rods.
- `e_mesh_step_grid` always assumed perimeter rods; `rods_on_perimeter=False` now applies IEEE 80 Eqs. (82) and (90).
- The single-rod solver case failed at Δ = 0.2 m (+9 %); it now runs at 0.1 m (+1.9 %).
- `Network.step_voltage` sampled the surface at 0.0488 m instead of 1/`mesh_no` (0.05 m), so its "1 m" step was 0.97–0.98 m long and missed the grid corner. It read about 2.5 % low on Example 2 (444.0 V against EPRI 459.1 V). The grid spacing is now exact, the corner lies on a grid point, and differences are scaled to exactly one step length. Example 2 now gives 457.9 V. Fixed in 2.0.3.
- `Network.generate_model` could raise `ZeroDivisionError` at very small steps (seen at Δ = 0.00625 m). Fixed in 3.0.0.
- Two terms of the solver matrix were interchanged: the effect of element 1 on element 2, and that of 2 on 1. They differ only if the elements have different sizes: Example 2 step voltage 457.9 V → 457.8 V, Example 3 367.6 V → 367.5 V. Fixed in 3.0.0.

## Files

| File | Purpose |
| --- | --- |
| `cases.py` | All cases: inputs, reference values, sources and tolerances. Add new cases here. |
| `run_validation.py` | Command-line runner and report writer. |
| `test_standards.py`, `conftest.py` | pytest wrapper around the same cases. |
| `report.md` | Latest full report. |
| `discretisation_sweep.py` | Prints the solver step-size tables. |
