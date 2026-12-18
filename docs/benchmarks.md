# Benchmarks

Blankenbach et al. (1989), van Keken et al. (2008), Tosi et al. (2015),
SolKz, and a manufactured solution for variable-viscosity Stokes.

The benchmarks run from input files (`deepearth template blankenbach_1a`, ...,
`deepearth template vk2008_1c`, `deepearth template tosi2015_1`, `deepearth template solkz`)
and from Python (`deepearth.benchmarks.blankenbach`, `deepearth.benchmarks.vk2008`,
`deepearth.benchmarks.tosi2015`, `deepearth.benchmarks.solkz`). Coarse versions are in
the test suite (`tests/test_time_stepping.py`, `tests/test_vk2008.py`,
`tests/test_tosi2015.py`, `tests/test_solkz.py`, `tests/test_stokes_mms.py`).

## Blankenbach et al. (1989): thermal convection

The box is L x 1 with free slip on every side, T = 1 below and T = 0 above,
and insulated sides. The viscosity is eta = exp(-b T + c (1 - z)):

| case | Ra | b | c | L |
|---|---|---|---|---|
| 1a | 1e4 | 0 | 0 | 1 |
| 1b | 1e5 | 0 | 0 | 1 |
| 1c | 1e6 | 0 | 0 | 1 |
| 2a | 1e4 | ln 1000 | 0 | 1 |
| 2b | 1e4 | ln 16384 | ln 64 | 2.5 |

DeepEarth time-steps from a boundary-layer temperature (T = 0.5 inside, linear
layers 0.1 thick, plus 0.1 cos(pi x / L) sin(pi z)) until
max |dT/dt| < 1e-6. It uses BDF2 with error control and
`error_tolerance: 3e-2`. Nu is the
consistent boundary flux at the top. The mesh is uniform P2-P1 with n x n
squares, each split into two triangles.

Relative errors against Table 9 of Blankenbach et al. (1989). ASPECT is
version 3.0's own Q2-Q1 results on the same number of cells, from
`benchmarks/blankenbach/statistics.txt` in the ASPECT source.

| case | n | DeepEarth Nu error | DeepEarth Vrms error | ASPECT Nu error | steps |
|---|---|---|---|---|---|
| 1a | 16 | 6.3e-6 | 1.3e-5 | 3.9e-5 | 36 |
| 1a | 32 | 8.5e-7 | 4.1e-7 | 4.2e-6 | 36 |
| 1a | 64 | 1.1e-7 | 7.6e-8 | 3.1e-7 | 36 |
| 1b | 32 | 7.2e-6 | 2.4e-6 | 6.6e-8 | 48 |
| 1b | 64 | 2.4e-6 | 1.0e-6 | 2.7e-6 | 48 |
| 1c | 32 | 5.3e-3 | 8.1e-4 | 5.2e-3 | 148 |
| 1c | 64 | 6.5e-5 | 2.1e-5 | 6.7e-5 | 149 |
| 2a | 32 | 1.1e-2 | 8.7e-3 | 1.3e-2 | 83 |
| 2a | 64 | 4.7e-4 | 5.4e-4 | 5.3e-4 | 84 |
| 2b | 32 | 1.7e-3 | 9.4e-3 | 2.6e-5 | 188 |
| 2b | 64 | 2.2e-5 | 1.1e-3 | 1.1e-5 | 190 |

The reference values have 5-8 significant digits. So 1a at n = 64
(1.1e-7) is at the precision of the reference itself.

On the same mesh, DeepEarth's errors match ASPECT's. That is expected: both
use quadratic velocity and temperature, and both reach the steady state.
2a converges slowly on uniform meshes because its hot, low-viscosity
boundary layer at the base is thin. `mesh.grading` concentrates cells
there.

**Steps.** With the error tolerance at 3e-2, the steady state takes 36-150
steps. The tolerance does not change the steady answer: 2a on 16 x 16 gives
the same Nu to 3e-7 with tolerance 1e-3, but needs 3276 steps instead of
83.

ASPECT's benchmark inputs instead run to t = 1 at a Courant number of 5,
with the step limited by the CFL condition. Its README lists the steps this
takes:

| case | cells | DeepEarth steps | ASPECT steps |
|---|---|---|---|
| 1a | 32 / 64 | 36 / 36 | 232 / 470 |
| 1b | 32 / 64 | 48 / 48 | 690 / 1368 |
| 1c | 32 / 64 | 148 / 149 | 3397 / 6728 |
| 2a | 32 / 64 | 83 / 84 | 6638 / 13593 |
| 2b | 32 / 64 | 188 / 190 | 17034 / 34164 |

These are not the same task. ASPECT follows the whole transient with
CFL-limited steps (its velocity and temperature are solved one after the
other). DeepEarth solves them together, takes steps of any size and stops at
steady state. For a steady benchmark, though, the unconditionally stable
implicit coupled solve needs 6-180x fewer steps, and the count does not
grow with resolution.

**Case 2b has more than one steady state.** Its viscosity varies by a
factor of 16384 with temperature and 64 with depth. Which state a run ends
in depends on where it starts:

- From the conductive profile plus a 0.01 perturbation (the function in
  ASPECT's input file), DeepEarth on 32 cells stays time-dependent up to t = 1.
  Nu wanders between 7.0 and 8.5.
- Increasing the viscosity contrast step by step (25%, 50%, 75%, 100%)
  ends in a different steady state, with Nu 8.18 and Vrms 168.6.
- From the boundary-layer start used for the other cases, DeepEarth reaches the
  benchmark steady state: on 32 cells, Nu 6.9419 (error 1.7e-3) and Vrms
  170.15 (error 9.4e-3), in 188 steps. The template uses this start.
- ASPECT itself does not start from its function either. Its 2b input reads
  a precomputed convecting temperature field (`initial_temperature_case2b.txt`).
  From that field, DeepEarth reaches the same state as from the boundary layers
  (Nu 6.9421).

In this case Newton sometimes fails from the extrapolated guess once the
step has grown. The step is then repeated 4x smaller, automatically
(`TimeStepper.failed` counts these).

On 64 cells (3 MPI processes, 12 min), 2b gives Nu 6.92975 (error 2.2e-5)
and Vrms 171.563 (error 1.1e-3) in 190 steps. ASPECT's README lists 34164
steps for this case at that resolution.

Timings depend on the machine. These ran on one core of a shared 4-core
cloud container, so they are not a speed comparison. Speed comparisons with
ASPECT and CitcomCU are in [code_comparison.md](code_comparison.md).

## van Keken et al. (2008): subduction zone with a kinematic slab

The domain is 660 x 600 km. The slab dips at 45 degrees and moves at
5 cm/yr. The overriding plate is rigid down to 50 km. Below that, the wedge
is coupled to the slab through a 2 km linear ramp, as in the paper's UM
runs. The cases:

- 1a: analytic corner flow, heat only.
- 1b: isoviscous Stokes with corner-flow velocity on the inflow boundaries.
- 1c: isoviscous Stokes with stress-free inflow.
- 2a: diffusion creep.
- 2b: dislocation creep.

The rheological cases also have a cap of 1e26 Pa s.

The table gives temperatures in deg C: T_11_11 at (60, 60) km, and the RMS
of T along the slab top (T_slab) and in the wedge corner (T_wedge). The
DeepEarth runs are P2-P1, with element size fm km at the corner. The published
values are the finest-resolution results of the three codes (PGC, UM, WHOI)
in van Keken et al. (2008).

| case | quantity | DeepEarth fm 2 | DeepEarth fm 1 | DeepEarth fm 0.5 | PGC | UM | WHOI |
|---|---|---|---|---|---|---|---|
| 1a | T_11_11 | 388.00 | 388.30 | 388.35 | 388.21 | 388.24 | 388.26 |
| 1a | T_slab | 503.67 | 503.77 | 503.79 | 503.69 | 503.77 | 503.75 |
| 1a | T_wedge | 854.38 | 854.38 | 854.39 | 854.34 | 825.89* | 854.37 |
| 1b | T_11_11 | 388.43 | 388.29 | 388.28 | 388.21 | 388.22 | 389.08 |
| 1b | T_slab | 503.80 | 503.76 | 503.76 | 503.69 | 503.65 | 504.50 |
| 1b | T_wedge | 854.43 | 854.38 | 854.38 | 854.34 | 854.12 | 856.08 |
| 1c | T_11_11 | 387.98 | 387.84 | 387.83 | 387.78 | 387.84 | 388.73 |
| 1c | T_slab | 503.20 | 503.16 | 503.16 | 503.10 | 503.13 | 504.03 |
| 1c | T_wedge | 853.03 | 852.97 | 852.97 | 852.97 | 852.92 | 854.99 |
| 2a | T_11_11 | 580.29 | 581.16 | 580.79 | 580.52 | 580.66 | 581.30 |
| 2a | T_slab | 606.39 | 607.12 | 607.09 | 606.94 | 607.11 | 607.26 |
| 2a | T_wedge | 1003.68 | 1003.11 | 1003.06 | 1002.85 | 1003.20 | 1003.35 |
| 2b | T_11_11 | 584.46 | 583.70 | 583.57 | 582.65 | 583.36 | 583.11 |
| 2b | T_slab | 605.16 | 605.20 | 605.19 | 604.51 | 605.11 | 604.96 |
| 2b | T_wedge | 1000.59 | 999.96 | 999.88 | 998.71 | 1000.01 | 1000.05 |

\* This is the value printed in Table 2 of the paper. It is 28 deg C below
PGC and WHOI (854.3) and below UM's own case 1b value (854.12). The paper's
text says that PGC, UM and WHOI agree within 0.1 deg C at the highest
resolution in case 1a, so the printed 825.89 is most likely a typo for a
value near 854. The tests leave it out.

At 0.5 km, DeepEarth is within 0.3 deg C of UM in every case. For cases 1b and
1c, it is within 0.07 deg C. The 2 km results are already within 1.1 deg C.
Case 2b needs fm <= 2.5 km: at 4 km, T_11_11 is 471 deg C, because the cold
corner is not resolved. The paper also discusses this resolution dependence.

For the nonlinear cases, the coupled solver's `auto` mode tries Newton
first. From the isoviscous guess Newton stalls, and the solver then
switches to Picard followed by Newton. It converges in about 25 iterations
(14 Picard, 4 Newton at 2 km for 2a).

## Wilson & van Keken (2023): kinematic-slab subduction benchmark

The updated subduction benchmark of Wilson & van Keken (2023, Progress in
Earth and Planetary Science 10:68, part II, section 2.3.5): a 400 x 200 km
box, a straight slab dipping atan(1/2) at 10 cm/yr, a two-layer crust with
heat production, and wedge coupling from 80 km depth with a 2.5 km ramp.
Case 1 has an isoviscous wedge; case 2 has dry-olivine dislocation creep
with a 1e25 Pa s cap. The heat equation is steady. Inputs are Tables 2 and 3
of the paper. The four metrics are the slab temperature at 100 km depth,
the mean slab-surface temperature between 70 and 120 km depth, and the mean
temperature and rms velocity in the wedge corner (eqs. 118-121). `fm` is the
element size (km) near the coupling point; DeepEarth's meshes are graded with
gmsh, so its T dofs at a given fm differ from the paper's. The published
rows below are Tables 4 and 5 (stored in `deepearth.benchmarks.wvk2023.PUBLISHED`).
Run with `examples/run_wvk2023.py --json`; `examples/results_table.py`
prints these tables from `results/wvk2023/`. Run times are serial, one core
of the dev container.

Case 1

| code | fm (km) | T dofs | T(200,-100) (C) | T_s (C) | T_w (C) | V_rms,w (mm/yr) | run time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepEarth P2-P1-P2 (triangles) | 2 | 12034 | 516.83 | 451.71 | 926.30 | 34.64 | 1 |
| DeepEarth P2-P1-P2 (triangles) | 1 | 46261 | 516.85 | 451.63 | 926.14 | 34.64 | 3 |
| DeepEarth P2-P1-P2 (triangles) | 0.5 | 183721 | 516.81 | 451.60 | 926.08 | 34.64 | 13 |
| DeepEarth P2-P1-P2 (triangles) | 0.25 | 729795 | 516.80 | 451.59 | 926.05 | 34.64 | 83 |
| DeepEarth Q2-Q1-Q2 (quadrilaterals) | 2 | 11805 | 517.12 | 451.75 | 926.28 | 34.64 | 0 |
| DeepEarth Q2-Q1-Q2 (quadrilaterals) | 1 | 41913 | 516.87 | 451.64 | 926.19 | 34.64 | 2 |
| DeepEarth Q2-Q1-Q2 (quadrilaterals) | 0.5 | 161413 | 516.81 | 451.59 | 926.06 | 34.64 | 10 |
| TerraFERMA TH P2P1P2 | 2 | 21403 | 517.17 | 451.83 | 926.62 | 34.64 | |
| TerraFERMA TH P2P1P2 | 1 | 83935 | 516.95 | 451.71 | 926.33 | 34.64 | |
| TerraFERMA TH P2P1P2 | 0.5 | 332307 | 516.86 | 451.63 | 926.15 | 34.64 | |
| Sepran TH P2P1P2 | 2 | 17585 | 514.83 | 450.74 | 925.47 | 34.29 | |
| Sepran TH P2P1P2 | 1.5 | 30851 | 515.37 | 451.07 | 925.71 | 34.36 | |
| Sepran TH P2P1P2 | 1 | 68633 | 516.08 | 451.31 | 926.34 | 34.45 | |
| Sepran TH P2P1P2 | 0.75 | 121366 | 516.24 | 451.31 | 926.30 | 34.50 | |
| Sepran TH P2P1P2 | 0.5 | 270348 | 516.47 | 451.40 | 926.30 | 34.54 | |
| Sepran PF P2P2 | 2 | 17585 | 515.07 | 450.92 | 926.03 | 34.28 | |
| Sepran PF P2P2 | 1.5 | 30851 | 515.54 | 451.20 | 926.11 | 34.35 | |
| Sepran PF P2P2 | 1 | 68633 | 516.17 | 451.37 | 926.56 | 34.45 | |
| Sepran PF P2P2 | 0.75 | 121366 | 516.29 | 451.34 | 926.44 | 34.50 | |
| Sepran PF P2P2 | 0.5 | 270348 | 516.48 | 451.40 | 926.37 | 34.54 | |

Case 2

| code | fm (km) | T dofs | T(200,-100) (C) | T_s (C) | T_w (C) | V_rms,w (mm/yr) | run time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepEarth P2-P1-P2 (triangles) | 2 | 12042 | 683.69 | 571.81 | 936.44 | 41.11 | 6 |
| DeepEarth P2-P1-P2 (triangles) | 1 | 46233 | 683.29 | 572.31 | 939.21 | 41.15 | 26 |
| DeepEarth P2-P1-P2 (triangles) | 0.5 | 183761 | 682.90 | 572.16 | 940.14 | 41.16 | 126 |
| DeepEarth Q2-Q1-Q2 (quadrilaterals) | 2 | 11749 | 683.41 | 575.29 | 934.69 | 41.39 | 5 |
| DeepEarth Q2-Q1-Q2 (quadrilaterals) | 1 | 41801 | 683.17 | 572.61 | 939.03 | 41.19 | 22 |
| DeepEarth Q2-Q1-Q2 (quadrilaterals) | 0.5 | 161205 | 682.92 | 572.19 | 940.11 | 41.16 | 119 |
| TerraFERMA TH P2P1P2 | 2 | 21403 | 683.05 | 571.58 | 936.65 | 40.89 | |
| TerraFERMA TH P2P1P2 | 1 | 83935 | 682.87 | 572.23 | 936.11 | 40.78 | |
| TerraFERMA TH P2P1P2 | 0.5 | 332307 | 682.80 | 572.05 | 937.37 | 40.77 | |
| Sepran TH P2P1P2 | 2 | 17581 | 681.28 | 570.26 | 935.47 | 41.05 | |
| Sepran TH P2P1P2 | 1.5 | 30947 | 682.48 | 570.73 | 937.11 | 40.91 | |
| Sepran TH P2P1P2 | 1 | 68713 | 683.07 | 571.23 | 940.47 | 40.92 | |
| Sepran TH P2P1P2 | 0.75 | 121574 | 682.97 | 571.62 | 941.23 | 41.00 | |
| Sepran TH P2P1P2 | 0.5 | 270668 | 682.92 | 572.04 | 941.28 | 41.06 | |
| Sepran PF P2P2 | 2 | 17585 | 682.38 | 567.96 | 936.52 | 40.67 | |
| Sepran PF P2P2 | 1.5 | 30851 | 683.67 | 569.60 | 942.73 | 40.63 | |
| Sepran PF P2P2 | 1 | 68633 | 683.61 | 571.86 | 941.18 | 40.87 | |
| Sepran PF P2P2 | 0.75 | 121366 | 683.03 | 571.77 | 940.32 | 40.98 | |
| Sepran PF P2P2 | 0.5 | 270348 | 682.38 | 571.44 | 939.73 | 41.06 | |

- **Case 1** converges to 516.80, 451.59, 926.05 C and 34.64 mm/yr with
  both elements. At 0.5 km DeepEarth is within 0.07 C of TerraFERMA's finest mesh
  in every metric. DeepEarth at 1 km (46k T dofs) is closer to TerraFERMA's 0.5 km
  result than TerraFERMA's own 1 km mesh (84k dofs).
- **Case 2**: the slab metrics T(200,-100) and T_s agree with both codes'
  finest meshes to 0.1 C. In the wedge corner DeepEarth's T_w (940.1 C) and
  V_rms,w (41.16 mm/yr) at 0.5 km sit with Sepran (939.7-941.3 C,
  41.06 mm/yr) and 2.8 C and 1 % above TerraFERMA (937.4 C, 40.77 mm/yr).
  The paper reports the same systematic TerraFERMA-Sepran difference in
  these two metrics for case 2 and attributes it to how pressure is treated
  near the coupling point. TerraFERMA's own T_w is not monotone in fm
  (936.65, 936.11, 937.37), and DeepEarth's changes by 0.9 C from 1 to 0.5 km, so
  this metric is not yet converged in any code to better than about 1-3 C.
- Case 2 at fm = 0.25 km (730k T dofs, 650k wedge Stokes dofs) needs more
  than the dev container's 15 GB in serial; it is left for the scaling runs.

## Tosi et al. (2015): viscoplastic convection

The unit square has free slip on every side, T = 1 below and T = 0 above,
and insulated sides. Ra = 100. The run starts from
T = 1 - z + 0.01 cos(pi x) sin(pi z). The viscosity is

    eta_lin   = exp(-ln(1e5) T + ln(dEta_z) (1 - z))
    eta_plast = eta* + sigma_Y / sqrt(e_ij e_ij)
    eta       = 2 / (1 / eta_lin + 1 / eta_plast)

| case | dEta_z | sigma_Y | regime |
|---|---|---|---|
| 1 | 1 | none (eta = eta_lin) | stagnant lid |
| 2 | 1 | 1 | mobile lid |
| 3 | 10 | none | stagnant lid |
| 4 | 10 | 1 | mobile lid |
| 5a | 10 | 4 | periodic |

with eta* = 1e-3. In the input file this is `law: viscoplastic` around
`law: exponential`, with `combination: harmonic_mean` and
`strain_rate: norm` (sqrt(e_ij e_ij), which is sqrt(2) times DeepEarth's usual
second invariant). The Newton derivatives of the viscoplastic law are
exact and are checked against finite differences.

The diagnostics are the paper's: mean temperature, Nu at the top and the
bottom (consistent boundary flux), Vrms, the RMS and the maximum of the
surface velocity, W = integral of T u_z, and Phi/Ra, where Phi is the
integral of 4 eta edot^2. W and Phi/Ra must agree at a steady state. DeepEarth
matches them to 1e-11 % or better, which checks the viscous dissipation
and the buoyancy work independently of the solution's accuracy.

The runs use P2-P1 on n x n squares, BDF2, `error_tolerance: 3e-2` and stop
at max |dT/dt| < 1e-6. The published columns are the mean and the range of
the ten codes in the paper's Table 2 (MC3D is left out, as in the paper's
own discussion). The paper's supporting information also gives
extrapolated values; they are not used here.

Case 1:

| quantity | DeepEarth 32 | DeepEarth 64 | DeepEarth 128 | published mean | published range |
|---|---|---|---|---|---|
| <T> | 0.77573 | 0.77603 | 0.77605 | 0.7761 | 0.7758 - 0.7768 |
| Nu top | 3.42045 | 3.42435 | 3.42459 | 3.4387 | 3.4091 - 3.5889 |
| Nu bottom | 3.42732 | 3.42489 | 3.42460 | 3.3935 | 3.3130 - 3.4259 |
| Vrms | 249.36600 | 249.77600 | 249.80379 | 250.1283 | 248.9252 - 252.0906 |
| Vsurf rms | 1.86935 | 1.86935 | 1.86942 | 1.8697 | 1.8298 - 1.8999 |
| Vsurf max | 2.60600 | 2.60636 | 2.60642 | 2.6094 | 2.5516 - 2.6477 |
| W | 2.42465 | 2.42450 | 2.42459 | 2.4196 | 2.3690 - 2.4583 |
| Phi/Ra | 2.42465 | 2.42450 | 2.42459 | 2.4186 | 2.3920 - 2.4333 |

Case 2:

| quantity | DeepEarth 32 | DeepEarth 64 | DeepEarth 128 | published mean | published range |
|---|---|---|---|---|---|
| <T> | 0.60317 | 0.60353 | 0.60365 | 0.6044 | 0.6027 - 0.6071 |
| Nu top | 8.54627 | 8.55669 | 8.55921 | 8.5750 | 8.5115 - 8.7475 |
| Nu bottom | 8.54995 | 8.55650 | 8.55919 | 8.5399 | 8.3990 - 8.6489 |
| Vrms | 140.48300 | 140.69600 | 140.76847 | 141.1692 | 140.1871 - 143.8518 |
| Vsurf rms | 104.56200 | 104.65800 | 104.68724 | 104.5085 | 102.8500 - 105.1767 |
| Vsurf max | 121.67200 | 121.77600 | 121.80802 | 121.7048 | 119.4120 - 122.9754 |
| W | 7.54924 | 7.55671 | 7.55920 | 7.5675 | 7.5199 - 7.6400 |
| Phi/Ra | 7.54924 | 7.55671 | 7.55920 | 7.5590 | 7.4690 - 7.6422 |

Case 3:

| quantity | DeepEarth 32 | DeepEarth 64 | DeepEarth 128 | published mean | published range |
|---|---|---|---|---|---|
| <T> | 0.72745 | 0.72750 | 0.72750 | 0.7272 | 0.7241 - 0.7286 |
| Nu top | 3.03415 | 3.03482 | 3.03487 | 3.0390 | 3.0253 - 3.0918 |
| Nu bottom | 3.03484 | 3.03484 | 3.03487 | 3.0216 | 2.9628 - 3.0410 |
| Vrms | 100.10800 | 100.14300 | 100.14590 | 100.1672 | 99.8701 - 100.9467 |
| Vsurf rms | 2.07321 | 2.07265 | 2.07265 | 2.0711 | 2.0374 - 2.0916 |
| Vsurf max | 2.89539 | 2.89441 | 2.89457 | 2.8958 | 2.8458 - 2.9207 |
| W | 2.03449 | 2.03483 | 2.03487 | 2.0296 | 2.0028 - 2.0400 |
| Phi/Ra | 2.03449 | 2.03483 | 2.03487 | 2.0305 | 2.0164 - 2.0370 |

Case 4:

| quantity | DeepEarth 32 | DeepEarth 64 | DeepEarth 128 | published mean | published range |
|---|---|---|---|---|---|
| <T> | 0.52747 | 0.52757 | 0.52758 | 0.5279 | 0.5273 - 0.5289 |
| Nu top | 6.61249 | 6.61499 | 6.61539 | 6.6156 | 6.5572 - 6.6822 |
| Nu bottom | 6.61342 | 6.61499 | 6.61539 | 6.6097 | 6.5243 - 6.6690 |
| Vrms | 79.04600 | 79.08200 | 79.08842 | 79.1273 | 78.6652 - 79.6202 |
| Vsurf rms | 75.08180 | 75.10920 | 75.11437 | 74.9919 | 74.1719 - 75.4814 |
| Vsurf max | 88.86050 | 88.88850 | 88.89435 | 88.8282 | 87.6118 - 89.2940 |
| W | 5.61279 | 5.61499 | 5.61539 | 5.6186 | 5.5903 - 5.6512 |
| Phi/Ra | 5.61279 | 5.61499 | 5.61539 | 5.6113 | 5.5434 - 5.6463 |

Every DeepEarth value at 64 and 128 cells falls inside the published range. At
32 cells, two values of case 1 fall just outside it: the mean temperature
(0.77573, against a lowest code of 0.7758) and Nu at the bottom (3.4273,
against a highest code of 3.4259, 0.04 % away). All the other values are
already inside the range at 32 cells. A steady case takes 10-45 s
at 32 cells. At 128 cells it takes 6-29 min, with four runs sharing a
4-core cloud container, so these times are not a speed comparison.

### Case 5a: periodic convection

With sigma_Y = 4, the flow settles into a strictly periodic cycle by
t = 1. The run reports the period and the extremes over its last four
cycles (`convection.reference: tosi2015_5a`; time step control
`error_tolerance: 1e-3`). The cycle lengths agree to 5e-5 at 32 cells.

| quantity | DeepEarth 32 | DeepEarth 64 | published mean | published range |
|---|---|---|---|---|
| period | 0.076568 | 0.076539 | 0.076988 | 0.076 - 0.0792 |
| <T> min | 0.65086 | 0.65097 | 0.65115 | 0.6491 - 0.6543 |
| <T> max | 0.66893 | 0.66901 | 0.6693 | 0.6671 - 0.6722 |
| Nu top min | 2.6789 | 2.6803 | 2.6874 | 2.6787 - 2.695 |
| Nu top max | 7.4159 | 7.4143 | 7.3793 | 7.2792 - 7.4314 |
| Vrms min | 41.242 | 41.299 | 41.496 | 41.249 - 41.981 |
| Vrms max | 99.909 | 99.854 | 99.278 | 98.004 - 100.54 |
| Phi/Ra min | 1.3323 | 1.3341 | 1.343 | 1.3307 - 1.3629 |
| Phi/Ra max | 9.4918 | 9.4775 | 9.3878 | 9.14 - 9.54 |

At 64 cells every quantity is inside the published range. At 32 cells only
the minimum of Vrms falls outside it, at 41.242 against a lowest code of
41.249 (0.02 % below). Both runs were stopped and restarted from
checkpoints (the 64-cell run moved from 1 to 3 MPI processes on restart).
The summary covers the whole time series across the restarts.

A rerun at 32 cells on 3 MPI processes from the start (Dec 18, 2888 steps,
8 minutes) reproduces the 32-cell column to the digits shown. Its time series
is stored in `results/tosi2015/`, and
`python benchmarks/paper/plot_tosi5a.py results/tosi2015/case5a_p2p1_n32_timeseries.csv out.pdf`
draws it against the published ranges:

![Tosi et al. (2015) case 5a time series](figures/tosi2015_case5a.png)

## SolKz: smooth viscosity variation

The viscosity grows as exp(2 B z), by a factor of 1e6 from bottom to top,
and the box is forced by f_z = sin(2 z) cos(3 pi x). This is ASPECT's
setup (Duretz et al. 2011). The analytic solution comes from the
Underworld/ASPECT source, which is GPL, so DeepEarth does not ship it:
`benchmarks/solkz/build_solkz_lib.sh` builds it from an ASPECT checkout,
and `DEEPEARTH_SOLKZ_LIB` points to the library. Errors are absolute L2 over the
quadrature points. The pressure is compared with its mean removed.

| cells | P2-P1 velocity | rate | P2-P1 pressure | rate | Q2-Q1 velocity | rate | Q2-Q1 pressure | rate |
|---|---|---|---|---|---|---|---|---|
| 8 | 1.86e-6 | | 4.81e-3 | | 7.72e-7 | | 4.14e-3 | |
| 16 | 2.79e-7 | 2.74 | 1.26e-3 | 1.93 | 1.86e-7 | 2.05 | 1.06e-3 | 1.96 |
| 32 | 3.76e-8 | 2.89 | 3.17e-4 | 1.99 | 2.86e-8 | 2.70 | 2.64e-4 | 2.01 |
| 64 | 4.79e-9 | 2.97 | 7.91e-5 | 2.00 | 3.76e-9 | 2.93 | 6.57e-5 | 2.01 |

Both elements reach the optimal rates, h^3 for velocity and h^2 for
pressure. The relative velocity error at 64 cells is 1.9e-4 (P2-P1) and
1.5e-4 (Q2-Q1). The iterative Stokes solver (FGMRES with a Schur
complement preconditioner and BoomerAMG) takes 22-25 iterations from 32 to
128 cells, so the 1e6 contrast does not slow it down as the mesh is
refined. On 3 MPI processes, `deepearth run solkz.yaml` (32 cells) gives the same
error as the serial run.

## Manufactured solution: variable-viscosity Stokes

`tests/test_stokes_mms.py` checks Stokes with a smooth viscosity that
varies by a factor of 1000 across the box, without the GPL library. It uses
stream function sin(pi x) sin(2 pi z), pressure cos(pi x) cos(pi z) and
viscosity exp(ln(10) x + ln(100) z). The body force is derived by hand and
checked against sympy. With the exact velocity on the whole boundary, P2-P1
and Q2-Q1 both converge at h^3 in velocity and h^2 in pressure from 8 to 32
cells.

## Manufactured solution: fully coupled Stokes + heat

`tests/test_coupled_mms.py` exercises every coupling of the steady coupled
solver at once: a viscosity that depends on temperature and strain rate
(exp(-ln(100) T) times a smooth Carreau-type power law with n = 3),
Boussinesq buoyancy (Ra = 10), heat advected by the computed velocity, and
a variable conductivity 1 + xz/2. The exact fields are the stream function
0.5 sin(pi x) sin(2 pi z), pressure cos(pi x) cos(pi z) and temperature
0.5 + 0.3 sin(pi x) cos(pi z) + 0.2 z; sympy derives the momentum forcing
(passed as `body_force`) and the heat source. Newton starts from u = 0 and a
uniform T and converges in 6-9 steps, with the same answer as Picard-Newton.

| element | cells | velocity L2 | rate | pressure L2 | rate | temperature L2 | rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| P2-P1-P2 | 4 | 5.43e-2 | | 1.07e-1 | | 1.19e-3 | |
| | 8 | 6.51e-3 | 3.06 | 2.10e-2 | 2.36 | 1.44e-4 | 3.05 |
| | 16 | 8.27e-4 | 2.98 | 4.27e-3 | 2.30 | 1.79e-5 | 3.01 |
| Q2-Q1-Q2 | 4 | 3.61e-2 | | 1.51e-1 | | 4.94e-4 | |
| | 8 | 4.24e-3 | 3.09 | 2.70e-2 | 2.48 | 6.18e-5 | 3.00 |
| | 16 | 5.32e-4 | 2.99 | 6.64e-3 | 2.02 | 7.73e-6 | 3.00 |

Both elements reach the optimal rates for the whole nonlinear system.
