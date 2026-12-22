# Remaining ICON two-moment setup, utilities, and wet growth

ICON release 2026.10 at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
The [parent rules](../port/RULES.md) define the S1–S32 translation rules.
Stage audits: [setup](RULES_setup.md), [util](RULES_util.md),
[D_min wet growth](RULES_dmin.md).

The [shared SLURM recipe](../../../../scripts/cluster/icon_physics/build_run_sb2m_rem_b_oracle.sbatch)
builds the public and access libraries with the parent compiler flags, then
reproduces each available stage's banked fixtures. Each stage runner also
supports `compare <dirA> <dirB>`.

## Votes

| Vote | Decision | Record |
|---|---|---|
| V1 | One new module per ICON source file | claude a / glm a / codex a |
| V2 | New shared harness and a rule audit, runner, wrappers and bank per stage | claude a / glm a / codex a |
| V3 | Public/composite routines use unmodified ICON. Private routines use the exact access copies | claude a / glm a / codex a |
| V4 | Host float64 setup in source order. Traced, differentiable state kernels | claude a / glm a / codex a |
| V5 | Record the stage's I/O, print-only and obsolete exclusions | claude a / glm a / codex a |
| V6 | Reuse Switches and the five config widths. Test the hard, gap and gradient paths per switch | claude a / glm a / codex a |
| V7 | No decision supplied | |
| V8 | Preserve ICON saturation expressions inside translated routines with ratchet escapes where required | claude a / glm a / codex a |
| V9 | Bank-only uint64 comparisons at x64. Plant a per-stage relative 2^-50 parameter mutant | claude a / glm a / codex a |
| V10 | No decision supplied | |

| Round 2 | Item | Adopted | Record |
|---|---|---|---|
| P1 | Setup smoothing scales | a | claude a / glm a / codex a |
| P2 | Setup fixture grid | a | claude a / glm a / codex a |
| P3 | Setup host API (mappings, explicit `wcb_min`, `ValueError`) | a | claude a / glm a / codex a |
| P4 | Gradient criteria | a | claude a / glm a / codex a |
| P5 | Util clamp/floor scales | a | claude a / glm a / codex a |
| P6 | `dmin_wetgrowth_fun` ratio gate design | a | claude a / glm a / codex a |
| P7 | `e_stick` colder-side blend | a | claude a / glm a / codex a |
| P8 | Util fixtures and legacy lookup fed the S2 table | a | claude a / glm a / codex a |
| P9 | `ValueError` and signed normalized per-case gaps | a | claude a / glm a / codex a |
| P10 | Dmin generator/filename API | a | claude a / glm a / codex a |
| P11 | `ValueError` on undefined neighbour index | a | claude a / glm a / codex a |
| P12 | Dmin helper sampling and release comparison | a | claude a / glm a / codex a |
| P13 | Resampled-table digest | b | claude b / glm b / codex a |
| P14 | Keep the 10-line additive edit to `_icon_2mom_tables.py` | a | claude a / glm a / codex a |
| P15 | Accept sibling private-attribute access as [open debt](#open-debt) | a | claude a / glm a / codex a |
| P16 | Use ICON's exact C1 rain shape switch at every width | b | claude b / glm b / codex b |

## Open debt

P15 accepts sibling private-attribute access in rem-b as open debt.

## Driver and run-start initialization

| ICON source | Namelist-reachable numerical arms | Port |
|---|---|---|
| `mo_2mom_mcrph_driver.f90:1284–1396` | `mo_nwp_phy_init.f90:881–904` passes configuration on gscp 4/5/7. Only gscp 5 requests the CCN and IN profiles. Both sides of the driver's `igscp == 7` call the same initializer. AES calls gscp 4 without configuration at `mo_aes_phy_init.f90:277`. The namelist allows `ccn_type=-1` (automatic), 6–9, `ccn_Ncn0` overrides, and `iwarmrain=0–4`. | `_icon_2mom_setup_ext.two_moment_mcrph_init` reuses `set_ccn_cloud_type`, adds the warm-rain digit, applies the strict > -900 override, and returns both profiles for gscp 5. |
| `mo_2mom_mcrph_main.f90:764–805` | `twomom_mcrph_nml` exposes `nu_r`, `nu/mu/ageo/bgeo/avel/bvel` for ice, snow, graupel and hail, plus `cap_ice`, `cap_snow`, `vsedi_max_s`, and `xmax_h`. Each field takes the constructor value or a strict > -900 replacement. | `_icon_2mom_tables.init_2mom_scheme` applies the overrides after base selection. |
| `mo_2mom_mcrph_main.f90:808–825` | Domain 1 `inwp_gscp == 7` selects Vivek graupel and hail. The other arm uses COSMO5. Cloud, rain, ice and snow are shared. | `_icon_2mom_tables.init_2mom_types_base` shares the Vivek overrides with the LWF port, including all five LWF fields for both species. |
| `mo_2mom_mcrph_main.f90:833–1486` | S2 coefficients, `rain_cmu0/1/3/4` overrides, Segal–Khain, hail diagnostics, and 24 shedding tables. Each of `iice_stick`, `isnow_stick`, and `iparti_stick` selects modes 1–10 or the unity-efficiency fallback. `itype_shedding_gh` 0/1/2 affects riming, while table setup always runs. `mu_Dm_rain_typ = 1` is a compile-time parameter and differs from the runtime `luse_mu_Dm_rain` switch. | `_icon_2mom_setup_ext.init_2mom_scheme_once` reuses S2, rem-b partial moments and diagnostics, and copies the Segal–Khain table into the returned state. It maps the second Fortran index in `moma(0,1:5)` to Python 0–4 before building the gamma lookups. |
| `mo_2mom_mcrph_driver.f90:1332–1352`, `mo_2mom_mcrph_util.f90:1065–1213,1221–1442` | The compile-time Dmin table flag is true. Both particles try the primary basename, then the geometry-specific basename. Either basename supports NetCDF or the legacy ASCII file when NetCDF open fails. Missing tables generate from the selected geometry. | `_icon_2mom_dmin_wetgrowth.init_dmin_wg_gr_ltab_equi` reuses S26 and BD8. Read raw values from NetCDF3/4, while ASCII axes and values already use SI. Generation applies ICON's write/read unit round trip in memory and checks the binary32 geometry attributes against ICON's existing tolerance. |

These entry points build standalone host initialization results. The experiment
configuration and traced kernels use their existing runtime wiring.
All selectors here use host configuration, file metadata or host table values.
The existing traced sticking and wet-growth switches retain their RULE 5
behavior. The new host sticking path shares the piecewise expressions and
uses scalar host `exp`/`pow` as in S11.

**UNCOVERED.** Source-only rain shape cases 0, 2 and 3, the Dmin 4-D fit and
table-vs-fit printout flags, and `nuc_c_typ <= 5` are outside the release
namelist paths above. CCN 1 is a direct helper case excluded by
`mo_2mom_mcrph_nml.f90:274–276`. ART gscp 6 calls its own initializer
(`mo_nwp_phy_init.f90:935–940`), and SBM gscp 8 delegates to gscp 4
(`mo_sbm_util.f90:1172`). The oracle invokes the initializer directly. The
setup rejects names outside ICON's `t_cfg_2mom` and `inwp_gscp` values other
than 4, 5 and 7. The bank excludes logger/timer, MPI/OpenACC, malformed file I/O, and rejection
of generated geometry outside the NetCDF attribute tolerance. S24 still
applies to runtime shedding.
The numerical bank also excludes direct-call patterns with only one aerosol
profile present or with an absent `msg_level` in the run-start helper.

**Oracle.** Slurm allocation 11910787, ICON
`7de853356c97db40d9f57105c58e72c3bf822cb0`, repo base `ae94d2ac3b`,
gfortran 8.5.0, glibc 2.28, `-O0 -ffp-contract=off`. In a new build
directory, reuse the objects, module files and libraries from
`sb2m_rem_b/out/11902869`. Replace only `mo_2mom_mcrph_main.o` with a
build from ICON's same module after changing its module-wide `PRIVATE`
to `PUBLIC`. Reverse the edit and `cmp` it to the release source.
The original driver and all numerical dependencies are reused. Compile
`../oracle_wrapper.f90` and `../oracle_wrapper_init.f90` with the access
module first in the include path, then link with the recipe's
`-shared -Wl,-Bsymbolic` and NetCDF/fortran-support libraries.
The library SHA-256 is
`46b5ae0ec7fceb6447fc14b1407afdeb13b3676ecdea1d515b2a35c8d788dcc7`.

Run `../run_init.py LIB CASE OUT.json` from a fresh scratch directory per
case, with the repo packages on `PYTHONPATH`. The case names, explicit
namelist inputs and table inputs live in the runner. Combine the per-case
JSON objects keyed by case name into `../banked/init_digests.json.gz`.
The bank records 4,648 fields and 5,655,092 64-bit words across eight
cases, including both graupel and hail file/generation results and
primary and alternate ASCII paths plus NetCDF3 and NetCDF4,
184 shedding coefficients and 24 gamma tables per case. Digests include
dtype and shape and cover every little-endian word in C order. The
unmodified release graupel data comes from the S26 bank. During development,
outside the committed tests, each x64 pytest case rejected a planted violation for the Dmin hail table,
profiles, Vivek constructors, namelist overrides, shedding coefficients,
sticking tables or hail diagnostics, respectively. Those edits are not committed. `g5_ccn_override` was added
in review (job 11911202, same library; the first seven cases reproduced exactly)
and has no planted violation of its own. A one-ULP perturbation
of the graupel-cloud shedding gamma table changes its digest.

## Open review items (GLM, accepted, documentation)

- [Setup helper input domains](RULES_setup.md#open-review-items-glm-accepted-documentation)
- [Wet-growth fit flag blends, gradients, and callers](RULES_util.md#open-review-items-glm-accepted-documentation)

## ASKED (user, 2026-12-21)

Stream rem-a owns the option-only LWF routines and `qgl`/`qhl` state. Rem-b
provides the traced helpers `particle_lwf_idx`, `particle_normdiameter` and
`rat2do3`. Their signatures must stay stable.
