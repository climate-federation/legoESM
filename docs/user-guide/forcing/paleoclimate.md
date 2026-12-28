# Paleoclimate forcing (PMIP4)

Issue #2400. This page covers what a run can select today (orbit, trace gases and
solar constant of the PMIP4-CMIP6 protocols) and what the Last Glacial Maximum
still needs.

## Presets

`config/paleo/` holds three forcing presets. They set existing configuration keys
only; there is no paleoclimate switch in the code.

| | `pi_1850` (control) | `mid_holocene_6ka` | `lgm_21ka` |
|---|---|---|---|
| eccentricity | 0.016764 | 0.018682 | 0.018994 |
| obliquity [deg] | 23.459 | 24.105 | 22.949 |
| longitude of perihelion [deg] (paper: minus 180) | 280.33 (100.33) | 180.87 (0.87) | 294.42 (114.42) |
| CO2 [ppm] | 284.3 | 264.4 | 190 |
| CH4 [ppb] | 808.2 | 597 | 375 |
| N2O [ppb] | 273.0 | 262 | 200 |
| CFC-11, CFC-12, HCFC-22 [ppt] | 0 | 0 | 0 |
| CCl4, CF4 [ppt] | 0.025, 34.05 | 0, 0 | 0.025, 34.05 |
| solar constant [W m-2] | 1360.747 | same | same |
| source | OB17 Table 1, p. 3983 | OB17 Table 1, p. 3983 | K17 Table 1, p. 4040, Sect. 4.1-4.2, p. 4042 |

OB17 = Otto-Bliesner et al. (2017), GMD 10, 3979, doi:10.5194/gmd-10-3979-2017.
K17 = Kageyama et al. (2017), GMD 10, 4035, doi:10.5194/gmd-10-4035-2017. K17
names no solar constant; Kageyama et al. (2018), GMD 11, 1033, Table 2 gives
solar activity "as in PI". The 1850 halogens are the global means of input4MIPs
UoM-CMIP-1-2-0. K17 sets only the CFCs to zero, so CCl4 and CF4 stay as in the
control.

A run deck selects a preset by listing it after its base deck; a later file wins:

```yaml
# my_lgm_run.yaml
include: [../amip/amip_production.yaml, ../paleo/lgm_21ka.yaml]
```

This works on `run_amip` and `run_coupled` decks with RRTMGP radiation. ecRad
(`amip_ifs49r1.yaml`) refuses a preset, because it reads gases and sun from files.
`amip_production_cam6_faithful.yaml` needs `rrtmgp_ghg_profile: uniform` beside a preset,
because its gas profiles belong to the gas file. Gray radiation feels only the orbit and
the solar constant. Flags on the command line still win over every file: the launchers'
path flags (`AMIP_PATH_FLAGS`) are safe, but `--ghg-forcing`, `--solar-source` or
`--experiment` would undo part of a preset.

Compare a paleo run with the same deck plus `pi_1850.yaml`, not with the production run:
that one has today's orbit and historical gases. A misspelt preset stops the run ("file not found"), and
`--experiment lgm` or `--experiment midHolocene` is refused, because those names
are not in the CMIP experiment table: a name that set the gases but not the orbit
would be a trap.

The presets do not set ozone, aerosol, volcanoes, land cover, sea surface
temperature or sea ice. The protocols take the first four from the pre-industrial
control (dust and vegetation may also change), so a protocol run needs a base
deck with 1850 files for them; `config/esoteric/deepmip_eocene_5x.yaml` shows such
rows. CMIP output files carry the run deck's `experiment` name; the presets leave
it empty, which the output module writes as `amip`.

With a preset, the land's photosynthesis reads the same CO2 as the radiation. Two other CO2
values are separate and must be set by hand if a run uses those parts (K17,
Sect. 4.1, asks for one value everywhere): the start of an interactive CO2 run
(`--co2-init`) and ocean biogeochemistry (`pCO2_atm`).

Other dates: `orbit_year` gives the Berger (1978) orbit of any year within a million
years of 1950 (38 ka BP is -36050); the gases then have to be chosen. The
DeepMIP-Eocene decks are in `config/esoteric/`.

## Orbit and calendar

The orbit code's own Berger (1978) solution of the three dates (`orbit_year` 1850,
-4050 and -19050) rounds to every digit the tables print; the differences are at most
3e-7 in eccentricity, 0.0004 deg in obliquity and 0.005 deg in perihelion. OB17 cites
Berger & Loutre (1991) for the elements, but the numbers in its table are the 1978 ones:
the 1991 solution has eccentricity 0.019249 at 6 ka. At the equinoxes and solstices the
model's daily insolation is within 0.3 W m-2 of Berger's published table for 0, 6 and
21 ka at all 19 latitudes; one unit of the table's last digit is 0.48 W m-2.

The model runs fixed-day (modern) months of a 365-day year, with the vernal equinox
at noon on 21 March (day 80.5) for every orbit, as both protocols ask. Months of
fixed solar longitude ("celestial" months) are not what the model writes. At
6 ka the difference is large: the celestial August is 1.6 days shorter than
today's, and at 45N the sun in the celestial September, October and November is
10 to 15 W m-2 stronger than in the fixed-day months. A September-November anomaly
of a 6 ka run therefore mixes climate with calendar. Save daily output and convert
it (Bartlein & Shafer, 2019, GMD 12, 3889, publish the tool PaleoCalAdjust) before
comparing autumn with proxies or with models that use celestial months. At 21 ka
the two calendars differ by less than 0.3 days and 1.5 W m-2.

Maps by month and latitude, and the comparison with Berger's table:
`python scripts/plot/plot_orbit_insolation.py <out_dir>` on a compute node, file
`insolation_paleo_presets.png`.

## What the Last Glacial Maximum still lacks

With `lgm_21ka` alone the model keeps today's ice sheets, coast, plants, dust and
ocean. K17 also asks for the following. Sizes and licences were looked up on
28 December 2026; nothing was downloaded. The PMIP4 site refused connections that
day, so its files are listed from K17 and from search results.

| Boundary condition (K17) | Public data | Size, licence | Way into the model | Missing |
|---|---|---|---|---|
| Ice-sheet height, coastline, ocean depth (Sect. 4.3): one of ICE-6G_C, GLAC-1D, PMIP3 | ICE-6G_C, 10 arc-minutes, 0 and 21 ka (Toronto, PMIP4 site). GLAC-1D, all dates in one file (PMIP4 site). | ICE-6G_C 47 MB per date (as copied in palegoESM-data). No licence found for either; both ask to be cited. | One geography file (`legoesm.grids.geography`, deck key `geography`): terrain, land fraction and ocean depth together. Subgrid mountains with `scripts/data/prep_subgrid_orography.py --input`. | A builder `lgm` in `scripts/data/make_geography.py` beside `deepmip_eocene`: today's relief plus (21 ka minus 0 ka). Coupled runs: only the MPAS ocean on the atmosphere's mesh, in one process; the lat-lon ocean refuses a geography file. |
| The same, already merged with ETOPO at 0.25 deg | `topo_lgm_ice6gc_0p25deg.nc` and three other reconstructions, by the author of #2400 ([palegoESM-data](https://huggingface.co/datasets/guidov/palegoESM-data)) | 4 to 5 MB each (whole set 343 MB), MIT; the page repeats no terms of the original reconstructions | As above | As above, without the merging step. Check against the original 21 ka file first. |
| Ice cover and plants (Sect. 4.5): control vegetation, extended onto the new land | `surfdata_fv1_lgm_ice6gc.nc` in the same set (CLM format) | 54 MB, MIT | CLM variables inside the geography file (`PCT_GLACIER`, `PCT_NAT_PFT`, ...) | The two-leaf canopy of the production decks cannot use them yet: it reads its parameters from a second file (`--surfdata`), which is refused beside `geography`. The geography reader has to build them. |
| Dust (Sect. 4.6): control or one of three data sets | Albani et al. (2014, 2016) with optical depth, PMIP4 site; Lambert et al. (2015), deposition only, [PANGAEA 847983](https://doi.org/10.1594/PANGAEA.847983) | Albani: not checked. Lambert: 0.8 MB, CC-BY-3.0 | `aerosol_file` (optical depth by month, latitude, longitude) | Nothing for a first run: the control's dust is allowed. |
| Ocean salinity +1 psu at the start (Sect. 4.8) | none needed | - | - | A key for the starting salinity; on the MPAS ocean only `ocean_ic: deepmip_eocene` sets one. |
| Fresh water (Sect. 4.4): rivers reach the ocean, no unlimited snow on the ice sheets | none needed | - | Runoff already goes from each dry cell to the nearest ocean cell. The elevation-band snow scheme (`--elev-bands`) turns snow above 1 m of water into ice, limits the ice to 10 m of water and sends the excess to runoff, on the coupler's own land tile. | The production decks use the atmosphere's land instead (`atm_owns_surface`), where snow has no limit. |
| Same air mass as the control (Sect. 4.8) | none needed | - | - | The start state lowers surface pressure over high ground, so new ice sheets would remove air. The starting pressure has to be rescaled to the control's dry mass. |

A smaller ocean volume follows from the lower sea level in the same geography file.

**Question for the owner.** Which ice-sheet reconstruction should the glacial runs use, and may
it be staged? Suggested: ICE-6G_C. PMIP4 accepts it, one 10-minute grid holds surface
height, ice mask and sea floor, and a merged file and land map already exist to check the
builder against. GLAC-1D would be the second choice, as a test of how much the ice-sheet
shape matters.
