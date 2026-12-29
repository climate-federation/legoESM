Probes behind "Production land: five snow layers" (29 December 2026), main 4dacf4c4c9.  Drop the prefix landswitch_ and put them into one folder.
env: REPO = checkout to test, JAX_PLATFORMS=cpu, one or two cores and 4 GB a process.
prep.py                      tower files -> towers_in/*.npz, cell centres of the mesh -> mesh6_latlon.npz
cells.py ARM I/16 out/cells  global test (JUNE = folder for arm A's state of 1 June; run arm A first)
towers.py ARM I/4 out/towers flux towers, 2000 to 2005
score.py                     counts and errors -> out/score.json;  plate.py ARM: heat conducted at 4 cm, seasons, days with snow;  tables.py: tables of the pull request;  figure.py OUT.png
orig.py                      the 10-day means and daily ranges against the original CLM5 under the same weather;  quarter.py, look.py to look5.py: where the July increase comes from
ARMS (lib.py): A production, B layered + equal_mass, Bc layered + clm5, Cc Bc + clm5 soil heat, Kc Bc + organic matter on the calibrated minerals (patch), Pc planted fault, Bw, Ao probes of the cause, old_* the code of PR 3173 (658fc7ad73)
