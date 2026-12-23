# Recorded smoothing gaps: which XLA settings

Since 2026-12-22 nine gap tables are measured and tested with
`XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"`, in a subprocess started by the
tests (`tests/atmosphere/conftest.py`): cloudice_1mom, graupel_1mom, sb2m, aes_muphys, cloud_cover,
cloudice2mom, aes_tmx, turbtran, turbdiff.  Tolerances are unchanged (1e-6 relative, 1e-12 absolute,
same non-zero columns; for sb2m the same columns above 1e-12, its V90).  This replaces the "default XLA path" of the older votes (D17 and copies).

Why: XLA's default code depends on the CPU model.  The nine tables were recomputed on Intel Xeon 6226R,
Intel Xeon 6975P-C, AMD EPYC 7763, 9V74 and 9V45 (glibc 2.28, jax 0.9.1).  With the flags all are
bit-identical; with the defaults four of them change their non-zero columns.  The five forcing-smoothed
turbdiff calls were added to its table afterwards and are not part of that comparison; the test checks
them on every GitHub run at the usual tolerance.

What moved when they were re-measured: mostly round-off, but in cloudice_1mom and graupel_1mom some
entries moved by up to 4.4e-4.  Checked in three fixtures of each: in the columns that moved most
(122; 175 and 231) a hard run lands on the other side of an ICON threshold depending on the last bit.
The all-hard run differs from the compiled ICON output there by 6.4e-10 or less, or by the full 4.5e-5
to 4.4e-4, depending on the XLA settings; ICON's own `exp` is needed to match it everywhere, as the bitwise
tests do.  In column 122 of cloudice_1mom the presence and positive-part runs differ from ICON by
the same amount to three digits under both settings.

Votes (codex, GLM, Claude): flags B/B with A from codex, accepted once cross-CPU agreement was measured;
set by the tests, not the workflow: 3/3; all nine tables rather than the four that move: B/B/A.

The re-measured cloudice_1mom table makes `test_gradients_at_the_default` pick other columns.  Its one-step
reverse check moved from eps 1e-7 to 1e-9, tolerances unchanged, and now also covers `presence_width`.  The
finite-difference error falls tenfold per tenfold smaller step (8.7e-2 at 1e-6 to 8.6e-5 at 1e-9 in the worst
of four directions for `comparison_rel_width`), so the old step, not the derivative, caused the failure.
Vote: Claude C, GLM C.
