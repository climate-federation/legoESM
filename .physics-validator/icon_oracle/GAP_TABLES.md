# Recorded smoothing gaps: which XLA settings

Since 2026-12-22 nine gap tables are measured and tested with
`XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"`, in a subprocess started by the
tests (`tests/atmosphere/conftest.py`): cloudice_1mom, graupel_1mom, sb2m, aes_muphys, cloud_cover,
cloudice2mom, aes_tmx, turbtran, turbdiff.  Tolerances are unchanged (1e-6 relative, 1e-12 absolute,
same non-zero columns).  This replaces the "default XLA path" of the older votes (D17 and copies).

Why: XLA's default code depends on the CPU model.  The nine tables were recomputed on Intel Xeon 6226R,
Intel Xeon 6975P-C, AMD EPYC 7763, 9V74 and 9V45 (glibc 2.28, jax 0.9.1).  With the flags all are
bit-identical; with the defaults four of them change their non-zero columns.

What moved when they were re-measured: mostly round-off, but in cloudice_1mom and graupel_1mom some
entries moved by up to 4.4e-4.  Checked in three fixtures of each: in the columns that moved most
(122; 175 and 231) a hard run lands on the other side of an ICON threshold depending on the last bit.
The all-hard run differs from the compiled ICON output there by 0 or by the full 5e-5 to 4e-4
depending on the XLA settings; ICON's own `exp` is needed to match it everywhere, as the bitwise
tests do.  In column 122 of cloudice_1mom the presence and positive-part runs do not change with the
settings.

Votes (codex, GLM, Claude): flags B/B with A from codex, accepted once cross-CPU agreement was measured;
set by the tests, not the workflow: 3/3; all nine tables rather than the four that move: B/B/A.
