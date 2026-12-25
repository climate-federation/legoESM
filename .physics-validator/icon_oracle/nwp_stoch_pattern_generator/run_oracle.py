"""Run the compiled ICON oracle of mo_stoch_pattern_generator.f90 and mo_math_legendre.f90.

    python run_oracle.py fixtures <liboracle.so> <outdir>      # every case, each in a FRESH process
    python run_oracle.py case <liboracle.so> <outdir> <name>   # one case (used by `fixtures`)
    python run_oracle.py compare <dirA> <dirB> [--only <prefix>]   # bitwise, every array of every case
    python run_oracle.py coverage <file.f90.gcov> ...          # UNCOVERED lines / branches, ICON line numbers

Each case writes <outdir>/<case>.npz: ``in_*`` inputs, ``set_*`` settings, ``out_*`` oracle outputs.  Index order is
the reverse of ICON's: ``out_rcoeff[state, jj, n, m]`` is rcoeff(m, n, jj) after the state-changing call ``state``
(every init and every step, in call order), rows n = ``set_n0`` ... , columns m = 0 ...; ``out_spg[syn, pattern, cell]``.
``in_uniforms[draw]`` holds the uniforms ICON drew in drawing call ``draw`` (init and the steps with ``out_drew``), in ICON's
order: pattern by pattern, scale by scale, 2 * nlen(scale) values each.
"""
import ctypes
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
CONST = ("pi", "rpi_2", "pi_2", "earth_radius")
SCALARS = ("ntime", "nstep", "nspg", "nscales", "lfourier", "nmaxwave", "smax", "itype_random_normals", "itype_legendre_polys")


def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data_as(P)


class Oracle:
    def __init__(self, lib_path):
        self.lib = ctypes.CDLL(str(lib_path))
        assert self.lib.oracle_kinds_ok() == 1
        self.state = hasattr(self.lib, "oracle_scalars")       # False in the "plain" build: public routines only
        self.k = self.lib.oracle_seed_size()
        c = np.zeros(len(CONST))
        self.lib.oracle_constants(ptr(c))
        self.const = dict(zip(CONST, map(float, c)))

    def seed(self):
        s = np.zeros(self.k, dtype=np.int32)
        self.lib.oracle_seed_get(I(self.k), ptr(s))
        return s

    def scalars(self):
        i, box = np.zeros(len(SCALARS), dtype=np.int32), np.zeros(8)
        self.lib.oracle_scalars(ptr(i), ptr(box))
        return dict(zip(SCALARS, map(int, i))), box

    def bands(self, ns):
        b = [np.zeros(ns, dtype=np.int32) for _ in range(3)] + [np.zeros(ns, dtype=np.float32)]
        self.lib.oracle_bands(I(ns), *map(ptr, b))
        return b

    def coefficients(self):
        """rcoeff, and sigma or gcoeff, as ICON allocated them, with their lower bounds in n."""
        i = np.zeros(16, dtype=np.int32)
        self.lib.oracle_shapes(ptr(i))
        lo, up = i[0:3], i[3:6]
        shape = tuple((up - lo + 1)[::-1])
        re_, im = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        self.lib.oracle_get_rcoeff(*map(I, map(int, shape[::-1])), ptr(re_), ptr(im))
        rc = np.empty(shape, dtype=np.complex64)
        rc.real, rc.imag = re_, im
        if i[8]:                                                     # sigma(nstart0:nend0, nscales)
            v = np.zeros((int(i[9]), int(i[8] - i[6] + 1)), dtype=np.float32)
            self.lib.oracle_get_sigma(I(v.shape[1]), I(v.shape[0]), ptr(v))
        else:                                                        # gcoeff(nstart0:nend0, nstart0:nend0, ndim)
            v = np.zeros(tuple(int(x) for x in (i[13:16] - i[10:13] + 1)[::-1]), dtype=np.float32)
            self.lib.oracle_get_gcoeff(*map(I, v.shape[::-1]), ptr(v))
        return rc, int(lo[1]), v

    def replay(self, before, npat, nlen):
        """The uniforms of one drawing call: go back to `before`, draw what ICON draws, and require ICON's end state."""
        after = self.seed()
        before()
        u = []
        for _ in range(npat):
            for n in nlen:
                a = np.zeros(2 * int(n), dtype=np.float32)
                self.lib.oracle_draw(I(a.size), ptr(a))
                u.append(a)
        if not np.array_equal(self.seed(), after):
            raise SystemExit("the replayed draws do not end in the generator state ICON left; no fixture written")
        return np.concatenate(u)


def run_sequence(o, name):
    c = fixtures.sequence(name)
    lib, npat, ncell = o.lib, c["npat"], c["ncell"]
    clat, clon = (np.ascontiguousarray(c[x], dtype=np.float64) for x in ("clat", "clon"))
    spg = c["spg0"].copy()
    if c["box"] is not None:                                   # ICON's own min/max search, over the four corner cells
        lib.oracle_box(I(4), ptr(clat), ptr(clon))
    if o.state:
        print(f"case {name}: ntime in the fresh library = {lib.oracle_pin_ntime()} (pinned to 0)")
    rec = {k: [] for k in ("uniforms", "drew", "ntime", "rcoeff", "spg", "seed")}
    ntime, sc = 0, None  # "init", always the first operation, sets both
    for op in c["ops"]:
        level = max(c["msg_level"], 6) if op[0] == "init" else c["msg_level"]     # ICON prints its seed above level 5
        lib.oracle_config(I(c["limited_area"]), I(level), I(c["member"]))
        if op[0] == "syn":
            held = spg.copy()
            lib.oracle_synthesis(I(ncell), I(c["istart"]), I(c["iend"]), I(npat), ptr(spg), ptr(clat), ptr(clon))
            if o.state:
                computed = ntime % sc["nstep"] == 0
                outside = np.r_[0:c["istart"] - 1, c["iend"]:ncell]
                ok = np.all(spg[:, outside] == 0.0) if computed else spg.tobytes() == held.tobytes()
                if not (ok and np.all(np.isfinite(spg))):
                    raise SystemExit(f"case {name}: the pattern array is not what ICON's index range implies")
            rec["spg"].append(spg.copy())
            continue
        s0 = o.seed()
        if op[0] == "init":
            date = np.array(op[1], dtype=np.int32)
            lib.oracle_init(D(c["dtime"]), I(npat), I(5), ptr(c["plength"]), ptr(c["ptime"]), ptr(c["pvar"]),
                            ptr(c["pmodes"]), I(c["plam"]), ptr(date))
            rec["seed"].append(lib.oracle_last_seed())
        else:
            lib.oracle_step(D(c["dtime"]))
        if not o.state:
            continue
        sc, box = o.scalars()
        ntime = sc["ntime"]
        band = o.bands(sc["nscales"])
        drew = op[0] == "init" or not np.array_equal(o.seed(), s0)
        if drew:
            lib.oracle_config(I(c["limited_area"]), I(0), I(c["member"]))         # the replay issues no messages
            before = ((lambda: lib.oracle_reseed(I(o.k), I(rec["seed"][-1]))) if op[0] == "init"
                      else (lambda: lib.oracle_seed_put(I(o.k), ptr(s0))))
            rec["uniforms"].append(o.replay(before, npat, band[2]))
        rc, n_low, var = o.coefficients()
        n0, n1 = int(band[0].min()), int(band[1].max())        # the allocated range also covers never-set scales
        sl = slice(n0 - n_low, n1 - n_low + 1)
        inside = np.zeros(rc.shape, dtype=bool)
        for jj in range(rc.shape[0]):
            b, e = int(band[0][jj % sc["nscales"]]), int(band[1][jj % sc["nscales"]])
            for n in range(b, e + 1):
                inside[jj, n - n_low, slice(b, e + 1) if sc["lfourier"] else slice(0, n + 1)] = True
        if np.any(rc[~inside] != 0.0) or not np.all(np.isfinite(rc)):
            raise SystemExit(f"case {name}: rcoeff outside its band is not zero, or not finite; no fixture written")
        if op[0] == "init":                                    # position of every uniform: coefficient = positive factor * normal
            z = rec["uniforms"][-1].copy()
            lib.oracle_box_muller(I(z.size), ptr(z))           # ICON's own; every block has an even length
            at = 0
            for jj in range(rc.shape[0]):
                n, x = int(band[2][jj % sc["nscales"]]), rc[jj][inside[jj]]          # rows n, columns m = ICON's order
                for part, start in ((x.real, at), (x.imag, at + n)):
                    if not np.all((np.sign(part) == np.sign(z[start:start + x.size])) | (part == 0.0)):
                        raise SystemExit(f"case {name}: a coefficient and its normal have different signs; no fixture written")
                at += 2 * n
        rec["drew"].append(drew)
        rec["ntime"].append(ntime)
        rec["rcoeff"].append(rc[:, sl])
    out = {f"in_{k}": np.asarray(c[k]) for k in ("plength", "ptime", "pvar", "pmodes", "clat", "clon", "spg0", "dtime")}
    out.update({f"set_{k}": np.asarray(c[k]) for k in ("limited_area", "plam", "msg_level", "member", "npat", "istart", "iend")})
    out.update(set_ops=np.array([op[0] for op in c["ops"]]), out_spg=np.array(rec["spg"]), set_messages=lib.oracle_messages(),
               set_dates=np.array([op[1] for op in c["ops"] if op[0] == "init"], dtype=np.int32))
    if o.state:
        out.update(in_uniforms=np.array(rec["uniforms"]), set_seed=np.array(rec["seed"], dtype=np.int32), set_n0=np.asarray(n0),
                   out_drew=np.array(rec["drew"]), out_ntime=np.array(rec["ntime"], dtype=np.int32),
                   out_rcoeff=np.array(rec["rcoeff"]), out_nstart=band[0], out_nend=band[1], out_nlen=band[2],
                   out_tau_spg=band[3], out_nstep=np.asarray(sc["nstep"]), out_nscales=np.asarray(sc["nscales"]),
                   out_lfourier=np.asarray(sc["lfourier"]))
        if sc["lfourier"]:
            out.update(out_gcoeff=var[:, sl, sl], in_box=box[:4], out_box_centre_length=box[4:])
        else:
            out.update(out_sigma=var[:, sl])
        r, thr = np.array(rec["rcoeff"])[:, inside[:, sl]], np.float32(1.0e-16)
        cen = {"modes": int(inside.sum()), "draws": len(rec["uniforms"]), "uniform=0": int(np.sum(out["in_uniforms"] == 0.0)),
               "subnormal_coeff_parts": int(sum(np.sum((np.abs(x) > 0) & (np.abs(x) < np.finfo(np.float32).tiny))
                                                for x in (r.real, r.imag))),
               "zero_coeff": int(np.sum(r == 0.0)), "messages": int(out["set_messages"])}
        if sc["lfourier"]:                                     # :464 keeps a mode if either part is > 1e-16
            keep, big = (r.real > thr) | (r.imag > thr), (np.abs(r.real) > thr) | (np.abs(r.imag) > thr)
            neg = ~keep & (r.real < 0) & (r.imag < 0) & big
            cen.update(kept=int(keep.sum()), skipped_both_negative=int(neg.sum()), skipped_other_sign=int((~keep & big & ~neg).sum()),
                       skipped_tiny=int((~keep & ~big).sum()))
        print(f"CENSUS {name}: nstep={sc['nstep']} nstart={band[0].tolist()} nend={band[1].tolist()} nlen={band[2].tolist()} "
              + " ".join(f"{k}={v}" for k, v in cen.items()) + f" spg_rms={np.sqrt(np.mean(out['out_spg']**2)):.3g}")
    return out


def run_box_muller(o):
    if not o.state:
        return {}
    u = fixtures.box_muller_uniforms()
    z = u.copy()
    o.lib.oracle_box_muller(I(z.size), ptr(z))
    # get_complex_random_normals: 2n uniforms -> n real parts, then n imaginary parts
    o.lib.oracle_reseed(I(o.k), I(20260115))                   # else the compiler's generator starts from the clock
    s0, n = o.seed(), 50
    re_, im = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    o.lib.oracle_complex_normals(I(n), ptr(re_), ptr(im))
    pu = o.replay(lambda: o.lib.oracle_seed_put(I(o.k), ptr(s0)), 1, [n])
    print(f"CENSUS kernel_box_muller: values={z.size} inf={int(np.isinf(z).sum())} nan={int(np.isnan(z).sum())}")
    return dict(in_uniforms=u, out_normals=z, in_pack_uniforms=pu, out_pack_real=re_, out_pack_imag=im)


def run_plmon(o):
    out = {}
    for label, (lmax, phase, cnorm, z) in fixtures.PLMON.items():
        p, ierr = np.full((z.size, (lmax + 1) * (lmax + 2) // 2), np.nan), ctypes.c_int(-9)
        for i, x in enumerate(z):
            o.lib.oracle_plmon(I(p.shape[1]), I(lmax), D(x), I(phase), I(cnorm), ptr(p[i]), ctypes.byref(ierr))
            if ierr.value != 0 or not np.all(np.isfinite(p[i])):
                raise SystemExit(f"PlmON {label} z={x}: error status {ierr.value} or an unset value; no fixture written")
        out.update({f"set_{label}": np.array([lmax, phase, cnorm], dtype=np.int32), f"in_{label}": z, f"out_{label}": p})
        tiny = int(np.sum((np.abs(p) > 0) & (np.abs(p) < np.finfo(np.float64).tiny)))
        print(f"CENSUS kernel_plmon {label}: values={p.size} max={np.abs(p).max():.4g} zero={int(np.sum(p == 0))} subnormal={tiny}")
    for label, (np_, lmax, z, phase) in fixtures.PLMON_ERRORS.items():
        p, ierr = np.full(np_, np.nan), ctypes.c_int(-9)
        o.lib.oracle_plmon(I(np_), I(lmax), D(z), I(phase), I(0), ptr(p), ctypes.byref(ierr))
        if not np.all(np.isnan(p)):
            raise SystemExit(f"PlmON {label}: ICON wrote values although it reports an error; no fixture written")
        out[f"out_error_{label}"] = np.asarray(ierr.value)
    lm = np.array([(n, m) for n in range(fixtures.PLMINDEX_LMAX + 1) for m in range(n + 1)], dtype=np.int32)
    out.update(in_index_lm=lm, out_index=np.array([o.lib.oracle_plmindex(I(int(n)), I(int(m))) for n, m in lm], dtype=np.int32))
    return out


KERNELS = {"kernel_box_muller": run_box_muller, "kernel_plmon": run_plmon}


def case_mode(lib_path, outdir, name):
    o = Oracle(lib_path)
    arrs = KERNELS[name](o) if name in KERNELS else run_sequence(o, name)
    arrs.update({f"const_{k}": np.asarray(v) for k, v in o.const.items()})
    np.savez_compressed(pathlib.Path(outdir) / f"{name}.npz", **arrs)
    print(f"case {name}: {sum(k.startswith('out_') for k in arrs)} output arrays written")


def fixtures_mode(lib_path, outdir):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    names, failed = list(fixtures.SEQUENCES) + list(KERNELS), []
    for name in names:                       # fresh process per case: module state starts as the loader leaves it
        r = subprocess.run([sys.executable, __file__, "case", str(lib_path), str(outdir), name], capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        if r.returncode:
            failed.append(name)
            print(f"CASE FAILED {name} rc={r.returncode}: {r.stderr.strip()[-1500:]}")
    print(f"RESULT fixtures {'FAILED: ' + str(failed) if failed else f'{len(names)} cases written to {outdir}'}")
    return not failed


def compare_mode(a, b, only=""):
    a, b = pathlib.Path(a), pathlib.Path(b)
    files = sorted(a.glob("*.npz"))
    if not files or [f.name for f in files] != sorted(f.name for f in b.glob("*.npz")):
        print(f"RESULT compare FAILED: case files differ ({len(files)} vs {len(list(b.glob('*.npz')))})")
        return False
    bad = same = 0
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        ka, kb = (sorted(k for k in z.files if k.startswith(only)) for z in (za, zb))
        if ka != kb:
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(ka) ^ set(kb))}")
            continue
        for key in ka:
            x, y = za[key], zb[key]
            if x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes():
                same += 1
                continue
            bad += 1
            detail = ""
            if x.shape == y.shape and x.dtype.kind in "fc":
                d = np.abs(x - y)
                detail = f": {int(np.sum(d > 0))} of {d.size} differ, max {np.nanmax(d):.3e}, max|a| {np.nanmax(np.abs(x)):.3e}"
            print(f"DIFF {fa.stem}/{key}{detail}")
    print(f"RESULT compare {'BITWISE' if bad == 0 and same else 'FAILED'}: {same} arrays of {len(files)} cases equal, {bad} differ"
          + (f" (arrays {only}* only)" if only else ""))
    return bad == 0 and same > 0


def coverage_mode(gcov_files):
    for path in map(pathlib.Path, gcov_files):
        nexec = nline = 0
        unc, br, cur = [], [], None
        for raw in path.read_text().splitlines():
            head = raw.split(":", 2)
            if len(head) == 3 and head[1].strip().isdigit():
                cnt, no, src = head[0].strip(), int(head[1]), head[2]
                cur = (no, src.strip()) if no else None
                if cur and cnt != "-":
                    nline += 1
                    nexec += cnt != "#####"
                    if cnt == "#####":
                        unc.append(cur)
            elif cur and raw.startswith("branch") and re.search(r"never executed|taken 0(\s|$)", raw):
                if not br or br[-1][0] != cur:
                    br.append([cur, 0])
                br[-1][1] += 1
        print(f"COVERAGE {path.name[:-5]}: {nexec} of {nline} executable lines executed")
        print(f"UNCOVERED lines ({len(unc)}):")
        for no, src in unc:
            print(f"  :{no}  {src}")
        print(f"lines with gcov branches never taken ({len(br)}; includes compiler-generated loop/descriptor branches):")
        for (no, src), k in br:
            print(f"  :{no} [{k}]  {src}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fixtures":
        sys.exit(0 if fixtures_mode(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "case":
        case_mode(*sys.argv[2:5])
    elif mode == "compare":
        sys.exit(0 if compare_mode(sys.argv[2], sys.argv[3], sys.argv[5] if sys.argv[4:5] == ["--only"] else "") else 1)
    elif mode == "coverage":
        coverage_mode(sys.argv[2:])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
