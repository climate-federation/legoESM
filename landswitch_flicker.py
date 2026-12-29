"""flicker.py I/16: production's land from its state of 1 June, five days, the last three counted: why does the evaporation of dry ground go on and off?  The dryness of the ground enters twice, both from the water of the top layer (3 mm) at the START of the half hour:
h = relative humidity of the pores (Kelvin), w = relative saturation -> Sellers' resistance.  A as is; s300 steps of 300 s; mean = both from the mean of start and end of the step (four passes); hfix / wfix = that factor held at its value of 1 June."""
import sys; PART = sys.argv[1]; sys.argv = ["cells.py", "A", PART, "/tmp/x"]  # noqa: E401,E702
import inspect  # noqa: E401,E402
from lib import *  # noqa: F401,F403,E402
from legoesm.land import multilayer_land as ml  # noqa: E402
src = inspect.getsource(ml._step_multilayer_land_impl); a = "        # Wetted leaf fraction from the START-of-step canopy-water store"; assert src.count(a) == 1  # noqa: E702
ml.HOOK = {}; exec("from __future__ import annotations\n" + src.replace(a, "        HOOK['h'], HOOK['w'] = _h_r_top, _W1_top\n        _h_r_top, _W1_top = HOOK.get('h_in', _h_r_top), HOOK.get('w_in', _W1_top)\n" + a), ml.__dict__)  # noqa: E702
exec(open(__file__.replace("flicker", "cells")).read().split("def store(s)")[0])  # noqa: E702
pre, cfg_, par, carb, la_ = own; f = f"{D}/out/june/june.p{ci:02d}.npz"; j = np.load(f); s0 = graft(init_multilayer_land_state(nc, cfg_), cfg_, {k: j[k] for k in j.files})  # noqa: E702


def one(kind, fix):
    def solve(s, a, dt, l_, dy, **h):
        ml.HOOK.clear(); ml.HOOK.update(h); raw, _ = apply_canopy_updater(pre, s.theta_soil[:, 0], l_, jnp.asarray(1979.5))  # noqa: E702
        new, r, _, d = ml.step_multilayer_land_with_diagnostics(s, a, cfg_, 1.0, dt, lat=la_, doy=dy, land_params=md._carry_unset_land_params(raw, par), carbon_state=carb); return match_leaf_dtypes(new, s), r, ml.HOOK["h"], ml.HOOK["w"]  # noqa: E702

    def step(s, x):
        a, dy, l_ = x; T0 = s.T_soil[:, 0]  # noqa: E702
        if kind == "s300":
            def sub(c, _): c, r, h, w = solve(c, a, 300., l_, dy); return c, (r.lhflx, h.astype(float), w.astype(float), r.surface_mass_flux)  # noqa: E702,E704
            new, q = jax.lax.scan(sub, s, None, length=6); le, h, w, ev = (v.mean(0) for v in q)  # noqa: E702
        else:
            use = dict(h_in=fix[0]) if kind == "hfix" else dict(w_in=fix[1]) if kind == "wfix" else {}
            new, r, h, w = solve(s, a, 1800., l_, dy, **use)
            if kind == "mean":
                def better(c, _):
                    n, hm, wm = c; _, _, h1, w1 = solve(n, a, 1800., l_, dy); hm, wm = .5 * hm + .25 * (h + h1), .5 * wm + .25 * (w + w1)  # noqa: E702
                    n, q, _, _ = solve(s, a, 1800., l_, dy, h_in=hm, w_in=wm); return (n, hm, wm), (q.lhflx, q.surface_mass_flux)  # noqa: E702
                (new, h, w), q = jax.lax.scan(better, (new, h, w), None, length=4); le, ev = q[0][-1], q[1][-1]  # noqa: E702
            else: le, ev = r.lhflx, r.surface_mass_flux  # noqa: E701
        return new, dict(le=le, top=new.T_soil[:, 0], top0=T0, h=h, w=w, th=new.theta_soil[:, 0], th1=new.theta_soil[:, 1], evap=ev)
    return eqx.filter_jit(lambda s, xs: jax.lax.scan(step, s, xs))


x0 = weather(151); _, _, h0, w0 = (lambda s, a: (lambda q: (ml.HOOK.clear(), ml.step_multilayer_land_with_diagnostics(s, a, cfg_, 1.0, 1800., lat=la_, doy=152., land_params=par, carbon_state=carb), ml.HOOK["h"], ml.HOOK["w"]))(0))(s0, jax.tree.map(lambda v: v[0], x0[0]))  # noqa: E702
out = {}
for kind in ("A", "s300", "mean", "hfix", "wfix"):
    g, s, keep = one(kind, (h0, w0)), s0, []  # noqa: E702
    for day in range(151, 156): s, o = g(s, weather(day)); keep.append({k: np.asarray(v) for k, v in o.items()})  # noqa: E701,E702
    for k in keep[0]: out[f"{kind}.{k}"] = np.concatenate([q[k] for q in keep[2:]])  # noqa: E701
    jax.clear_caches(); le = out[kind + ".le"]; d = np.diff(le, axis=0); n = ((d[1:] * d[:-1] < 0) & (np.abs(d[1:]) > 20) & (np.abs(d[:-1]) > 20)).sum(0)  # noqa: E702
    print(PART, kind, "turns > 20 W/m2", n.sum(), "in", (n > 0).sum(), "of", nc, "cells; mean LE %.2f" % le.mean(), f"{time.time() - t0:.0f} s", flush=True)
np.savez(f"{D}/out/flicker.p{ci:02d}.npz", cell=idx, lat=la, lon=lo, **out)
