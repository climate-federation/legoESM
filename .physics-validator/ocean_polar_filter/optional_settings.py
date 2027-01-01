"""Energy that each optional setting and each recipe that reproduces another model
leaves out of the budget of the lat-lon ocean (docs/dycore_acceptance.md, 2026-12-29).

The uneven ocean of ``budget.py`` with a 0.5 m/s jet, 6 h of 1200 s steps: the change
of heat plus mechanical energy [W/m2], after a first step that is not counted.
``PYTHONPATH=<packages> python optional_settings.py [amplitude [m/s] [steps [name ...]]]``
"""
import sys
from budget import (LatLonCGridOceanConfig, LatLonCGridOceanModel, LA, LO, area, g, jnp, np, s, tot, z, zc)
from legoesm.ocean.frictional_heat import resolve_frictional_heating
amp=float(sys.argv[1]) if len(sys.argv)>1 else 0.5; n=int(sys.argv[2]) if len(sys.argv)>2 else 18; dt=1200.0
jet=amp*(np.exp(-((np.degrees(LA)-15)/12)**2)*(1+0.5*np.sin(6*LO)))[...,None]*np.exp(-np.abs(zc)/700)
u=np.concatenate([jet,jet[:,:1]],1)*np.asarray(s.u_mask.data)[...,None]
start=s._replace(u=s.u.replace(data=jnp.asarray(u)),eta=s.eta.replace(data=0*s.eta.data)); base=None
from legoesm.ocean.fidelity.reference_config import reference_ocean_config
from legoesm.ocean.recipes import get_recipe
flat=lambda **kw: LatLonCGridOceanConfig.from_flat(freshwater_closure="real_freshwater",**kw)
CASES={"default":{},"flux_form":dict(momentum_advection="flux_form"),"flux_form nemo_up3":dict(momentum_advection="flux_form",momentum_flux_scheme="nemo_up3"),**{k:dict(momentum_advection=k) for k in ("weno5","weno7","weno9")},
       "adaptive_implicit_vertadv":dict(adaptive_implicit_vertadv=True),
       " + nemo_advective":dict(adaptive_implicit_vertadv=True,vertical_momentum_scheme="nemo_advective"),
       "pgf cell_integral":dict(pgf_quadrature="cell_integral"),"pgf nemo_trapezoid":dict(pgf_quadrature="nemo_trapezoid"),
       "pgf smc03":dict(pgf_scheme="smc03"),"frictional_heating off":dict(frictional_heating=False)}
CASES={k:(lambda kw=kw: flat(**kw)) for k,kw in CASES.items()}
for r in ("legoesm_nemo_like_v1","veros_faithful_v1","mitgcm_v1"):
    CASES[r]=lambda r=r: reference_ocean_config(**get_recipe(r))
CASES["NEMO GYRE stepper"]=lambda: reference_ocean_config(momentum_time_integrator="rk3_ws",tracer_time_integrator="rk3_ws")
only=sys.argv[3:] or list(CASES)
for name in only:
    try:
        m=LatLonCGridOceanModel(g,z,CASES[name]()); m._ensure_vertex_mask(start)
        x=m.step(start,dt); t0=tot(x,m.config)      # a rigid lid first drops the jet's divergent part
        for _ in range(n): x=m.step(x,dt)
    except (TypeError,ValueError,NotImplementedError) as e:
        print(name,"not run:",str(e)[:300]); continue
    d=(tot(x,m.config)-t0)/(n*dt*area); r=d[1]+d[3:].sum(); base=r if base is None else base
    print(f"{name:26s} heating {resolve_frictional_heating(m.config)!s:5s} heat {d[1]:.3e} KE {d[3]:.3e} PE {d[4:].sum():.3e} sum {r:.2e} W/m2",flush=True)
