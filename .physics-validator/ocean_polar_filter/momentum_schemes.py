"""Energy that each optional momentum setting of the lat-lon ocean leaves out of its
heat (docs/dycore_acceptance.md, 2026-12-29).

The uneven ocean of ``budget.py`` with a 0.5 m/s jet, 6 h of 1200 s steps: the change
of heat plus mechanical energy [W/m2], and its difference from the default setting.
``PYTHONPATH=<packages> python momentum_schemes.py [amplitude [m/s] [steps]]``
"""
import sys
from budget import (LatLonCGridOceanConfig, LatLonCGridOceanModel, LA, LO, area, g, jnp, np, s, tot, z, zc)
from legoesm.ocean.frictional_heat import resolve_frictional_heating
amp=float(sys.argv[1]) if len(sys.argv)>1 else 0.5; n=int(sys.argv[2]) if len(sys.argv)>2 else 18; dt=1200.0
jet=amp*(np.exp(-((np.degrees(LA)-15)/12)**2)*(1+0.5*np.sin(6*LO)))[...,None]*np.exp(-np.abs(zc)/700)
u=np.concatenate([jet,jet[:,:1]],1)*np.asarray(s.u_mask.data)[...,None]
start=s._replace(u=s.u.replace(data=jnp.asarray(u)),eta=s.eta.replace(data=0*s.eta.data)); base=None
for kw in ({},dict(momentum_advection="flux_form"),dict(momentum_advection="flux_form",flux_form_scheme="centered"),
           *(dict(momentum_advection=k) for k in ("weno5","weno7","weno9","nemo_up3")),
           dict(adaptive_implicit_vertadv=True),dict(adaptive_implicit_vertadv=True,vertical_momentum_scheme="nemo_advective")):
    try:
        m=LatLonCGridOceanModel(g,z,LatLonCGridOceanConfig.from_flat(freshwater_closure="real_freshwater",**kw)); m._ensure_vertex_mask(start)
        x=start; t0=tot(x,m.config)
        for _ in range(n): x=m.step(x,dt)
    except (TypeError,ValueError) as e:
        print(kw,"not run:",str(e)[:160]); continue
    d=(tot(x,m.config)-t0)/(n*dt*area); r=d[1]+d[3:].sum(); base=r if base is None else base
    print(kw or "default","heating",resolve_frictional_heating(m.config),"heat %.3e KE %.3e PE %.3e sum %.3e, beyond default %.1e W/m2"%(d[1],d[3],d[4:].sum(),r,r-base),flush=True)
