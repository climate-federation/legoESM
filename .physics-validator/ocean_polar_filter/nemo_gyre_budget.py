"""Heat and energy budget of the stepper that reproduces NEMO, in its own GYRE setup
(fixed layers under a moving surface) with a 3 K east-west contrast, 6 h without
surface forcing (docs/dycore_acceptance.md, 2026-12-29).  Heat counts the water in
the sea level at the temperature of the top layer.
``PYTHONPATH=<packages> python nemo_gyre_budget.py``
"""
import jax; jax.config.update("jax_enable_x64",True)
import jax.numpy as jnp, numpy as np
from legoesm import constants as C
from legoesm.core.precision import PrecisionPolicy,set_policy; set_policy(PrecisionPolicy.fp64())
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.fidelity.nemo_recipe import build_nemo_gyre_recipe
from legoesm.ocean.budgets import compute_boussinesq_total_energy as BE
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.vertical import compute_layer_thickness
r=build_nemo_gyre_recipe(); c=r.model_config; z=r.z_coord; g=r.grid; s=r.initial_state
m=LatLonCGridOceanModel(g,z,c); wet=np.asarray(s.land_mask.data); zc=np.asarray(z.z_full_ref)
x=np.linspace(-1,1,wet.shape[1])[None,:,None]
s=s._replace(T=s.T.replace(data=s.T.data+jnp.asarray(1.5*np.tanh(4*x)*np.exp(-np.abs(zc)/800)*wet[...,None])))
A=np.broadcast_to(np.asarray(g.area),wet.shape)*wet; area=A.sum()
def tot(q):
    h=np.asarray(compute_layer_thickness(q.eta.data*0,q.H_bathy.data,z)); e=BE(q,z,grid_type="latlon",grid=g,eos_fn=make_eos_fn(c.eos,c.eos_linear,eos_nemo_seos=c.eos_nemo_seos,rho0=c.rho_0),rho_0=float(c.rho_0),g_val=float(c.g),min_water_column_m=c.min_water_column_m)
    return np.array([C.rho_ocean*C.c_sw*np.sum(A[...,None]*h*np.asarray(q.T.data))+C.rho_ocean*C.c_sw*np.sum(A*np.asarray(q.eta.data)*np.asarray(q.T.data)[...,0]),float(e.KE),float(e.PE_surface),float(e.PE_interior)])
for dt in (1800.0,):
    y=m.step(s,dt); t0=tot(y); n=12
    for _ in range(n): y=m.step(y,dt)
    d=(tot(y)-t0)/(n*dt*area); print("GYRE",dt,"heat %.3e KE %.3e PEs %.3e PEi %.3e mech sum %.3e W/m2 u %.2f"%(*d,d[1:].sum(),float(jnp.max(jnp.abs(y.u.data)))))
