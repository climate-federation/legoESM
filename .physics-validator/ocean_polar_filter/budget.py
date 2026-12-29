"""Budget of the lat-lon ocean's polar filter (docs/dycore_acceptance.md, 2026-12-29).

48x96 ocean, 10 levels, uneven floor, starts out of balance, 1200 s steps.  Prints
what the filter alone adds per m2 of ocean: heat, salt, kinetic, surface and
interior potential energy.  ``PYTHONPATH=<packages> python budget.py [steps [held]]``;
``held``: the flow is held (``prescribed_flow="frozen"``), only T and S are filtered.
Before the fix, 24 steps: heat 3.79 W/m2, salt -1.5e-4 of all per year.
"""
import sys; import jax; jax.config.update("jax_enable_x64",True)
import jax.numpy as jnp, numpy as np
from legoesm import constants as C
from legoesm.core.precision import PrecisionPolicy, set_policy; set_policy(PrecisionPolicy.fp64())
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star
from legoesm.ocean.budgets import compute_boussinesq_total_energy as BE
from legoesm.ocean.eos import make_eos_fn
nlat,nlon,nz,dt=48,96,10,1200.0
g=create_latlon_grid(n_lat=nlat,n_lon=nlon); z=create_ocean_z_star(n_levels=nz,H_max=4000.0)
lat,lon=np.asarray(g.lat),np.asarray(g.lon); LA,LO=np.meshgrid(lat,lon,indexing="ij")
wet=np.ones((nlat,nlon)); wet[np.degrees(LA)>78]=0; wet[np.degrees(LA)<-72]=0; wet[(np.degrees(LA)>20)&(np.degrees(LO)%360>200)&(np.degrees(LO)%360<260)]=0
H=2500+1200*np.sin(3*LO)*np.cos(LA)+200*np.cos(7*LO)
s=rest_state_latlon_cgrid_ocean(g,z,land_mask_override=jnp.asarray(wet),H_bathy_override=jnp.asarray(H*wet))
zc=np.asarray(z.z_full_ref) if hasattr(z,"z_full_ref") else np.linspace(0,-4000,nz)
T=(2+22*np.cos(LA)[...,None]**2*np.exp(-np.abs(zc)/800)+0.8*np.sin(5*LO)[...,None]*np.exp(-np.abs(zc)/800))*wet[...,None]
Sa=(35+0.5*np.sin(4*LO+LA)[...,None]*np.exp(-np.abs(zc)/800))*wet[...,None]
s=s._replace(T=s.T.replace(data=jnp.asarray(T)),S=s.S.replace(data=jnp.asarray(Sa)),eta=s.eta.replace(data=jnp.asarray(0.3*np.cos(2*LO)*np.cos(LA)*wet)))
def tot(q,c):
    h=np.asarray(compute_layer_thickness(q.eta.data,q.H_bathy.data,z,min_water_column_m=c.min_water_column_m)); A=np.asarray(g.area)[...,None]*wet[...,None]
    e=BE(q,z,grid_type="latlon",grid=g,eos_fn=make_eos_fn(c.eos,c.eos_linear,eos_nemo_seos=c.eos_nemo_seos,rho0=c.rho_0),rho_0=float(c.rho_0),g_val=float(c.g),min_water_column_m=c.min_water_column_m)
    hr=0 if q.heat_residual is None else np.sum(A[...,0]*np.asarray(q.heat_residual.data))
    return np.array([np.sum(A*h), C.rho_ocean*C.c_sw*(np.sum(A*h*np.asarray(q.T.data))+hr), np.sum(A*h*np.asarray(q.S.data)), float(e.KE), float(e.PE_surface), float(e.PE_interior)])
area=np.sum(np.asarray(g.area)*wet)
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 24
    held=dict(prescribed_flow="frozen") if "held" in sys.argv else dict(freshwater_closure="real_freshwater")
    def model(on):
        m=LatLonCGridOceanModel(g,z,LatLonCGridOceanConfig.from_flat(use_polar_filter=on,**held)); m._ensure_vertex_mask(s); return m
    m,bare=model(True),model(False); c=m.config; f=jax.jit(lambda q: m._apply_polar_filter(q,dt)); acc=np.zeros(6); x=s; t0=tot(s,c)
    for i in range(n):
        x=bare.step(x,dt); b=tot(x,c); x=f(x); acc+=tot(x,c)-b
    W=acc/(n*dt)/area
    print("filter, %d steps: heat %.4e KE %.3e PEs %.3e PEi %.4e, sum %.2e W/m2; salt %.2e, water %.2e of all per year"%(n,W[1],*W[3:],W[1]+W[3:].sum(),*(acc[[2,0]]/t0[[2,0]]*365*86400/(n*dt))))
