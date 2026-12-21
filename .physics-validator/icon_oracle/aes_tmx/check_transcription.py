"""Check the executable stage-2 glue against its ICON source citations (O4)."""

import re
import sys
from pathlib import Path

VDF = "mo_vdf.f90"
ATMO = "mo_vdf_atmo.f90"
BLOCK = re.compile(
    r"^ *! @icon (mo_vdf(?:_atmo)?\.f90):(\d+)-(\d+)\n(.*?)^ *! @end *$", re.M | re.S
)
RANGES = {
    VDF: {
        (1618, 1618),
        (1690, 1690),
        (1693, 1695),
        (1708, 1717),
        (1722, 1733),
        (1736, 1740),
        (1753, 1764),
        (1881, 1891),
        (1898, 1902),
        (1311, 1311),
        (1338, 1342),
        (1435, 1435),
        (1449, 1458),
        (1462, 1467),
        (1472, 1478),
        (1492, 1493),
        (1502, 1512),
        (1517, 1517),
        (1525, 1535),
        (1540, 1540),
        (1548, 1559),
        (1564, 1564),
        (1575, 1575),
        (498, 498),
        (540, 562),
        (707, 733),
        (251, 253),
        (258, 260),
        (1573, 1578),
        (265, 266),
        (271, 272),
    },
    ATMO: {
        (1451, 1452),
        (1459, 1475),
        (562, 582),
        (585, 587),
        (594, 607),
        (341, 359),
        (1624, 1644),
        (439, 442),
        (445, 454),
        (462, 463),
    },
}


def normalize(s):
    return re.sub(
        r"[\s&]+", "", "\n".join(line.partition("!")[0] for line in s.splitlines())
    ).lower()


def replace(text, old, new):
    old = normalize(old)
    if old not in text:
        raise ValueError(f"adapter no longer matches source: {old}")
    return text.replace(old, normalize(new))


# Source dispatch is to the full process objects. These are its C-array adapters.
DISPATCH = {
    251: (
        "Compute_diffusion_temperature(patch,p_int,this%atmo%domain,this%atmo,conf_atmo,ins_atmo,diags_atmo,diags_sfc)",
        """oracle_vdiff_temperature(ncol,nlev,solver_type,energy_type,use_scale,scale_flux,dtime,mair,inv_dzh,
          kh_ic,ghf,shfl,ufts,ufvs,qr,qs,qg,tracer(:,:,1),tracer(:,:,2),tracer(:,:,3),new_tracer(:,:,1),
          new_tracer(:,:,2),new_tracer(:,:,3),state_ta,tend_ta,new_state_ta)""",
    ),
    258: (
        "Compute_diffusion_hor_wind(patch,p_int,p_nh_metrics,this%atmo%domain,this%atmo,conf_atmo,ins_atmo,"
        "diags_atmo,diags_sfc)",
        """oracle_hor_wind(ncol,nlev,solver_type,dtime,rho_e,inv_dzf_e,inv_dzh_e,km_ie,w_difference,
          inv_dual_edge_length,flux_dn_e,edge_tend,vn,vn_tend,new_vn)""",
    ),
    265: (
        "Compute_diffusion_vert_wind(patch,p_int,p_nh_metrics,this%atmo%domain,this%atmo,conf_atmo,ins_atmo,diags_atmo)",
        """oracle_vert_wind(ncol,nlev,dtime,rho_ic,inv_dzh,inv_dzf,km_c,div_c,w,horizontal_tend,w_tend,new_w)""",
    ),
    271: (
        "Update_energy_tendencies(patch,this%atmo%domain,this%atmo,conf_atmo,ins_atmo,diags_atmo,diags_sfc)",
        """oracle_energy_tendencies(ncol,nlev,dtime,dissipation_factor,mair,cvair,q_snocpymlt,
          state_u,new_state_u,state_v,new_state_v,state_ta,heating,dissip_ke,tend_ta,new_state_ta)""",
    ),
}


def adapt(file, start, source):
    """Allow only the documented C-array substitutions, with exact source operands."""
    s = normalize(source)
    if file == VDF:
        if start in DISPATCH:
            return replace(s, *DISPATCH[start])
        if start in (1693, 1435):
            return re.sub(r"callinit\((\w+),lacc=\.true\.\)", r"\1=0._wp", s)
        if start in (1722, 1502):
            s = replace(s, "CALL prepare_diffusion_matrix(", "CALL prepare_diffusion_matrix_wp(")
        if start in (1449, 1462, 1472, 1502):
            s = s.replace("p_nh_metrics%", "").replace("patch%edges%", "")
            s = re.sub(
                r"\(pwp1\(iecidx\(je,jb,2\),([^,]+),iecblk\(je,jb,2\)\)"
                r"-pwp1\(iecidx\(je,jb,1\),\1,iecblk\(je,jb,1\)\)\)",
                r"w_difference(je,\1,jb)",
                s,
            )
        if start == 1492:
            s = replace(s, "flux_dn_e *", "surface_stress(je,jb) *")
        if start == 1881:
            avg = "+".join(
                f"hori_tend_e(ieidx(jc,jb,{i}),jk,ieblk(jc,jb,{i}))*p_int%e_bln_c_s(jc,{i},jb)"
                for i in (1, 2, 3)
            )
            s = replace(s, f"({avg})", "horizontal_tend(jc,jk,jb)")
        if start == 1575:
            s = replace(
                s,
                "new_state_u(jc,jk,jb)=state_u(jc,jk,jb)+tend_u(jc,jk,jb)*dtime",
                "new_vn=vn+tot_tend*dtime",
            )
        if start == 1573:
            s = s.replace("(jc,jk,jb)", "(jc,jk)")
        if start == 707:
            s = replace(s, "IF (l_co2)", "IF (with_co2 /= 0)")
            s, n = re.subn(
                r"(?:state|tend|new_state)=>atmo%(?:states|tendencies|new_states)"
                r"\(atmo%tracer_idx\)%p%get_ptr_wp3d\(ref=field%ref_idx\(itrac\)\)",
                "",
                s,
            )
            if n != 3:
                raise ValueError("expected three tracer pointer lookups")
            s = replace(s, "CALL copy(evapotrans,sfc_flx,lacc=.TRUE.)", "sfc_flx=evapotrans")
            s = replace(s, "CALL copy(co2flx,sfc_flx,lacc=.TRUE.)", "sfc_flx=co2flx")
            s = replace(s, "CALL init(sfc_flx,lacc=.TRUE.)", "sfc_flx=0._wp")
    if file == ATMO:
        if start == 562:
            s = replace(s, "(domain,", "(dp,")
        if start in (585, 439):
            s = re.sub(r"callinit\((\w+),lacc=\.true\.\)", r"\1=0._wp", s)
            if start == 439:
                s = replace(s, "km_ie=0._wp", "")
        if start == 341:
            s = s.replace("(domain,", "(dp,").replace("(patch,", "(pp,")
        if start == 1624:
            for level in ("jk", "jk-1"):
                avg = "+".join(
                    f"shear_e(patch%cells%edge_idx(jc,jb,{i}),{level},patch%cells%edge_blk(jc,jb,{i}))"
                    f"*ptr_int%e_bln_c_s(jc,{i},jb)"
                    for i in (1, 2, 3)
                )
                s = replace(s, f"({avg})", f"shear(jc,{level},jb)")
        if start == 445:
            s = replace(s, "km_ic,kh_ic)ELSE", "kip,khp)ELSE")
        if start == 462:
            s = replace(s, "(km_ic,km_min,patch,", "(kip,km_min,pp,")
            s = replace(s, ",km_c)", ",kcp)")
    return s


def check(icon_tmx_dir, wrapper):
    source = {name: (icon_tmx_dir / name).read_text().splitlines() for name in RANGES}
    pending = {name: set(ranges) for name, ranges in RANGES.items()}
    for name, lo, hi, body in BLOCK.findall(wrapper):
        start, end = int(lo), int(hi)
        if (start, end) not in pending[name]:
            raise ValueError(f"unexpected or duplicate transcription {name}:{lo}-{hi}")
        pending[name].remove((start, end))
        expected = adapt(name, start, "\n".join(source[name][start - 1 : end]))
        if normalize(body) != expected:
            raise ValueError(
                f"transcription differs at {name}:{lo}-{hi}\nexpected: {expected}\n"
                f"actual:   {normalize(body)}"
            )
    if any(pending.values()):
        raise ValueError(f"missing stage-2 citations {pending}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(__file__).with_name("oracle_wrapper.f90").read_text())
    print(f"RESULT audited {sum(map(len, RANGES.values()))} stage-2 source spans")
