! What the stand-alone RRTMG_SW needs from CAM: three constants (physconst.F90) and the unused cloud sampler's name.
module physconst
  use shr_kind_mod, only: r8 => shr_kind_r8
  real(r8), parameter :: cday = 86400._r8, gravit = 9.80616_r8, cpair = 1.00464e3_r8
end module physconst
module mcica_subcol_gen_sw
contains
  subroutine mcica_subcol_sw()
  end subroutine mcica_subcol_sw
end module mcica_subcol_gen_sw
