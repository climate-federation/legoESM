! BIND(C) entry points for the compiled ICON AES TMX oracle (stage 1, column routines).
!
! Arrays are explicit-shape column-major buffers owned by the caller, one ICON block
! (nproma = ncol, nblks = 1): full levels (ncol, nlev, 1), half levels (ncol, nlev+1, 1),
! level 1 = model top.  The entries forward to ICON's own routines: the real
! mo_tmx_smagorinsky / mo_tmx_numerics modules and the verbatim extracts of
! mo_vdf_atmo / mo_nh_vert_interp_les (extract.py).  The two COMPOSITE entries
! (vdiff_tracer, vdiff_temperature) sequence those routines as mo_vdf.f90's
! Compute_diffusion_hydrometeors / Compute_diffusion_temperature do; their glue
! statements are TRANSCRIBED from the cited mo_vdf.f90 lines (RULES.md O3), and the
! horizontal-diffusion term of those routines is not included (stage 2).
MODULE icon_tmx_oracle
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind, ONLY: wp
  USE mo_physical_constants, ONLY: cpd, cvd
  USE mo_model_domain, ONLY: t_patch
  USE mo_tmx_field_class, ONLY: t_domain
  USE mo_vdf_atmo_memory, ONLY: t_vdf_atmo_config, t_vdf_atmo_inputs, t_vdf_atmo_diags
  USE mo_tmx_smagorinsky, ONLY: Smagorinsky_init, Smagorinsky_model
  USE mo_tmx_numerics, ONLY: diffuse_vertical_explicit, diffuse_vertical_implicit
  USE mo_nonhydro_types, ONLY: t_nh_metrics
  USE tmx_vdf_atmo_x
  USE tmx_vert_interp_les_x
  IMPLICIT NONE
  PRIVATE

  TYPE(t_patch), TARGET, SAVE :: patch
  TYPE(t_domain), TARGET, SAVE :: domain

CONTAINS

  SUBROUTINE setup(ncol, nlev)
    INTEGER, INTENT(in) :: ncol, nlev
    patch%n_cells_stub = ncol
    patch%nlev = nlev
    domain%nlev = nlev
    domain%nproma = ncol
    domain%npromz = ncol
    IF (ALLOCATED(domain%i_startidx_c)) DEALLOCATE(domain%i_startidx_c, domain%i_endidx_c)
    ALLOCATE(domain%i_startidx_c(1), domain%i_endidx_c(1))
    domain%i_startidx_c(1) = 1
    domain%i_endidx_c(1) = ncol
    domain%patch => patch
  END SUBROUTINE setup

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  ! Smagorinsky_init: compute_mixing_length (+ compute_scaling_factor_louis if use_louis).
  SUBROUTINE oracle_smag_init(ncol, nlev, smag_constant, max_turb_scale, use_louis, dz_ic, &
       geopot_agl_ic, area, mix_len_sq, louis_factor) BIND(C, name='oracle_smag_init')
    INTEGER(c_int), VALUE :: ncol, nlev, use_louis
    REAL(c_double), VALUE :: smag_constant, max_turb_scale
    REAL(c_double), INTENT(IN), TARGET :: dz_ic(ncol, nlev+1, 1), geopot_agl_ic(ncol, nlev+1, 1), area(ncol)
    REAL(c_double), INTENT(INOUT), TARGET :: mix_len_sq(ncol, nlev+1, 1), louis_factor(ncol, 1)
    TYPE(t_vdf_atmo_config) :: config
    TYPE(t_vdf_atmo_inputs) :: inputs
    TYPE(t_vdf_atmo_diags) :: diags
    REAL(wp), TARGET :: sc, mts
    LOGICAL, TARGET :: ul
    CALL setup(ncol, nlev)
    IF (ALLOCATED(domain%area)) DEALLOCATE(domain%area)
    ALLOCATE(domain%area(ncol, 1))
    domain%area(:, 1) = area
    sc = smag_constant; mts = max_turb_scale; ul = use_louis /= 0
    config%smag_constant%r0 => sc
    config%max_turb_scale%r0 => mts
    config%use_louis%l0 => ul
    inputs%dz_ic%r3 => dz_ic
    inputs%geopot_agl_ic%r3 => geopot_agl_ic
    diags%mix_len_sq%r3 => mix_len_sq
    diags%louis_factor%r2 => louis_factor
    CALL Smagorinsky_init(domain, config, inputs, diags)
  END SUBROUTINE oracle_smag_init

  SUBROUTINE oracle_smag_model(ncol, nlev, mech_prod, bruvais, rho_ic, mix_len_sq, rturb_prandtl, &
       use_louis, use_louis_land, use_louis_ice, louis_constant_b, louis_factor, fract_land, &
       fract_ice, km_ic, kh_ic) BIND(C, name='oracle_smag_model')
    INTEGER(c_int), VALUE :: ncol, nlev, use_louis, use_louis_land, use_louis_ice
    REAL(c_double), VALUE :: rturb_prandtl, louis_constant_b
    REAL(c_double), INTENT(IN) :: mech_prod(ncol, nlev+1, 1), bruvais(ncol, nlev+1, 1), &
         rho_ic(ncol, nlev+1, 1), mix_len_sq(ncol, nlev+1, 1), louis_factor(ncol, 1), &
         fract_land(ncol, 1), fract_ice(ncol, 1)
    REAL(c_double), INTENT(INOUT), TARGET :: km_ic(ncol, nlev+1, 1), kh_ic(ncol, nlev+1, 1)
    REAL(wp), POINTER :: kmp(:,:,:), khp(:,:,:)
    CALL setup(ncol, nlev)
    kmp => km_ic; khp => kh_ic
    CALL Smagorinsky_model(domain, mech_prod, bruvais, rho_ic, mix_len_sq, rturb_prandtl, &
         use_louis /= 0, use_louis_land /= 0, use_louis_ice /= 0, louis_constant_b, louis_factor, &
         fract_land, fract_ice, kmp, khp)
  END SUBROUTINE oracle_smag_model

  SUBROUTINE oracle_const_visc(ncol, nlev, rho_ic, km_const, rturb_prandtl, km_ic, kh_ic) &
       BIND(C, name='oracle_const_visc')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), VALUE :: km_const, rturb_prandtl
    REAL(c_double), INTENT(IN) :: rho_ic(ncol, nlev+1, 1)
    REAL(c_double), INTENT(INOUT) :: km_ic(ncol, nlev+1, 1), kh_ic(ncol, nlev+1, 1)
    CALL setup(ncol, nlev)
    CALL Assign_constant_eddy_viscosity(domain, rho_ic, km_const, rturb_prandtl, km_ic, kh_ic)
  END SUBROUTINE oracle_const_visc

  SUBROUTINE oracle_visc2cell(ncol, nlev, km_ic, km_min, km_c) BIND(C, name='oracle_visc2cell')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), VALUE :: km_min
    REAL(c_double), INTENT(IN), TARGET :: km_ic(ncol, nlev+1, 1)
    REAL(c_double), INTENT(INOUT), TARGET :: km_c(ncol, nlev, 1)
    REAL(wp), POINTER :: kip(:,:,:), kcp(:,:,:)
    TYPE(t_patch), POINTER :: pp
    CALL setup(ncol, nlev)
    kip => km_ic; kcp => km_c; pp => patch
    CALL interpolate_eddy_viscosity2cell(kip, km_min, pp, 1, 1, kcp)
  END SUBROUTINE oracle_visc2cell

  SUBROUTINE oracle_energy(ncol, nlev, zf, zh, temp, qv, qc, qi, qr, qs, qg, rho, dz, ghf, &
       static_energy, temp_from_static, internal_energy, temp_from_internal, uvi, theta_v_in, &
       pres, theta_v) BIND(C, name='oracle_energy')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), INTENT(IN), TARGET :: zf(ncol, nlev, 1), zh(ncol, nlev+1, 1), temp(ncol, nlev, 1), &
         qv(ncol, nlev, 1), qc(ncol, nlev, 1), qi(ncol, nlev, 1), qr(ncol, nlev, 1), &
         qs(ncol, nlev, 1), qg(ncol, nlev, 1), rho(ncol, nlev, 1), dz(ncol, nlev, 1), &
         theta_v_in(ncol, nlev, 1), pres(ncol, nlev, 1)
    REAL(c_double), INTENT(INOUT), TARGET :: ghf(ncol, nlev, 1), static_energy(ncol, nlev, 1), &
         temp_from_static(ncol, nlev, 1), internal_energy(ncol, nlev, 1), &
         temp_from_internal(ncol, nlev, 1), uvi(ncol, 1), theta_v(ncol, nlev, 1)
    TYPE(t_domain), POINTER :: dp
    TYPE(t_patch), POINTER :: pp
    REAL(wp), POINTER :: tvp(:,:,:), pap(:,:,:), thp(:,:,:)
    CALL setup(ncol, nlev)
    dp => domain; pp => patch
    CALL compute_geopotential_height_above_ground(dp, zf, zh, ghf)
    CALL compute_static_energy(dp, cpd, temp, ghf, static_energy)
    CALL compute_temp_from_static_energy(dp, cpd, static_energy, ghf, temp_from_static)
    CALL compute_internal_energy(dp, ghf, qr, qs, qg, temp, qv, qc, qi, internal_energy)
    CALL compute_temperature_from_internal_energy(dp, ghf, qr, qs, qg, internal_energy, qv, qc, qi, &
         temp_from_internal)
    CALL compute_internal_energy_vi(dp, rho, dz, qr, qs, qg, temp, qv, qc, qi, uvi)
    ! virtual potential temperature of the virtual temperature theta_v_in (mo_vdf_atmo:383)
    tvp => theta_v_in; pap => pres; thp => theta_v
    CALL get_virtual_potential_temperature(pp, tvp, pap, thp, 1, 1)
  END SUBROUTINE oracle_energy

  SUBROUTINE oracle_flux_x(ncol, energy_type, shflx, ufts, ufvs, flux_x) BIND(C, name='oracle_flux_x')
    INTEGER(c_int), VALUE :: ncol, energy_type
    REAL(c_double), INTENT(IN) :: shflx(ncol, 1), ufts(ncol, 1), ufvs(ncol, 1)
    REAL(c_double), INTENT(INOUT) :: flux_x(ncol, 1)
    TYPE(t_vdf_atmo) :: this
    INTEGER, TARGET :: et
    REAL(wp), TARGET :: c_p, c_v
    CALL setup(ncol, 1)
    et = energy_type; c_p = cpd; c_v = cvd
    this%config%energy_type%i0 => et
    this%config%cpd%r0 => c_p
    this%config%cvd%r0 => c_v
    this%domain => domain
    CALL compute_flux_x(this, shflx, ufts, ufvs, flux_x)
  END SUBROUTINE oracle_flux_x

  SUBROUTINE oracle_bruvais(ncol, nlev, theta_v, wgtfac_c, wgtfacq_c, wgtfacq1_c, inv_ddqz_z_half, &
       rho, rho_ic, bruvais) BIND(C, name='oracle_bruvais')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), INTENT(IN) :: theta_v(ncol, nlev, 1), wgtfac_c(ncol, nlev+1, 1), &
         wgtfacq_c(ncol, 3, 1), wgtfacq1_c(ncol, 3, 1), inv_ddqz_z_half(ncol, nlev+1, 1), rho(ncol, nlev, 1)
    REAL(c_double), INTENT(INOUT) :: rho_ic(ncol, nlev+1, 1), bruvais(ncol, nlev+1, 1)
    TYPE(t_nh_metrics) :: m
    CALL setup(ncol, nlev)
    m%wgtfac_c = wgtfac_c; m%wgtfacq_c = wgtfacq_c; m%wgtfacq1_c = wgtfacq1_c
    m%inv_ddqz_z_half = inv_ddqz_z_half
    ! the two calls of mo_vdf_atmo Compute_diagnostics (:385, :388)
    CALL vert_intp_full2half_cell_3d(patch, m, rho, rho_ic, 1, 1, lacc=.FALSE.)
    CALL brunt_vaisala_freq(patch, m, ncol, theta_v, bruvais, opt_rlstart=3, lacc=.FALSE.)
  END SUBROUTINE oracle_bruvais

  SUBROUTINE oracle_matrix(ncol, nlev, lhalflvl, use_prefac, zprefac, inv_mair, inv_dz, zk, a, b, c) &
       BIND(C, name='oracle_matrix')
    INTEGER(c_int), VALUE :: ncol, nlev, lhalflvl, use_prefac
    REAL(c_double), VALUE :: zprefac
    REAL(c_double), INTENT(IN) :: inv_mair(ncol, nlev), inv_dz(ncol, nlev+1), zk(ncol, nlev+1)
    REAL(c_double), INTENT(INOUT) :: a(ncol, nlev), b(ncol, nlev), c(ncol, nlev)
    IF (use_prefac /= 0) THEN
      CALL prepare_diffusion_matrix_wp(1, ncol, 1, nlev, lhalflvl /= 0, inv_mair, inv_dz, zk, zprefac, a, b, c)
    ELSE
      CALL prepare_diffusion_matrix_wp(1, ncol, 1, nlev, lhalflvl /= 0, inv_mair, inv_dz, zk, a=a, b=b, c=c)
    END IF
  END SUBROUTINE oracle_matrix

  SUBROUTINE oracle_diffuse(ncol, nlev, implicit, rdtime, a, b, c, rhs, var, tend) BIND(C, name='oracle_diffuse')
    INTEGER(c_int), VALUE :: ncol, nlev, implicit
    REAL(c_double), VALUE :: rdtime
    REAL(c_double), INTENT(IN) :: a(ncol, nlev), b(ncol, nlev), c(ncol, nlev), rhs(ncol, nlev), var(ncol, nlev)
    REAL(c_double), INTENT(INOUT) :: tend(ncol, nlev)
    IF (implicit /= 0) THEN
      CALL diffuse_vertical_implicit(1, ncol, 1, nlev, a, c, b, rhs, rdtime, var, tend)
    ELSE
      CALL diffuse_vertical_explicit(1, ncol, 1, nlev, a, b, c, rhs, var, tend)
    END IF
  END SUBROUTINE oracle_diffuse

  ! COMPOSITE: vertical part of mo_vdf.f90 Compute_diffusion_hydrometeors for one tracer
  ! (itrac 1-3: rhs(nlev) = -sfc_flx/mair; itrac 4 (CO2): +sfc_flx/mair).
  SUBROUTINE oracle_vdiff_tracer(ncol, nlev, solver_type, co2_sign, dtime, mair, inv_dzh, kh_ic, &
       sfc_flx, state, tend, new_state) BIND(C, name='oracle_vdiff_tracer')
    INTEGER(c_int), VALUE :: ncol, nlev, solver_type, co2_sign
    REAL(c_double), VALUE :: dtime
    REAL(c_double), INTENT(IN) :: mair(ncol, nlev), inv_dzh(ncol, nlev+1), kh_ic(ncol, nlev+1), &
         sfc_flx(ncol), state(ncol, nlev)
    REAL(c_double), INTENT(INOUT) :: tend(ncol, nlev), new_state(ncol, nlev)
    REAL(wp) :: inv_mair(ncol, nlev), a(ncol, nlev), b(ncol, nlev), c(ncol, nlev), rhs(ncol, nlev), &
         top_flx(ncol), rdtime
    INTEGER :: jc, jk
    top_flx = 0._wp                                                   ! mo_vdf.f90:650
    rdtime = 1._wp / dtime                                            ! :671
    DO jk = 1, nlev                                                   ! :677-681
      DO jc = 1, ncol
        inv_mair(jc,jk) = 1._wp / mair(jc,jk)
      END DO
    END DO
    CALL prepare_diffusion_matrix_wp(1, ncol, 1, nlev, .FALSE., inv_mair, inv_dzh, kh_ic, a=a, b=b, c=c)  ! :689-699
    tend = 0._wp; rhs = 0._wp                                         ! :736-737
    DO jc = 1, ncol                                                   ! :745-752
      IF (co2_sign /= 0) THEN
        rhs(jc,nlev) = + sfc_flx(jc) * inv_mair(jc,nlev)
      ELSE
        rhs(jc,nlev) = - sfc_flx(jc) * inv_mair(jc,nlev)
      END IF
      rhs(jc,1   ) = + top_flx(jc) * inv_mair(jc,1   )
    END DO
    IF (solver_type == 1) THEN                                        ! :758-795
      CALL diffuse_vertical_explicit(1, ncol, 1, nlev, a, b, c, rhs, state, tend)
    ELSE
      CALL diffuse_vertical_implicit(1, ncol, 1, nlev, a, c, b, rhs, rdtime, state, tend)
    END IF
    DO jk = 1, nlev                                                   ! :880-888 (horizontal term :838-875 not included)
      DO jc = 1, ncol
        new_state(jc,jk) = state(jc,jk) + tend(jc,jk) * dtime
      END DO
    END DO
  END SUBROUTINE oracle_vdiff_tracer

  ! COMPOSITE: vertical part of mo_vdf.f90 Compute_diffusion_temperature.
  SUBROUTINE oracle_vdiff_temperature(ncol, nlev, solver_type, energy_type, use_scale, scale_flux, &
       dtime, mair, inv_dzh, kh_ic, ghf, shfl, ufts, ufvs, qr, qs, qg, qv, qc, qi, qv_new, qc_new, &
       qi_new, state_ta, tend_ta, new_ta) BIND(C, name='oracle_vdiff_temperature')
    INTEGER(c_int), VALUE :: ncol, nlev, solver_type, energy_type, use_scale
    REAL(c_double), VALUE :: scale_flux, dtime
    REAL(c_double), INTENT(IN) :: mair(ncol, nlev), inv_dzh(ncol, nlev+1), kh_ic(ncol, nlev+1), &
         ghf(ncol, nlev, 1), shfl(ncol, 1), ufts(ncol, 1), ufvs(ncol, 1), qr(ncol, nlev, 1), &
         qs(ncol, nlev, 1), qg(ncol, nlev, 1), qv(ncol, nlev, 1), qc(ncol, nlev, 1), qi(ncol, nlev, 1), &
         qv_new(ncol, nlev, 1), qc_new(ncol, nlev, 1), qi_new(ncol, nlev, 1), state_ta(ncol, nlev, 1)
    REAL(c_double), INTENT(INOUT) :: tend_ta(ncol, nlev), new_ta(ncol, nlev, 1)
    REAL(wp) :: inv_mair(ncol, nlev), a(ncol, nlev), b(ncol, nlev), c(ncol, nlev), rhs(ncol, nlev), &
         top_flx(ncol), sfc_flx(ncol, 1), energy(ncol, nlev, 1), new_energy(ncol, nlev, 1), &
         tend_energy(ncol, nlev), rdtime, zfactor
    TYPE(t_vdf_atmo) :: this
    TYPE(t_domain), POINTER :: dp
    INTEGER, TARGET :: et
    REAL(wp), TARGET :: c_p, c_v
    INTEGER :: jc, jk
    CALL setup(ncol, nlev)
    dp => domain
    et = energy_type; c_p = cpd; c_v = cvd
    this%config%energy_type%i0 => et
    this%config%cpd%r0 => c_p
    this%config%cvd%r0 => c_v
    this%domain => domain
    rdtime = 1._wp / dtime                                            ! mo_vdf.f90:1002
    top_flx = 0._wp; tend_energy = 0._wp; rhs = 0._wp                 ! :1006-1008
    IF (use_scale /= 0) THEN                                          ! :1010-1015
      zfactor = scale_flux
    ELSE
      zfactor = 1.0_wp
    END IF
    ! temp_to_energy(state_ta, energy, use_new_moisture_state=.FALSE.)  :1017 (mo_vdf_atmo:627-685)
    IF (energy_type == 1) THEN
      CALL compute_static_energy(dp, cpd, state_ta, ghf, energy)
    ELSE
      CALL compute_internal_energy(dp, ghf, qr, qs, qg, state_ta, qv, qc, qi, energy)
    END IF
    CALL compute_flux_x(this, shfl, ufts, ufvs, sfc_flx)              ! :1020
    DO jk = 1, nlev                                                   ! :1027-1031
      DO jc = 1, ncol
        inv_mair(jc,jk) = 1._wp / mair(jc,jk)
      END DO
    END DO
    CALL prepare_diffusion_matrix_wp(1, ncol, 1, nlev, .FALSE., inv_mair, inv_dzh, kh_ic, zfactor, a, b, c)  ! :1039-1050
    DO jc = 1, ncol                                                   ! :1054-1057
      rhs(jc,nlev) = - sfc_flx(jc,1) * zfactor * inv_mair(jc,nlev)
      rhs(jc,1   ) = + top_flx(jc) * zfactor * inv_mair(jc,1   )
    END DO
    IF (solver_type == 1) THEN                                        ! :1063-1100
      CALL diffuse_vertical_explicit(1, ncol, 1, nlev, a, b, c, rhs, energy(:,:,1), tend_energy)
    ELSE
      CALL diffuse_vertical_implicit(1, ncol, 1, nlev, a, c, b, rhs, rdtime, energy(:,:,1), tend_energy)
    END IF
    DO jk = 1, nlev                                                   ! :1165-1171 (horizontal term :1124-1157 not included)
      DO jc = 1, ncol
        new_energy(jc,jk,1) = energy(jc,jk,1) + tend_energy(jc,jk) * dtime
      END DO
    END DO
    ! energy_to_temp(new_energy, new_state_ta, use_new_moisture_state=.TRUE.)  :1176 (mo_vdf_atmo:687-744)
    IF (energy_type == 1) THEN
      CALL compute_temp_from_static_energy(dp, cpd, new_energy, ghf, new_ta)
    ELSE
      CALL compute_temperature_from_internal_energy(dp, ghf, qr, qs, qg, new_energy, qv_new, qc_new, &
           qi_new, new_ta)
    END IF
    DO jk = 1, nlev                                                   ! :1180-1186
      DO jc = 1, ncol
        tend_ta(jc,jk) = (new_ta(jc,jk,1) - state_ta(jc,jk,1)) * rdtime
      END DO
    END DO
  END SUBROUTINE oracle_vdiff_temperature

  ! COMPOSITE: mo_vdf.f90 Update_energy_tendencies (:1931-2025), loop bodies transcribed
  ! verbatim (the routine takes the full process objects; RULES.md O3).
  SUBROUTINE oracle_energy_tendencies(ncol, nlev, dtime, dissipation_factor, mair, cvair, q_snocpymlt, &
       state_u, new_state_u, state_v, new_state_v, state_ta, heating, dissip_kin_energy, tend_ta, &
       new_state_ta) BIND(C, name='oracle_energy_tendencies')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), VALUE :: dtime, dissipation_factor
    REAL(c_double), INTENT(IN) :: mair(ncol, nlev), cvair(ncol, nlev), q_snocpymlt(ncol), &
         state_u(ncol, nlev), new_state_u(ncol, nlev), state_v(ncol, nlev), new_state_v(ncol, nlev), &
         state_ta(ncol, nlev)
    REAL(c_double), INTENT(INOUT) :: heating(ncol, nlev), dissip_kin_energy(ncol, nlev), &
         tend_ta(ncol, nlev), new_state_ta(ncol, nlev)
    REAL(wp) :: rdtime
    INTEGER :: jc, jk
    rdtime = 1._wp / dtime                                            ! :1992
    heating = 0._wp                                                   ! :1995 CALL init(heating)
    DO jc = 1, ncol                                                   ! :2001-2005
      heating(jc,nlev) = - q_snocpymlt(jc) ! non-zero only for land
    END DO
    DO jk = 1, nlev                                                   ! :2007-2023
      DO jc = 1, ncol
        dissip_kin_energy(jc,jk) = 0.5_wp * mair(jc,jk) * dissipation_factor * rdtime  &
                                      * (   state_u(jc,jk)**2._wp - new_state_u(jc,jk)**2._wp  &
                                          + state_v(jc,jk)**2._wp - new_state_v(jc,jk)**2._wp  &
                                        )
        heating(jc,jk)      = heating(jc,jk) + dissip_kin_energy(jc,jk)
        tend_ta(jc,jk)      = tend_ta(jc,jk) + heating(jc,jk) / cvair(jc,jk)
        new_state_ta(jc,jk) = state_ta(jc,jk) + tend_ta(jc,jk) * dtime
      END DO
    END DO
  END SUBROUTINE oracle_energy_tendencies

  ! PROBE: gfortran MAX / MIN on NaN and signed-zero operands, both operand orders (RULES.md T2).
  SUBROUTINE oracle_minmax(n, a, b, mx, mn) BIND(C, name='oracle_minmax')
    INTEGER(c_int), VALUE :: n
    REAL(c_double), INTENT(IN) :: a(n), b(n)
    REAL(c_double), INTENT(OUT) :: mx(n), mn(n)
    INTEGER :: i
    DO i = 1, n
      mx(i) = MAX(a(i), b(i))
      mn(i) = MIN(a(i), b(i))
    END DO
  END SUBROUTINE oracle_minmax

END MODULE icon_tmx_oracle
