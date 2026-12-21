! BIND(C) entry points for the compiled ICON AES TMX column oracle.
!
! Arrays are explicit-shape column-major buffers owned by the caller, one ICON block
! (nproma = ncol, nblks = 1): full levels (ncol, nlev, 1), half levels (ncol, nlev+1, 1),
! level 1 = model top.  The entries forward to ICON's own routines: the real
! mo_tmx_smagorinsky / mo_tmx_numerics modules and the verbatim extracts of
! mo_vdf_atmo / mo_nh_vert_interp_les (extract.py). The composite entries sequence
! the compiled routines using source-cited glue (RULES.md O3 and O4). Stage 2
! uses the supplied horizontal and surface fields and a fixture reconstruction.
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


  SUBROUTINE oracle_vert_wind(ncol, nlev, dtime, rho_ic, inv_dzh, inv_dzf, km_c, div_c, pwp1, &
       horizontal_tend, tend, new_state) BIND(C, name='oracle_vert_wind')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), VALUE :: dtime
    REAL(c_double), INTENT(IN) :: rho_ic(ncol,nlev+1,1), inv_dzh(ncol,nlev+1,1), inv_dzf(ncol,nlev,1), &
         km_c(ncol,nlev,1), div_c(ncol,nlev,1), horizontal_tend(ncol,nlev+1,1)
        REAL(c_double), INTENT(IN), TARGET :: pwp1(ncol,nlev+1,1)
    REAL(wp), POINTER :: state(:,:,:)
    REAL(c_double), INTENT(OUT) :: tend(ncol,nlev+1,1), new_state(ncol,nlev+1,1)
    REAL(wp) :: inv_rho_ic(ncol,nlev+1,1), inv_mair_ic(ncol,nlev+1,1), rhs(ncol,nlev+1,1), &
         a(ncol,nlev+1,1), b(ncol,nlev+1,1), c(ncol,nlev+1,1), rdtime
        INTEGER :: jc, jk, jb, i_startidx_c(1), i_endidx_c(1)
    ! @icon mo_vdf.f90:1618-1618
    REAL(wp),         PARAMETER :: z_1by3  = 1._wp/3._wp
    ! @end
    jb = 1; i_startidx_c = 1; i_endidx_c = ncol
    state => pwp1
    ! @icon mo_vdf.f90:1690-1690
    rdtime = 1._wp / dtime
    ! @end
    ! @icon mo_vdf.f90:1693-1695
    tend = 0._wp
    new_state = 0._wp
    rhs = 0._wp
    ! @end
    ! @icon mo_vdf.f90:1708-1717
    DO jk = 2, nlev
      DO jc = i_startidx_c(jb), i_endidx_c(jb)
        inv_rho_ic(jc,jk,jb) = 1._wp / rho_ic(jc,jk,jb)
        inv_mair_ic(jc,jk,jb) = inv_rho_ic(jc,jk,jb) * inv_dzh(jc,jk,jb)
        rhs(jc,jk,jb) = 2._wp * inv_mair_ic(jc,jk,jb)                       &
            * (   km_c(jc,jk,jb)   * z_1by3 * div_c(jc,jk,jb)   &
            - km_c(jc,jk-1,jb) * z_1by3 * div_c(jc,jk-1,jb) &
            )
      END DO
    END DO
    ! @end
    ! @icon mo_vdf.f90:1722-1733
    CALL prepare_diffusion_matrix_wp( &
        & ics=i_startidx_c(jb), ice=i_endidx_c(jb), &
        & minlvl=2, maxlvl=nlev,                    &
        & lhalflvl=.TRUE.,                          &
        & inv_mair=inv_mair_ic(:,:,jb),             &
        & inv_dz=inv_dzf(:,:,jb),                   &
        & zk=km_c(:,:,jb),                          &
        & zprefac=2._wp,                            &
        & a=a(:,:,jb),                              &
        & b=b(:,:,jb),                              &
        & c=c(:,:,jb)                               &
        & )
    ! @end
    ! @icon mo_vdf.f90:1736-1740
    DO jc = i_startidx_c(jb), i_endidx_c(jb)
      b(jc,2,jb)    = b(jc,2,jb)    + 2._wp * km_c(jc,1,jb)    * inv_dzf(jc,1,jb)    * inv_mair_ic(jc,2,jb)
      b(jc,nlev,jb) = b(jc,nlev,jb) + 2._wp * km_c(jc,nlev,jb) * inv_dzf(jc,nlev,jb) * inv_mair_ic(jc,nlev,jb)
    END DO
    ! @end
    ! @icon mo_vdf.f90:1753-1764
    CALL diffuse_vertical_implicit( &
        & ics=i_startidx_c(jb),       &
        & ice=i_endidx_c(jb),         &
        & minlvl=2, maxlvl=nlev,      &
        & a=a(:,:,jb),                &
        & c=c(:,:,jb),                &
        & bb=b(:,:,jb),               &
        & rhs=rhs(:,:,jb),            &
        & rdtime=rdtime,              &
        & var=pwp1(:,:,jb),           &
        & tend=tend(:,:,jb)           &
        & )
    ! @end
    ! @icon mo_vdf.f90:1881-1891
    DO jk = 2, nlev
      DO jc = i_startidx_c(jb), i_endidx_c(jb)
        tend(jc,jk,jb) = tend(jc,jk,jb)                                                                  &
            + inv_rho_ic(jc,jk,jb)                                                          &
            * horizontal_tend(jc,jk,jb)
      END DO
    END DO
    ! @end
    ! @icon mo_vdf.f90:1898-1902
    DO jk = 2, nlev
      DO jc = i_startidx_c(jb), i_endidx_c(jb)
        new_state(jc,jk,jb) = state(jc,jk,jb) + tend(jc,jk,jb) * dtime
      END DO
    END DO
    ! @end
  END SUBROUTINE oracle_vert_wind

  SUBROUTINE oracle_hor_wind(ncol, nlev, solver_type, dtime, rho_e, inv_ddqz_z_full_e, inv_ddqz_z_half_e, &
       km_ie, w_difference, inv_dual_edge_length, surface_stress, horizontal_tend, vn, &
       tot_tend, new_vn) BIND(C, name='oracle_hor_wind')
    INTEGER(c_int), VALUE :: ncol, nlev, solver_type
    REAL(c_double), VALUE :: dtime
    REAL(c_double), INTENT(IN) :: rho_e(ncol,nlev,1), inv_ddqz_z_full_e(ncol,nlev,1), &
         inv_ddqz_z_half_e(ncol,nlev+1,1), km_ie(ncol,nlev+1,1), w_difference(ncol,nlev+1,1), &
         inv_dual_edge_length(ncol,1), surface_stress(ncol,1), horizontal_tend(ncol,nlev,1), vn(ncol,nlev,1)
        REAL(c_double), INTENT(OUT) :: tot_tend(ncol,nlev,1), new_vn(ncol,nlev,1)
    REAL(wp) :: inv_rhoe(ncol,nlev,1), inv_maire(ncol,nlev,1), zrhs(ncol,nlev,1), &
         za(ncol,nlev,1), zb(ncol,nlev,1), zc(ncol,nlev,1), rdtime, dwdn
        INTEGER :: jb, je, jk, i_startidx, i_endidx
    jb = 1; i_startidx = 1; i_endidx = ncol
    inv_rhoe = rho_e    ! input replaces the cells2edges_scalar call (mo_vdf.f90:1324-1325)
    tot_tend = horizontal_tend    ! input replaces the horizontal operator (mo_vdf.f90:1421-1424)
    ! @icon mo_vdf.f90:1311-1311
    rdtime = 1._wp / dtime
    ! @end
    ! @icon mo_vdf.f90:1338-1342
    DO jk = 1, nlev
      DO je = i_startidx, i_endidx
        inv_rhoe(je,jk,jb) = 1._wp / inv_rhoe(je,jk,jb)
      END DO
    END DO
    ! @end
    ! @icon mo_vdf.f90:1435-1435
    zrhs = 0._wp
    ! @end
    ! @icon mo_vdf.f90:1449-1458
    DO jk = 2, nlev-1
      DO je = i_startidx, i_endidx
        inv_maire(je,jk,jb) = inv_ddqz_z_full_e(je,jk,jb) * inv_rhoe(je,jk,jb)
        zrhs(je,jk,jb) = (  km_ie(je,jk,jb) * inv_dual_edge_length(je,jb)                                    &
            * w_difference(je,jk,jb)    &
            - km_ie(je,jk+1,jb) * inv_dual_edge_length(je,jb)                                  &
            * w_difference(je,jk+1,jb)&
            ) * inv_maire(je,jk,jb)
      END DO
    END DO
    ! @end
    ! @icon mo_vdf.f90:1462-1467
    DO je = i_startidx, i_endidx
      inv_maire(je,1,jb) = inv_rhoe(je,1,jb) * inv_ddqz_z_full_e(je,1,jb)
      zrhs(je,1,jb) = ( - km_ie(je,2,jb) * inv_dual_edge_length(je,jb)                              &
          * w_difference(je,2,jb) &
          ) * inv_maire(je,1,jb)
    END DO
    ! @end
    ! @icon mo_vdf.f90:1472-1478
    DO je = i_startidx, i_endidx
      inv_maire(je,nlev,jb) = inv_rhoe(je,nlev,jb) * inv_ddqz_z_full_e(je,nlev,jb)
      dwdn = km_ie(je,nlev,jb) * inv_dual_edge_length(je,jb)                                   &
          * w_difference(je,nlev,jb) &
          * inv_maire(je,nlev,jb)
    ! @end
    ! @icon mo_vdf.f90:1492-1493
    zrhs(je,nlev,jb) = dwdn - surface_stress(je,jb) * inv_maire(je,nlev,jb)
    END DO
    ! @end
    ! @icon mo_vdf.f90:1502-1512
    CALL prepare_diffusion_matrix_wp(                      &
        & ics=i_startidx, ice=i_endidx,                   &
        & minlvl=1, maxlvl=nlev,                          &
        & lhalflvl=.FALSE.,                               &
        & inv_mair=inv_maire(:,:,jb),                     &
        & inv_dz=inv_ddqz_z_half_e(:,:,jb),  &
        & zk=km_ie(:,:,jb),                               &
        & a=za(:,:,jb),                                   &
        & b=zb(:,:,jb),                                   &
        & c=zc(:,:,jb)                                    &
        & )
    ! @end
    ! @icon mo_vdf.f90:1517-1517
    IF ( SOLVER_TYPE == 1 ) THEN
    ! @end
    ! @icon mo_vdf.f90:1525-1535
    CALL diffuse_vertical_explicit( &
        & ics=i_startidx,             &
        & ice=i_endidx,               &
        & minlvl=1, maxlvl=nlev,      &
        & a=za(:,:,jb),               &
        & b=zb(:,:,jb),               &
        & c=zc(:,:,jb),               &
        & rhs=zrhs(:,:,jb),           &
        & var=vn(:,:,jb),             &
        & tend=tot_tend(:,:,jb)       &
        & )
    ! @end
    ! @icon mo_vdf.f90:1540-1540
    ELSE
    ! @end
    ! @icon mo_vdf.f90:1548-1559
    CALL diffuse_vertical_implicit( &
        & ics=i_startidx,             &
        & ice=i_endidx,               &
        & minlvl=1, maxlvl=nlev,      &
        & a=za(:,:,jb),               &
        & c=zc(:,:,jb),               &
        & bb=zb(:,:,jb),              &
        & rhs=zrhs(:,:,jb),           &
        & rdtime=rdtime,              &
        & var=vn(:,:,jb),             &
        & tend=tot_tend(:,:,jb)       &
        & )
    ! @end
    ! @icon mo_vdf.f90:1564-1564
    END IF
    ! @end
    ! Edge Euler state uses the same update as the reconstructed wind (mo_vdf.f90:1575).
    ! @icon mo_vdf.f90:1575-1575
    new_vn = vn + tot_tend * dtime
    ! @end
  END SUBROUTINE oracle_hor_wind

  SUBROUTINE oracle_shear(ncol, nlev, gradient, shear, div_of_stress) BIND(C, name='oracle_shear')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), INTENT(IN), TARGET :: gradient(ncol,nlev,1,3,3)
    REAL(c_double), INTENT(OUT) :: shear(ncol,nlev,1), div_of_stress(ncol,nlev,1)
    TYPE :: t_component
      REAL(wp), POINTER :: ptr(:,:,:)
    END TYPE t_component
    TYPE(t_component) :: vel_grad_e(3,3)
    REAL(wp) :: D_12, D_13, D_23
    INTEGER :: i, j, jb, jk, je, i_startidx, i_endidx
    jb = 1; i_startidx = 1; i_endidx = ncol
    DO j = 1, 3
      DO i = 1, 3
        vel_grad_e(i,j)%ptr => gradient(:,:,:,i,j)
      END DO
    END DO
    ! @icon mo_vdf_atmo.f90:1451-1452
    DO jk = 1, nlev
      DO je = i_startidx, i_endidx
    ! @end
    ! @icon mo_vdf_atmo.f90:1459-1475
    D_12       = vel_grad_e(1,2)%ptr(je,jk,jb) + vel_grad_e(2,1)%ptr(je,jk,jb)
    D_13       = vel_grad_e(1,3)%ptr(je,jk,jb) + vel_grad_e(3,1)%ptr(je,jk,jb)
    D_23       = vel_grad_e(2,3)%ptr(je,jk,jb) + vel_grad_e(3,2)%ptr(je,jk,jb)
    shear(je,jk,jb) = 4._wp * (  vel_grad_e(1,1)%ptr(je,jk,jb)**2._wp  &
        + vel_grad_e(2,2)%ptr(je,jk,jb)**2._wp  &
        + vel_grad_e(3,3)%ptr(je,jk,jb)**2._wp) &
        + 2._wp * ( D_12**2._wp + D_13**2._wp + D_23**2._wp)
    div_of_stress(je,jk,jb) =   vel_grad_e(1,1)%ptr(je,jk,jb) &
        + vel_grad_e(2,2)%ptr(je,jk,jb) &
        + vel_grad_e(3,3)%ptr(je,jk,jb)
    ENDDO
    ENDDO
    ! @end
  END SUBROUTINE oracle_shear

  SUBROUTINE oracle_viscosity_diagnostics(ncol, nlev, use_const, km_const, rturb_prandtl, km_ic, kh_ic, &
       km_sfc, kh_sfc, km, kh) BIND(C, name='oracle_viscosity_diagnostics')
    INTEGER(c_int), VALUE :: ncol, nlev, use_const
    REAL(c_double), VALUE :: km_const, rturb_prandtl
    REAL(c_double), INTENT(IN) :: km_ic(ncol,nlev+1,1), kh_ic(ncol,nlev+1,1), km_sfc(ncol,1), kh_sfc(ncol,1)
    REAL(c_double), INTENT(OUT) :: km(ncol,nlev,1), kh(ncol,nlev,1)
    INTEGER :: jc, jk, jb, nlevm1
    LOGICAL :: use_km_const
    CALL setup(ncol, nlev)
    jb = 1; use_km_const = use_const /= 0
    ! @icon mo_vdf.f90:498-498
    nlevm1 = nlev - 1
    ! @end
    ! @icon mo_vdf.f90:540-562
    DO jk = 1, nlevm1
      DO jc = domain%i_startidx_c(jb), domain%i_endidx_c(jb)
        km(jc,jk,jb) = km_ic(jc,jk+1,jb)
        kh(jc,jk,jb) = kh_ic(jc,jk+1,jb)
      END DO
    END DO
    IF (use_km_const) THEN
      DO jc = domain%i_startidx_c(jb), domain%i_endidx_c(jb)
        km(jc,nlev,jb) = km_const
        kh(jc,nlev,jb) = km_const * rturb_prandtl
      END DO
    ELSE
      DO jc = domain%i_startidx_c(jb), domain%i_endidx_c(jb)
        km(jc,nlev,jb) = km_sfc(jc,jb)
        kh(jc,nlev,jb) = kh_sfc(jc,jb)
      END DO
    END IF
    ! @end
  END SUBROUTINE oracle_viscosity_diagnostics

  SUBROUTINE oracle_column_energy_diagnostics(ncol, nlev, dtime, rho, dz, ghf, pxrm1, pxsm1, pxgm1, &
       state_ta, state_qv, state_qc, state_qi, new_state_ta, new_state_qv, new_state_qc, new_state_qi, &
       dissip_ke, ctgzvi, dissip_ke_vi, int_energy_vi_tend) BIND(C, name='oracle_column_energy_diagnostics')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), VALUE :: dtime
    REAL(c_double), INTENT(IN) :: rho(ncol,nlev,1), dz(ncol,nlev,1), ghf(ncol,nlev,1), &
         pxrm1(ncol,nlev,1), pxsm1(ncol,nlev,1), pxgm1(ncol,nlev,1), &
         state_ta(ncol,nlev,1), state_qv(ncol,nlev,1), state_qc(ncol,nlev,1), state_qi(ncol,nlev,1), &
         new_state_ta(ncol,nlev,1), new_state_qv(ncol,nlev,1), new_state_qc(ncol,nlev,1), new_state_qi(ncol,nlev,1), &
         dissip_ke(ncol,nlev,1)
        REAL(c_double), INTENT(OUT) :: ctgzvi(ncol,1), dissip_ke_vi(ncol,1), int_energy_vi_tend(ncol,1)
    REAL(wp) :: ctgz(ncol,nlev,1), int_energy_vi(ncol,1), int_energy_vi_old(ncol,1)
    TYPE(t_domain), POINTER :: dp
    INTEGER :: jb, jc, jk
    CALL setup(ncol, nlev)
    dp => domain; jb = 1
    ! @icon mo_vdf_atmo.f90:562-582
    CALL compute_static_energy( &
        & dp, &
        & cpd, new_state_ta(:,:,:), ghf(:,:,:), &
        & ctgz(:,:,:) &
        & )
    CALL compute_internal_energy_vi( &
        & dp, &
        & rho(:,:,:), dz(:,:,:), pxrm1(:,:,:), pxsm1(:,:,:), pxgm1(:,:,:), &
        & state_ta(:,:,:), state_qv(:,:,:), state_qc(:,:,:), state_qi(:,:,:), &
        & int_energy_vi_old(:,:) &
        & )
    CALL compute_internal_energy_vi( &
        & dp, &
        & rho(:,:,:), dz(:,:,:), pxrm1(:,:,:), pxsm1(:,:,:), pxgm1(:,:,:), &
        & new_state_ta(:,:,:), new_state_qv(:,:,:), new_state_qc(:,:,:), new_state_qi(:,:,:), &
        & int_energy_vi(:,:) &
        & )
    ! @end
    ! @icon mo_vdf_atmo.f90:585-587
    ctgzvi = 0._wp
    dissip_ke_vi = 0._wp
    int_energy_vi_tend = 0._wp
    ! @end
    ! @icon mo_vdf_atmo.f90:594-607
    DO jk = 1,domain%nlev
      DO jc = domain%i_startidx_c(jb),domain%i_endidx_c(jb)
        ctgzvi(jc,jb) = ctgzvi(jc,jb) + ctgz(jc,jk,jb) * rho(jc,jk,jb) * dz(jc,jk,jb)
        dissip_ke_vi(jc,jb) = dissip_ke_vi(jc,jb) + dissip_ke(jc,jk,jb)
        int_energy_vi_tend(jc,jb) = (int_energy_vi(jc,jb) - int_energy_vi_old(jc,jb)) / dtime
      END DO
    END DO
    ! @end
  END SUBROUTINE oracle_column_energy_diagnostics


  SUBROUTINE oracle_column_diagnostics(ncol, nlev, use_const, km_const, rturb_prandtl, use_louis_in, &
       use_land_in, use_ice_in, louis_constant_b, km_min, zf, zh, ptm1, vt, pres, rho, &
       wgtfac_c, wgtfacq_c, wgtfacq1_c, inv_dzh, shear, mix_len_sq, louis_factor, fract_land, fract_ice, &
       ghf, ctgz, theta, rho_ic, bruvais, mech_prod, km_ic, kh_ic, km_c) BIND(C, name='oracle_column_diagnostics')
    INTEGER(c_int), VALUE :: ncol, nlev, use_const, use_louis_in, use_land_in, use_ice_in
    REAL(c_double), VALUE :: km_const, rturb_prandtl, louis_constant_b, km_min
    REAL(c_double), INTENT(IN) :: zf(ncol,nlev,1), zh(ncol,nlev+1,1), ptm1(ncol,nlev,1), rho(ncol,nlev,1), &
         wgtfac_c(ncol,nlev+1,1), wgtfacq_c(ncol,3,1), wgtfacq1_c(ncol,3,1), inv_dzh(ncol,nlev+1,1), &
         shear(ncol,nlev,1), mix_len_sq(ncol,nlev+1,1), louis_factor(ncol,1), fract_land(ncol,1), fract_ice(ncol,1)
        REAL(c_double), INTENT(IN), TARGET :: vt(ncol,nlev,1), pres(ncol,nlev,1)
    REAL(c_double), INTENT(OUT), TARGET :: ghf(ncol,nlev,1), ctgz(ncol,nlev,1), theta(ncol,nlev,1), &
         rho_ic(ncol,nlev+1,1), bruvais(ncol,nlev+1,1), mech_prod(ncol,nlev+1,1), km_ic(ncol,nlev+1,1), &
         kh_ic(ncol,nlev+1,1), km_c(ncol,nlev,1)
        TYPE(t_domain), POINTER :: dp
    TYPE(t_patch), POINTER :: pp
    TYPE(t_nh_metrics) :: p_nh_metrics
    REAL(wp), POINTER :: ptvm1(:,:,:), papm1(:,:,:), theta_v(:,:,:), kip(:,:,:), khp(:,:,:), kcp(:,:,:), shear_ic(:,:,:)
    LOGICAL :: use_km_const, use_louis, use_louis_land, use_louis_ice
    INTEGER :: jb, jk, jc, i_startidx, i_endidx, rl_start, rl_end, min_rlcell_int, grf_bdywidth_c
    CALL setup(ncol, nlev)
    dp => domain; pp => patch
    ptvm1 => vt; papm1 => pres; theta_v => theta
    kip => km_ic; khp => kh_ic; kcp => km_c; shear_ic => mech_prod
    use_km_const = use_const /= 0
    use_louis = use_louis_in /= 0; use_louis_land = use_land_in /= 0; use_louis_ice = use_ice_in /= 0
    p_nh_metrics%wgtfac_c = wgtfac_c; p_nh_metrics%wgtfacq_c = wgtfacq_c; p_nh_metrics%wgtfacq1_c = wgtfacq1_c
    p_nh_metrics%inv_ddqz_z_half = inv_dzh
    jb = 1; i_startidx = 1; i_endidx = ncol
    rl_start = 1; rl_end = 1; min_rlcell_int = 3; grf_bdywidth_c = 1
    bruvais = 0._wp
    mech_prod = 0._wp
    ! @icon mo_vdf_atmo.f90:341-359
    CALL compute_geopotential_height_above_ground(dp, zf, zh, ghf)
    CALL compute_static_energy(dp, cpd, ptm1, ghf, ctgz)
    CALL get_virtual_potential_temperature(pp, ptvm1, papm1, theta_v, &
                                           rl_start, rl_end)
        CALL vert_intp_full2half_cell_3d(pp, p_nh_metrics, rho, rho_ic, &
                                     2, min_rlcell_int-2, lacc=.TRUE.)
        CALL brunt_vaisala_freq(pp, p_nh_metrics, domain%nproma, theta_v, bruvais, &
                            opt_rlstart=3, lacc=.TRUE.)
    ! @end
    ! mo_vdf_atmo.f90:429-430 calls this loop. Shear supplied after horizontal averaging.
    ! @icon mo_vdf_atmo.f90:1624-1644
    DO jk = 2, nlev
      DO jc = i_startidx, i_endidx
        shear_ic(jc,jk,jb) = &
                p_nh_metrics%wgtfac_c(jc,jk,jb) &
                * shear(jc,jk,jb) &
              + ( 1._wp - p_nh_metrics%wgtfac_c(jc,jk,jb) ) &
                * shear(jc,jk-1,jb)
      END DO
    END DO
    ! @end
    ! @icon mo_vdf_atmo.f90:439-442
    km_c = 0._wp
    kh_ic = 0._wp
    km_ic = 0._wp
    ! @end
    ! @icon mo_vdf_atmo.f90:445-454
    IF (.NOT. use_km_const) THEN
      CALL Smagorinsky_model(domain, mech_prod, bruvais, rho_ic, &
                             mix_len_sq, rturb_prandtl, use_louis, use_louis_land, use_louis_ice, &
                             louis_constant_b, louis_factor, fract_land, fract_ice, &
                             kip, khp)
    ELSE
      CALL Assign_constant_eddy_viscosity(domain, rho_ic, km_const, &
                                          rturb_prandtl, &
                                          km_ic, kh_ic)
    END IF
    ! @end
    ! @icon mo_vdf_atmo.f90:462-463
    CALL interpolate_eddy_viscosity2cell(kip, km_min, pp, grf_bdywidth_c, &
                                         min_rlcell_int-1, kcp)
    ! @end
  END SUBROUTINE oracle_column_diagnostics

  SUBROUTINE oracle_column_step(ncol, nlev, solver_type, energy_type, use_scale, with_co2, scale_flux, &
       dtime, dissipation_factor, mair, cvair, inv_dzh, inv_dzf, kh_ic, km_c, ghf, evapotrans, &
       co2flx, shfl, ufts, ufvs, q_snocpymlt, qr, qs, qg, tracer, state_ta, rho_ic, div_c, w, &
       rho_e, inv_dzf_e, inv_dzh_e, km_ie, w_difference, inv_dual_edge_length, flux_dn_e, edge_tend, &
       vn, state_u, state_v, v_reconstruction, horizontal_tend, trac_tend, new_tracer, tend_ta, &
       new_state_ta, vn_tend, new_vn, w_tend, new_w, tend_u, new_state_u, tend_v, new_state_v, &
       heating, dissip_ke) BIND(C, name='oracle_column_step')
    INTEGER(c_int), VALUE :: ncol, nlev, solver_type, energy_type, use_scale, with_co2
    REAL(c_double), VALUE :: scale_flux, dtime, dissipation_factor
    REAL(c_double), INTENT(IN) :: mair(ncol,nlev), cvair(ncol,nlev), inv_dzh(ncol,nlev+1), inv_dzf(ncol,nlev), &
         kh_ic(ncol,nlev+1), km_c(ncol,nlev), ghf(ncol,nlev), evapotrans(ncol), co2flx(ncol), shfl(ncol), &
         ufts(ncol), ufvs(ncol), q_snocpymlt(ncol), qr(ncol,nlev), qs(ncol,nlev), qg(ncol,nlev), &
         tracer(ncol,nlev,4), state_ta(ncol,nlev), rho_ic(ncol,nlev+1), div_c(ncol,nlev), w(ncol,nlev+1), &
         rho_e(ncol,nlev), inv_dzf_e(ncol,nlev), inv_dzh_e(ncol,nlev+1), km_ie(ncol,nlev+1), &
         w_difference(ncol,nlev+1), inv_dual_edge_length(ncol), flux_dn_e(ncol), edge_tend(ncol,nlev), &
         vn(ncol,nlev), state_u(ncol,nlev), state_v(ncol,nlev), v_reconstruction(ncol,nlev), horizontal_tend(ncol,nlev+1)
        REAL(c_double), INTENT(OUT) :: trac_tend(ncol,nlev,4), new_tracer(ncol,nlev,4), tend_ta(ncol,nlev), &
         new_state_ta(ncol,nlev), vn_tend(ncol,nlev), new_vn(ncol,nlev), w_tend(ncol,nlev+1), new_w(ncol,nlev+1), &
         tend_u(ncol,nlev), new_state_u(ncol,nlev), tend_v(ncol,nlev), new_state_v(ncol,nlev), &
         heating(ncol,nlev), dissip_ke(ncol,nlev)
        REAL(wp) :: sfc_flx(ncol)
    INTEGER :: itrac, no_of_tracers, jc, jk, jb, i_startidx_c(1), i_endidx_c(1)
    jb = 1; i_startidx_c = 1; i_endidx_c = ncol
    trac_tend = 0._wp; new_tracer = 0._wp
    ! mo_vdf.f90:240-242 calls the tracer sequence below.
    ! @icon mo_vdf.f90:707-733
    no_of_tracers = 3
    IF (with_co2 /= 0) no_of_tracers = 4
    DO itrac = 1, no_of_tracers
      SELECT CASE(itrac)
      CASE (1)
        sfc_flx = evapotrans
      CASE (2)
        sfc_flx = 0._wp
      CASE (3)
        sfc_flx = 0._wp
      CASE (4)
        sfc_flx = co2flx
      END SELECT
    ! @end
      ! The existing O3 tracer entry implements mo_vdf.f90:736-795,880-888.
      CALL oracle_vdiff_tracer(ncol, nlev, solver_type, MERGE(1, 0, itrac == 4), dtime, mair, inv_dzh, kh_ic, &
                               sfc_flx, tracer(:,:,itrac), trac_tend(:,:,itrac), new_tracer(:,:,itrac))
    END DO ! mo_vdf.f90:895
    ! @icon mo_vdf.f90:251-253
    CALL oracle_vdiff_temperature(ncol, nlev, solver_type, energy_type, use_scale, scale_flux, dtime, &
         mair, inv_dzh, kh_ic, ghf, shfl, ufts, ufvs, qr, qs, qg, tracer(:,:,1), tracer(:,:,2), tracer(:,:,3), &
         new_tracer(:,:,1), new_tracer(:,:,2), new_tracer(:,:,3), state_ta, tend_ta, new_state_ta)
    ! @end
    ! @icon mo_vdf.f90:258-260
    CALL oracle_hor_wind(ncol, nlev, solver_type, dtime, rho_e, inv_dzf_e, inv_dzh_e, km_ie, w_difference, &
                         inv_dual_edge_length, flux_dn_e, edge_tend, vn, vn_tend, new_vn)
    ! @end
    ! The fixture's reconstruction takes the edge tendency as u and supplies v.
    tend_u = vn_tend; tend_v = v_reconstruction
    ! @icon mo_vdf.f90:1573-1578
    DO jk = 1, nlev
      DO jc = i_startidx_c(jb), i_endidx_c(jb)
        new_state_u(jc,jk) = state_u(jc,jk) + tend_u(jc,jk) * dtime
        new_state_v(jc,jk) = state_v(jc,jk) + tend_v(jc,jk) * dtime
      END DO
    END DO
    ! @end
    ! @icon mo_vdf.f90:265-266
    CALL oracle_vert_wind(ncol, nlev, dtime, rho_ic, inv_dzh, inv_dzf, km_c, div_c, w, horizontal_tend, w_tend, new_w)
    ! @end
    ! @icon mo_vdf.f90:271-272
    CALL oracle_energy_tendencies(ncol, nlev, dtime, dissipation_factor, mair, cvair, q_snocpymlt, &
         state_u, new_state_u, state_v, new_state_v, state_ta, heating, dissip_ke, tend_ta, new_state_ta)
    ! @end
  END SUBROUTINE oracle_column_step

END MODULE icon_tmx_oracle
