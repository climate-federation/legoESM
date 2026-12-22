! BIND(C) entries for the ICON 7de853356c warm rain and diagnostic nucleation alternatives.
MODULE oracle_sb2m_rem_a
  USE ISO_C_BINDING
  USE mo_kind, ONLY: wp
  USE mo_2mom_mcrph_driver, ONLY: two_moment_mcrph, two_moment_mcrph_init
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_atm_phy_nwp_config, ONLY: atm_phy_nwp_config
  USE mo_2mom_mcrph_main, ONLY: init_2mom_scheme, cloud_coeffs, rain_coeffs, ice_coeffs, &
       snow_coeffs, graupel_coeffs, hail_coeffs, rain_gfak
  USE mo_2mom_mcrph_types, ONLY: particle, particle_coeffs, atmosphere, dep_imm_coeffs
  USE mo_2mom_mcrph_setup, ONLY: cfg_params, particle_meanmass
  USE mo_2mom_mcrph_processes, ONLY: auto_typ, nuc_c_typ, nuc_i_typ, &
       autoconversionKB, accretionKB, autoconversionKK, accretionKK, autoconversionAS, accretionAS, &
       autoconversionSB, accretionSB, rain_selfcollectionSB, ccn_activation_hdcp2, ice_nucleation_het_hdcp2, &
       init_onishi, eddy_dissipation_rate, kturb_onishi_au, kturb_onishi_ac, &
       sedi_icon_rain, sedi_icon_sphere, sedi_icon_core, sedi_icon_box_core, sedi_vel_rain, rain_evaporation
  USE mo_2mom_mcrph_processes, ONLY: sedi_vel_lwf, sedi_icon_sphere_lwf, sedi_icon_core_lwf, &
       sedi_icon_box_core_lwf, prepare_melting_lwf, particle_melting_lwf
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_types, ONLY: aerosol_ccn
  USE mo_2mom_mcrph_setup, ONLY: set_ccn_cloud_type
  USE mo_2mom_mcrph_processes, ONLY: ccn_activation_sk_4d
  IMPLICIT NONE
  PRIVATE
  INCLUDE 'hdcp2_nuc_coeffs.inc'
CONTAINS

  SUBROUTINE select_options(iwarm, iccn, inuc, iturb, imu, tlen)
    INTEGER(C_INT), INTENT(IN) :: iwarm, iccn, inuc, iturb, imu
    REAL(wp), INTENT(IN) :: tlen
    cfg_params%iwarmrain = iwarm
    cfg_params%lturb_enhc = iturb /= 0
    cfg_params%luse_mu_Dm_rain = imu /= 0
    cfg_params%turb_len = tlen
    ! Normally decoded once from cloud_type in init_2mom_scheme_once.
    cfg_params%i2mom_solver = 1
    auto_typ = cfg_params%iwarmrain
    nuc_c_typ = iccn
    nuc_i_typ = inuc
  END SUBROUTINE select_options

  SUBROUTINE oracle_rem_a_proc(id, ncol, nlev, dt, iccn, inuc, iturb, imu, tlen, &
       rhocld, rhocorr, pres, tk, w, tke, qv, qc, qnc, qr, qnr, qi, qni, ninact, nuc_na) BIND(C)
    INTEGER(C_INT), VALUE :: id, ncol, nlev, iccn, inuc, iturb, imu
    REAL(C_DOUBLE), VALUE :: dt, tlen
    REAL(C_DOUBLE), TARGET, INTENT(IN) :: rhocld(ncol,nlev), rhocorr(ncol,nlev), &
         pres(ncol,nlev), tk(ncol,nlev), w(ncol,nlev+1), tke(ncol,nlev+1)
    REAL(C_DOUBLE), TARGET, INTENT(INOUT) :: qv(ncol,nlev), qc(ncol,nlev), qnc(ncol,nlev), &
         qr(ncol,nlev), qnr(ncol,nlev), qi(ncol,nlev), qni(ncol,nlev), ninact(ncol,nlev)
    REAL(C_DOUBLE), INTENT(OUT) :: nuc_na(ncol,nlev)
    TYPE(particle) :: cl, ra, ic, sn, gr, ha
    TYPE(atmosphere) :: atmo
    INTEGER :: ik(4)
    LOGICAL :: ndiag_mask(ncol,nlev)
    CALL select_options(3, iccn, inuc, iturb, imu, tlen)
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    cl%q => qc; cl%n => qnc; cl%rho_v => rhocld
    ra%q => qr; ra%n => qnr; ra%rho_v => rhocorr
    ic%q => qi; ic%n => qni
    atmo%p => pres; atmo%t => tk; atmo%w => w; atmo%qv => qv; atmo%tke => tke
    ik = [1, ncol, 1, nlev]
    nuc_na = 0.0_wp
    SELECT CASE (id)
    CASE (1); CALL autoconversionKB(ik, dt, cl, ra)
    CASE (2); CALL accretionKB(ik, dt, cl, ra)
    CASE (3); CALL autoconversionKK(ik, dt, cl, ra)
    CASE (4); CALL accretionKK(ik, dt, cl, ra)
    CASE (5); CALL autoconversionAS(ik, dt, atmo, cloud_coeffs, cl, ra)
    CASE (6); CALL accretionAS(ik, dt, atmo, cl, ra)
    CASE (7); CALL autoconversionSB(ik, dt, atmo, cloud_coeffs, cl, ra)
    CASE (8); CALL accretionSB(ik, dt, atmo, cl, ra)
    CASE (9); CALL ccn_activation_hdcp2(ik, atmo, cl)
    CASE (10)
      CALL ice_nucleation_het_hdcp2(ik, atmo, ic, cl, .FALSE., hdcp2_nuc_coeffs(inuc), ninact, ndiag_mask, nuc_na)
      IF (ANY(ndiag_mask)) ERROR STOP 'unexpected prognostic HDCP2 IN mask'
    CASE (11); CALL rain_selfcollectionSB(ik, dt, atmo, ra)
    CASE (12); CALL rain_evaporation(ik, dt, rain_coeffs, rain_gfak, atmo, cl, ra)
    CASE DEFAULT; ERROR STOP 'invalid rem-a process id'
    END SELECT
  END SUBROUTINE oracle_rem_a_proc

  SUBROUTINE oracle_rem_a_ccn_sk(ncol, nlev, ccn_type, rho, hhl, w, qv, qc, qnc) BIND(C)
    INTEGER(C_INT), VALUE :: ncol, nlev, ccn_type
    REAL(C_DOUBLE), TARGET, INTENT(IN) :: rho(ncol,nlev), hhl(ncol,nlev+1), w(ncol,nlev+1)
    REAL(C_DOUBLE), TARGET, INTENT(INOUT) :: qv(ncol,nlev), qc(ncol,nlev), qnc(ncol,nlev)
    TYPE(t_cfg_2mom) :: config
    TYPE(aerosol_ccn) :: coeffs
    TYPE(particle) :: cl, ra, ic, sn, gr, ha
    TYPE(atmosphere) :: atmo
    INTEGER :: selected, cloud_type

    config%ccn_type = ccn_type
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    CALL set_ccn_cloud_type(selected, cloud_type, coeffs, zcfg_2mom=config)
    IF (selected /= ccn_type) ERROR STOP 'wrong diagnostic CCN type'
    atmo%rho => rho; atmo%zh => hhl; atmo%w => w; atmo%qv => qv
    cl%q => qc; cl%n => qnc
    CALL ccn_activation_sk_4d([1, ncol, 1, nlev], coeffs, atmo, cl)
  END SUBROUTINE oracle_rem_a_ccn_sk

  SUBROUTINE oracle_rem_a_rain_velocity(ncol, nlev, imu, has_cloud, q, n, qc, rhocorr, vn, vq) BIND(C)
    INTEGER(C_INT), VALUE :: ncol, nlev, imu, has_cloud
    REAL(C_DOUBLE), INTENT(IN) :: q(ncol,nlev), n(ncol,nlev), qc(ncol,nlev), rhocorr(ncol,nlev)
    REAL(C_DOUBLE), INTENT(OUT) :: vn(ncol,nlev), vq(ncol,nlev)
    TYPE(particle) :: cl, ra, ic, sn, gr, ha
    REAL(wp) :: x(ncol)
    INTEGER :: k
    CALL select_options(3, 7, 6, 0, imu, 300.0_wp)
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    DO k = 1, nlev
      x = particle_meanmass(ra, q(:,k), n(:,k))
      IF (has_cloud /= 0) THEN
        CALL sedi_vel_rain(ra, rain_coeffs, q(:,k), x, rhocorr(:,k), vn(:,k), vq(:,k), 1, ncol, qc(:,k), lacc=.TRUE.)
      ELSE
        CALL sedi_vel_rain(ra, rain_coeffs, q(:,k), x, rhocorr(:,k), vn(:,k), vq(:,k), 1, ncol, lacc=.TRUE.)
      END IF
    END DO
  END SUBROUTINE oracle_rem_a_rain_velocity

  SUBROUTINE oracle_rem_a_onishi(ncol, nlev, tlen, nu, tke, dc, xr, coeffs, diss, au, ac) BIND(C)
    INTEGER(C_INT), VALUE :: ncol, nlev
    REAL(C_DOUBLE), VALUE :: tlen
    REAL(C_DOUBLE), INTENT(IN) :: nu(ncol,nlev), tke(ncol,nlev), dc(ncol,nlev), xr(ncol,nlev)
    REAL(C_DOUBLE), INTENT(OUT) :: coeffs(ncol,nlev,4), diss(ncol,nlev), au(ncol,nlev), ac(ncol,nlev)
    TYPE(particle) :: cl, ra, ic, sn, gr, ha
    INTEGER :: i, k
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    DO k = 1, nlev
      DO i = 1, ncol
        CALL init_onishi(nu(i,k), coeffs(i,k,1), coeffs(i,k,2), coeffs(i,k,3), coeffs(i,k,4))
      END DO
    END DO
    diss = eddy_dissipation_rate(tke, tlen)
    au = kturb_onishi_au(tke, dc, tlen, coeffs(:,:,1), coeffs(:,:,4), coeffs(:,:,2), coeffs(:,:,3))
    ac = kturb_onishi_ac(ra, xr, tke, tlen)
  END SUBROUTINE oracle_rem_a_onishi

  SUBROUTINE oracle_rem_a_sedi(id, ncol, nlev, dt, substep, imu, ntsedi, &
       adz, rhocorr, vn, vq, qc, q, n, prec, prec3d, cmax, amount) BIND(C)
    INTEGER(C_INT), VALUE :: id, ncol, nlev, substep, imu
    INTEGER(C_INT), INTENT(OUT) :: ntsedi
    REAL(C_DOUBLE), VALUE :: dt
    REAL(C_DOUBLE), INTENT(IN) :: adz(ncol,nlev), rhocorr(ncol,nlev), vn(ncol,nlev), vq(ncol,nlev)
    REAL(C_DOUBLE), INTENT(IN) :: qc(ncol,nlev)
    REAL(C_DOUBLE), INTENT(INOUT) :: q(ncol,nlev), n(ncol,nlev), prec(ncol), prec3d(ncol,nlev), cmax(ncol), amount(ncol)
    REAL(wp) :: vn_pad(ncol,0:nlev), vq_pad(ncol,0:nlev), step_dt
    TYPE(particle) :: cl, ra, ic, sn, gr, ha, sphere
    TYPE(particle_coeffs) :: coeffs
    INTEGER :: i, step

    CALL select_options(3, 7, 6, 0, imu, 300.0_wp)
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    SELECT CASE (id)
    CASE (2); sphere = ic; coeffs = ice_coeffs
    CASE (3); sphere = sn; coeffs = snow_coeffs
    CASE (4); sphere = gr; coeffs = graupel_coeffs
    CASE (5); sphere = ha; coeffs = hail_coeffs
    END SELECT
    ntsedi = 1
    ! Exercise the driver's dormant lfullyexplicit step-count expression in
    ! the direct routine probe. The stock whole call always uses ntsedi=1.
    IF (substep /= 0) THEN
      IF (id == 1) THEN
        ntsedi = CEILING(ra%vsedi_max * (MAXVAL(adz) * dt))
      ELSE IF (id == 4 .OR. id == 5) THEN
        ntsedi = CEILING(sphere%vsedi_max * (MAXVAL(adz) * dt))
      ELSE
        ERROR STOP 'substep fixture requires rain, graupel or hail'
      END IF
    END IF
    step_dt = dt / ntsedi
    vn_pad(:,0) = 0.0_wp; vn_pad(:,1:) = vn
    vq_pad(:,0) = 0.0_wp; vq_pad(:,1:) = vq
    prec = 0.0_wp; prec3d = 0.0_wp; cmax = 0.0_wp; amount = 0.0_wp
    DO i = 1, ncol
      DO step = 1, ntsedi
        SELECT CASE (id)
        CASE (1)
          CALL sedi_icon_rain(ra, rain_coeffs, q, n, prec, prec3d, qc, rhocorr, adz, step_dt, &
                              i, i, 1, nlev, cmax(i), lacc=.TRUE.)
        CASE (2:5)
          CALL sedi_icon_sphere(sphere, coeffs, q, n, prec, prec3d, rhocorr, adz, step_dt, &
                                i, i, 1, nlev, cmax(i), lacc=.TRUE.)
        CASE (6)
          CALL sedi_icon_core(vn_pad(i:i,:), vq_pad(i:i,:), adz, step_dt, i, i, 1, nlev, &
                              n, q, prec, prec3d, cmax(i))
        CASE (7)
          CALL sedi_icon_box_core(vn_pad(i:i,:), vq_pad(i:i,:), adz, step_dt, i, i, 1, nlev, &
                                  n, q, prec, prec3d, cmax(i))
        CASE DEFAULT
          ERROR STOP 'invalid rem-a sedimentation id'
        END SELECT
        amount(i) = amount(i) + prec(i) * step_dt
      END DO
    END DO
  END SUBROUTINE oracle_rem_a_sedi

  SUBROUTINE oracle_rem_a_mcrph(ncol, nlev, dt, iwarm, iccn, inuc, iturb, isolver, imu, tlen, &
       dz, hhl, rho, pres, w, tke, qv, qc, qnc, qr, qnr, qi, qni, &
       qs, qns, qg, qng, qh, qnh, ninact, tk, prec_r, prec_i, prec_s, prec_g, prec_h, qrsflux, ilwf, qgl, qhl) BIND(C)
    INTEGER(C_INT), VALUE :: ncol, nlev, iwarm, iccn, inuc, iturb, isolver, imu, ilwf
    REAL(C_DOUBLE), VALUE :: dt, tlen
    REAL(C_DOUBLE), INTENT(IN), TARGET :: dz(ncol,nlev), rho(ncol,nlev), pres(ncol,nlev), &
         hhl(ncol,nlev+1), w(ncol,nlev+1), tke(ncol,nlev+1)
    REAL(C_DOUBLE), INTENT(INOUT), TARGET :: qv(ncol,nlev), qc(ncol,nlev), qnc(ncol,nlev), &
         qr(ncol,nlev), qnr(ncol,nlev), qi(ncol,nlev), qni(ncol,nlev), qs(ncol,nlev), qns(ncol,nlev), &
         qg(ncol,nlev), qng(ncol,nlev), qh(ncol,nlev), qnh(ncol,nlev), ninact(ncol,nlev), tk(ncol,nlev), qrsflux(ncol,nlev)
    REAL(C_DOUBLE), INTENT(INOUT) :: prec_r(ncol), prec_i(ncol), prec_s(ncol), prec_g(ncol), prec_h(ncol)
    REAL(C_DOUBLE), INTENT(INOUT), TARGET :: qgl(ncol,nlev), qhl(ncol,nlev)
    REAL(wp), POINTER :: tke_ptr(:,:), qgl_ptr(:,:), qhl_ptr(:,:)
    CALL select_options(iwarm, iccn, inuc, iturb, imu, tlen)
    cfg_params%i2mom_solver = isolver
    NULLIFY(tke_ptr, qgl_ptr, qhl_ptr)
    IF (iturb /= 0) tke_ptr => tke
    IF (ilwf /= 0) THEN
      qgl_ptr => qgl
      qhl_ptr => qhl
    END IF
    CALL two_moment_mcrph(isize=ncol, ke=nlev, is=1, ie=ncol, ks=1, dt=dt, dz=dz, hhl=hhl, &
         rho=rho, pres=pres, tke=tke_ptr, qv=qv, qc=qc, qnc=qnc, qr=qr, qnr=qnr, qi=qi, qni=qni, &
         qs=qs, qns=qns, qg=qg, qng=qng, qh=qh, qnh=qnh, qgl=qgl_ptr, qhl=qhl_ptr, ninact=ninact, tk=tk, w=w, &
         prec_r=prec_r, prec_i=prec_i, prec_s=prec_s, prec_g=prec_g, prec_h=prec_h, &
         qrsflux=qrsflux, msg_level=0, l_cv=.TRUE., ithermo_water=0)
  END SUBROUTINE oracle_rem_a_mcrph

  SUBROUTINE oracle_rem_a_init_lwf() BIND(C)
    IF (init_satpres_coeffs(1) /= 0) ERROR STOP 'init_satpres_coeffs failed'
    atm_phy_nwp_config(1)%inwp_gscp = 7
    CALL two_moment_mcrph_init(igscp=7, msg_level=0)
  END SUBROUTINE oracle_rem_a_init_lwf

  SUBROUTINE oracle_rem_a_lwf_melt(id, ncol, nlev, dt, tk, pres, rho, qv, gta, q, n, ql, qr, nr) BIND(C)
    INTEGER(C_INT), VALUE :: id, ncol, nlev
    REAL(C_DOUBLE), VALUE :: dt
    REAL(C_DOUBLE), TARGET, INTENT(IN) :: tk(ncol,nlev), pres(ncol,nlev), rho(ncol,nlev), qv(ncol,nlev)
    REAL(C_DOUBLE), INTENT(INOUT) :: gta(ncol,nlev)
    REAL(C_DOUBLE), TARGET, INTENT(INOUT) :: q(ncol,nlev), n(ncol,nlev), ql(ncol,nlev), qr(ncol,nlev), nr(ncol,nlev)
    TYPE(particle) :: cl, ra, ic, sn, gr, ha, mixed
    TYPE(atmosphere) :: atmo
    INTEGER :: ik(4)
    ik = [1, ncol, 1, nlev]
    IF (id == 0) THEN
      atmo%t => tk; atmo%p => pres; atmo%rho => rho; atmo%qv => qv
      CALL prepare_melting_lwf(ik, atmo, gta)
      RETURN
    END IF
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    IF (id == 1) THEN
      mixed = gr
    ELSE
      mixed = ha
    END IF
    mixed%q => q; mixed%n => n; mixed%l => ql
    ra%q => qr; ra%n => nr
    CALL particle_melting_lwf(ik, dt, mixed, ra, gta)
  END SUBROUTINE oracle_rem_a_lwf_melt

  SUBROUTINE oracle_rem_a_lwf_sedi(id, isp, ncol, nlev, dt, substeps, &
       adz, rhocorr, vn, vq, vl, q, n, ql, prec, prec3d, cmax, amount, speed_min, speed_max) BIND(C)
    INTEGER(C_INT), VALUE :: id, isp, ncol, nlev, substeps
    REAL(C_DOUBLE), VALUE :: dt, speed_min, speed_max
    REAL(C_DOUBLE), INTENT(IN) :: adz(ncol,nlev), rhocorr(ncol,nlev)
    REAL(C_DOUBLE), INTENT(INOUT) :: vn(ncol,nlev), vq(ncol,nlev), vl(ncol,nlev)
    REAL(C_DOUBLE), TARGET, INTENT(INOUT) :: q(ncol,nlev), n(ncol,nlev), ql(ncol,nlev)
    REAL(C_DOUBLE), INTENT(OUT) :: prec(ncol), prec3d(ncol,nlev), cmax(ncol), amount(ncol)
    REAL(wp) :: vn_pad(ncol,0:nlev), vq_pad(ncol,0:nlev), vl_pad(ncol,0:nlev), x(ncol), step_dt
    TYPE(particle) :: cl, ra, ic, sn, gr, ha, mixed
    TYPE(particle_coeffs) :: coeffs
    INTEGER :: i, k, step
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    IF (isp == 1) THEN
      mixed = gr; coeffs = graupel_coeffs
    ELSE
      mixed = ha; coeffs = hail_coeffs
    END IF
    IF (speed_min > 0.0_wp) mixed%vsedi_min = speed_min
    IF (speed_max > 0.0_wp) mixed%vsedi_max = speed_max
    mixed%q => q; mixed%n => n; mixed%l => ql
    IF (id == 0) THEN
      DO k = 1, nlev
        x = particle_meanmass(mixed, q(:,k), n(:,k))
        ! RULE 6: ICON leaves the liquid velocity unset at/below q_crit.
        vl(:,k) = 0.0_wp
        CALL sedi_vel_lwf(mixed, q(:,k), ql(:,k), x, rhocorr(:,k), vn(:,k), vq(:,k), vl(:,k), 1, ncol)
      END DO
      RETURN
    END IF
    vn_pad(:,0) = 0.0_wp; vn_pad(:,1:) = vn
    vq_pad(:,0) = 0.0_wp; vq_pad(:,1:) = vq
    vl_pad(:,0) = 0.0_wp; vl_pad(:,1:) = vl
    prec = 0.0_wp; prec3d = 0.0_wp; cmax = 0.0_wp; amount = 0.0_wp
    step_dt = dt / substeps
    DO i = 1, ncol
      DO step = 1, substeps
        SELECT CASE (id)
        CASE (1)
          CALL sedi_icon_sphere_lwf(mixed, coeffs, q, n, ql, prec, prec3d, rhocorr, adz, step_dt, i, i, 1, nlev, cmax(i))
        CASE (2)
          CALL sedi_icon_core_lwf(vn_pad(i:i,:), vq_pad(i:i,:), vl_pad(i:i,:), adz, step_dt, i, i, 1, nlev, &
                                  n, q, ql, prec, prec3d, cmax(i))
        CASE (3)
          CALL sedi_icon_box_core_lwf(vn_pad(i:i,:), vq_pad(i:i,:), vl_pad(i:i,:), adz, step_dt, i, i, 1, nlev, &
                                      n, q, ql, prec, prec3d, cmax(i))
        CASE DEFAULT
          ERROR STOP 'invalid rem-a LWF sedimentation id'
        END SELECT
        amount(i) = amount(i) + prec(i) * step_dt
      END DO
    END DO
  END SUBROUTINE oracle_rem_a_lwf_sedi
END MODULE oracle_sb2m_rem_a
