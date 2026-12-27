! BIND(C) entry points of the compiled ICON 2-moment (Seifert-Beheng) oracle.
!  oracle_init         : two_moment_mcrph_init(igscp=4) with cfg_2mom_default (iicephase override
!                        only for the warm-domain control); returns the run-time coefficients.
!  oracle_mcrph        : ICON's two_moment_mcrph with the NWP inwp_gscp=4 arguments
!                        (oracle_set_lhn toggles the stub's ldass_lhn for the qrsflux arm)
!                        (mo_nwp_gscp_interface.f90:568): l_cv=.TRUE., ithermo_water=0
!                        (namelist default), nccn/ninpot/qgl/qhl/dtemp/cfg_2mom_pert absent,
!                        tke not associated, ks=1.  Arrays (ncol,nlev); hhl, w (ncol,nlev+1).
!  oracle_proc         : one process routine on density-unit cloud/rain/atmo arrays
!                        (first-divergence localisation).
!  oracle_proc3        : stage S3 ice process on density-unit arrays of all six species
!                        (ids 11-20, see the routine).
!  oracle_dmin_*       : the graupel wet-growth D_min table ltabdminwgg as two_moment_mcrph_init
!                        built it from the dmin_wetgrowth_lookup.nc in the cwd (S4).
!  oracle_s2_*         : stage S2 init-time state (coefficients, integer switches, incomplete-gamma
!                        and sticking-efficiency tables) read from ICON's module variables.  The
!                        PRIVATE Phillips tables afrac_* have no accessor: run_oracle.py reads their
!                        compiled storage through the library's symbol table (vote V30).
MODULE oracle_sb2m
  USE ISO_C_BINDING
  USE mo_kind, ONLY: wp
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_config_default, ONLY: cfg_2mom_default
  USE mo_2mom_mcrph_driver, ONLY: two_moment_mcrph, two_moment_mcrph_init
  USE mo_2mom_mcrph_main, ONLY: init_2mom_scheme, rain_coeffs, cloud_coeffs, ccn_coeffs, rain_gfak, &
       & ice_coeffs, snow_coeffs, graupel_coeffs, hail_coeffs, scr_coeffs, srr_coeffs, irr_coeffs, &
       & icr_coeffs, hrr_coeffs, grr_coeffs, hcr_coeffs, gcr_coeffs, sic_coeffs, hic_coeffs, &
       & gic_coeffs, hsc_coeffs, gsc_coeffs, rain_ltable1, rain_ltable2, rain_ltable3, &
       & graupel_ltable1, graupel_ltable2, rain_nm1, rain_nm2, rain_nm3, rain_g1, rain_g2, &
       & graupel_nm1, graupel_nm2, graupel_g1, graupel_g2
  USE mo_2mom_mcrph_types, ONLY: particle, atmosphere, particle_coeffs, collection_coeffs, &
       & rain_riming_coeffs, lookupt_1D, ltab_estick_ice, ltab_estick_snow, ltab_estick_parti
  USE mo_2mom_mcrph_setup, ONLY: cfg_params
  USE mo_2mom_mcrph_util, ONLY: tab, gamlookuptable
  USE mo_2mom_mcrph_processes, ONLY: ice_typ, nuc_i_typ, nuc_c_typ, auto_typ
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_2mom_mcrph_processes, ONLY: autoconversionSB, accretionSB, rain_selfcollectionSB, &
       & rain_evaporation, sedi_vel_rain, ccn_activation_sk_4d, set_default_n
  USE mo_2mom_mcrph_processes, ONLY: ice_nucleation_homhet, cloud_freeze, vapor_dep_relaxation, &
       & ice_melting, snow_melting, graupel_melting, hail_melting_simple, evaporation
  USE mo_2mom_mcrph_main, ONLY: qnc_const
  USE mo_2mom_mcrph_processes, ONLY: ice_selfcollection, snow_selfcollection, &
       & particle_particle_collection, graupel_selfcollection, graupel_hail_conv_wet_gamlook, &
       & ice_riming, snow_riming, particle_cloud_riming, particle_rain_riming, rain_freeze_gamlook
  USE mo_2mom_mcrph_types, ONLY: coll_coeffs_ir_pm, ltabdminwgg, ltabdminwgh
  IMPLICIT NONE
CONTAINS
  INTEGER(C_INT) FUNCTION oracle_init(iicephase) BIND(C, name='oracle_init')
    INTEGER(C_INT), VALUE :: iicephase
    TYPE(t_cfg_2mom) :: cfg
    ! non-Cray builds keep c1es..c4les as run-time variables set here; ICON calls it at
    ! physics init with the namelist default itype_satpres_coeffs = 1 (mo_nwp_phy_nml.f90:252)
    IF (init_satpres_coeffs(1) /= 0) STOP 'init_satpres_coeffs failed'
    cfg = cfg_2mom_default
    cfg%iicephase = iicephase
    CALL two_moment_mcrph_init(igscp=4, msg_level=0, cfg_2mom=cfg)
    oracle_init = 0
  END FUNCTION oracle_init

  ! coefficient vector (fixed order, see oracle.py COEF_NAMES)
  SUBROUTINE oracle_coefficients(c) BIND(C, name='oracle_coefficients')
    REAL(C_DOUBLE), INTENT(OUT) :: c(26)
    TYPE(particle) :: cl, ra, ic, sn, gr, ha
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    c = (/ rain_coeffs%alfa, rain_coeffs%beta, rain_coeffs%gama, rain_coeffs%cmu0, &
         & rain_coeffs%cmu1, rain_coeffs%cmu2, rain_coeffs%cmu3, rain_coeffs%cmu4, &
         & REAL(rain_coeffs%cmu5, wp), rain_gfak, cloud_coeffs%k_au, cloud_coeffs%k_sc, &
         & ccn_coeffs%Ncn0, ccn_coeffs%lsigs, ccn_coeffs%R2, ccn_coeffs%etas, ccn_coeffs%wcb_min, &
         & ccn_coeffs%z0, ccn_coeffs%z1e, rain_coeffs%a_f, rain_coeffs%b_f, &
         & ra%nu, ra%mu, ra%x_min, ra%x_max, cl%x_min /)
  END SUBROUTINE oracle_coefficients

  ! ---- stage S2: every init-time coefficient, fixed order (run_oracle.py S2_COEF_NAMES) ----
  SUBROUTINE put(c, i, v)
    REAL(C_DOUBLE), INTENT(INOUT) :: c(:)
    INTEGER, INTENT(INOUT) :: i
    REAL(wp), INTENT(IN) :: v(:)
    c(i+1:i+SIZE(v)) = v
    i = i + SIZE(v)
  END SUBROUTINE put

  SUBROUTINE put_particle(c, i, p)      ! 22 REAL fields, declaration order (pointers skipped)
    REAL(C_DOUBLE), INTENT(INOUT) :: c(:)
    INTEGER, INTENT(INOUT) :: i
    TYPE(particle), INTENT(IN) :: p
    CALL put(c, i, (/ p%nu, p%mu, p%x_max, p%x_min, p%a_geo, p%b_geo, p%a_vel, p%b_vel, p%a_ven, &
         & p%b_ven, p%cap, p%vsedi_max, p%vsedi_min, p%ecoll_c, p%D_crit_c, p%q_crit_c, p%s_vel, &
         & p%lwf_cnorm1, p%lwf_cnorm2, p%lwf_cnorm3, p%lwf_cmelt1, p%lwf_cmelt2 /))
  END SUBROUTINE put_particle

  SUBROUTINE put_pcoeffs(c, i, q)       ! 22 REAL fields, declaration order (INTEGER cmu5 skipped)
    REAL(C_DOUBLE), INTENT(INOUT) :: c(:)
    INTEGER, INTENT(INOUT) :: i
    TYPE(particle_coeffs), INTENT(IN) :: q
    CALL put(c, i, (/ q%a_f, q%b_f, q%c_i, q%c_z, q%coeff_alfa_n, q%coeff_alfa_q, q%coeff_lambda, &
         & q%alfa, q%beta, q%gama, q%cmu0, q%cmu1, q%cmu2, q%cmu3, q%cmu4, q%k_au, q%k_sc, &
         & q%sc_coll_n, q%sc_delta_n, q%sc_theta_n, q%sc_delta_q, q%sc_theta_q /))
  END SUBROUTINE put_pcoeffs

  SUBROUTINE put_coll1(c, i, q)         ! collection_coeffs, 12 fields
    REAL(C_DOUBLE), INTENT(INOUT) :: c(:)
    INTEGER, INTENT(INOUT) :: i
    TYPE(collection_coeffs), INTENT(IN) :: q
    CALL put(c, i, (/ q%delta_n_aa, q%delta_n_ab, q%delta_n_bb, q%delta_q_aa, q%delta_q_ab, &
         & q%delta_q_bb, q%theta_n_aa, q%theta_n_ab, q%theta_n_bb, q%theta_q_aa, q%theta_q_ab, &
         & q%theta_q_bb /))
  END SUBROUTINE put_coll1

  SUBROUTINE put_coll2(c, i, q)         ! rain_riming_coeffs, 14 fields
    REAL(C_DOUBLE), INTENT(INOUT) :: c(:)
    INTEGER, INTENT(INOUT) :: i
    TYPE(rain_riming_coeffs), INTENT(IN) :: q
    CALL put(c, i, (/ q%delta_n_aa, q%delta_n_ab, q%delta_n_bb, q%delta_q_aa, q%delta_q_ab, &
         & q%delta_q_ba, q%delta_q_bb, q%theta_n_aa, q%theta_n_ab, q%theta_n_bb, q%theta_q_aa, &
         & q%theta_q_ab, q%theta_q_ba, q%theta_q_bb /))
  END SUBROUTINE put_coll2

  SUBROUTINE oracle_s2_coefficients(n, c) BIND(C, name='oracle_s2_coefficients')
    INTEGER(C_INT), VALUE :: n
    REAL(C_DOUBLE), INTENT(OUT) :: c(n)
    TYPE(particle) :: cl, ra, ic, sn, gr, ha
    INTEGER :: i
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    i = 0
    CALL put_particle(c, i, cl); CALL put_particle(c, i, ra); CALL put_particle(c, i, ic)
    CALL put_particle(c, i, sn); CALL put_particle(c, i, gr); CALL put_particle(c, i, ha)
    CALL put_pcoeffs(c, i, cloud_coeffs); CALL put_pcoeffs(c, i, rain_coeffs)
    CALL put_pcoeffs(c, i, ice_coeffs); CALL put_pcoeffs(c, i, snow_coeffs)
    CALL put_pcoeffs(c, i, graupel_coeffs); CALL put_pcoeffs(c, i, hail_coeffs)
    CALL put_coll1(c, i, scr_coeffs); CALL put_coll2(c, i, srr_coeffs)
    CALL put_coll2(c, i, irr_coeffs); CALL put_coll1(c, i, icr_coeffs)
    CALL put_coll1(c, i, hrr_coeffs); CALL put_coll1(c, i, grr_coeffs)
    CALL put_coll1(c, i, hcr_coeffs); CALL put_coll1(c, i, gcr_coeffs)
    CALL put_coll1(c, i, sic_coeffs); CALL put_coll1(c, i, hic_coeffs)
    CALL put_coll1(c, i, gic_coeffs); CALL put_coll1(c, i, hsc_coeffs)
    CALL put_coll1(c, i, gsc_coeffs)
    CALL put(c, i, (/ ccn_coeffs%Ncn0, ccn_coeffs%Nmin, ccn_coeffs%lsigs, ccn_coeffs%R2, &
         & ccn_coeffs%etas, ccn_coeffs%wcb_min, ccn_coeffs%z0, ccn_coeffs%z1e /))
    CALL put(c, i, (/ rain_gfak, rain_nm1, rain_nm2, rain_nm3, rain_g1, rain_g2, graupel_nm1, &
         & graupel_nm2, graupel_g1, graupel_g2 /))
    CALL put(c, i, (/ cfg_params%alpha_spacefilling, cfg_params%in_fact, cfg_params%melt_g_tune_fac, &
         & cfg_params%melt_h_tune_fac, cfg_params%D_conv_ii, cfg_params%D_rainfrz_ig, &
         & cfg_params%D_rainfrz_gh, cfg_params%ecoll_gg, cfg_params%ecoll_gg_wet, &
         & cfg_params%Tcoll_gg_wet, cfg_params%Tmax_gr_rime, cfg_params%D_shed_gh, &
         & cfg_params%wgt_D_coll_limgrprod, cfg_params%wgt_rho_coll_limgrprod /))
    IF (i /= n) STOP 'oracle_s2_coefficients: name list length mismatch'
  END SUBROUTINE oracle_s2_coefficients

  SUBROUTINE oracle_s2_ints(iv) BIND(C, name='oracle_s2_ints')
    INTEGER(C_INT), INTENT(OUT) :: iv(18)
    iv = (/ ice_typ, nuc_i_typ, nuc_c_typ, auto_typ, rain_coeffs%cmu5, &
         & rain_ltable1%n, rain_ltable1%nhr, rain_ltable2%n, rain_ltable2%nhr, &
         & rain_ltable3%n, rain_ltable3%nhr, graupel_ltable1%n, graupel_ltable1%nhr, &
         & graupel_ltable2%n, graupel_ltable2%nhr, ltab_estick_ice%iflag, &
         & ltab_estick_snow%iflag, ltab_estick_parti%iflag /)
  END SUBROUTINE oracle_s2_ints

  ! incomplete-gamma table id 1..3 rain_ltable1..3, 4..5 graupel_ltable1..2; sizes checked
  SUBROUTINE oracle_s2_gamtab(id, n, nhr, sc, x, xhr, igf, igfhr) BIND(C, name='oracle_s2_gamtab')
    INTEGER(C_INT), VALUE :: id, n, nhr
    REAL(C_DOUBLE), INTENT(OUT) :: sc(5), x(n), xhr(nhr), igf(n), igfhr(nhr)
    TYPE(gamlookuptable) :: t
    SELECT CASE (id)
    CASE (1); t = rain_ltable1
    CASE (2); t = rain_ltable2
    CASE (3); t = rain_ltable3
    CASE (4); t = graupel_ltable1
    CASE (5); t = graupel_ltable2
    CASE DEFAULT; STOP 'oracle_s2_gamtab: bad id'
    END SELECT
    IF (t%n /= n .OR. t%nhr /= nhr .OR. .NOT. t%is_initialized) STOP 'oracle_s2_gamtab: size'
    sc = (/ t%a, t%dx, t%dxhr, t%odx, t%odxhr /)
    x = t%x; xhr = t%xhr; igf = t%igf; igfhr = t%igfhr
  END SUBROUTINE oracle_s2_gamtab

  ! sticking-efficiency table id 1 ice, 2 snow, 3 inter-categorical
  SUBROUTINE oracle_s2_estick(id, n, sc, x1, lt) BIND(C, name='oracle_s2_estick')
    INTEGER(C_INT), VALUE :: id, n
    REAL(C_DOUBLE), INTENT(OUT) :: sc(2), x1(n), lt(n)
    TYPE(lookupt_1D) :: t
    SELECT CASE (id)
    CASE (1); t = ltab_estick_ice
    CASE (2); t = ltab_estick_snow
    CASE (3); t = ltab_estick_parti
    CASE DEFAULT; STOP 'oracle_s2_estick: bad id'
    END SELECT
    IF (t%n1 /= n .OR. .NOT. t%is_initialized) STOP 'oracle_s2_estick: size'
    sc = (/ t%dx1, t%odx1 /)
    x1 = t%x1; lt = t%ltable
  END SUBROUTINE oracle_s2_estick

  SUBROUTINE oracle_mcrph(ncol, nlev, dt, dz, hhl, rho, pres, w, qv, qc, qnc, qr, qnr, qi, qni, &
       & qs, qns, qg, qng, qh, qnh, ninact, tk, prec_r, prec_i, prec_s, prec_g, prec_h, qrsflux) &
       & BIND(C, name='oracle_mcrph')
    INTEGER(C_INT), VALUE :: ncol, nlev
    REAL(C_DOUBLE), VALUE :: dt
    REAL(C_DOUBLE), INTENT(IN), TARGET :: dz(ncol,nlev), rho(ncol,nlev), pres(ncol,nlev), &
         & hhl(ncol,nlev+1), w(ncol,nlev+1)
    REAL(C_DOUBLE), INTENT(INOUT), TARGET :: qv(ncol,nlev), qc(ncol,nlev), qnc(ncol,nlev), &
         & qr(ncol,nlev), qnr(ncol,nlev), qi(ncol,nlev), qni(ncol,nlev), qs(ncol,nlev), &
         & qns(ncol,nlev), qg(ncol,nlev), qng(ncol,nlev), qh(ncol,nlev), qnh(ncol,nlev), &
         & ninact(ncol,nlev), tk(ncol,nlev), qrsflux(ncol,nlev)
    REAL(C_DOUBLE), INTENT(INOUT) :: prec_r(ncol), prec_i(ncol), prec_s(ncol), prec_g(ncol), &
         & prec_h(ncol)
    REAL(wp), POINTER :: tke(:,:)
    NULLIFY(tke)
    CALL two_moment_mcrph(isize=ncol, ke=nlev, is=1, ie=ncol, ks=1, dt=dt, dz=dz, hhl=hhl, &
         & rho=rho, pres=pres, tke=tke, qv=qv, qc=qc, qnc=qnc, qr=qr, qnr=qnr, qi=qi, qni=qni, &
         & qs=qs, qns=qns, qg=qg, qng=qng, qh=qh, qnh=qnh, ninact=ninact, tk=tk, w=w, &
         & prec_r=prec_r, prec_i=prec_i, prec_s=prec_s, prec_g=prec_g, prec_h=prec_h, &
         & qrsflux=qrsflux, msg_level=0, l_cv=.TRUE., ithermo_water=0)
  END SUBROUTINE oracle_mcrph

  ! mo_run_config%ldass_lhn (stub module variable, ICON namelist default .FALSE.): the only
  ! switch of the qrsflux arm (votes V73/V74).  1 = .TRUE., else .FALSE.
  SUBROUTINE oracle_set_lhn(on) BIND(C, name='oracle_set_lhn')
    USE mo_run_config, ONLY: ldass_lhn
    INTEGER(C_INT), VALUE :: on
    ldass_lhn = (on == 1)
  END SUBROUTINE oracle_set_lhn

  ! Segal-Khain equidistant table built by equi_table (3x5x129x11) + grids and 1/dx.
  SUBROUTINE oracle_sk_table(lt, x1, x2, x3, x4, odx) BIND(C, name='oracle_sk_table')
    REAL(C_DOUBLE), INTENT(OUT) :: lt(3,5,129,11), x1(3), x2(5), x3(129), x4(11), odx(4)
    lt = tab%ltable; x1 = tab%x1; x2 = tab%x2; x3 = tab%x3; x4 = tab%x4
    odx = (/ tab%odx1, tab%odx2, tab%odx3, tab%odx4 /)
  END SUBROUTINE oracle_sk_table

  ! One process on density-unit arrays (q [kg/m3], n [1/m3], qv vapour density):
  !  1 autoconversionSB  2 accretionSB  3 rain_selfcollectionSB  4 rain_evaporation
  !  5 ccn_activation_sk_4d (no n_cn)  6 set_default_n  7 sedi_vel_rain (vn->qi, vq->qni)
  SUBROUTINE oracle_proc(id, ncol, nlev, dt, rho, rhocorr, rhocld, pres, tk, w, hhl, qv, &
       & qc, qnc, qr, qnr, vn, vq) BIND(C, name='oracle_proc')
    INTEGER(C_INT), VALUE :: id, ncol, nlev
    REAL(C_DOUBLE), VALUE :: dt
    REAL(C_DOUBLE), INTENT(IN), TARGET :: rho(ncol,nlev), rhocorr(ncol,nlev), rhocld(ncol,nlev), &
         & pres(ncol,nlev), tk(ncol,nlev), w(ncol,nlev+1), hhl(ncol,nlev+1)
    REAL(C_DOUBLE), INTENT(INOUT), TARGET :: qv(ncol,nlev), qc(ncol,nlev), qnc(ncol,nlev), &
         & qr(ncol,nlev), qnr(ncol,nlev), vn(ncol,nlev), vq(ncol,nlev)
    REAL(wp), TARGET :: z(ncol,nlev)
    TYPE(particle), TARGET :: cl, ra, ic, sn, gr, ha
    TYPE(atmosphere) :: atmo
    INTEGER :: ik(4), k
    z = 0.0_wp
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    cl%q => qc; cl%n => qnc; cl%rho_v => rhocld
    ra%q => qr; ra%n => qnr; ra%rho_v => rhocorr
    ic%q => z; ic%n => z; sn%q => z; sn%n => z; gr%q => z; gr%n => z; ha%q => z; ha%n => z
    atmo%w => w; atmo%t => tk; atmo%p => pres; atmo%qv => qv; atmo%rho => rho; atmo%zh => hhl
    NULLIFY(atmo%tke)
    ik = (/ 1, ncol, 1, nlev /)
    SELECT CASE (id)
    CASE (1); CALL autoconversionSB(ik, dt, atmo, cloud_coeffs, cl, ra)
    CASE (2); CALL accretionSB(ik, dt, atmo, cl, ra)
    CASE (3); CALL rain_selfcollectionSB(ik, dt, atmo, ra)
    CASE (4); CALL rain_evaporation(ik, dt, rain_coeffs, rain_gfak, atmo, cl, ra)
    CASE (5); CALL ccn_activation_sk_4d(ik, ccn_coeffs, atmo, cl)
    CASE (6); CALL set_default_n(ik, cl, ic, ra, sn, gr, ha)
    CASE (7)
      DO k = 1, nlev
        CALL sedi_vel_rain(ra, rain_coeffs, qr(:,k), MIN(MAX(qr(:,k)/(qnr(:,k)+1e-20_wp), &
             & ra%x_min), ra%x_max), rhocorr(:,k), vn(:,k), vq(:,k), 1, ncol, qc(:,k))
      END DO
    END SELECT
  END SUBROUTINE oracle_proc

  ! Stage S3: one ice process on density-unit arrays (q [kg/m3], n [1/m3], qv vapour density),
  ! rho_v = rhocld for cloud, rhocorr for rain/ice/snow/graupel/hail (prepare_twomoment).
  !  11 ice_nucleation_homhet (use_prog_in = .FALSE.: NWP CASE(4) passes no ninpot)
  !  12 cloud_freeze, then the ice-number clamp of clouds_twomoment (main.f90:569-577,
  !     inline there, copied verbatim below; vote V54)
  !  13 vapor_dep_relaxation (dep_rate_ice/snow INOUT; clouds_twomoment zeroes them first)
  !  14 ice_melting  15 snow_melting  16 graupel_melting  17 hail_melting_simple
  !  18/19/20 evaporation of snow / graupel / hail
  ! Stage S4 (ids 21-36, clouds_twomoment order; see the S4 block of the SELECT).
  SUBROUTINE oracle_proc3(id, ncol, nlev, dt, rho, rhocorr, rhocld, pres, tk, w, hhl, qv, &
       & qc, qnc, qr, qnr, qi, qni, qs, qns, qg, qng, qh, qnh, ninact, dri, drs) &
       & BIND(C, name='oracle_proc3')
    INTEGER(C_INT), VALUE :: id, ncol, nlev
    REAL(C_DOUBLE), VALUE :: dt
    REAL(C_DOUBLE), INTENT(IN), TARGET :: rho(ncol,nlev), rhocorr(ncol,nlev), rhocld(ncol,nlev), &
         & pres(ncol,nlev), tk(ncol,nlev), w(ncol,nlev+1), hhl(ncol,nlev+1)
    REAL(C_DOUBLE), INTENT(INOUT), TARGET :: qv(ncol,nlev), qc(ncol,nlev), qnc(ncol,nlev), &
         & qr(ncol,nlev), qnr(ncol,nlev), qi(ncol,nlev), qni(ncol,nlev), qs(ncol,nlev), &
         & qns(ncol,nlev), qg(ncol,nlev), qng(ncol,nlev), qh(ncol,nlev), qnh(ncol,nlev), &
         & ninact(ncol,nlev), dri(ncol,nlev), drs(ncol,nlev)
    TYPE(particle), TARGET :: cl, ra, ic, sn, gr, ha
    TYPE(atmosphere) :: atmo
    INTEGER :: ik(4), i, k
    TYPE(coll_coeffs_ir_pm) :: shc
    TYPE(gamlookuptable) :: g1, g2, g3, g4, g5, g6
    CALL init_2mom_scheme(cl, ra, ic, sn, gr, ha)
    cl%q => qc; cl%n => qnc; cl%rho_v => rhocld
    ra%q => qr; ra%n => qnr; ra%rho_v => rhocorr
    ic%q => qi; ic%n => qni; ic%rho_v => rhocorr
    sn%q => qs; sn%n => qns; sn%rho_v => rhocorr
    gr%q => qg; gr%n => qng; gr%rho_v => rhocorr
    ha%q => qh; ha%n => qnh; ha%rho_v => rhocorr
    atmo%w => w; atmo%t => tk; atmo%p => pres; atmo%qv => qv; atmo%rho => rho; atmo%zh => hhl
    NULLIFY(atmo%tke)
    ik = (/ 1, ncol, 1, nlev /)
    SELECT CASE (id)
    CASE (11); CALL ice_nucleation_homhet(ik, .FALSE., atmo, cl, ic, ninact)
    CASE (12)
      CALL cloud_freeze(ik, dt, cloud_coeffs, qnc_const, atmo, cl, ic)
      DO k = 1, nlev
        DO i = 1, ncol
          ic%n(i,k) = MIN(ic%n(i,k), ic%q(i,k)/ic%x_min)
          ic%n(i,k) = MAX(ic%n(i,k), ic%q(i,k)/ic%x_max)
        END DO
      END DO
    CASE (13); CALL vapor_dep_relaxation(ik, dt, ice_coeffs, snow_coeffs, graupel_coeffs, &
         & hail_coeffs, atmo, ic, sn, gr, ha, dri, drs)
    CASE (14); CALL ice_melting(ik, atmo, ic, cl, ra)
    CASE (15); CALL snow_melting(ik, dt, snow_coeffs, atmo, sn, ra)
    CASE (16); CALL graupel_melting(ik, dt, graupel_coeffs, atmo, gr, ra)
    CASE (17); CALL hail_melting_simple(ik, dt, hail_coeffs, atmo, ha, ra)
    CASE (18); CALL evaporation(ik, dt, atmo, sn, snow_coeffs)
    CASE (19); CALL evaporation(ik, dt, atmo, gr, graupel_coeffs)
    CASE (20); CALL evaporation(ik, dt, atmo, ha, hail_coeffs)
    ! ---- stage S4, clouds_twomoment call order (main.f90:600-655) ----
    CASE (21); CALL ice_selfcollection(ik, dt, atmo, ic, sn, ice_coeffs, ltab_estick_ice)
    CASE (22); CALL snow_selfcollection(ik, dt, atmo, sn, snow_coeffs, ltab_estick_snow)
    CASE (23); CALL particle_particle_collection(ik, dt, atmo, ic, sn, sic_coeffs, ltab_estick_parti)
    CASE (24); CALL graupel_selfcollection(ik, dt, atmo, gr, graupel_coeffs)
    CASE (25); CALL particle_particle_collection(ik, dt, atmo, ic, gr, gic_coeffs, ltab_estick_parti)
    CASE (26); CALL particle_particle_collection(ik, dt, atmo, sn, gr, gsc_coeffs, ltab_estick_parti)
    CASE (27); CALL graupel_hail_conv_wet_gamlook(ik, graupel_ltable1, graupel_ltable2, &
         & graupel_nm1, graupel_nm2, graupel_g1, graupel_g2, ltabdminwgg, atmo, gr, cl, ra, ic, sn, ha)
    CASE (28); CALL particle_particle_collection(ik, dt, atmo, ic, ha, hic_coeffs, ltab_estick_parti)
    CASE (29); CALL particle_particle_collection(ik, dt, atmo, sn, ha, hsc_coeffs, ltab_estick_parti)
    CASE (30); CALL ice_riming(ik, dt, icr_coeffs, irr_coeffs, atmo, ic, cl, ra, gr, dri)
    CASE (31); CALL snow_riming(ik, dt, scr_coeffs, srr_coeffs, atmo, sn, cl, ra, ic, gr, drs)
    ! the optional shedding arguments are PRESENT in clouds_twomoment (shedding_enabled = .TRUE.);
    ! ICON's own shedding objects are PRIVATE to mo_2mom_mcrph_main, so wrapper-local ones are
    ! passed (vote V66): itype_shedding_gh = 0 matches no CASE and none of them is read.
    CASE (32); CALL particle_cloud_riming(ik, dt, atmo, ha, hcr_coeffs, cl, ra, ic, shc, sn, &
         & ltabdminwgh, g1, g2, g3, g4, g5, g6)
    CASE (33); CALL particle_rain_riming(ik, dt, atmo, ha, hrr_coeffs, ra, ic, shc, cl, sn, &
         & ltabdminwgh, g1, g2, g3, g4, g5, g6)
    CASE (34); CALL particle_cloud_riming(ik, dt, atmo, gr, gcr_coeffs, cl, ra, ic, shc, sn, &
         & ltabdminwgg, g1, g2, g3, g4, g5, g6)
    CASE (35); CALL particle_rain_riming(ik, dt, atmo, gr, grr_coeffs, ra, ic, shc, cl, sn, &
         & ltabdminwgg, g1, g2, g3, g4, g5, g6)
    CASE (36); CALL rain_freeze_gamlook(ik, dt, rain_ltable1, rain_ltable2, rain_ltable3, &
         & rain_nm1, rain_nm2, rain_nm3, rain_g1, rain_g2, rain_coeffs, atmo, ra, ic, sn, gr, ha)
    CASE DEFAULT; STOP 'oracle_proc3: bad id'
    END SELECT
  END SUBROUTINE oracle_proc3

  ! ---- graupel wet-growth D_min table (ltabdminwgg), S4 ----
  SUBROUTINE oracle_dmin_sizes(nn) BIND(C, name='oracle_dmin_sizes')
    INTEGER(C_INT), INTENT(OUT) :: nn(4)
    IF (.NOT. ltabdminwgg%is_initialized) STOP 'oracle_dmin_sizes: table not initialised'
    nn = (/ ltabdminwgg%n1, ltabdminwgg%n2, ltabdminwgg%n3, ltabdminwgg%n4 /)
  END SUBROUTINE oracle_dmin_sizes

  SUBROUTINE oracle_dmin(n1, n2, n3, n4, sc, x1, x2, x3, x4, lt) BIND(C, name='oracle_dmin')
    INTEGER(C_INT), VALUE :: n1, n2, n3, n4
    REAL(C_DOUBLE), INTENT(OUT) :: sc(8), x1(n1), x2(n2), x3(n3), x4(n4), lt(n1,n2,n3,n4)
    IF (ltabdminwgg%n1 /= n1 .OR. ltabdminwgg%n2 /= n2 .OR. ltabdminwgg%n3 /= n3 .OR. &
         & ltabdminwgg%n4 /= n4) STOP 'oracle_dmin: size'
    sc = (/ ltabdminwgg%dx1, ltabdminwgg%dx2, ltabdminwgg%dx3, ltabdminwgg%dx4, &
         & ltabdminwgg%odx1, ltabdminwgg%odx2, ltabdminwgg%odx3, ltabdminwgg%odx4 /)
    x1 = ltabdminwgg%x1; x2 = ltabdminwgg%x2; x3 = ltabdminwgg%x3; x4 = ltabdminwgg%x4
    lt = ltabdminwgg%ltable
  END SUBROUTINE oracle_dmin
END MODULE oracle_sb2m
