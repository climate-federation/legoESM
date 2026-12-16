! BIND(C) entry points of the compiled ICON 2-moment (Seifert-Beheng) oracle.
!  oracle_init         : two_moment_mcrph_init(igscp=4) with cfg_2mom_default (iicephase override
!                        only for the warm-domain control); returns the run-time coefficients.
!  oracle_mcrph        : ICON's two_moment_mcrph with the NWP inwp_gscp=4 arguments
!                        (mo_nwp_gscp_interface.f90:568): l_cv=.TRUE., ithermo_water=0
!                        (namelist default), nccn/ninpot/qgl/qhl/dtemp/cfg_2mom_pert absent,
!                        tke not associated, ks=1.  Arrays (ncol,nlev); hhl, w (ncol,nlev+1).
!  oracle_proc         : one process routine on density-unit cloud/rain/atmo arrays
!                        (first-divergence localisation).
MODULE oracle_sb2m
  USE ISO_C_BINDING
  USE mo_kind, ONLY: wp
  USE mo_2mom_mcrph_config, ONLY: t_cfg_2mom
  USE mo_2mom_mcrph_config_default, ONLY: cfg_2mom_default
  USE mo_2mom_mcrph_driver, ONLY: two_moment_mcrph, two_moment_mcrph_init
  USE mo_2mom_mcrph_main, ONLY: init_2mom_scheme, rain_coeffs, cloud_coeffs, ccn_coeffs, rain_gfak
  USE mo_2mom_mcrph_types, ONLY: particle, atmosphere, particle_coeffs
  USE mo_2mom_mcrph_setup, ONLY: cfg_params
  USE mo_2mom_mcrph_util, ONLY: tab
  USE mo_granules_phys, ONLY: init_satpres_coeffs
  USE mo_2mom_mcrph_processes, ONLY: autoconversionSB, accretionSB, rain_selfcollectionSB, &
       & rain_evaporation, sedi_vel_rain, ccn_activation_sk_4d, set_default_n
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
END MODULE oracle_sb2m
