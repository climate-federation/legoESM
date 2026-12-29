! Thin BIND(C) entries around ICON's UNCHANGED mo_aes_phy_diag.f90 (RULES.md, votes B1-B3, C1).
! Each entry points ICON's field memory at the caller's arrays, sets the dimensions and the
! configuration ICON reads from module variables, and CALLs the ICON routine on one block
! (jg = 1, jb = 1, jcs = 1, jce = nproma = ncol).  No arithmetic is done here.
MODULE oracle_wrapper
  USE, INTRINSIC :: iso_c_binding, ONLY: c_int, c_double
  USE mo_kind,               ONLY: wp
  USE mo_physical_constants, ONLY: cvd, cvv, clw, ci      ! the names mo_aes_phy_diag.f90:17 imports
  USE mo_parallel_config,    ONLY: nproma
  USE mo_run_config,         ONLY: num_lev, ntracer, iqv, iqc, iqi, iqr, iqs, iqg
  USE mo_aes_phy_dims,       ONLY: init_aes_phy_dims
  USE mo_aes_phy_memory,     ONLY: prm_field
  USE mo_aes_cop_config,     ONLY: aes_cop_config, init_aes_cop_config
  USE mo_aes_phy_diag,       ONLY: droplet_number, get_cvair
  IMPLICIT NONE
CONTAINS

  INTEGER(c_int) FUNCTION oracle_wp_ok() BIND(C, name='oracle_wp_ok')
    oracle_wp_ok = MERGE(1, 0, wp == c_double)
  END FUNCTION oracle_wp_ok

  SUBROUTINE setup(ncol, nlev, ntrac)
    INTEGER, INTENT(in) :: ncol, nlev, ntrac
    nproma = ncol
    num_lev(:) = nlev
    ntracer = ntrac
    CALL init_aes_phy_dims
    IF (.NOT. ALLOCATED(prm_field)) ALLOCATE (prm_field(1))
  END SUBROUTINE setup

  ! cvd, cvv, clw, ci as compiled into mo_aes_phy_diag (vote C1)
  SUBROUTINE oracle_constants(c) BIND(C, name='oracle_constants')
    REAL(c_double), INTENT(out) :: c(4)
    c(1) = cvd
    c(2) = cvv
    c(3) = clw
    c(4) = ci
  END SUBROUTINE oracle_constants

  ! cn1lnd, cn2lnd, cn1sea, cn2sea as ICON's init_aes_cop_config sets them (vote B1/C1)
  SUBROUTINE oracle_cop_defaults(cn) BIND(C, name='oracle_cop_defaults')
    REAL(c_double), INTENT(out) :: cn(4)
    CALL init_aes_cop_config
    cn(1) = aes_cop_config(1)%cn1lnd
    cn(2) = aes_cop_config(1)%cn2lnd
    cn(3) = aes_cop_config(1)%cn1sea
    cn(4) = aes_cop_config(1)%cn2sea
  END SUBROUTINE oracle_cop_defaults

  ! cn = cn1lnd, cn2lnd, cn1sea, cn2sea [1e6 m-3]
  SUBROUTINE oracle_droplet_number(ncol, nlev, cn, sftlf, sftgif, pfull, acdnc) &
    & BIND(C, name='oracle_droplet_number')
    INTEGER(c_int), VALUE :: ncol, nlev
    REAL(c_double), INTENT(in) :: cn(4)
    REAL(c_double), TARGET :: sftlf(ncol, 1), sftgif(ncol, 1), pfull(ncol, nlev, 1), acdnc(ncol, nlev, 1)
    CALL setup(ncol, nlev, 0)
    aes_cop_config(1)%cn1lnd = cn(1)
    aes_cop_config(1)%cn2lnd = cn(2)
    aes_cop_config(1)%cn1sea = cn(3)
    aes_cop_config(1)%cn2sea = cn(4)
    prm_field(1)%sftlf => sftlf
    prm_field(1)%sftgif => sftgif
    prm_field(1)%pfull => pfull
    prm_field(1)%acdnc => acdnc
    CALL droplet_number(1, 1, 1, ncol)
    NULLIFY (prm_field(1)%sftlf, prm_field(1)%sftgif, prm_field(1)%pfull, prm_field(1)%acdnc)
  END SUBROUTINE oracle_droplet_number

  ! iq = iqv, iqc, iqi, iqr, iqs, iqg: 1-based tracer slots of qtrc(ncol, nlev, 1, ntrac)
  SUBROUTINE oracle_get_cvair(ncol, nlev, ntrac, iq, qtrc, mair, cvair) BIND(C, name='oracle_get_cvair')
    INTEGER(c_int), VALUE :: ncol, nlev, ntrac
    INTEGER(c_int), INTENT(in) :: iq(6)
    REAL(c_double), TARGET :: qtrc(ncol, nlev, 1, ntrac), mair(ncol, nlev, 1), cvair(ncol, nlev, 1)
    CALL setup(ncol, nlev, ntrac)
    iqv = iq(1)
    iqc = iq(2)
    iqi = iq(3)
    iqr = iq(4)
    iqs = iq(5)
    iqg = iq(6)
    prm_field(1)%qtrc_phy => qtrc
    prm_field(1)%mair => mair
    prm_field(1)%cvair => cvair
    CALL get_cvair(1, 1, 1, ncol)
    NULLIFY (prm_field(1)%qtrc_phy, prm_field(1)%mair, prm_field(1)%cvair)
  END SUBROUTINE oracle_get_cvair

END MODULE oracle_wrapper
