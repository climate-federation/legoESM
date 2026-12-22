! ICON 2026.10 setup arithmetic, isolated from grid access and initialization.
! Boundary inputs are supplied by the seam contract (W8-W13).
program setup_oracle
  use iso_fortran_env, only: wp => real64
  implicit none
  real(wp), parameter :: h650_standard = 3590.69_wp, h850_standard = 1457.235199_wp, &
       h950_standard = 540.3130233_wp                     ! mo_nwp_phy_init.f90:1354-1356
  real(wp), parameter :: pr800 = 800._wp / 1013.25_wp, pr400 = 400._wp / 1013.25_wp, &
       pr700 = 700._wp / 1013.25_wp                       ! mo_nwp_phy_init.f90:217-219
  real(wp), parameter :: p0ref = 100000._wp                ! mo_physical_constants.f90:156
  integer :: n, c, nlev, jlev, jk, ic, kcon1, kcon2, k650, k950, k850, k800, k700, k400, nedge
  real(wp), allocatable :: pmean(:), geo_full(:), edges(:)
  real(wp) :: zpres, zpres0, rg, hag, zlat, tropics_mask
  real(wp) :: rtice, rtwat, zplim, tune(9)
  integer :: nktopg, ngwdtop, ngwdlim
  real(wp) :: own, neigh(2:10), res, zn_avg, zn_sq, zn_min, zn_rms, mask_mtnpoints, center, avg

  read(*,*) n
  do c = 1, n
    read(*,*) nlev, rg
    allocate(pmean(nlev), geo_full(nlev))
    read(*,*) pmean
    read(*,*) geo_full

    ! mo_cuparameters.f90:1471-1476, using the current column for PMEAN (W9).
    kcon1 = 2
    kcon2 = 2
    DO jlev = nlev, 2, -1
      IF (pmean(jlev) > 350.e2_wp) kcon1 = jlev
      IF (pmean(jlev) > 60.e2_wp) kcon2 = jlev
    ENDDO

    ! mo_nwp_phy_init.f90:1340-1346,1366-1386 with hydrostatic height (W11).
    k650 = nlev
    k950 = nlev
    k850 = nlev
    DO jk=nlev, 1, -1
      hag = geo_full(jk)/rg
      IF (hag < h650_standard) THEN
        k650 = jk
      ENDIF
      IF (hag < h950_standard) THEN
        k950 = jk
      ENDIF
      IF (hag < h850_standard) THEN
        k850 = jk
      ELSE
        EXIT
      ENDIF
    ENDDO
    k650 = MAX(k650,2)
    k950 = MAX(k950,2)
    k850 = MAX(k850,2)

    ! mo_nwp_phy_init.f90:1388-1400, substituting full-level pressure for Exner (W10).
    k800 = nlev
    k700 = nlev
    k400 = nlev
    zpres0 = pmean(nlev)
    DO jk=nlev-1, 2, -1
      zpres = pmean(jk)
      IF (zpres/zpres0 >= pr800) k800 = jk
      IF (zpres/zpres0 >= pr700) k700 = jk
      IF (zpres/zpres0 >= pr400*SQRT(p0ref/zpres0)) THEN
        k400 = jk
      ELSE
        EXIT
      ENDIF
    ENDDO
    write(*,'(4(I0,1X))') kcon1, kcon2, k700, k950
    deallocate(pmean, geo_full)
  enddo

  read(*,*) n
  do c = 1, n
    read(*,*) zlat
    ! mo_nwp_phy_init.f90:422-431, input latitude is already in degrees.
    zlat = ABS(zlat)
    IF (zlat < 25._wp) THEN
      tropics_mask = 1._wp
    ELSE IF (zlat > 30._wp) THEN
      tropics_mask = 0._wp
    ELSE
      tropics_mask = (30._wp-zlat)/5._wp
    ENDIF
    write(*,'(ES26.17E3)') tropics_mask
  enddo

  read(*,*) n
  do c = 1, n
    read(*,*) own, res, neigh
    ! mo_vertical_grid.f90:608-624 (grid index lookups replaced by scalars).
    zn_avg = 0._wp
    zn_sq  = 0._wp
    zn_min = own
    DO ic = 2, 10
      zn_avg = zn_avg + neigh(ic)
      zn_sq  = zn_sq  + neigh(ic)**2
      zn_min = MIN(zn_min,neigh(ic))
    ENDDO
    zn_avg = zn_avg/9._wp
    zn_sq  = zn_sq/9._wp
    zn_rms = SQRT(MAX(0._wp,zn_sq - zn_avg**2))
    IF (own-zn_min > 200._wp .AND. own > zn_avg) THEN
      mask_mtnpoints = MIN(1._wp,1.e5_wp*MAX(0._wp,MAX(zn_rms,own-zn_avg)-200._wp)/res**2)
    ELSE
      mask_mtnpoints = 0._wp
    ENDIF
    write(*,'(ES26.17E3)') mask_mtnpoints
  enddo

  read(*,*) n
  do c = 1, n
    read(*,*) nedge, center
    allocate(edges(nedge))
    read(*,*) edges
    ! mo_vertical_grid.f90:648-652 CELL_AVG, with W13 weights and centre-first order.
    avg = center * 0.5_wp
    DO ic = 1, nedge
      avg = avg + edges(ic) * (0.5_wp / nedge)
    ENDDO
    write(*,'(ES26.17E3)') avg
    deallocate(edges)
  enddo

  ! SUVDF module variables, mo_cuparameters.f90:1835–1870 (local znu folded as in ICON).
  write(*,'(18(ES26.17E3,1X),I0)') 150._wp, 0.4_wp, 0.018_wp, 1.5_wp, 0.001_wp, &
      (0.1_wp)**2, 0.0001_wp, 1.4e-5_wp, 1.3e-4_wp, &
      0.11_wp*1.5e-5_wp, 0.40_wp*1.5e-5_wp, 0.62_wp*1.5e-5_wp, &
      0.20_wp, 2._wp, 0.6_wp, 0.1_wp, 1000._wp, 15._wp, 1

  ! SUPHLI, mo_cuparameters.f90:1707–1773.
  read(*,*) n
  do c = 1, n
    read(*,*) rtice, rtwat
    write(*,'(2(I0,1X),11(ES26.17E3,1X),I0)') 0, 1, rtice+(rtwat-rtice)/sqrt(2._wp), &
        0.15_wp, 20._wp, 5._wp, 5._wp, 5._wp, 4000._wp, 0.2_wp, 0._wp, 0._wp, 30000._wp, 0
  enddo

  ! SUGWD, mo_cuparameters.f90:2145–2218 (jg tuning values supplied as inputs).
  read(*,*) n
  do c = 1, n
    read(*,*) nlev
    allocate(pmean(nlev))
    read(*,*) pmean
    read(*,*) tune
    nktopg = nlev
    DO jk = nlev, 1, -1
      IF (pmean(jk) >= 75000._wp) nktopg = jk
    ENDDO
    ngwdtop = 1
    DO jk = 1, nlev
      IF (pmean(jk) < 9.9_wp) ngwdtop = jk
    ENDDO
    IF (nlev > 19) THEN
      zplim = 5000._wp
    ELSE
      zplim = 1000._wp
    ENDIF
    ngwdlim = 0
    DO jk = nlev, 1, -1
      IF (pmean(jk) >= zplim) ngwdlim = jk
    ENDDO
    write(*,'(2(I0,1X),9(ES26.17E3,1X),I0)') nktopg, ngwdtop, tune, ngwdlim
    deallocate(pmean)
  enddo
end program setup_oracle
