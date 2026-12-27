! ICON release-2026.10. Run the source routines in a CPU library.
MODULE oracle_wrapper
  USE ISO_C_BINDING, ONLY: c_int, c_double
  USE mo_physical_constants, ONLY: amd, amo3
  USE mo_lcariolle, ONLY: t_avi, t_time_interpolation, pvi, nlatx, nlevx, nmonthx, &
    lcariolle_init, lcariolle_init_o3, lcariolle_lat_intp_li, lcariolle_pres_intp_li, &
    lcariolle_o3_column, lcariolle_do3dt
  USE mo_read_interface, ONLY: table, lat, pressure_hpa
  IMPLICIT NONE
CONTAINS
  SUBROUTINE oracle_cariolle(ncol, nlev, m1, m2, w1, w2, g, coeff, rlat_deg, plev, &
      cell_lat, p_full, p_half, temp, ozone, mu0, padded, geometry, delta_lat, &
      lat_weights, lat_indices, p_weights, p_indices, vmr, vmr2molm2, &
      init_o3, column, column_up, source, tendency) BIND(C, name="oracle_cariolle")
    INTEGER(c_int), VALUE, INTENT(IN) :: ncol, nlev, m1, m2
    REAL(c_double), VALUE, INTENT(IN) :: w1, w2, g
    REAL(c_double), INTENT(IN) :: coeff(nmonthx,nlevx,nlatx,8), rlat_deg(nlatx), plev(nlevx)
    REAL(c_double), TARGET, INTENT(IN) :: cell_lat(ncol), p_full(ncol,nlev), temp(ncol,nlev)
    REAL(c_double), INTENT(IN) :: p_half(ncol,nlev+1), ozone(ncol,nlev), mu0(ncol)
    REAL(c_double), INTENT(OUT) :: padded(0:nlatx+1,nlevx,0:nmonthx+1,8), geometry(0:nlatx+1), delta_lat
    REAL(c_double), INTENT(OUT) :: lat_weights(ncol,2), p_weights(ncol,nlev,2)
    INTEGER(c_int), INTENT(OUT) :: lat_indices(ncol,2), p_indices(ncol,nlev,2)
    REAL(c_double), TARGET, INTENT(OUT) :: vmr(ncol,nlev), vmr2molm2(ncol,nlev)
    REAL(c_double), INTENT(OUT) :: init_o3(ncol,nlev), column(ncol,nlev), column_up(ncol,nlev), &
      source(ncol,nlev), tendency(ncol,nlev)
    LOGICAL, TARGET :: lday(ncol)
    TYPE(t_avi) :: avi
    TYPE(t_time_interpolation) :: weights
    REAL(c_double) :: mair(ncol,nlev)

    table = coeff
    lat = rlat_deg
    pressure_hpa = plev / 100._c_double
    CALL lcariolle_init()
    ! The repo supplies Pa directly. Avoid a synthetic Pa -> hPa -> Pa round trip.
    pvi%plev = plev
    padded(:,:,:,1) = pvi%a1
    padded(:,:,:,2) = pvi%a2
    padded(:,:,:,3) = pvi%a3
    padded(:,:,:,4) = pvi%a4
    padded(:,:,:,5) = pvi%a5
    padded(:,:,:,6) = pvi%a6
    padded(:,:,:,7) = pvi%a7
    padded(:,:,:,8) = pvi%a8
    geometry = pvi%rlat
    delta_lat = pvi%delta_lat
    weights = t_time_interpolation(m1, m2, w1, w2)

    ! mo_interface_aes_car.f90:89,105-106,114,163. Hydrostatic mair = dp/g.
    mair = (p_half(:,2:) - p_half(:,:nlev)) / g
    vmr = ozone * amd / amo3
    vmr2molm2 = mair / amd * 1.e3_c_double
    lday = mu0 > 1.e-3_c_double
    avi = t_avi(temp, vmr2molm2, p_full, vmr, lday, cell_lat, .TRUE.)

    CALL lcariolle_lat_intp_li(1, ncol, ncol, cell_lat, nlatx, pvi%rlat, pvi%delta_lat, &
      pvi%l_lat_sn, lat_weights(:,1), lat_weights(:,2), lat_indices(:,1), lat_indices(:,2))
    CALL lcariolle_pres_intp_li(1, ncol, ncol, nlev, p_full, nlevx, pvi%plev, &
      p_weights(:,:,1), p_weights(:,:,2), p_indices(:,:,1), p_indices(:,:,2))
    CALL lcariolle_init_o3(1, ncol, ncol, nlev, weights, avi, init_o3)
    CALL lcariolle_o3_column(1, ncol, ncol, nlev, vmr, vmr2molm2, .TRUE., column)
    CALL lcariolle_o3_column(1, ncol, ncol, nlev, vmr, vmr2molm2, .FALSE., column_up)
    CALL lcariolle_do3dt(1, ncol, ncol, nlev, weights, avi, source)
    tendency = source * amo3 / amd
  END SUBROUTINE
END MODULE
