! CAM6 cam6-physics gw_rdg_nl as resolved by bld/build-namelist at
! cam_cesm2_1_rel_60 (a03b84b7): gw_rdg_do_divstream .true. (build-namelist
! :3227) -> gw_rdg_Fr_c 1.0 and gw_rdg_do_backward_compat .false.
! (:3343-3345); every other value from bld/namelist_files/namelist_defaults_cam.xml
! :528-539; gw_rdg_do_vdiff keeps its module default .true. (gw_rdg.F90).
&gw_rdg_nl
 gw_rdg_do_divstream = .true.
 gw_rdg_C_BetaMax_DS = 0.0d0
 gw_rdg_C_GammaMax = 2.0d0
 gw_rdg_Frx0 = 2.0d0
 gw_rdg_Frx1 = 3.0d0
 gw_rdg_C_BetaMax_SM = 2.0d0
 gw_rdg_Fr_c = 1.0d0
 gw_rdg_do_smooth_regimes = .false.
 gw_rdg_do_adjust_tauoro = .true.
 gw_rdg_do_backward_compat = .false.
 gw_rdg_orohmin = 0.01d0
 gw_rdg_orovmin = 1.0d-3
 gw_rdg_orostratmin = 0.002d0
 gw_rdg_orom2min = 0.1d0
 gw_rdg_do_vdiff = .true.
/
