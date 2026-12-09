! CAM6 modal aerosol optics oracle (cam_cesm2_1_rel_60, fetched from github.com/ESCOMP/CAM) for
! tests/atmosphere/hydrostatic/unit/test_cam6_aerosol_optics.py.
! VERBATIM: modal_aero_wateruptake.F90:564-832 (modal_aero_kohler, makoh_cubic, makoh_quartic),
!           modal_aer_opt.F90:1552-1619 (binterp).  The driver below copies statement blocks (cited).
! Build: gfortran -O0 -ffree-line-length-none -fno-fast-math cam6_aerosol_optics_oracle.F90 -o o && ./o < cam6_aerosol_optics_oracle_cases.txt
module oracle_core
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  integer, parameter :: pcols = 1, iulog = 6
  real(r8) :: pi, pi43
  real(r8), parameter :: third = 1._r8/3._r8
contains
      subroutine modal_aero_kohler(   &
          rdry_in, hygro, s, rwet_out, im )

! calculates equlibrium radius r of haze droplets as function of
! dry particle mass and relative humidity s using kohler solution
! given in pruppacher and klett (eqn 6-35)

! for multiple aerosol types, assumes an internal mixture of aerosols

      implicit none

! arguments
      integer :: im         ! number of grid points to be processed
      real(r8) :: rdry_in(:)    ! aerosol dry radius (m)
      real(r8) :: hygro(:)      ! aerosol volume-mean hygroscopicity (--)
      real(r8) :: s(:)          ! relative humidity (1 = saturated)
      real(r8) :: rwet_out(:)   ! aerosol wet radius (m)

! local variables
      integer, parameter :: imax=200
      integer :: i, n, nsol

      real(r8) :: a, b
      real(r8) :: p40(imax),p41(imax),p42(imax),p43(imax) ! coefficients of polynomial
      real(r8) :: p30(imax),p31(imax),p32(imax) ! coefficients of polynomial
      real(r8) :: p
      real(r8) :: r3, r4
      real(r8) :: r(im)         ! wet radius (microns)
      real(r8) :: rdry(imax)    ! radius of dry particle (microns)
      real(r8) :: ss            ! relative humidity (1 = saturated)
      real(r8) :: slog(imax)    ! log relative humidity
      real(r8) :: vol(imax)     ! total volume of particle (microns**3)
      real(r8) :: xi, xr

      complex(r8) :: cx4(4,imax),cx3(3,imax)

      real(r8), parameter :: eps = 1.e-4_r8
      real(r8), parameter :: mw = 18._r8
      real(r8), parameter :: pi = 3.14159_r8
      real(r8), parameter :: rhow = 1._r8
      real(r8), parameter :: surften = 76._r8
      real(r8), parameter :: tair = 273._r8
      real(r8), parameter :: third = 1._r8/3._r8
      real(r8), parameter :: ugascon = 8.3e7_r8


!     effect of organics on surface tension is neglected
      a=2.e4_r8*mw*surften/(ugascon*tair*rhow)

      do i=1,im
           rdry(i) = rdry_in(i)*1.0e6_r8   ! convert (m) to (microns)
           vol(i) = rdry(i)**3          ! vol is r**3, not volume
           b = vol(i)*hygro(i)

!          quartic
           ss=min(s(i),1._r8-eps)
           ss=max(ss,1.e-10_r8)
           slog(i)=log(ss)
           p43(i)=-a/slog(i)
           p42(i)=0._r8
           p41(i)=b/slog(i)-vol(i)
           p40(i)=a*vol(i)/slog(i)
!          cubic for rh=1
           p32(i)=0._r8
           p31(i)=-b/a
           p30(i)=-vol(i)
      end do


       do 100 i=1,im

!       if(vol(i).le.1.e-20)then
        if(vol(i).le.1.e-12_r8)then
           r(i)=rdry(i)
           go to 100
        endif

        p=abs(p31(i))/(rdry(i)*rdry(i))
        if(p.lt.eps)then
!          approximate solution for small particles
           r(i)=rdry(i)*(1._r8+p*third/(1._r8-slog(i)*rdry(i)/a))
        else
           call makoh_quartic(cx4(1,i),p43(i),p42(i),p41(i),p40(i),1)
!          find smallest real(r8) solution
           r(i)=1000._r8*rdry(i)
           nsol=0
           do n=1,4
              xr=real(cx4(n,i))
              xi=aimag(cx4(n,i))
              if(abs(xi).gt.abs(xr)*eps) cycle  
              if(xr.gt.r(i)) cycle  
              if(xr.lt.rdry(i)*(1._r8-eps)) cycle  
              if(xr.ne.xr) cycle  
              r(i)=xr
              nsol=n
           end do  
           if(nsol.eq.0)then
              write(iulog,*)   &
               'ccm kohlerc - no real(r8) solution found (quartic)'
              write(iulog,*)'roots =', (cx4(n,i),n=1,4)
              write(iulog,*)'p0-p3 =', p40(i), p41(i), p42(i), p43(i)
              write(iulog,*)'rh=',s(i)
              write(iulog,*)'setting radius to dry radius=',rdry(i)
              r(i)=rdry(i)
!             stop
           endif
        endif

        if(s(i).gt.1._r8-eps)then
!          save quartic solution at s=1-eps
           r4=r(i)
!          cubic for rh=1
           p=abs(p31(i))/(rdry(i)*rdry(i))
           if(p.lt.eps)then
              r(i)=rdry(i)*(1._r8+p*third)
           else
              call makoh_cubic(cx3,p32,p31,p30,im)
!             find smallest real(r8) solution
              r(i)=1000._r8*rdry(i)
              nsol=0
              do n=1,3
                 xr=real(cx3(n,i))
                 xi=aimag(cx3(n,i))
                 if(abs(xi).gt.abs(xr)*eps) cycle  
                 if(xr.gt.r(i)) cycle  
                 if(xr.lt.rdry(i)*(1._r8-eps)) cycle  
                 if(xr.ne.xr) cycle  
                 r(i)=xr
                 nsol=n
              end do  
              if(nsol.eq.0)then
                 write(iulog,*)   &
                  'ccm kohlerc - no real(r8) solution found (cubic)'
                 write(iulog,*)'roots =', (cx3(n,i),n=1,3)
                 write(iulog,*)'p0-p2 =', p30(i), p31(i), p32(i)
                 write(iulog,*)'rh=',s(i)
                 write(iulog,*)'setting radius to dry radius=',rdry(i)
                 r(i)=rdry(i)
!                stop
              endif
           endif
           r3=r(i)
!          now interpolate between quartic, cubic solutions
           r(i)=(r4*(1._r8-s(i))+r3*(s(i)-1._r8+eps))/eps
        endif

  100 continue

! bound and convert from microns to m
      do i=1,im
         r(i) = min(r(i),30._r8) ! upper bound based on 1 day lifetime
         rwet_out(i) = r(i)*1.e-6_r8
      end do

      return
      end subroutine modal_aero_kohler


!-----------------------------------------------------------------------
      subroutine makoh_cubic( cx, p2, p1, p0, im )
!
!     solves  x**3 + p2 x**2 + p1 x + p0 = 0
!     where p0, p1, p2 are real
!
      integer, parameter :: imx=200
      integer :: im
      real(r8) :: p0(imx), p1(imx), p2(imx)
      complex(r8) :: cx(3,imx)

      integer :: i
      real(r8) :: eps, q(imx), r(imx), sqrt3, third
      complex(r8) :: ci, cq, crad(imx), cw, cwsq, cy(imx), cz(imx)

      save eps
      data eps/1.e-20_r8/

      third=1._r8/3._r8
      ci=cmplx(0._r8,1._r8,r8)
      sqrt3=sqrt(3._r8)
      cw=0.5_r8*(-1+ci*sqrt3)
      cwsq=0.5_r8*(-1-ci*sqrt3)

      do i=1,im
      if(p1(i).eq.0._r8)then
!        completely insoluble particle
         cx(1,i)=(-p0(i))**third
         cx(2,i)=cx(1,i)
         cx(3,i)=cx(1,i)
      else
         q(i)=p1(i)/3._r8
         r(i)=p0(i)/2._r8
         crad(i)=r(i)*r(i)+q(i)*q(i)*q(i)
         crad(i)=sqrt(crad(i))

         cy(i)=r(i)-crad(i)
         if (abs(cy(i)).gt.eps) cy(i)=cy(i)**third
         cq=q(i)
         cz(i)=-cq/cy(i)

         cx(1,i)=-cy(i)-cz(i)
         cx(2,i)=-cw*cy(i)-cwsq*cz(i)
         cx(3,i)=-cwsq*cy(i)-cw*cz(i)
      endif
      enddo

      return
      end subroutine makoh_cubic


!-----------------------------------------------------------------------
      subroutine makoh_quartic( cx, p3, p2, p1, p0, im )

!     solves x**4 + p3 x**3 + p2 x**2 + p1 x + p0 = 0
!     where p0, p1, p2, p3 are real
!
      integer, parameter :: imx=200
      integer :: im
      real(r8) :: p0(imx), p1(imx), p2(imx), p3(imx)
      complex(r8) :: cx(4,imx)

      integer :: i
      real(r8) :: third, q(imx), r(imx)
      complex(r8) :: cb(imx), cb0(imx), cb1(imx),   &
                     crad(imx), cy(imx), czero


      czero=cmplx(0.0_r8,0.0_r8,r8)
      third=1._r8/3._r8

      do 10 i=1,im

      q(i)=-p2(i)*p2(i)/36._r8+(p3(i)*p1(i)-4*p0(i))/12._r8
      r(i)=-(p2(i)/6)**3+p2(i)*(p3(i)*p1(i)-4*p0(i))/48._r8   &
       +(4*p0(i)*p2(i)-p0(i)*p3(i)*p3(i)-p1(i)*p1(i))/16

      crad(i)=r(i)*r(i)+q(i)*q(i)*q(i)
      crad(i)=sqrt(crad(i))

      cb(i)=r(i)-crad(i)
      if(cb(i).eq.czero)then
!        insoluble particle
         cx(1,i)=(-p1(i))**third
         cx(2,i)=cx(1,i)
         cx(3,i)=cx(1,i)
         cx(4,i)=cx(1,i)
      else
         cb(i)=cb(i)**third

         cy(i)=-cb(i)+q(i)/cb(i)+p2(i)/6

         cb0(i)=sqrt(cy(i)*cy(i)-p0(i))
         cb1(i)=(p3(i)*cy(i)-p1(i))/(2*cb0(i))

         cb(i)=p3(i)/2+cb1(i)
         crad(i)=cb(i)*cb(i)-4*(cy(i)+cb0(i))
         crad(i)=sqrt(crad(i))
         cx(1,i)=(-cb(i)+crad(i))/2._r8
         cx(2,i)=(-cb(i)-crad(i))/2._r8

         cb(i)=p3(i)/2-cb1(i)
         crad(i)=cb(i)*cb(i)-4*(cy(i)-cb0(i))
         crad(i)=sqrt(crad(i))
         cx(3,i)=(-cb(i)+crad(i))/2._r8
         cx(4,i)=(-cb(i)-crad(i))/2._r8
      endif
   10 continue

      return
      end subroutine makoh_quartic

    subroutine binterp(table,ncol,km,im,jm,x,y,xtab,ytab,ix,jy,t,u,out)

        !     bilinear interpolation of table
        !
        implicit none
        integer im,jm,km,ncol
        real(r8) table(km,im,jm),xtab(im),ytab(jm),out(pcols,km)
        integer i,ix(pcols),ip1,j,jy(pcols),jp1,k,ic,ip1m(pcols),jp1m(pcols),ixc,jyc
        real(r8) x(pcols),dx,t(pcols),y(pcols),dy,u(pcols),tu(pcols),tuc(pcols),tcu(pcols),tcuc(pcols)
        
        if(ix(1).gt.0) go to 30
        if(im.gt.1)then
            do ic=1,ncol
                do i=1,im
                    if(x(ic).lt.xtab(i))go to 10
                enddo
                10 ix(ic)=max0(i-1,1)
                ip1=min(ix(ic)+1,im)
                dx=(xtab(ip1)-xtab(ix(ic)))
                if(abs(dx).gt.1.e-20_r8)then
                    t(ic)=(x(ic)-xtab(ix(ic)))/dx
                else
                    t(ic)=0._r8
                endif
            end do
        else
            ix(:ncol)=1
            t(:ncol)=0._r8
        endif
        if(jm.gt.1)then
            do ic=1,ncol
                do j=1,jm
                    if(y(ic).lt.ytab(j))go to 20
                enddo
                20 jy(ic)=max0(j-1,1)
                jp1=min(jy(ic)+1,jm)
                dy=(ytab(jp1)-ytab(jy(ic)))
                if(abs(dy).gt.1.e-20_r8)then
                    u(ic)=(y(ic)-ytab(jy(ic)))/dy
                else
                    u(ic)=0._r8
                endif
            end do
        else
            jy(:ncol)=1
            u(:ncol)=0._r8
        endif
        30 continue
        do ic=1,ncol
            tu(ic)=t(ic)*u(ic)
            tuc(ic)=t(ic)-tu(ic)
            tcuc(ic)=1._r8-tuc(ic)-u(ic)
            tcu(ic)=u(ic)-tu(ic)
            jp1m(ic)=min(jy(ic)+1,jm)
            ip1m(ic)=min(ix(ic)+1,im)
        enddo
        do ic=1,ncol
            jyc=jy(ic)
            ixc=ix(ic)
            jp1=jp1m(ic)
            ip1=ip1m(ic)
            do k=1,km
                out(ic,k) = tcuc(ic) * table(k,ixc,jyc) + tuc(ic) * table(k,ip1,jyc) + &
                              tu(ic) * table(k,ip1,jp1) + tcu(ic) * table(k,ixc,jp1)
            end do
        end do
        return
    end subroutine binterp
end module oracle_core

! ---------------------------------------------------------------------------
! Driver (not verbatim): one cell at a time (pcols = ncol = 1), one mode per case.
! Statement blocks copied from cam_cesm2_1_rel_60:
!   calcsize : modal_aero_calcsize.F90:1350-1394 (modal_aero_calcsize_diag)
!   calcdry  : modal_aero_calcsize.F90 modal_aero_calcdry (hygro, naer, dryvol, dryrad)
!   rh       : modal_aero_wateruptake.F90:395-409
!   uptake   : modal_aero_wateruptake.F90:510-561 (modal_strat_sulfate = .false. branch)
!              and :425-426 (dgncur_awet, qaerwat)
!   SW optics: modal_aer_opt.F90:776-875, 1098-1103 (modal_aero_sw), size: 1512-1548
!   LW optics: modal_aer_opt.F90:1270-1340 (modal_aero_lw)
! qs is an input (CAM qsat_water evaluated by the caller).
program cam6_aerosol_optics_oracle
  use oracle_core
  implicit none
  integer, parameter :: nsw = 14, nlw = 16, ncoef = 5, prefr = 7, prefi = 10, maxspec = 6
  integer :: ncase, icase, mode, nlev, nspec, k, l, isw, ilw, nc, i
  real(r8) :: sigmag, dgnum, dgnumlo, dgnumhi, rhcrystal, rhdeliques
  real(r8) :: dens(maxspec), hyg(maxspec)
  real(r8) :: srefr_sw(maxspec,nsw), srefi_sw(maxspec,nsw), srefr_lw(maxspec,nlw), srefi_lw(maxspec,nlw)
  real(r8) :: wr_sw(nsw), wi_sw(nsw), wr_lw(nlw), wi_lw(nlw)
  complex(r8) :: specrefindex_sw(maxspec,nsw), specrefindex_lw(maxspec,nlw), crefwsw(nsw), crefwlw(nlw)
  real(r8) :: refrtabsw(prefr,nsw), refitabsw(prefi,nsw), refrtablw(prefr,nlw), refitablw(prefi,nlw)
  real(r8) :: extpsw(ncoef,prefr,prefi,nsw), abspsw(ncoef,prefr,prefi,nsw), asmpsw(ncoef,prefr,prefi,nsw)
  real(r8) :: absplw(ncoef,prefr,prefi,nlw)
  real(r8) :: specmmr(maxspec), mode_num, qs, h2ommr, cldn, mass
  ! calcsize / calcdry
  real(r8) :: dryvol_a, alnsg, dumfac, voltonumblo, voltonumbhi, v2nxx, v2nyy, dgnxx, dgnyy
  real(r8) :: drv_a, num_a0, num_a, dgncur_a, dryvolmr, hygro, v2ncur_a, naer, dryvol, dryrad, dumb
  ! rh / uptake
  real(r8) :: rh, hystfac, wetrad(1), wetvol, wtrvol, dgncur_awet, qaerwat
  real(r8) :: rdry1(1), hyg1(1), rh1(1)
  ! optics
  real(r8) :: xrmin, xrmax, explnsigma, radsurf, logradsurf, xrad, cheb(ncoef)
  real(r8) :: vol, dryvolo, watervol, wetvolo, refr(1), refi(1)
  complex(r8) :: crefin
  integer :: itab(1), jtab(1)
  real(r8) :: ttab(1), utab(1), cext(1,ncoef), cabs(1,ncoef), casm(1,ncoef)
  real(r8) :: pext, pabs, pasm, palb, dopaer
  real(r8) :: tau(nsw), tau_w(nsw), tau_w_g(nsw), tau_w_f(nsw), tlw(nlw)
  real(r8), parameter :: rhoh2o = 1.0e3_r8

  pi = 4.0_r8*atan(1.0_r8)
  pi43 = pi*4.0_r8/3.0_r8
  xrmin = log(0.01e-6_r8)
  xrmax = log(25.e-6_r8)
  read(*,*) ncase
  do icase = 1, ncase
    read(*,*) mode, nlev, nspec
    read(*,*) sigmag, dgnum, dgnumlo, dgnumhi, rhcrystal, rhdeliques
    read(*,*) dens(1:nspec)
    read(*,*) hyg(1:nspec)
    do l = 1, nspec
      read(*,*) srefr_sw(l,:)
      read(*,*) srefi_sw(l,:)
      read(*,*) srefr_lw(l,:)
      read(*,*) srefi_lw(l,:)
      do i = 1, nsw
        specrefindex_sw(l,i) = cmplx(srefr_sw(l,i), abs(srefi_sw(l,i)), kind=r8)
      end do
      do i = 1, nlw
        specrefindex_lw(l,i) = cmplx(srefr_lw(l,i), abs(srefi_lw(l,i)), kind=r8)
      end do
    end do
    read(*,*) wr_sw
    read(*,*) wi_sw
    read(*,*) wr_lw
    read(*,*) wi_lw
    do i = 1, nsw
      crefwsw(i) = cmplx(wr_sw(i), abs(wi_sw(i)), kind=r8)
    end do
    do i = 1, nlw
      crefwlw(i) = cmplx(wr_lw(i), abs(wi_lw(i)), kind=r8)
    end do
    read(*,*) refrtabsw
    read(*,*) refitabsw
    read(*,*) refrtablw
    read(*,*) refitablw
    read(*,*) extpsw
    read(*,*) abspsw
    read(*,*) asmpsw
    read(*,*) absplw
    do k = 1, nlev
      read(*,*) specmmr(1:nspec), mode_num, qs, h2ommr, cldn, mass
      ! ---------------- calcsize_diag
      dgncur_a = dgnum
      dryvol_a = 0.0_r8
      do l = 1, nspec
        dryvol_a = dryvol_a + max(0.0_r8, specmmr(l))*(1.0_r8/dens(l))
      end do
      alnsg  = log( sigmag )
      dumfac = exp(4.5_r8*alnsg**2)*pi/6.0_r8
      voltonumblo = 1._r8 / ( (pi/6._r8)*(dgnumlo**3)*exp(4.5_r8*alnsg**2) )
      voltonumbhi = 1._r8 / ( (pi/6._r8)*(dgnumhi**3)*exp(4.5_r8*alnsg**2) )
      v2nxx = voltonumbhi
      v2nyy = voltonumblo
      dgnxx = dgnumhi
      dgnyy = dgnumlo
      drv_a = dryvol_a
      num_a0 = mode_num
      num_a = max( 0.0_r8, num_a0 )
      if (drv_a > 0.0_r8) then
         if (num_a <= drv_a*v2nxx) then
            dgncur_a = dgnxx
         else if (num_a >= drv_a*v2nyy) then
            dgncur_a = dgnyy
         else
            dgncur_a = (drv_a/(dumfac*num_a))**third
         end if
      end if
      ! ---------------- calcdry
      dryvolmr = 0._r8
      hygro = 0._r8
      do l = 1, nspec
         dumb = specmmr(l)/dens(l)
         dryvolmr = dryvolmr + dumb
         hygro = hygro + dumb*hyg(l)
      end do
      if (dryvolmr > 1.0e-30_r8) then
         hygro = hygro/dryvolmr
      else
         hygro = hyg(1)
      end if
      v2ncur_a = 1._r8 / ( (pi/6._r8)*(dgncur_a**3._r8)*exp(4.5_r8*alnsg**2._r8) )
      naer = dryvolmr*v2ncur_a
      dryvol = 1.0_r8/v2ncur_a
      dryrad = (dryvol/pi43)**third
      ! ---------------- rh
      if (qs > h2ommr) then
         rh = h2ommr/qs
      else
         rh = 0.98_r8
      endif
      rh = max(rh, 0.0_r8)
      rh = min(rh, 0.98_r8)
      if (cldn .lt. 1.0_r8) then
         rh = (rh - cldn) / (1.0_r8 - cldn)  ! clear portion
      end if
      rh = max(rh, 0.0_r8)
      ! ---------------- wateruptake_sub (non-strat branch)
      hystfac = 1.0_r8 / max(1.0e-5_r8, (rhdeliques - rhcrystal))
      rdry1(1) = dryrad
      hyg1(1) = hygro
      rh1(1) = rh
      call modal_aero_kohler(rdry1, hyg1, rh1, wetrad, 1)
      wetrad(1) = max(wetrad(1), dryrad)
      wetvol = pi43*wetrad(1)**3
      wetvol = max(wetvol, dryvol)
      wtrvol = wetvol - dryvol
      wtrvol = max(wtrvol, 0.0_r8)
      if (rh < rhcrystal) then
         wetrad(1) = dryrad
         wetvol = dryvol
         wtrvol = 0.0_r8
      else if (rh < rhdeliques) then
         wtrvol = wtrvol*hystfac*(rh - rhcrystal)
         wtrvol = max(wtrvol, 0.0_r8)
         wetvol = dryvol + wtrvol
         wetrad(1) = (wetvol/pi43)**third
      end if
      dgncur_awet = dgncur_a * (wetrad(1)/dryrad)
      qaerwat     = rhoh2o*naer*wtrvol
      ! ---------------- modal_size_parameters
      alnsg = log(sigmag)
      explnsigma = exp(2.0_r8*alnsg*alnsg)
      radsurf = 0.5_r8*dgncur_awet*explnsigma
      logradsurf = log(radsurf)
      xrad = max(logradsurf,xrmin)
      xrad = min(xrad,xrmax)
      xrad = (2._r8*xrad-xrmax-xrmin)/(xrmax-xrmin)
      cheb(1) = 1._r8
      cheb(2) = xrad
      do nc = 3, ncoef
         cheb(nc) = 2._r8*xrad*cheb(nc-1)-cheb(nc-2)
      end do
      ! ---------------- modal_aero_sw
      do isw = 1, nsw
         crefin = (0._r8, 0._r8)
         dryvolo = 0._r8
         do l = 1, nspec
            vol      = specmmr(l)/dens(l)
            dryvolo  = dryvolo + vol
            crefin   = crefin + vol*specrefindex_sw(l,isw)
         end do
         watervol = qaerwat/rhoh2o
         wetvolo = watervol + dryvolo
         if (watervol < 0._r8) then
            watervol = 0._r8
            wetvolo = dryvolo
         end if
         crefin = crefin + watervol*crefwsw(isw)
         crefin = crefin/max(wetvolo,1.e-60_r8)
         refr(1)   = real(crefin)
         refi(1)   = abs(aimag(crefin))
         itab(1) = 0
         call binterp(extpsw(:,:,:,isw), 1, ncoef, prefr, prefi, &
                      refr, refi, refrtabsw(:,isw), refitabsw(:,isw), &
                      itab, jtab, ttab, utab, cext)
         call binterp(abspsw(:,:,:,isw), 1, ncoef, prefr, prefi, &
                      refr, refi, refrtabsw(:,isw), refitabsw(:,isw), &
                      itab, jtab, ttab, utab, cabs)
         call binterp(asmpsw(:,:,:,isw), 1, ncoef, prefr, prefi, &
                      refr, refi, refrtabsw(:,isw), refitabsw(:,isw), &
                      itab, jtab, ttab, utab, casm)
         if (logradsurf .le. xrmax) then
            pext = 0.5_r8*cext(1,1)
            do nc = 2, ncoef
               pext = pext + cheb(nc)*cext(1,nc)
            enddo
            pext = exp(pext)
         else
            pext = 1.5_r8/(radsurf*rhoh2o) ! geometric optics
         endif
         pext = pext*wetvolo*rhoh2o
         pabs = 0.5_r8*cabs(1,1)
         pasm = 0.5_r8*casm(1,1)
         do nc = 2, ncoef
            pabs = pabs + cheb(nc)*cabs(1,nc)
            pasm = pasm + cheb(nc)*casm(1,nc)
         enddo
         pabs = pabs*wetvolo*rhoh2o
         pabs = max(0._r8,pabs)
         pabs = min(pext,pabs)
         palb = 1._r8-pabs/max(pext,1.e-40_r8)
         dopaer = pext*mass
         tau(isw)     = dopaer
         tau_w(isw)   = dopaer*palb
         tau_w_g(isw) = dopaer*palb*pasm
         tau_w_f(isw) = dopaer*palb*pasm*pasm
      end do
      ! ---------------- modal_aero_lw (same cheby: log(0.5 dgnumwet) + 2 ln^2 sigma)
      xrad = log(0.5_r8*dgncur_awet) + 2.0_r8*alnsg*alnsg
      xrad = max(xrad, xrmin)
      xrad = min(xrad, xrmax)
      xrad = (2*xrad-xrmax-xrmin)/(xrmax-xrmin)
      cheb(1) = 1.0_r8
      cheb(2) = xrad
      do nc = 3, ncoef
         cheb(nc) = 2.0_r8*xrad*cheb(nc-1)-cheb(nc-2)
      end do
      do ilw = 1, nlw
         crefin = (0._r8, 0._r8)
         dryvolo = 0._r8
         do l = 1, nspec
            vol     = specmmr(l)/dens(l)
            dryvolo = dryvolo + vol
            crefin  = crefin + vol*specrefindex_lw(l,ilw)
         end do
         watervol = qaerwat/rhoh2o
         wetvolo  = watervol + dryvolo
         if (watervol < 0.0_r8) then
            watervol = 0._r8
            wetvolo  = dryvolo
         end if
         crefin = crefin + watervol*crefwlw(ilw)
         if (wetvolo > 1.e-40_r8) crefin = crefin/wetvolo
         refr(1) = real(crefin)
         refi(1) = aimag(crefin)
         itab(1) = 0
         call binterp(absplw(:,:,:,ilw), 1, ncoef, prefr, prefi, &
                      refr, refi, refrtablw(:,ilw), refitablw(:,ilw), &
                      itab, jtab, ttab, utab, cabs)
         pabs = 0.5_r8*cabs(1,1)
         do nc = 2, ncoef
            pabs = pabs + cheb(nc)*cabs(1,nc)
         end do
         pabs   = pabs*wetvolo*rhoh2o
         pabs   = max(0._r8,pabs)
         tlw(ilw) = pabs*mass
      end do
      write(*,'(8es25.16e3)') rh, dgncur_a, dryrad, hygro, wetrad(1), wtrvol, dgncur_awet, qaerwat
      write(*,'(14es25.16e3)') tau
      write(*,'(14es25.16e3)') tau_w
      write(*,'(14es25.16e3)') tau_w_g
      write(*,'(14es25.16e3)') tau_w_f
      write(*,'(16es25.16e3)') tlw
    end do
  end do
end program cam6_aerosol_optics_oracle
