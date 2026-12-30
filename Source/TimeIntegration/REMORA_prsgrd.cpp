#include <REMORA.H>

#include <limits>

using namespace amrex;

namespace {
// a+b for the harmonic means 2ab/(a+b) below. They are used only where 2ab > eps, so a and b
// have the same sign and this equals a+b. It is never zero, because optimized GCC builds
// (AMReX adds -fno-trapping-math) also compute a guarded division where its guard is false,
// and 0/0 there would stop a run with amrex.fpe_trap_invalid on.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real same_sign_sum (Real a, Real b)
{
    return amrex::Math::copysign(amrex::Math::abs(a) + amrex::Math::abs(b)
                                 + std::numeric_limits<Real>::min(), a);
}

#ifdef AMREX_USE_CUDA
// Density and height slopes at a cell center.
struct Slopes
{
    Real dr, dz;
};

/** Hydrostatic reconstruction between neighboring centers. Keep the
 *  contractions of the separate CUDA pressure and face kernels. */
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real reconstruction (Real r1, Real r0, Real z1, Real z0,
                     Slopes high, Slopes low) noexcept
{
    const Real c12 = one/Real(12.0);
    const Real dr = std::fma(-c12, high.dr + low.dr, r1-r0);
    const Real dz = std::fma(-c12, high.dz + low.dz, z1-z0);
    const Real corr = std::fma(high.dr-low.dr, dz, -(high.dz-low.dz)*dr);
    return std::fma(r1+r0, z1-z0, -Real(0.2)*corr);
}

/** Pressure-gradient contribution on a u or v face. The two neighboring
 *  slopes need three masked differences in the face-normal direction. */
template <int Dir>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real pressure_face (int i, int j, int k, Real half_g,
                    Array4<Real const> const& rho, Array4<Real const> const& z,
                    Array4<Real const> const& Hz, Array4<Real const> const& p,
                    Array4<Real const> const& mask, Array4<Real const> const& length) noexcept
{
    constexpr int x = Dir == 0, y = Dir == 1;
    const auto slope = [] (Real lo, Real hi) noexcept
    {
        const Real twice = two*lo*hi;
        return twice > Real(1.0e-10) ? twice*(one/same_sign_sum(hi,lo)) : zero;
    };
    const auto diff = [=] (int a, int b) noexcept -> Slopes
    {
        const Real m = mask(a,b,0);
        return {(rho(a,b,k)-rho(a-x,b-y,k))*m, (z(a,b,k)-z(a-x,b-y,k))*m};
    };
    const auto l = diff(i-x,j-y);
    const auto m = diff(i,j);
    const auto h = diff(i+x,j+y);
    const Slopes low{slope(l.dr,m.dr), slope(l.dz,m.dz)};
    const Slopes high{slope(m.dr,h.dr), slope(m.dz,h.dz)};
    const Real thick = Real(0.5)*(Hz(i,j,k)+Hz(i-x,j-y,k));
    const Real value = reconstruction(rho(i,j,k),rho(i-x,j-y,k),z(i,j,k),z(i-x,j-y,k),high,low);
    return length(i,j,0)*thick*std::fma(-half_g,value,p(i-x,j-y,k)-p(i,j,k));
}
#endif
}

/**
 * @param[in   ] phi_bx   tilebox
 * @param[in   ] phi_gbx  grownbox
 * @param[in   ] utbx     u-nodal tilebox
 * @param[in   ] vtbx     v-nodal tilebox
 * @param[  out] ru       u-velocity RHS
 * @param[  out] rv       v-velocity RHS
 * @param[in   ] om_v     om_v metric at v points
 * @param[in   ] on_u     on_u metric at u points
 * @param[in   ] rho      density
 * @param        FC       temporary
 * @param[in   ] Hz       vertical cell height
 * @param[in   ] z_r      z coordinates at rho points
 * @param[in   ] z_w      z coordinates at w points
 * @param[in   ] msku     land-sea mask on u-points
 * @param[in   ] mskv     land-sea mask on v-points
 * @param[in   ] nrhs     index of RHS component
 * @param[in   ] N        number of vertical levels
 */
void
REMORA::prsgrd (const Box& phi_bx, const Box& phi_gbx,
               const Box& utbx, const Box& vtbx,
               const Array4<Real      >& ru,
               const Array4<Real      >& rv,
               const Array4<Real const>& on_u,
               const Array4<Real const>& om_v,
               const Array4<Real const>& rho,
               const Array4<Real      >& FC,
               const Array4<Real const>& Hz,
               const Array4<Real const>& z_r,
               const Array4<Real const>& z_w,
               const Array4<Real const>& msku,
               const Array4<Real const>& mskv,
               const int nrhs, const int N)
{
    BL_PROFILE("REMORA::prsgrd()");
    auto phi_bxD=phi_bx;
    phi_bxD.makeSlab(2,0);
    auto phi_gbxD=phi_gbx & phi_bx;
    phi_gbxD.makeSlab(2,0);
    Box phi_ubx = surroundingNodes(phi_bx,0);
    Box phi_vbx = surroundingNodes(phi_bx,1);

    const Real OneFifth = Real(0.2);
    const Real OneTwelfth = one/Real(12.0);
    const Real eps = Real(1.0e-10);
    Real GRho     = solverChoice.g/solverChoice.rho0;
    Real GRho0    = Real(1000.0) * GRho;
    Real HalfGRho = Real(0.5)    * GRho;

#ifdef AMREX_USE_CUDA
    if (Gpu::inLaunchRegion() && N >= 1) {
        // A column needs the current and preceding differences and the
        // already integrated pressure. Only pressure crosses thread boundaries.
        FArrayBox pressure(phi_bx, 1, The_Async_Arena());
        const auto P = pressure.array();
        ParallelFor(phi_bxD, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            Real r = rho(i,j,N);
            Real z = z_r(i,j,N);
            Real dr = r-rho(i,j,N-1);
            Real dz = z-z_r(i,j,N-1);
            const Real surface = z_w(i,j,N+1);
            const Real anomaly = std::fma(Real(0.5)*dr*(surface-z), one/dz, r);
            Real p = std::fma(GRho0, surface, GRho*anomaly*(surface-z));
            P(i,j,N) = p;

            Slopes upper{};
            for (int k = N; k >= 0; --k) {
                const Real r0 = rho(i,j,k);
                const Real z0 = z_r(i,j,k);
                const Real dr0 = k > 0 ? r0-rho(i,j,k-1) : dr;
                const Real dz0 = k > 0 ? z0-z_r(i,j,k-1) : dz;
                const Real cff = two*dr*dr0;
                const Slopes lower{cff > eps ? cff/same_sign_sum(dr,dr0) : zero,
                                   two*dz*dz0/(dz+dz0)};
                if (k < N) {
                    p = std::fma(HalfGRho, reconstruction(r,r0,z,z0,upper,lower), p);
                    P(i,j,k) = p;
                }
                r = r0;
                z = z0;
                dr = dr0;
                dz = dz0;
                upper = lower;
            }
        });
        const auto p = pressure.const_array();
        ParallelFor(utbx, vtbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            ru(i,j,k,nrhs) = pressure_face<0>(i,j,k,HalfGRho,rho,z_r,Hz,p,msku,on_u);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            rv(i,j,k,nrhs) = pressure_face<1>(i,j,k,HalfGRho,rho,z_r,Hz,p,mskv,om_v);
        });
        return;
    }
#endif

    int ncomp = 0;
    int P_comp = ncomp++;
    int aux_comp = ncomp++;
    int dR_comp = ncomp++;
    int dZ_comp = ncomp++;
    int dRx_comp = ncomp++;
    int dZx_comp = ncomp++;

    FArrayBox fab(grow(phi_bx,IntVect(1,1,0)),ncomp,The_Async_Arena());

    auto P=  fab.array(P_comp);
    auto aux=fab.array(aux_comp);
    auto dR= fab.array(dR_comp);
    auto dZ= fab.array(dZ_comp);
    auto dRx=fab.array(dRx_comp);
    auto dZx=fab.array(dZx_comp);

    // Derivatives in the z direction
    ParallelFor(phi_bx,
    [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        if(k>=0&&k<N) {
            dR(i,j,k)=rho(i,j,k+1)-rho(i,j,k);
            dZ(i,j,k)=z_r(i,j,k+1)-z_r(i,j,k);
        } else {
            dR(i,j,N)=rho(i,j,N)-rho(i,j,N-1);
            dZ(i,j,N)=z_r(i,j,N)-z_r(i,j,N-1);
        }
    });

    // The column loops below run level by level as ParallelFor(slab, levels), so on the
    // CPU the loop over i vectorizes. This one goes from the top down, so dR(k-1) and
    // dZ(k-1) still hold the differences when level k reads them.
    ParallelFor(phi_bxD, N+1,
    [=] AMREX_GPU_DEVICE (int i, int j, int , int kk)
    {
        const int k = N - kk;
        Real cff= k>0 ? two*dR(i,j,k)*dR(i,j,k-1) : two*dR(i,j,k)*dR(i,j,k);
        Real sum = k>0 ? same_sign_sum(dR(i,j,k),dR(i,j,k-1)) : same_sign_sum(dR(i,j,k),dR(i,j,k));
        dR(i,j,k)= cff>eps ? cff/sum : zero;
        dZ(i,j,k)= k>0 ? two*dZ(i,j,k)*dZ(i,j,k-1)/(dZ(i,j,k)+dZ(i,j,k-1)) :
                         two*dZ(i,j,k)*dZ(i,j,k)/(dZ(i,j,k)+dZ(i,j,k));
    });

    // Integrate the pressure down from the surface
    ParallelFor(phi_bxD, N+1,
    [=] AMREX_GPU_DEVICE (int i, int j, int , int kk)
    {
        const int k = N - kk;
        if (k == N) {
            Real cff1=one/(z_r(i,j,N)-z_r(i,j,N-1));
            Real cff2=Real(0.5)*(rho(i,j,N)-rho(i,j,N-1))*(z_w(i,j,N+1)-z_r(i,j,N))*cff1;

            P(i,j,N)=GRho0*z_w(i,j,N+1)+GRho*(rho(i,j,N)+cff2)*(z_w(i,j,N+1)-z_r(i,j,N));
        } else {
            Real rho_diff = rho(i,j,k+1)-rho(i,j,k) - OneTwelfth* (dR(i,j,k+1)+dR(i,j,k));
            Real   z_diff = z_r(i,j,k+1)-z_r(i,j,k) - OneTwelfth* (dZ(i,j,k+1)+dZ(i,j,k));
            Real   rz_avg = (rho(i,j,k+1)+rho(i,j,k)) * (z_r(i,j,k+1)-z_r(i,j,k));

            P(i,j,k) = P(i,j,k+1) + HalfGRho * ( rz_avg -
                          OneFifth* ( (dR(i,j,k+1)-dR(i,j,k)) *  z_diff -
                                      (dZ(i,j,k+1)-dZ(i,j,k)) * rho_diff ) );
        }
    });

    //This should be nodal
    // Derivatives in the x direction
    ParallelFor(phi_ubx,
    [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        FC(i,j,k)=(rho(i,j,k)-rho(i-1,j,k)) * msku(i,j,0);
        aux(i,j,k)=(z_r(i,j,k)-z_r(i-1,j,k)) * msku(i,j,0);
    });

    //This should be nodal aux and FC need wider boxes above
    //dZx and dRx may have index mismatch issues at k=2 and k=N
    ParallelFor(phi_bx,
    [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        Real cff= two*aux(i,j,k)*aux(i+1,j,k);
        Real cff1= one/same_sign_sum(aux(i+1,j,k),aux(i,j,k));
        dZx(i,j,k)= cff>eps ? cff*cff1 : zero;
        Real cff2= two*FC(i,j,k)*FC(i+1,j,k);
        Real cff3= one/same_sign_sum(FC(i,j,k),FC(i+1,j,k));
        dRx(i,j,k)= cff2>eps ? cff2*cff3 : zero;
    });

    //This should be nodal aux and FC need wider boxes above
    ParallelFor(utbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        Real rho_diff   = rho(i,j,k)-rho(i-1,j,k)- OneTwelfth* (dRx(i,j,k)+dRx(i-1,j,k));
        Real z_r_diff   = z_r(i,j,k)-z_r(i-1,j,k)- OneTwelfth* (dZx(i,j,k)+dZx(i-1,j,k));
        Real   Hz_avg   = Real(0.5) * (Hz(i,j,k)+Hz(i-1,j,k));

        ru(i,j,k,nrhs) = on_u(i,j,0) * Hz_avg * (
                        P(i-1,j,k) - P(i,j,k) - HalfGRho *
                        ( (rho(i,j,k)+rho(i-1,j,k))*(z_r(i,j,k)-z_r(i-1,j,k))-
                          OneFifth * ( (dRx(i,j,k)-dRx(i-1,j,k)) * z_r_diff -
                                       (dZx(i,j,k)-dZx(i-1,j,k)) * rho_diff ) ) );
    });

    //This should be nodal
    ParallelFor(phi_vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        FC(i,j,k)= (rho(i,j,k)-rho(i,j-1,k)) * mskv(i,j,0);
        aux(i,j,k)= (z_r(i,j,k)-z_r(i,j-1,k)) * mskv(i,j,0);
    });

    //This should be nodal aux and FC need wider boxes above
    //dZx and dRx may have index mismatch issues at k=2 and k=N
    ParallelFor(phi_bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        Real cff= two*aux(i,j,k)*aux(i,j+1,k);
        Real cff1= one/same_sign_sum(aux(i,j+1,k),aux(i,j,k));
        dZx(i,j,k)= cff>eps ? cff*cff1 : zero;
        Real cff2= two*FC(i,j,k)*FC(i,j+1,k);
        Real cff3= one/same_sign_sum(FC(i,j,k),FC(i,j+1,k));
        dRx(i,j,k)= cff2>eps ? cff2*cff3 : zero;
    });

    //This should be nodal aux and FC need wider boxes above
    ParallelFor(vtbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        Real rho_diff   = rho(i,j,k)-rho(i,j-1,k)- OneTwelfth* (dRx(i,j,k)+dRx(i,j-1,k));
        Real z_r_diff   = z_r(i,j,k)-z_r(i,j-1,k)- OneTwelfth* (dZx(i,j,k)+dZx(i,j-1,k));
        Real   Hz_avg   = Real(0.5) * (Hz(i,j,k)+Hz(i,j-1,k));

        rv(i,j,k,nrhs) = om_v(i,j,0) * Hz_avg * (
                        P(i,j-1,k) - P(i,j,k) - HalfGRho *
                        ( (rho(i,j,k)+rho(i,j-1,k))*(z_r(i,j,k)-z_r(i,j-1,k))-
                          OneFifth * ( (dRx(i,j,k)-dRx(i,j-1,k)) * z_r_diff -
                                       (dZx(i,j,k)-dZx(i,j-1,k)) * rho_diff ) ) );
    });
}
