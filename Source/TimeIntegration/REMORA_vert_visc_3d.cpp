#include <REMORA.H>

using namespace amrex;

namespace {

/** Average of a cell-centered field onto the u-face (IOFF = 1), the v-face (JOFF = 1), or
 *  its value at the cell center for tracers (both 0), which equals 0.5*(a+a) exactly
 *  unless a+a overflows. */
template <int IOFF, int JOFF>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real face_avg (Array4<Real const> const& a, int i, int j, int k) noexcept
{
    if constexpr (IOFF == 0 && JOFF == 0) {
        return a(i,j,k);
    } else {
        return Real(0.5) * (a(i-IOFF,j-JOFF,k) + a(i,j,k));
    }
}

/** remora.implicit_bdrag: 1/(1 + dt r/Hz0) for the bottom layer, with the drag rate
 *  r = bstr/u_old (Cd|u_b| for quadratic drag); 1 where the old bottom velocity is zero. */
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real implicit_drag_factor (Real bstr, Real ub, Real dt, Real oHz0) noexcept
{
    const Real r = (std::abs(ub) > Real(1.0e-12)) ? amrex::max(Real(0.0), bstr / ub) : Real(0.0);
    return Real(1.0) / (Real(1.0) + dt * r * oHz0);
}

}

/**
 * Time-steps vertical viscosity (or diffusivity, for tracers) implicitly with a
 * tridiagonal solve in each column. Corresponds to the vertical viscosity part of
 * step3d_uv.F and the vertical diffusion part of step3d_t.F in ROMS.
 *
 * @param[in   ] phi_bx     box to update on
 * @param[in   ] ioff       x-direction offset: 1 for u, 0 otherwise
 * @param[in   ] joff       y-direction offset: 1 for v, 0 otherwise
 * @param[inout] phi        velocity (u or v) or tracer
 * @param[in   ] Hz         vertical height of cells
 * @param[in   ] Akv        vertical viscosity or diffusivity coefficient
 * @param[in   ] nnew       index of time step to update
 * @param[in   ] N          number of vertical levels
 * @param[in   ] dt_lev     time step at this refinement level
 * @param[in   ] bstr       bottom stress (u or v), read only when drag_implicit
 * @param[in   ] vel_old    old velocity (u or v), read only when drag_implicit
 * @param[in   ] drag_implicit  take the bottom drag implicitly (remora.implicit_bdrag)
 */
void
REMORA::vert_visc_3d (const Box& phi_bx, const int ioff, const int joff,
                     const Array4<Real      >& phi,
                     const Array4<Real const>& Hz,
                     const Array4<Real const>& Akv,
                     const int nnew, const int N, const Real dt_lev,
                     const Array4<Real const>& bstr,
                     const Array4<Real const>& vel_old,
                     const bool drag_implicit)
{
    BL_PROFILE("REMORA::vert_visc_3d()");
    if (verbose > 1)
        amrex::Print() << "updating on box in vert_visc_3d: " << phi_bx << std::endl;

    AMREX_ASSERT(phi_bx.smallEnd(2) == 0 && phi_bx.bigEnd(2) == N);

    const Box bx2d = makeSlab(phi_bx,2,0);
    const Real sixth = one / Real(6.0);

    // Where the face lies: 0 for a tracer at the cell center, 1 for u, 2 for v
    AMREX_ASSERT(ioff + joff <= 1);
    const int face = (ioff == 1) ? 1 : ((joff == 1) ? 2 : 0);

    // remora.implicit_bdrag: the bottom layer's flux through the bed is r*phi_new(0), with
    // the drag rate r = bstr/u_old (Cd|u_b| for quadratic drag) from the old step. Then
    //   phi_new(0) = gam * (phi(0) + dt/Hz(0) * flux at w-level 1),  gam = 1/(1 + dt r/Hz(0)),
    // which puts gam on the bottom layer's terms of the first row (w-level 1) of the system.
    // gam = 1 is the zero-flux bottom. The bottom stress itself was left out of prestep.
    const bool drag_uv = drag_implicit && face != 0;

    // The face values of Hz and Akv are formed where they are used.
    // Both sweeps walk each column in order. Share the arithmetic between the
    // thread-local and tile-private storage paths.

    //
    //  Use conservative, parabolic spline reconstruction of vertical
    //  viscosity derivatives. Then, time step vertical viscosity term
    //  implicitly by solving a tridiagonal system: forward elimination over the
    //  interior w-levels k = 1..N, with zero flux at the bottom (k = 0).
    //
    const auto eliminate = [=] AMREX_GPU_DEVICE (int i, int j, int k, Real CFm1, Real DCm1,
                                                 Real& cf, Real& dc, auto face_c)
    {
        constexpr int IO = (face_c.value == 1) ? 1 : 0;
        constexpr int JO = (face_c.value == 2) ? 1 : 0;
        const Real Hzkm1 = face_avg<IO,JO>(Hz,i,j,k-1);
        const Real Hzk   = face_avg<IO,JO>(Hz,i,j,k  );
        const Real AKm1  = face_avg<IO,JO>(Akv,i,j,k-1);
        const Real AK    = face_avg<IO,JO>(Akv,i,j,k  );
        const Real AKp1  = face_avg<IO,JO>(Akv,i,j,k+1);

        const Real oHzkm1 = one / Hzkm1;
        const Real oHz    = one / Hzk;

        const Real gam = (drag_uv && k == 1) ? implicit_drag_factor(bstr(i,j,0), vel_old(i,j,0), dt_lev, oHzkm1) : one;

        const Real FC  = sixth * Hzkm1 - dt_lev * AKm1 / Hzkm1;
        const Real CFk = sixth * Hzk   - dt_lev * AKp1 / Hzk;
        const Real BC  = third * (Hzkm1 + Hzk) + dt_lev * AK * (gam * oHzkm1 + oHz);

        const Real cff = one / (BC - FC * CFm1);
        cf = CFk * cff;
        dc = cff * (phi(i,j,k,nnew) - gam * phi(i,j,k-1,nnew) - FC * DCm1);
    };

    //
    //  Backward substitution from the top (zero flux at k = N+1), then the update of
    //  cell k from the fluxes AK*DC at its two faces, as soon as both are final.
    //
    const auto substitute = [=] AMREX_GPU_DEVICE (int i, int j, int k, Real cf, Real dc,
                                                  Real DCp1, auto face_c) -> Real
    {
        constexpr int IO = (face_c.value == 1) ? 1 : 0;
        constexpr int JO = (face_c.value == 2) ? 1 : 0;
        const Real DCk = (k >= 1) ? dc - cf * DCp1 : zero;
        const Real flux_top = DCp1 * face_avg<IO,JO>(Akv,i,j,k+1);
        const Real Ak_bot   = face_avg<IO,JO>(Akv,i,j,k);

        const Real oHz = one / face_avg<IO,JO>(Hz,i,j,k);
        if (drag_uv && k == 0) {
            phi(i,j,k) = implicit_drag_factor(bstr(i,j,0), vel_old(i,j,0), dt_lev, oHz) * (phi(i,j,k) + dt_lev * oHz * flux_top);
        } else {
#if defined(__CUDA_ARCH__)
            // The separate CUDA sweep rounds the top flux, then contracts
            // the bottom product with the subtraction. Keep that order even
            // when the next level reuses this interface as its top flux.
            const Real divergence = std::fma(-DCk, Ak_bot, flux_top);
#else
            const Real divergence = flux_top - DCk * Ak_bot;
#endif
            phi(i,j,k) += dt_lev * oHz * divergence;
        }
        return DCk;
    };

#ifdef AMREX_USE_CUDA
    // Bound the thread-local working set. The two arrays hold only the interior
    // w-levels. The fixed loop bounds let the compiler address them statically.
    // Preserve the zero fluxes and the original order in both directions.
    if (Gpu::inLaunchRegion() && N <= 16) {
        AnyCTO(TypeList<CompileTimeOptions<0,1,2>>{}, {face},
        [&] (auto const& f) { ParallelFor(bx2d, f); },
        [=] AMREX_GPU_DEVICE (int i, int j, int, auto face_c)
        {
            GpuArray<Real,16> cf, dc;
            Real prev_cf = zero, prev_dc = zero;
            AMREX_UNROLL_LOOP(16)
            for (int k = 1; k <= 16; ++k) {
                if (k <= N) {
                    eliminate(i,j,k,prev_cf,prev_dc,cf[k-1],dc[k-1],face_c);
                    prev_cf = cf[k-1];
                    prev_dc = dc[k-1];
                }
            }
            Real next_dc = zero;
            AMREX_UNROLL_LOOP(16)
            for (int k = 16; k >= 1; --k) {
                if (k <= N) {
                    next_dc = substitute(i,j,k,cf[k-1],dc[k-1],next_dc,face_c);
                }
            }
            substitute(i,j,0,zero,zero,next_dc,face_c);
        });
        return;
    }
#endif

    // Larger columns use tile-private scratch. On the CPU the outer level
    // loop keeps the i loop available for vectorization.
    FArrayBox fab(phi_bx, 2, The_Async_Arena());
    auto const& CF = fab.array(0);
    auto const& DC = fab.array(1);
    AnyCTO(TypeList<CompileTimeOptions<0,1,2>>{}, {face},
    [&] (auto const& f) { ParallelFor(bx2d, N, f); },
    [=] AMREX_GPU_DEVICE (int i, int j, int, int kk, auto face_c)
    {
        const int k = kk+1;
        const Real CFm1 = (k == 1) ? zero : CF(i,j,k-1);
        const Real DCm1 = (k == 1) ? zero : DC(i,j,k-1);
        eliminate(i,j,k,CFm1,DCm1,CF(i,j,k),DC(i,j,k),face_c);
    });
    AnyCTO(TypeList<CompileTimeOptions<0,1,2>>{}, {face},
    [&] (auto const& f) { ParallelFor(bx2d, N+1, f); },
    [=] AMREX_GPU_DEVICE (int i, int j, int, int kk, auto face_c)
    {
        const int k = N - kk;
        const Real DCp1 = (k == N) ? zero : DC(i,j,k+1);
        if (k >= 1) {
            DC(i,j,k) = substitute(i,j,k,CF(i,j,k),DC(i,j,k),DCp1,face_c);
        } else {
            substitute(i,j,0,zero,zero,DCp1,face_c);
        }
    });
}
