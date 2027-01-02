#ifndef REMORA_PAIRED_TRACER_MIX_H_
#define REMORA_PAIRED_TRACER_MIX_H_
#ifdef AMREX_USE_CUDA
#include "REMORA_TracerFluxes.H"
#include <functional>
#include <type_traits>

namespace remora_tracer {

// Both callers use the same eligibility test. Shortwave redistribution
// must stay ahead of horizontal diffusion, so keep that path separate.
/** Can the old tracer state supply both advection and horizontal mixing on this box? */
inline bool mix_with_predictor (SolverChoice const& choice, int ncons, bool nonlocal,
                                amrex::Box const& bx, int N, int nrhs, int nstp, int nnew,
                                amrex::Array4<amrex::Real const> const& old,
                                amrex::Array4<amrex::Real const> const& current)
{
    using namespace amrex;
    const auto before = std::less_equal<Real const*>{};
    return ncons >= 2 && !choice.do_rivers && !choice.vert_adv_implicit &&
        !nonlocal && nrhs == 0 && nstp == 0 && nnew == 0 && inline_vertical(N) &&
        bx.ok() && bx.smallEnd(2) == 0 && bx.bigEnd(2) == N &&
        std::is_same_v<Real,double> && choice.use_salt && !choice.shortwave_penetration &&
        choice.harmonic_mixing_type == HarmonicMixingType::s &&
        (before(current.dataPtr()+current.size(),old.dataPtr()) ||
         before(old.dataPtr()+old.size(),current.dataPtr()));
}

// At each face both tracers use the old volumes, metrics and mask.
// Keep diffusion separate from advection, with the final product rounded
// before either neighboring cell takes its flux difference.
struct HorizontalMix
{
    amrex::Array4<amrex::Real const> thickness, diff, mu, mv;

    template<int Dir>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator() (int i, int j, int k, int n, FaceGradient<Dir> const& g) const noexcept
    {
        using namespace amrex;
        constexpr int x = Dir == 0, y = Dir == 1;
        const Real metric = Dir == 0 ? mu(i,j,0) : mv(i,j,0);
        const Real c = Real(0.25)*(diff(i,j,0,n)+diff(i-x,j-y,0,n))*metric;
        const Real h = thickness(i,j,k)+thickness(i-x,j-y,k);
        const Real flux = c*h*(g.q(i,j,k)-g.q(i-x,j-y,k));
        return rounded_product(flux,g.mask(i,j,0));
    }
};

/** Evaluate the two independent fluxes before updating temperature and salinity. */
template <class Update>
inline void predict_and_mix (amrex::Box const& bx, HorizontalFaces const& faces,
                             HorizontalMix const& mix, Update const& update)
{
    using namespace amrex;
    AMREX_ASSERT(!faces.FX && !faces.FE && !faces.reg.x && !faces.reg.y);
    AMREX_ASSERT(faces.gx.nrhs == 0 && faces.gy.nrhs == 0);
    constexpr int nx = 32, ny = 8, threads = nx*ny;
    const auto lo = amrex::lbound(bx);
    const auto hi = amrex::ubound(bx);
    const int nbx = (bx.length(0)+nx-2)/(nx-1);
    const int nby = (bx.length(1)+ny-2)/(ny-1);
    const int nz = bx.length(2);
    const auto gx = faces.gx;
    const auto gy = faces.gy;
    const auto u = faces.u;
    const auto v = faces.v;
    AnyCTO(TypeList<CompileTimeOptions<0,1>>{}, {faces.upstream3},
    [&] (auto const& f) { amrex::launch<threads>(nbx*nby*nz, Gpu::gpuStream(), f); },
    [=] AMREX_GPU_DEVICE (auto up3) noexcept
    {
        __shared__ Real fx[2][threads], fy[2][threads];
        __shared__ Real dx[2][threads], dy[2][threads];
        const int tid = int(threadIdx.x);
        const int b = int(blockIdx.x);
        const int tx = tid % nx, ty = tid / nx;
        const int i = lo.x + (b % nbx)*(nx-1) + tx;
        const int j = lo.y + (b / (nbx*nz))*(ny-1) + ty;
        const int k = lo.z + (b / nbx) % nz;
        const bool own_x = tx < nx-1 && i <= hi.x;
        const bool own_y = ty < ny-1 && j <= hi.y;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (own_y && i <= hi.x+1) {
                auto grad = gx;
                grad.q = Array4<Real const>(gx.q,n);
                fx[n][tid] = paired_face<0>(i,j,k,up3,grad,u);
                dx[n][tid] = mix(i,j,k,n,grad);
            }
            if (own_x && j <= hi.y+1) {
                auto grad = gy;
                grad.q = Array4<Real const>(gy.q,n);
                fy[n][tid] = paired_face<1>(i,j,k,up3,grad,v);
                dy[n][tid] = mix(i,j,k,n,grad);
            }
        }
        __syncthreads();
        if (own_x && own_y) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const Real divergence = (dx[n][tid+1]-dx[n][tid])+
                                        (dy[n][tid+nx]-dy[n][tid]);
                update(i,j,k,n,fx[n][tid],fx[n][tid+1],fy[n][tid],fy[n][tid+nx],divergence);
            }
        }
    });
}
} // namespace remora_tracer
#endif
#endif
