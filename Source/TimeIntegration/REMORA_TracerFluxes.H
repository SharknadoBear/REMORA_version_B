#ifndef REMORA_TRACER_FLUXES_H_
#define REMORA_TRACER_FLUXES_H_

#include <REMORA.H>

namespace remora_tracer {

// Optional coarse/fine flux register. When rivers can change a face, the
// caller leaves this empty and copies the final flux after river forcing.
struct RefluxFaces
{
    amrex::Array4<amrex::Real> x{}, y{};
    amrex::Real dx{}, dy{};
};

// Vertical advection reads the old tracer field, separate from the output.
// CUDA trades recomputing one face for avoiding a write and two reads of FC.
// Round the last product just as when it went through a scratch array.
struct VerticalFlux
{
    amrex::Array4<amrex::Real const> q, w;
    int N, n;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator() (int i, int j, int k) const noexcept
    {
        using namespace amrex;
        if (k == 0 || k == N+1) { return Real(0); }
        const Real c1=Real(0.5), c2=Real(7)/Real(12), c3=one/Real(12);
        Real value;
        if (k == 1) {
            value = c2*q(i,j,1,n) + c1*q(i,j,0,n) - c3*q(i,j,2,n);
        } else if (k == N) {
            value = c2*q(i,j,N-1,n) + c1*q(i,j,N,n) - c3*q(i,j,N-2,n);
        } else {
            value = c2*(q(i,j,k-1,n)+q(i,j,k,n)) - c3*(q(i,j,k-2,n)+q(i,j,k+1,n));
        }
#if defined(__CUDA_ARCH__)
        if constexpr (sizeof(Real) == sizeof(double)) { return __dmul_rn(value,w(i,j,k)); }
        else { return __fmul_rn(value,w(i,j,k)); }
#else
        return value*w(i,j,k);
#endif
    }
};

inline bool inline_vertical (int N) noexcept
{
#ifdef AMREX_USE_CUDA
    return N >= 2 && amrex::Gpu::inLaunchRegion();
#else
    amrex::ignore_unused(N);
    return false;
#endif
}

// Evaluate the three gradients needed by one face in registers. The mask
// multiplication was rounded before the next kernel formed a difference.
// In particular, do not contract it into an FMA with another gradient.
template <int Dir>
struct FaceGradient
{
    amrex::Array4<amrex::Real const> q, mask;
    int lo, hi, nrhs;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator() (int i, int j, int k) const noexcept
    {
        using namespace amrex;
        if constexpr (Dir == 0) { i = amrex::min(amrex::max(i,lo),hi); }
        else                    { j = amrex::min(amrex::max(j,lo),hi); }
        const Real diff = q(i,j,k,nrhs) - q(i-(Dir==0),j-(Dir==1),k,nrhs);
#if defined(__CUDA_ARCH__)
        if constexpr (sizeof(Real) == sizeof(double)) { return __dmul_rn(diff,mask(i,j,0)); }
        else { return __fmul_rn(diff,mask(i,j,0)); }
#else
        return diff * mask(i,j,0);
#endif
    }
};

// Keep the same flux expression for stored and on-demand gradients. Tracer
// values use component zero of the passed view, gradients use nrhs.
template <class GX, class GY>
inline void fluxes (amrex::Box const& ubx, amrex::Box const& vbx, int upstream3,
                    amrex::Array4<amrex::Real const> const& q,
                    amrex::Array4<amrex::Real const> const& Huon,
                    amrex::Array4<amrex::Real const> const& Hvom,
                    amrex::Array4<amrex::Real> const& FX, amrex::Array4<amrex::Real> const& FE,
                    GX const& FX0, GY const& FE0, RefluxFaces const& reg)
{
    using namespace amrex;
    // Fluxes on the faces of the tile, from the curvature (upstream3) or the averaged
    // gradient (centered4) at the cells on either side of the face
    Real cffa=one/Real(6.0);
    Real cffb=one/Real(3.0);
    AnyCTO(TypeList<CompileTimeOptions<0,1>>{}, {upstream3},
    [&] (auto const& fx, auto const& fy) { ParallelFor(ubx, vbx, fx, fy); },
    [=] AMREX_GPU_DEVICE (int i, int j, int k, auto up3)
    {
        if (up3.value) {
            const Real curv_i   = -FX0(i  ,j,k)+FX0(i+1,j,k);
            const Real curv_im1 = -FX0(i-1,j,k)+FX0(i  ,j,k);

            Real max_Huon = std::max(Huon(i,j,k),Real(0.0));
            Real min_Huon = std::min(Huon(i,j,k),Real(0.0));
            FX(i,j,k)=Huon(i,j,k)*Real(0.5)*(q(i,j,k)+q(i-1,j,k))-
                cffa*(curv_i*min_Huon+ curv_im1*max_Huon);
        } else {
            const Real grad_i   = Real(0.5)*(FX0(i  ,j,k)+FX0(i+1,j,k));
            const Real grad_im1 = Real(0.5)*(FX0(i-1,j,k)+FX0(i  ,j,k));
            FX(i,j,k)=Huon(i,j,k)*Real(0.5)*(q(i,j,k)+q(i-1,j,k)-
                                       cffb*(grad_i- grad_im1));
        }
        if (reg.x) { reg.x(i,j,k) = FX(i,j,k) * reg.dx; }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k, auto up3)
    {
        if (up3.value) {
            const Real curv_j   = -FE0(i,j  ,k)+FE0(i,j+1,k);
            const Real curv_jm1 = -FE0(i,j-1,k)+FE0(i,j  ,k);

            Real max_Hvom = std::max(Hvom(i,j,k),Real(0.0));
            Real min_Hvom = std::min(Hvom(i,j,k),Real(0.0));

            FE(i,j,k)=Hvom(i,j,k)*Real(0.5)*(q(i,j,k)+q(i,j-1,k))-
                cffa*(curv_j*min_Hvom+ curv_jm1*max_Hvom);
        } else {
            const Real grad_j   = Real(0.5)*(FE0(i,j  ,k)+FE0(i,j+1,k));
            const Real grad_jm1 = Real(0.5)*(FE0(i,j-1,k)+FE0(i,j  ,k));
            FE(i,j,k)=Hvom(i,j,k)*Real(0.5)*(q(i,j,k)+q(i,j-1,k)-
                                       cffb*(grad_j- grad_jm1));
        }
        if (reg.y) { reg.y(i,j,k) = FE(i,j,k) * reg.dy; }
    });
}

// Horizontal tracer advection for both the predictor and the final update.
// Write the flux register here if no subsequent river correction is needed.
inline void horizontal (amrex::Box const& bx, amrex::Box const& domain,
                        amrex::GeometryData const& geomdata, AdvectionScheme hadv,
                        int nrhs, amrex::Array4<amrex::Real const> const& q,
                        amrex::Array4<amrex::Real const> const& Huon,
                        amrex::Array4<amrex::Real const> const& Hvom,
                        amrex::Array4<amrex::Real const> const& msku,
                        amrex::Array4<amrex::Real const> const& mskv,
                        amrex::Array4<amrex::Real> const& FX, amrex::Array4<amrex::Real> const& FE,
                        RefluxFaces const& reg = {})
{
    using namespace amrex;
    if (hadv != AdvectionScheme::upstream3 && hadv != AdvectionScheme::centered4) {
        Error("Not a valid horizontal advection scheme");
    }
    const int upstream3 = (hadv == AdvectionScheme::upstream3) ? 1 : 0;
    const Box ubx = surroundingNodes(bx,0);
    const Box vbx = surroundingNodes(bx,1);
    const auto dlo = amrex::lbound(domain);
    const auto dhi = amrex::ubound(domain);
    const bool is_periodic_in_x = geomdata.isPeriodic(0);
    const bool is_periodic_in_y = geomdata.isPeriodic(1);
    // Gradients across the faces. Outside a non-periodic domain edge the gradient is the
    // one on the edge face, so the face index is clamped to the domain's faces there.
    const int ilo = is_periodic_in_x ? std::numeric_limits<int>::lowest() : dlo.x;
    const int ihi = is_periodic_in_x ? std::numeric_limits<int>::max()    : dhi.x+1;
    const int jlo = is_periodic_in_y ? std::numeric_limits<int>::lowest() : dlo.y;
    const int jhi = is_periodic_in_y ? std::numeric_limits<int>::max()    : dhi.y+1;

#ifdef AMREX_USE_CUDA
    if (Gpu::inLaunchRegion()) {
        fluxes(ubx, vbx, upstream3, q, Huon, Hvom, FX, FE,
               FaceGradient<0>{q,msku,ilo,ihi,nrhs}, FaceGradient<1>{q,mskv,jlo,jhi,nrhs}, reg);
        return;
    }
#endif
    const Box utbxp1 = surroundingNodes(grow(bx,0,1),0);
    const Box vtbxp1 = surroundingNodes(grow(bx,1,1),1);
    FArrayBox gradients(grow(bx,IntVect(NGROW,NGROW,0)),2,The_Async_Arena());
    auto FX0 = gradients.array(0);
    auto FE0 = gradients.array(1);
    ParallelFor(utbxp1, vtbxp1,
    [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        const int ii = amrex::min(amrex::max(i,ilo),ihi);
        FX0(i,j,k)=(q(ii,j,k,nrhs)-q(ii-1,j,k,nrhs)) * msku(ii,j,0);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        const int jj = amrex::min(amrex::max(j,jlo),jhi);
        FE0(i,j,k)=(q(i,jj,k,nrhs)-q(i,jj-1,k,nrhs)) * mskv(i,jj,0);
    });
    fluxes(ubx, vbx, upstream3, q, Huon, Hvom, FX, FE, FX0, FE0, reg);
}
} // namespace remora_tracer
#endif
