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

// Preserve the rounding of a CUDA multiply that used to end a kernel
// or feed a separately rounded term in the face expression.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real rounded_product (amrex::Real a, amrex::Real b) noexcept
{
#if defined(__CUDA_ARCH__)
    if constexpr (sizeof(amrex::Real) == sizeof(double)) { return __dmul_rn(a,b); }
    else { return __fmul_rn(a,b); }
#else
    return a*b;
#endif
}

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
        return rounded_product(value,w(i,j,k));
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
        return rounded_product(diff,mask(i,j,0));
    }
};

/** Combine the masked gradients in the original upstream or centered order. */
template <class Up3>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real tracer_flux (Up3 up3, amrex::Real g0, amrex::Real g1, amrex::Real g2,
                         amrex::Real sum, amrex::Real h) noexcept
{
    using namespace amrex;
    if (up3.value) {
        const Real curv_i = -g1+g2;
        const Real curv_im1 = -g0+g1;
        const Real corr = curv_i*std::min(h,Real(0.0)) + curv_im1*std::max(h,Real(0.0));
        return h*Real(0.5)*sum - rounded_product(one/Real(6.0),corr);
    } else {
        const Real grad_i = Real(0.5)*(g1+g2);
        const Real grad_im1 = Real(0.5)*(g0+g1);
        return rounded_product(h*Real(0.5),sum - (one/Real(3.0))*(grad_i-grad_im1));
    }
}

/** Compute a tracer flux at a valid face, reusing its two concentrations.
 *  At a nonperiodic edge, repeat the central masked gradient for the
 *  exterior gradient, as in the clamped face calculation.
 */
template <int Dir, class Up3>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real paired_face (int i, int j, int k, Up3 up3, FaceGradient<Dir> const& g,
                         amrex::Array4<amrex::Real const> const& transport) noexcept
{
    using namespace amrex;
    constexpr int x = Dir == 0, y = Dir == 1;
    const int face = Dir == 0 ? i : j;
    const Real left  = g.q(i-x,j-y,k);
    const Real right = g.q(i,j,k);
    const Real g1 = rounded_product(right-left,g.mask(i,j,0));
    const Real g0 = face == g.lo ? g1 :
        rounded_product(left-g.q(i-2*x,j-2*y,k),g.mask(i-x,j-y,0));
    const Real g2 = face == g.hi ? g1 :
        rounded_product(g.q(i+x,j+y,k)-right,g.mask(i+x,j+y,0));
    return tracer_flux(up3,g0,g1,g2,right+left,transport(i,j,k));
}

// Tracer values use component zero of the passed view. Gradients use nrhs.
// Keep the same face expression for stored and on-demand fluxes.
template <int Dir, class G, class Up3>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real face_flux (int i, int j, int k, Up3 up3,
                       amrex::Array4<amrex::Real const> const& q,
                       amrex::Array4<amrex::Real const> const& transport, G const& grad) noexcept
{
    using namespace amrex;
    constexpr int di = Dir == 0, dj = Dir == 1;
    const Real g0 = grad(i-di,j-dj,k);
    const Real g1 = grad(i,j,k);
    const Real g2 = grad(i+di,j+dj,k);
    const Real sum = q(i,j,k)+q(i-di,j-dj,k);
    const Real h = transport(i,j,k);
    return tracer_flux(up3,g0,g1,g2,sum,h);
}

struct HorizontalFaces
{
    amrex::Array4<amrex::Real> FX{}, FE{};
    FaceGradient<0> gx{};
    FaceGradient<1> gy{};
    amrex::Array4<amrex::Real const> u{}, v{};
    RefluxFaces reg{};
    int upstream3{};
};

/** Materialize both horizontal fluxes for the river pass and portable path. */
template <class GX, class GY>
inline void fluxes (amrex::Box const& ubx, amrex::Box const& vbx, int upstream3,
                    amrex::Array4<amrex::Real const> const& q,
                    amrex::Array4<amrex::Real const> const& Huon,
                    amrex::Array4<amrex::Real const> const& Hvom,
                    amrex::Array4<amrex::Real> const& FX, amrex::Array4<amrex::Real> const& FE,
                    GX const& FX0, GY const& FE0, RefluxFaces const& reg)
{
    BL_PROFILE("remora_tracer::fluxes()");
    using namespace amrex;
    AnyCTO(TypeList<CompileTimeOptions<0,1>>{}, {upstream3},
    [&] (auto const& fx, auto const& fy) { ParallelFor(ubx, vbx, fx, fy); },
    [=] AMREX_GPU_DEVICE (int i, int j, int k, auto up3)
    {
        FX(i,j,k) = face_flux<0>(i,j,k,up3,q,Huon,FX0);
        if (reg.x) { reg.x(i,j,k) = FX(i,j,k) * reg.dx; }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k, auto up3)
    {
        FE(i,j,k) = face_flux<1>(i,j,k,up3,q,Hvom,FE0);
        if (reg.y) { reg.y(i,j,k) = FE(i,j,k) * reg.dy; }
    });
}

/**
 * Prepare the horizontal advection stencil. Rivers modify the face fluxes
 * before the update and therefore require the full scratch width.
 */
inline HorizontalFaces
horizontal (amrex::Box const& bx, amrex::Box const& domain,
            amrex::GeometryData const& geomdata, AdvectionScheme hadv,
            int nrhs, amrex::Array4<amrex::Real const> const& q,
            amrex::Array4<amrex::Real const> const& Huon,
            amrex::Array4<amrex::Real const> const& Hvom,
            amrex::Array4<amrex::Real const> const& msku,
            amrex::Array4<amrex::Real const> const& mskv,
            amrex::FArrayBox& scratch, bool rivers, RefluxFaces const& reg = {})
{
    BL_PROFILE("remora_tracer::horizontal()");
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
    const FaceGradient<0> gx{q,msku,ilo,ihi,nrhs};
    const FaceGradient<1> gy{q,mskv,jlo,jhi,nrhs};
    if (Gpu::inLaunchRegion() && !rivers) {
        return {{}, {}, gx, gy, Huon, Hvom, reg, upstream3};
    }
#else
    amrex::ignore_unused(rivers);
#endif
    scratch.resize(grow(bx,IntVect(NGROW,NGROW,0)),2,The_Async_Arena());
    const auto FX = scratch.array(0);
    const auto FE = scratch.array(1);
#ifdef AMREX_USE_CUDA
    if (Gpu::inLaunchRegion()) {
        fluxes(ubx, vbx, upstream3, q, Huon, Hvom, FX, FE, gx, gy, reg);
        return {FX, FE};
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
    return {FX, FE};
}

#ifdef AMREX_USE_CUDA
/**
 * One pair of horizontal flux planes per component. The last column
 * and row supply high faces. Each register entry has a single owner.
 * A pair shares water transports, metrics and masks. Each tracer keeps
 * its own limiter, vertical flux and register component.
 */
template <int Count, class Update>
inline void advect_tile (amrex::Box const& bx, HorizontalFaces const& faces,
                         Update const& update)
{
    using namespace amrex;
    static_assert(Count == 1 || Count == 2);
    AMREX_ASSERT(!faces.FX && !faces.FE);
    AMREX_ASSERT(Count != 2 || (faces.gx.nrhs == 0 && faces.gy.nrhs == 0));
    const auto hi = amrex::ubound(bx);
    const auto gx = faces.gx;
    const auto gy = faces.gy;
    const auto u = faces.u;
    const auto v = faces.v;
    const auto reg = faces.reg;
    constexpr int nx = 32, ny = 8;
    constexpr int threads = nx*ny;
    const int nbx = (bx.length(0)+nx-2)/(nx-1);
    const int nby = (bx.length(1)+ny-2)/(ny-1);
    const int nz = bx.length(2);
    const auto lo = amrex::lbound(bx);
    AnyCTO(TypeList<CompileTimeOptions<0,1>>{}, {faces.upstream3},
    [&] (auto const& f) { amrex::launch<threads>(nbx*nby*nz, Gpu::gpuStream(), f); },
    [=] AMREX_GPU_DEVICE (auto up3) noexcept
    {
        __shared__ Real fx[Count][threads];
        __shared__ Real fy[Count][threads];
        const int tid = threadIdx.x;
        const int tx = tid % nx, ty = tid / nx;
        const int b = static_cast<int>(blockIdx.x);
        const int i = lo.x + (b % nbx)*(nx-1) + tx;
        // The paired update reads several consecutive vertical levels.
        // Keep x tiles contiguous and visit the next level of this row
        // before moving north. Tile ownership and the face order are unchanged.
        const int by = Count == 2 ? b / (nbx*nz) : (b / nbx) % nby;
        const int bz = Count == 2 ? (b / nbx) % nz : b / (nbx*nby);
        const int j = lo.y + by*(ny-1) + ty;
        const int k = lo.z + bz;
        const bool own_x = tx < nx-1 && i <= hi.x;
        const bool own_y = ty < ny-1 && j <= hi.y;
        #pragma unroll
        for (int n = 0; n < Count; ++n) {
            if (own_y && i <= hi.x+1) {
                auto grad = gx;
                grad.q = Array4<Real const>(gx.q,n);
                const Real flux = Count == 2 ? paired_face<0>(i,j,k,up3,grad,u)
                    : face_flux<0>(i,j,k,up3,grad.q,u,grad);
                fx[n][tid] = flux;
                if (reg.x && (own_x || i == hi.x+1)) { reg.x(i,j,k,n) = flux * reg.dx; }
            }
            if (own_x && j <= hi.y+1) {
                auto grad = gy;
                grad.q = Array4<Real const>(gy.q,n);
                const Real flux = Count == 2 ? paired_face<1>(i,j,k,up3,grad,v)
                    : face_flux<1>(i,j,k,up3,grad.q,v,grad);
                fy[n][tid] = flux;
                if (reg.y && (own_y || j == hi.y+1)) { reg.y(i,j,k,n) = flux * reg.dy; }
            }
        }
        __syncthreads();
        if (own_x && own_y) {
            #pragma unroll
            for (int n = 0; n < Count; ++n) {
                update(i,j,k,n,fx[n][tid],fx[n][tid+1],fy[n][tid],fy[n][tid+nx]);
            }
        }
    });
}
#endif

template <class Update>
inline void advect (amrex::Box const& bx, HorizontalFaces const& faces, Update const& update)
{
    BL_PROFILE("remora_tracer::advect()");
    using namespace amrex;
#ifdef AMREX_USE_CUDA
    if (!faces.FX) {
        advect_tile<1>(bx, faces, [=] AMREX_GPU_DEVICE (int i, int j, int k, int,
                                                       Real xlo, Real xhi, Real ylo, Real yhi)
        {
            update(i,j,k,xlo,xhi,ylo,yhi);
        });
        return;
    }
#endif
    const auto FX = faces.FX;
    const auto FE = faces.FE;
    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        update(i,j,k,FX(i,j,k),FX(i+1,j,k),FE(i,j,k),FE(i,j+1,k));
    });
}
} // namespace remora_tracer
#endif
