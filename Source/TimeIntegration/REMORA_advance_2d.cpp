#include <REMORA.H>
#include <REMORA_BoxLocalLoops.H>
#include <REMORA_MaskPoints.H>
#include <REMORA_InterfaceVelocity.H>
#include "REMORA_TracerFluxes.H"

#include <cmath>
#include <optional>
#include <type_traits>

using namespace amrex;

namespace {
/** \brief Copy the freshly filled leapfrog component into the other two, in the coarse-fine
 *         ghost band only.
 *
 * FillPatch writes only component knew. The solver updates every component inside the fine
 * grid but nothing writes the coarse-fine ghost band, so its other components stay a full
 * parent step stale -- and the 2D solver reads zeta(krhs) and ubar(kstp) from exactly those
 * cells. ROMS's put_refine2d sets the contact points it is about to read, so make every
 * component agree with the parent state just filled.
 *
 * The band (REMORA::cf_ghost_band) depends on the layout alone, and is given as the list of its
 * cells in each box, so that the loop covers only those.
 */
struct FillGhostKcomps
{
    Array4<Real> a;
    const Dim3* pts;
    int knew;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void operator() (int p) const noexcept
    {
        const Dim3 c = pts[p];
        const Real val = a(c.x,c.y,c.z,knew);
        a(c.x,c.y,c.z,0) = val;
        a(c.x,c.y,c.z,1) = val;
        a(c.x,c.y,c.z,2) = val;
    }
};

/** \brief FillGhostKcomps for two fields in one loop: points [0, nu) of fu, then those of fv */
struct FillGhostKcomps2
{
    FillGhostKcomps fu;
    FillGhostKcomps fv;
    int nu;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void operator() (int p) const noexcept
    {
        if (p < nu) { fu(p); } else { fv(p - nu); }
    }
};

void fill_ghost_kcomps (MultiFab& mf, int knew, const MaskPoints& band)
{
    BL_PROFILE("fill_ghost_kcomps()");
    AMREX_ASSERT(band.matches(mf));
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        ParallelFor(band.size(mfi), FillGhostKcomps{mf.array(mfi), band.data(mfi), knew});
    }
}

/** \brief fill_ghost_kcomps for ubar and vbar, which share a layout. On GPU one launch per box
 *         covers both. */
void fill_ghost_kcomps_uv (MultiFab& ubar, const MaskPoints& band_u,
                           MultiFab& vbar, const MaskPoints& band_v, int knew)
{
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        BL_PROFILE("fill_ghost_kcomps_uv()");
        // Box b of both fields runs in the same launch, on box b's stream
        AMREX_ASSERT(amrex::convert(ubar.boxArray(), IntVect(0))
                         == amrex::convert(vbar.boxArray(), IntVect(0))
                     && ubar.DistributionMap() == vbar.DistributionMap()
                     && band_u.matches(ubar) && band_v.matches(vbar));
        for (MFIter mfi(ubar); mfi.isValid(); ++mfi) {
            const int b = mfi.index();
            const int nu = band_u.size(mfi);
            ParallelFor(nu + band_v.size(mfi),
                        FillGhostKcomps2{FillGhostKcomps{ubar.array(b), band_u.data(mfi), knew},
                                         FillGhostKcomps{vbar.array(b), band_v.data(mfi), knew},
                                         nu});
        }
        return;
    }
#endif
    fill_ghost_kcomps(ubar, knew, band_u);
    fill_ghost_kcomps(vbar, knew, band_v);
}

/** \brief Exchange component knew of ubar and vbar and, when zeta is given, fill the periodic
 *         corners of every component of zeta (EnforcePeriodicity), with all their messages in
 *         flight at once and one wait for the GPU stream at the end. The three touch different
 *         fields, so the order does not matter. Every GPU stream must be idle on entry.
 */
void exchange_uvbar_and_zeta_corners (MultiFab& ubar, MultiFab& vbar, MultiFab* zeta, int knew,
                                      const Periodicity& per)
{
    const bool corners = zeta && per.isAnyPeriodic();
    exchange_then_sync(ubar.boxArray().size(), per, [&] {
        if (corners) {
            zeta->FBEP_nowait(0, zeta->nComp(), zeta->nGrowVect(), per, false, true);
        }
        ubar.FillBoundary_nowait(knew, 1, ubar.nGrowVect(), per);
        vbar.FillBoundary_nowait(knew, 1, vbar.nGrowVect(), per);
        if (corners) { zeta->FillBoundary_finish(); }
        ubar.FillBoundary_finish();
        vbar.FillBoundary_finish();
    });
}

#if defined(AMREX_USE_CUDA) && !defined(AMREX_ARRAY4_64BIT_INDEX) && !defined(AMREX_DEBUG) && !defined(AMREX_BOUND_CHECK)
// Evaluate the origin term once per array on the host. In this build
// AMReX guarantees a component fits in an int. The absolute indices can
// still be large or negative, so do the spatial arithmetic modulo 2^32.
// No pointer is formed outside the allocation. Preserve the full Long
// component stride and leave Array4 checks intact in diagnostic builds.
template <class T>
struct StagePlane
{
    T* data = nullptr;
    Long component = 0;
    unsigned row = 0, plane = 0, origin = 0;

    AMREX_GPU_HOST_DEVICE StagePlane () noexcept = default;
    StagePlane (Array4<T> const& a) noexcept { *this = a; }

    StagePlane& operator= (Array4<T> const& a) noexcept
    {
        auto lo = amrex::lbound(a);
        data = a.dataPtr();
        component = a.template get_stride<3>();
        row = static_cast<unsigned>(a.template get_stride<1>());
        plane = static_cast<unsigned>(a.template get_stride<2>());
        origin = 0u - unsigned(lo.x) - unsigned(lo.y)*row - unsigned(lo.z)*plane;
        return *this;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    T& operator() (int i, int j, int k, int n = 0) const noexcept
    {
        unsigned offset = origin + unsigned(i) + unsigned(j)*row + unsigned(k)*plane;
        return data[Long(offset) + Long(n)*component];
    }
};
#else
template <class T> using StagePlane = Array4<T>;
#endif

/** Which time averages of the barotropic fluxes a fast step accumulates */
enum AvgMode : int { avg_none, avg_first_pred, avg_pred, avg_corr };

/** \brief Add one fast step's barotropic flux D at face (i,j) to its time averages.
 *
 * avg1 is the time-averaged flux for the 2D equations and avg2 the one for coupling to the
 * 3D equations (DU_avg1 and DU_avg2 in ROMS). cff1_wt1 and cff2_wt are this fast step's
 * weights, worked out in advance_2d. The first predictor starts both averages, later
 * predictors add to both, and correctors add to avg2 only; avg_none adds nothing.
 */
template <int mode, class A>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void accumulate_flux_avg (int i, int j, Real D, A const& avg1,
                          A const& avg2, Real cff1_wt1, Real cff2_wt) noexcept
{
    if constexpr (mode == avg_first_pred) {
        avg1(i,j,0)=zero;
        avg2(i,j,0)=cff2_wt*D;
    } else if constexpr (mode == avg_pred) {
        avg1(i,j,0) += cff1_wt1*D;
        avg2(i,j,0) += cff2_wt*D;
    } else if constexpr (mode == avg_corr) {
        avg2(i,j,0)=avg2(i,j,0)+cff2_wt*D;
    }
}

#ifdef AMREX_USE_CUDA
// A single interior patch with zero set width has two strips of valid
// normal faces and an exterior ghost band for each field. Rebuild these
// values while forming the mass fluxes for the next stage. Each point
// has one writer. A neighbouring thread needing a filled ghost surface
// reads the cache, never the live slot being written.
struct TransportReplay
{
    struct Field
    {
        Array4<Real> dst;
        Array4<Real const> src;
        Array4<int const> filled;

        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        Real ghost (int i, int j, int slot) const noexcept
        {
            return filled(i,j,0) ? src(i,j,0,slot) : dst(i,j,0,slot);
        }

        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        Real restore (int i, int j, int slot) const noexcept
        {
            const bool write_slot = filled(i,j,0);
            const Real v = ghost(i,j,slot);
            for (int n = 0; n < 3; ++n) {
                if (write_slot || n != slot) { dst(i,j,0,n) = v; }
            }
            return v;
        }
    };

    struct Face
    {
        Field vel;
        Array4<Real const> saved, flux, mask, length;
        Array4<Real> transport, avg1, avg2;
    };

    Field z;
    Array4<Real const> h;
    Array4<Real> zavg;
    Face u, v;
    Dim3 lo, hi;
    int know, slot;
    Real wt1, wt2;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    bool valid (int i, int j) const noexcept
    {
        return i >= lo.x && i <= hi.x && j >= lo.y && j <= hi.y;
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real surface (int i, int j, int n) const noexcept
    {
        return valid(i,j) ? z.dst(i,j,0,n) : z.ghost(i,j,slot);
    }

    template <int Dir, int Mode>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void face (int i, int j, Real d, Face const& a) const noexcept
    {
        constexpr int dx = Dir == 0;
        constexpr int dy = Dir == 1;
        const int x = i-dx;
        const int y = j-dy;
        const bool plus = valid(i,j);
        const bool minus = valid(x,y);
        Real velocity;
        if (plus && minus) {
            velocity = a.vel.dst(i,j,0,slot);
        } else if (plus || minus) {
            // FillSetKept restores all three levels. Only the new one is
            // overwritten by the parent's transport if depth is positive.
            velocity = a.saved(i,j,0,slot);
            remora_boundary::apply_transport(velocity, a.flux, a.mask, i, j,
                h(x,y,0), surface(x,y,know), h(i,j,0), surface(i,j,know));
            for (int n = 0; n < 3; ++n) {
                a.vel.dst(i,j,0,n) = n == slot ? velocity : a.saved(i,j,0,n);
            }
        } else {
            velocity = a.vel.restore(i,j,slot);
        }
        const Real scale = Real(0.5)*a.length(i,j,0)*(d+(surface(x,y,slot)+h(x,y,0)));
        const Real q = velocity*scale;
        a.transport(i,j,0) = q;
        accumulate_flux_avg<Mode>(i,j,q,a.avg1,a.avg2,wt1,wt2);
    }

    template <int Mode>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void run (int i, int j) const noexcept
    {
        const Real eta = valid(i,j) ? z.dst(i,j,0,slot) : z.restore(i,j,slot);
        if constexpr (Mode == avg_pred) { zavg(i,j,0) += wt1*eta; }
        if (i < lo.x-NGROW || j < lo.y-NGROW) { return; }
        if (i > hi.x+NGROW && j > hi.y+NGROW) { return; }
        const Real d = eta+h(i,j,0);
        if (j <= hi.y+NGROW) { face<0,Mode>(i,j,d,u); }
        if (i <= hi.x+NGROW) { face<1,Mode>(i,j,d,v); }
    }
};

// Cells outside an isolated level see the same parent fields at every
// replay of a time slot. Their face fluxes have two exterior endpoints.
// Only interface faces still need the instantaneous valid surface.
struct ChildTransport
{
    struct Side
    {
        StagePlane<Real const> ghost, saved;
        Array4<Real const> flux, mask;
        StagePlane<Real const> length;
        StagePlane<Real> dst, avg1, avg2, live;
    };
    Side u, v;
    StagePlane<Real const> parent_zeta, h;
    StagePlane<Real> avg, zeta;
    Dim3 lo, hi;
    Real w1, w2;

    /** Accumulate a face transport with the weights of its consuming stage. */
    template <int mode>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void add (Side const& a, int i, int j, Real depth, Real speed) const noexcept
    {
        const Real value = speed * (Real(0.5)*a.length(i,j,0)*depth);
        a.dst(i,j,0) = value;
        accumulate_flux_avg<mode>(i,j,value,a.avg1,a.avg2,w1,w2);
    }

    /** Fill the outer rows, then the side columns excluding the four corners. */
    template <int mode, int slot>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void exterior (int p) const noexcept
    {
        constexpr int g = NGROW+1;
        const int nx = hi.x-lo.x+1;
        const int ny = hi.y-lo.y+1;
        const int width = nx+2*g;
        int i, j;
        if (p < width*2*g) {
            const int r = p / width;
            i = lo.x-g + p%width;
            j = lo.y-g + r + (r>=g ? ny : 0);
        } else {
            p -= width*2*g;
            if (p >= ny*2*g) { return; }
            const int c = p%(2*g);
            i = lo.x-g + c + (c>=g ? nx : 0);
            j = lo.y + p/(2*g);
        }
        const Real z = parent_zeta(i,j,0,slot);
        zeta(i,j,0,slot) = z;
        if constexpr (mode == avg_pred) { avg(i,j,0) += w1*z; }
        const Real d = z+h(i,j,0);
        if (i < lo.x-NGROW || j < lo.y-NGROW) { return; }
        if (j <= hi.y+NGROW && (i != hi.x+1 || j < lo.y || j > hi.y)) {
            const Real speed = u.ghost(i,j,0,slot);
            u.live(i,j,0,slot) = speed;
            add<mode>(u,i,j,d+(parent_zeta(i-1,j,0,slot)+h(i-1,j,0)),speed);
        }
        if (i <= hi.x+NGROW && (j != hi.y+1 || i < lo.x || i > hi.x)) {
            const Real speed = v.ghost(i,j,0,slot);
            v.live(i,j,0,slot) = speed;
            add<mode>(v,i,j,d+(parent_zeta(i,j-1,0,slot)+h(i,j-1,0)),speed);
        }
    }
    /** Compute one valid face transport. On the boundary, keep the new predictor
     *  RHS and recover the saved speed before imposing the parent's flux. */
    template <int dir, int mode, int slot, int know>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void face (int i, int j, Side const& a, Real d, Real other) const noexcept
    {
        constexpr int dx = dir == 0;
        constexpr int dy = dir == 1;
        const bool low  = dx ? i == lo.x : j == lo.y;
        const bool high = dx ? i > hi.x : j > hi.y;
        Real speed = a.live(i,j,0,slot);
        if (low || high) {
            const int x = i-dx;
            const int y = j-dy;
            speed = a.saved(i,j,0,slot);
            const Real left = low ? parent_zeta(x,y,0,slot) : zeta(x,y,0,know);
            const Real right = high ? parent_zeta(i,j,0,slot) : zeta(i,j,0,know);
            remora_boundary::apply_transport(speed, a.flux, a.mask, i, j,
                h(x,y,0), left, h(i,j,0), right);
            a.live(i,j,0,slot) = speed;
            if (low)  { other = left + h(x,y,0); }
            if (high) { d = right + h(i,j,0); }
        }
        add<mode>(a,i,j,d+other,speed);
    }
};
#endif

// Reads from older time levels on a pipelined patch. In the full
// replay the surface ghost is copied from krhs to all three levels,
// while an interface speed at kstp comes from the saved interpolant.
struct StageBoundary
{
    Dim3 lo, hi;
    StagePlane<Real const> u, v;

    /** Read the old free surface after accounting for the ghost fill. */
    template <bool pipeline, class A>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real surface (A const& z, int i, int j, int kstp, int krhs) const noexcept
    {
        if constexpr (pipeline) {
            if (i < lo.x || i > hi.x || j < lo.y || j > hi.y) { return z(i,j,0,krhs); }
        }
        return z(i,j,0,kstp);
    }

    /** Read the old velocity after accounting for the normal face restriction. */
    template <bool pipeline, int dir, class A>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real speed (A const& a, int i, int j, int kstp) const noexcept
    {
        if constexpr (pipeline) {
            if (dir == 0 && (i == lo.x || i > hi.x)) { return u(i,j,0,kstp); }
            if (dir == 1 && (j == lo.y || j > hi.y)) { return v(i,j,0,kstp); }
        }
        return a(i,j,0,kstp);
    }
};

/** \brief f(i,j,k,dir) on the x-faces bx (dir 0) and the y-faces by (dir 1), with dir a
 *         std::integral_constant. On GPU one kernel over the boxes' bounding box covers both,
 *         so f, which may hold many arrays, is a kernel argument once; on CPU each box is a
 *         loop of its own.
 */
template <class F>
void ParallelForXY (Box const& bx, Box const& by, F const& f)
{
    using X = std::integral_constant<int,0>;
    using Y = std::integral_constant<int,1>;
#ifdef AMREX_USE_GPU
    const Box bb(amrex::min(bx.smallEnd(), by.smallEnd()), amrex::max(bx.bigEnd(), by.bigEnd()));
    ParallelFor(bb, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        if (bx.contains(i,j,k)) { f(i, j, k, X{}); }
        if (by.contains(i,j,k)) { f(i, j, k, Y{}); }
    });
#else
    ParallelFor(bx, by,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) { f(i, j, k, X{}); },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) { f(i, j, k, Y{}); });
#endif
}

// In the tiled path the global scratch holds these coefficients after
// the first predictor/corrector pair, until the next 3D advance.
enum FastCoeff : int { viscosity_x_r, viscosity_y_r, viscosity_y_p, viscosity_x_p, coriolis_area,
                       mask_word, n_coeff };

#ifdef AMREX_USE_CUDA
// Four mask planes share one scratch load in the double-precision tile.
// Keep the sign, exponent and leading fraction bit of each value. Common
// masks (including signed zeros, 1 and 2) are exact. Any remaining bits
// select the original array instead. A fixed exponent makes the packed
// scratch word a normal finite double, including in NaN-checking builds.
struct TileMasks
{
    using Bits = unsigned long long;
    static constexpr int width = 13;
    static constexpr int shift = 64-width;
    static constexpr Bits escape = (Bits(1)<<width)-1;
    static constexpr Bits base = Bits(0x3ff)<<52;
    enum Slot : int { rho, psi, u, v };

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    static Bits encode (Real x) noexcept
    {
        const auto bits = static_cast<Bits>(__double_as_longlong(x));
        return (bits & ((Bits(1)<<shift)-1)) ? escape : bits>>shift;
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    static Real pack (Real r, Real p, Real x, Real y) noexcept
    {
        const Bits word = base | encode(r) | (encode(p)<<width)
                        | (encode(x)<<(2*width)) | (encode(y)<<(3*width));
        return __longlong_as_double(static_cast<long long>(word));
    }

    template <Slot S>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    static Real get (Real word, Array4<Real const> const& original, int i, int j) noexcept
    {
        const auto bits = static_cast<Bits>(__double_as_longlong(word));
        const Bits code = (bits>>(width*S)) & escape;
        if (code == escape) { return original(i,j,0); }
        return __hiloint2double(static_cast<int>(code << (shift-32)), 0);
    }
};
#endif

/** Components of the barotropic scratch MultiFab (REMORA::vec_scratch_2d) */
enum ScratchComp : int { Dnew_comp, zwrk_comp, gzeta_comp, gzeta2_comp, gzetaSA_comp,
                         rhs_ubar_comp, rhs_vbar_comp, n_scratch_comps };

/** Components of the per-tile momentum fluxes: advection, viscosity, curvilinear terms */
enum FluxComp : int { aUFx, aUFe, aVFx, aVFe, hUFx, hUFe, hVFx, hVFe, cUFx, cVFe, n_flux_comps };
// The tile retains the two raw face sums in the curvature planes.
// Store the turn rate and Coriolis factor separately to keep both additions.
enum TileFlux : int { depth_f = n_flux_comps, curve_f, n_tile_flux };

/** Time-stepping scheme of a fast step */
enum Scheme : int { first_step, leapfrog, adams_moulton };

enum Couple : int { couple_none, couple_first, couple_second, couple_ab3 };

// The first predictor subtracts the 2D momentum RHS from the vertically
// integrated forcing, then uses the same time weights and history slots as
// the separate coupling pass. Each face owns its force and both slots.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real combine_forcing (int i, int j, Real rhs, int couple, Array4<Real> const& force,
                      Array4<Real> const& history) noexcept
{
    if (couple == couple_none) { return rhs + force(i,j,0); }
    const Real residual = force(i,j,0) - rhs;
    force(i,j,0) = residual;
    if (couple == couple_first) {
        rhs += residual;
    } else {
        const Real prev = history(i,j,0,0);
        if (couple == couple_second) {
            rhs = rhs + Real(1.5)*residual - Real(0.5)*prev;
        } else {
            const Real a = Real(23.0)/Real(12.0);
            const Real b = Real(16.0)/Real(12.0);
            const Real c = Real(5.0)/Real(12.0);
            rhs = rhs + a*residual - b*prev + c*history(i,j,0,1);
        }
        history(i,j,0,1) = prev;
    }
    history(i,j,0,0) = residual;
    return rhs;
}

/** The fields of the barotropic scratch MultiFab, by name */
struct ScratchFields
{
    Array4<Real> scr;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real& Dnew (int i, int j, int k) const noexcept { return scr(i,j,k,Dnew_comp); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real& zwrk (int i, int j, int k) const noexcept { return scr(i,j,k,zwrk_comp); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real& gzeta (int i, int j, int k) const noexcept { return scr(i,j,k,gzeta_comp); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real& gzeta2 (int i, int j, int k) const noexcept { return scr(i,j,k,gzeta2_comp); }
    // In the shared tile this plane holds the old total depth instead.
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real& old_depth (int i, int j, int k) const noexcept { return scr(i,j,k,gzeta2_comp); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real& gzetaSA (int i, int j, int k) const noexcept { return scr(i,j,k,gzetaSA_comp); }
};

/**
 * The free-surface step and the momentum fluxes of one box or tile of advance_2d, a member
 * function per pass. A kernel that runs several passes then holds each array once.
 */
struct FreeSurfaceAndFluxes : ScratchFields
{
    StagePlane<Real const> ubar, vbar, h, rhoS, rhoA, pm, pn, DUon, DVom, dndx, dmde;
    StagePlane<Real> zeta, rzeta;
    Array4<Real const> metr, metp, visc2_r, visc2_p, mskr, mskp;
    Array4<Real> znew, flx;
    Dim3 dlo, dhi;
    Real zcff1, zcff2, zcff3, zcff4, zcff5, fac, sixth;
    int krhs, kstp, knew, ptsk;
    bool store_rhs, is_periodic_in_x, is_periodic_in_y;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real pmn (int i, int j, int k) const noexcept { return metr(i,j,k,MetricR::pmn); }

    template <bool Tiled = false, bool pipeline = false, class T1, class T2>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void zeta_step (int i, int j, T1 sch, T2 store_direct, bool save = true,
                    Real tile_mask = one, StageBoundary const& bd = {}) const noexcept
    {
        const Real mask = Tiled ? tile_mask : mskr(i,j,0);
        // The tile reads pm and pn for both velocity directions. Recreate
        // the three products in set_derived_metrics order from those values.
        const Real metric = Tiled ? pm(i,j,0)*pn(i,j,0) : pmn(i,j,0);
        Real rhs_zeta = zero;
        Real zeta_new, zw;
        if (sch.value == first_step) {
            rhs_zeta = (DUon(i,j,0)-DUon(i+1,j,0))+
                       (DVom(i,j,0)-DVom(i,j+1,0));
            zeta_new = (zeta(i,j,0,kstp)+ metric*zcff1*rhs_zeta) * mask;
            zw = Real(0.5)*(zeta(i,j,0,kstp)+zeta_new);
        } else if (sch.value == leapfrog) {
            rhs_zeta = (DUon(i,j,0)-DUon(i+1,j,0))+
                       (DVom(i,j,0)-DVom(i,j+1,0));
            zeta_new = (bd.surface<pipeline>(zeta,i,j,kstp,krhs)+
                        metric*zcff1*rhs_zeta) * mask;
            if constexpr (pipeline) {
                // The reference rounds the sum term before fusing zcff5.
                zw = std::fma(zcff5, zeta(i,j,0,krhs), zcff4*
                    (bd.surface<pipeline>(zeta,i,j,kstp,krhs)+zeta_new));
            } else {
                zw = zcff5*zeta(i,j,0,krhs)+zcff4*(zeta(i,j,0,kstp)+zeta_new);
            }
        } else {
            const Real divergence = (DUon(i,j,0)-DUon(i+1,j,0))+
                                    (DVom(i,j,0)-DVom(i,j+1,0));
            if constexpr (pipeline) {
                // Fuse the divergence with the already rounded history
                // term, then subtract the second history term.
                const Real combined = std::fma(zcff1, divergence, zcff2*rzeta(i,j,0,kstp));
                const Real full = std::fma(-zcff3,rzeta(i,j,0,ptsk),combined);
                zeta_new = std::fma(metric,full,bd.surface<pipeline>(zeta,i,j,kstp,krhs));
            } else {
                const Real cff=zcff1*divergence;
                zeta_new = zeta(i,j,0,kstp)+metric*(cff+
                    zcff2*rzeta(i,j,0,kstp)-zcff3*rzeta(i,j,0,ptsk));
            }
            zeta_new *= mask;
            // Keep the separate kernel's rounding of the second product.
            if constexpr (Tiled) {
                zw = std::fma(zcff5, zeta_new, zcff4*zeta(i,j,0,krhs));
            } else {
                zw = zcff5*zeta_new+zcff4*zeta(i,j,0,krhs);
            }
        }
        Dnew(i,j,0) = zeta_new+h(i,j,0);
        zwrk(i,j,0) = zw;
        Real gz = (fac+rhoS(i,j,0))*zw;
        gzeta(i,j,0) = gz;
        if constexpr (Tiled) {
            // The depth at the old step already has both source values
            // here. Reuse the quadratic pressure plane for the adjacent
            // face updates. The pressure product is reconstructed below.
            old_depth(i,j,0) = bd.surface<pipeline>(zeta,i,j,kstp,krhs)+h(i,j,0);
        } else {
            gzeta2(i,j,0) = gz*zw;
        }
        gzetaSA(i,j,0) = zw*(rhoS(i,j,0)-rhoA(i,j,0));

        if (!save) { return; }
        if (store_direct.value) {
            if (!pipeline || (i >= bd.lo.x && i <= bd.hi.x && j >= bd.lo.y && j <= bd.hi.y)) {
                zeta(i,j,0,knew) = zeta_new;
            }
            if (store_rhs) { rzeta(i,j,0,krhs) = rhs_zeta; }
        } else {
            znew(i,j,0,0) = zeta_new;
            znew(i,j,0,1) = rhs_zeta;
        }
    }

    // Rho points: the x-flux of u (read on [lo-1:hi+1] x [lo:hi]) and the y-flux of v
    // (read on [lo:hi] x [lo-1:hi+1])
    template <class T1>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void adv_u_rho (int i, int j, T1 up3) const noexcept
    {
        if (up3.value) {
            Real uxx_i   = ubar(i-1,j,0,krhs)-two*ubar(i  ,j,0,krhs)+ubar(i+1,j,0,krhs);
            Real uxx_ip1 = ubar(i  ,j,0,krhs)-two*ubar(i+1,j,0,krhs)+ubar(i+2,j,0,krhs);

            Real Huxx_i   = DUon(i-1,j,0)-two*DUon(i  ,j,0)+DUon(i+1,j,0);
            Real Huxx_ip1 = DUon(i  ,j,0)-two*DUon(i+1,j,0)+DUon(i+2,j,0);

            if (i == dlo.x && !is_periodic_in_x) {
                uxx_i = uxx_ip1;
                Huxx_i = Huxx_ip1;
            }
            else if (i == dhi.x && !is_periodic_in_x) {
                uxx_ip1 = uxx_i;
                Huxx_ip1 = Huxx_i;
            }

            Real ubar_avg = ubar(i  ,j,0,krhs)+ubar(i+1,j,0,krhs);

            flx(i,j,0,aUFx)=Real(0.25)*(ubar_avg-sixth*(uxx_i+uxx_ip1)) * (DUon(i,j,0)+ DUon(i+1,j,0)-sixth*(Huxx_i+ Huxx_ip1));
        } else {
            flx(i,j,0,aUFx) = Real(0.25) * (DUon(i,j,0)+DUon(i+1,j,0)) * (ubar(i,j,0,krhs)+ubar(i+1,j,0,krhs));
        }
    }

    template <class T1>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void adv_v_rho (int i, int j, T1 up3) const noexcept
    {
        if (up3.value) {
            Real vee_j    = vbar(i,j-1,0,krhs)-two*vbar(i,j  ,0,krhs)+vbar(i,j+1,0,krhs);
            Real vee_jp1  = vbar(i,j  ,0,krhs)-two*vbar(i,j+1,0,krhs)+vbar(i,j+2,0,krhs);

            Real Hvee_j   = DVom(i,j-1,0)-two*DVom(i,j  ,0)+DVom(i,j+1,0);
            Real Hvee_jp1 = DVom(i,j  ,0)-two*DVom(i,j+1,0)+DVom(i,j+2,0);

            if (j == dlo.y and !is_periodic_in_y) {
                vee_j = vee_jp1;
                Hvee_j = Hvee_jp1;
            }
            else if (j == dhi.y and !is_periodic_in_y) {
                vee_jp1 = vee_j;
                Hvee_jp1 = Hvee_j;
            }

            Real cff1=vbar(i,j  ,0,krhs)+vbar(i,j+1,0,krhs);

            flx(i,j,0,aVFe) = Real(0.25) * (cff1-(vee_j + vee_jp1)*sixth) * (DVom(i,j  ,0)+ DVom(i,j+1,0) -
                                               sixth  * (Hvee_j+ Hvee_jp1));
        } else {
            flx(i,j,0,aVFe) = Real(0.25) * (DVom(i,j,0) + DVom(i,j+1,0))*(vbar(i,j,0,krhs)+vbar(i,j+1,0,krhs));
        }
    }

    // The two viscous fluxes at a rho point share the strain term cff, so one pass over
    // the tile grown by one computes it once for both. The x-flux is read on at most
    // [lo-1:hi+1] x [lo:hi] and the y-flux on [lo:hi] x [lo-1:hi+1]; the rest is computed
    // but not read.
    template <bool Cached = false>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void visc_rho (int i, int j, StagePlane<Real const> const& coeff = {}) const noexcept
    {
        // The CUDA tile already reads both inverse spacings. Evaluate the
        // ratios in the same order as set_derived_metrics, in FP64.
        const Real pm_on = Cached ? pm(i,j,0)/pn(i,j,0) : metr(i,j,0,MetricR::pmon_r);
        const Real pn_om = Cached ? pn(i,j,0)/pm(i,j,0) : metr(i,j,0,MetricR::pnom_r);
        const Real cff = Real(0.5)*(zeta(i,j,0,krhs)+h(i,j,0)) * ( pm_on *
                                    ( (pn(i  ,j,0) + pn(i+1,j,0)) * ubar(i+1,j,0,krhs)-
                                      (pn(i-1,j,0) + pn(i  ,j,0)) * ubar(i  ,j,0,krhs) )-
                                                pn_om *
                                    ( (pm(i,j  ,0) + pm(i,j+1,0)) * vbar(i,j+1,0,krhs)-
                                      (pm(i,j-1,0) + pm(i,j  ,0)) * vbar(i,j  ,0,krhs) ) );
        if constexpr (Cached) {
            flx(i,j,0,hUFx) = coeff(i,j,0,viscosity_x_r) * cff;
            flx(i,j,0,hVFe) = coeff(i,j,0,viscosity_y_r) * cff;
        } else {
            const Real on_r = metr(i,j,0,MetricR::on_r);
            const Real om_r = metr(i,j,0,MetricR::om_r);
            flx(i,j,0,hUFx) = on_r * on_r * visc2_r(i,j,0) * cff;
            flx(i,j,0,hVFe) = om_r * om_r * visc2_r(i,j,0) * cff;
        }
    }

    // Psi points: the y-fluxes of u and the x-fluxes of v, both on [lo:hi+1]^2
    template <class T1>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void adv_u_psi (int i, int j, T1 up3) const noexcept
    {
        if (up3.value) {
            Real uee_j   = ubar(i,j-1,0,krhs)-two*ubar(i,j  ,0,krhs)+ubar(i,j+1,0,krhs);
            Real uee_jm1 = ubar(i,j-2,0,krhs)-two*ubar(i,j-1,0,krhs)+ubar(i,j  ,0,krhs);

            Real Hvxx_i   = DVom(i-1,j,0)-two*DVom(i  ,j,0)+DVom(i+1,j,0);
            Real Hvxx_im1 = DVom(i-2,j,0)-two*DVom(i-1,j,0)+DVom(i  ,j,0);

            if (j == dlo.y and !is_periodic_in_y) {
                uee_jm1 = uee_j;
            } else if (j == dhi.y+1 and !is_periodic_in_y) {
                uee_j = uee_jm1;
            }

            Real cff1=ubar(i,j  ,0,krhs)+ubar(i,j-1,0,krhs);
            Real cff2=DVom(i,j,0)+DVom(i-1,j,0);

            flx(i,j,0,aUFe)=Real(0.25)*(cff1-(uee_j+uee_jm1)*sixth)*
              (cff2-sixth*(Hvxx_i+Hvxx_im1));
        } else {
            flx(i,j,0,aUFe) = Real(0.25) * (DVom(i,j,0)+DVom(i-1,j,0)) * (ubar(i,j,0,krhs)+ubar(i,j-1,0,krhs));
        }
    }

    template <class T1>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void adv_v_psi (int i, int j, T1 up3) const noexcept
    {
        if (up3.value) {
            Real vxx_i   = vbar(i-1,j,0,krhs)-two*vbar(i  ,j,0,krhs)+vbar(i+1,j,0,krhs);
            Real vxx_im1 = vbar(i-2,j,0,krhs)-two*vbar(i-1,j,0,krhs)+vbar(i  ,j,0,krhs);

            Real Huee_j   = DUon(i,j-1,0)-two*DUon(i,j  ,0)+DUon(i,j+1,0);
            Real Huee_jm1 = DUon(i,j-2,0)-two*DUon(i,j-1,0)+DUon(i,j  ,0);

            if (i == dlo.x and !is_periodic_in_x) {
                vxx_im1 = vxx_i;
            } else if (i == dhi.x + 1 and !is_periodic_in_x) {
                vxx_i = vxx_im1;
            }

            Real cff1=vbar(i  ,j,0,krhs)+vbar(i-1,j,0,krhs);
            Real cff2=DUon(i,j,0)+DUon(i,j-1,0);

            flx(i,j,0,aVFx)=Real(0.25)*(cff1-(vxx_i + vxx_im1)*sixth)* (cff2-sixth*(Huee_j+ Huee_jm1));
        } else {
            flx(i,j,0,aVFx) = Real(0.25) * (DUon(i,j,0) + DUon(i,j-1,0))*(vbar(i,j,0,krhs)+vbar(i-1,j,0,krhs));
        }
    }

    // Both viscous fluxes at a psi point, on [lo:hi+1]^2, from one shared strain term
    template <bool Cached = false>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void visc_psi (int i, int j, StagePlane<Real const> const& coeff = {},
                   Real tile_mask = one) const noexcept
    {
        Real pm_on, pn_om;
        if constexpr (Cached) {
            const Real sum_pm = pm(i-1,j-1,0)+pm(i-1,j,0)+pm(i,j-1,0)+pm(i,j,0);
            const Real sum_pn = pn(i-1,j-1,0)+pn(i-1,j,0)+pn(i,j-1,0)+pn(i,j,0);
            pm_on = sum_pm/sum_pn;
            pn_om = sum_pn/sum_pm;
        } else {
            pm_on = metp(i,j,0,MetricP::pmon_p);
            pn_om = metp(i,j,0,MetricP::pnom_p);
        }
        const Real cff = (Cached ? tile_mask : mskp(i,j,0)) * Real(0.125) *
                    ((zeta(i-1,j  ,0,krhs)+h(i-1,j  ,0)) + (zeta(i,j  ,0,krhs)+h(i,j  ,0))+
                     (zeta(i-1,j-1,0,krhs)+h(i-1,j-1,0)) + (zeta(i,j-1,0,krhs)+h(i,j-1,0)))*
                    (pm_on*
                     ((pn(i  ,j-1,0)+pn(i  ,j,0))*vbar(i  ,j,0,krhs)-
                      (pn(i-1,j-1,0)+pn(i-1,j,0))*vbar(i-1,j,0,krhs))+
                     pn_om*
                     ((pm(i-1,j  ,0)+pm(i,j  ,0))*ubar(i,j  ,0,krhs)-
                      (pm(i-1,j-1,0)+pm(i,j-1,0))*ubar(i,j-1,0,krhs)));
        if constexpr (Cached) {
            flx(i,j,0,hUFe) = coeff(i,j,0,viscosity_y_p) * cff;
            flx(i,j,0,hVFx) = coeff(i,j,0,viscosity_x_p) * cff;
        } else {
            const Real om_p = metp(i,j,0,MetricP::om_p);
            const Real on_p = metp(i,j,0,MetricP::on_p);
            flx(i,j,0,hUFe) = om_p*om_p*visc2_p(i,j,0)*cff;
            flx(i,j,0,hVFx) = on_p*on_p*visc2_p(i,j,0)*cff;
        }
    }

    template <bool Tiled = false>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void curv_rho (int i, int j) const noexcept
    {
        Real cff1 = Real(0.5) * (vbar(i,j,0,krhs) + vbar(i  ,j+1,0,krhs));
        Real cff2 = Real(0.5) * (ubar(i,j,0,krhs) + ubar(i+1,j  ,0,krhs));
        Real cff3 = cff1 * dndx(i,j,0);
        Real cff4 = cff2 * dmde(i,j,0);
        Real cff = (zeta(i,j,0,krhs)+h(i,j,0)) * (cff3 - cff4);
        if constexpr (Tiled) {
            flx(i,j,0,cUFx) = vbar(i,j,0,krhs) + vbar(i,j+1,0,krhs);
            flx(i,j,0,cVFe) = ubar(i,j,0,krhs) + ubar(i+1,j,0,krhs);
            flx(i,j,0,curve_f) = cff;
        } else {
            flx(i,j,0,cUFx) = cff * cff1;
            flx(i,j,0,cVFe) = cff * cff2;
        }
    }
};

/**
 * The momentum right-hand side and time step of one box or tile of advance_2d, a member
 * function per part, so that a kernel that runs several of them holds each array once.
 */
struct MomentumStep : ScratchFields
{
    StagePlane<Real const> h, rhoA, pm, pn, metu, metv, zeta, rufrc, rvfrc;
    StagePlane<Real> ubar, vbar, rubar, rvbar;
    Array4<Real const> fcor, metr, msku, mskv, flx;
    Real g_half, mcff1, mcff2, mcff3;
    int krhs, kstp, knew, ptsk;

    template <bool Cached, int Component>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real speed_sum (int i, int j) const noexcept
    {
        if constexpr (Cached) { return flx(i,j,0,Component); }
        if constexpr (Component == cUFx) { return vbar(i,j,0,krhs)+vbar(i,j+1,0,krhs); }
        return ubar(i,j,0,krhs)+ubar(i+1,j,0,krhs);
    }

    template <bool Cached, int Component>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real curvature (int i, int j) const noexcept
    {
        if constexpr (!Cached) { return flx(i,j,0,Component); }
        return remora_tracer::rounded_product(flx(i,j,0,curve_f),Real(0.5)*flx(i,j,0,Component));
    }

    /** Depth times half the local Coriolis area factor at a rho point. */
    template <bool Cached>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real rotation (int i, int j) const noexcept
    {
        if constexpr (Cached) { return flx(i,j,0,depth_f); }
        return Real(0.5)*(zeta(i,j,0,krhs)+h(i,j,0)) * (fcor(i,j,0)*metr(i,j,0,MetricR::omn));
    }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real on_u (int i, int j, int k) const noexcept { return metu(i,j,k,MetricU::on_u); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real pmn4_u (int i, int j, int k) const noexcept { return metu(i,j,k,MetricU::pmn4_u); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real om_v (int i, int j, int k) const noexcept { return metv(i,j,k,MetricV::om_v); }
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real pmn4_v (int i, int j, int k) const noexcept { return metv(i,j,k,MetricV::pmn4_v); }

    //
    // Right-hand side of the 2D momentum equations, the terms in the order the
    // separate kernels added them: pressure gradient and advection, then Coriolis (with
    // fomn = fcor/(pm*pn)), curvilinear and viscosity; and the time step it drives.
    //
    /** Recover the quadratic term in the barotropic pressure gradient. */
    template <bool Tiled>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real quadratic_pressure (int i, int j) const noexcept
    {
        if constexpr (!Tiled) { return gzeta2(i,j,0); }
        // Match the rounding at the original store before taking a difference.
        return remora_tracer::rounded_product(gzeta(i,j,0),zwrk(i,j,0));
    }

    template <bool Tiled = false>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real rhs_u_pgadv (int i, int j) const noexcept
    {
        Real rhs = g_half * on_u(i,j,0) *
                      ((    h(i-1,j,0) +     h(i,j,0))*
                       (gzeta(i-1,j,0) - gzeta(i,j,0))+
                       (    h(i-1,j,0) -     h(i,j,0))*
                       (      gzetaSA(i-1,j,0) + gzetaSA(i,j,0)+
                        third*(   rhoA(i-1,j,0) -    rhoA(i,j,0))*
                             (   zwrk(i-1,j,0) -    zwrk(i,j,0)))+
                       (quadratic_pressure<Tiled>(i-1,j)-quadratic_pressure<Tiled>(i,j)));

        rhs -= ((flx(i,j  ,0,aUFx)-flx(i-1,j,0,aUFx)) +
                (flx(i-int(Tiled),j+1-int(Tiled),0,aUFe)-flx(i-int(Tiled),j-int(Tiled),0,aUFe)));
        return rhs;
    }

    template <bool Tiled = false>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real rhs_v_pgadv (int i, int j) const noexcept
    {
        Real rhs = g_half*om_v(i,j,0) *
                      ((    h(i,j-1,0) +     h(i,j,0))*
                       (gzeta(i,j-1,0) - gzeta(i,j,0))+
                       (    h(i,j-1,0) -     h(i,j,0))*
                       (gzetaSA(i,j-1,0)+ gzetaSA(i,j  ,0)+
                        third*(rhoA(i,j-1,0)- rhoA(i,j  ,0))*
                             (zwrk(i,j-1,0)- zwrk(i,j  ,0)))+
                       (quadratic_pressure<Tiled>(i,j-1)-quadratic_pressure<Tiled>(i,j)));

        rhs -= ((flx(i+1-int(Tiled),j-int(Tiled),0,aVFx)-flx(i-int(Tiled),j-int(Tiled),0,aVFx)) +
                (flx(i  ,j,0,aVFe)-flx(i,j-1,0,aVFe)));
        return rhs;
    }

    template <bool Cached = false, class T1, class T2>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real rhs_u_more (int i, int j, Real rhs, T1 cor, T2 curv) const noexcept
    {
        if (cor.value) {
            Real UFx_i   = rotation<Cached>(i  ,j) * speed_sum<Cached,cUFx>(i  ,j);
            Real UFx_im1 = rotation<Cached>(i-1,j) * speed_sum<Cached,cUFx>(i-1,j);
            rhs += Real(0.5)*(UFx_i + UFx_im1);
        }

        if (curv.value) {
            rhs += Real(0.5) * (curvature<Cached,cUFx>(i,j) + curvature<Cached,cUFx>(i-1,j));
        }

        const Real cff1=Real(0.5)*(pn(i-1,j,0)+pn(i,j,0))*(flx(i,j  ,0,hUFx)-flx(i-1,j,0,hUFx));
        const Real cff2=Real(0.5)*(pm(i-1,j,0)+pm(i,j,0))*(flx(i-int(Cached),j+1-int(Cached),0,hUFe)-flx(i-int(Cached),j-int(Cached),0,hUFe));
        return rhs + (cff1+cff2);
    }

    template <bool Cached = false, class T1, class T2>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real rhs_v_more (int i, int j, Real rhs, T1 cor, T2 curv) const noexcept
    {
        if (cor.value) {
            Real VFe_j   = rotation<Cached>(i,j  ) * speed_sum<Cached,cVFe>(i,j  );
            Real VFe_jm1 = rotation<Cached>(i,j-1) * speed_sum<Cached,cVFe>(i,j-1);
            rhs -= Real(0.5)*(VFe_j + VFe_jm1);
        }

        if (curv.value) {
            rhs -= Real(0.5) * (curvature<Cached,cVFe>(i,j) + curvature<Cached,cVFe>(i,j-1));
        }

        const Real cff1=Real(0.5)*(pn(i,j-1,0)+pn(i,j,0))*(flx(i+1-int(Cached),j-int(Cached),0,hVFx)-flx(i-int(Cached),j-int(Cached),0,hVFx));
        const Real cff2=Real(0.5)*(pm(i,j-1,0)+pm(i,j,0))*(flx(i  ,j,0,hVFe)-flx(i,j-1,0,hVFe));
        return rhs + (cff1-cff2);
    }

    //
    // Time step of the 2D momentum equations, from the right-hand side with the 3D
    // forcing added, and Dstp = zeta(kstp) + h. If predictor step, load right-side-term
    // into shared arrays for the subsequent corrector step.
    //
    template <bool Tiled = false, bool pipeline = false, class T1>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void step_u (int i, int j, Real rhs, T1 am3, bool is_pred,
                 Real tile_mask = one, StageBoundary const& bd = {}) const noexcept
    {
        const Real mask = Tiled ? tile_mask : msku(i,j,0);
        const Real cff = Tiled
            ? (pm(i,j,0)+pm(i-1,j,0))*(pn(i,j,0)+pn(i-1,j,0)) : pmn4_u(i,j,0);
        Real Dnew_avg=one/(Dnew(i,j,0)+Dnew(i-1,j,0));
        const Real Dstp_sum = Tiled ? old_depth(i,j,0)+old_depth(i-1,j,0)
            : (bd.surface<pipeline>(zeta,i,j,kstp,krhs)+h(i,j,0)) +
              (bd.surface<pipeline>(zeta,i-1,j,kstp,krhs)+h(i-1,j,0));
        const Real old_speed = bd.speed<pipeline,0>(ubar,i,j,kstp);
        if (am3.value) {
            ubar(i,j,0,knew)=(old_speed*Dstp_sum+
                             cff*(mcff1*rhs+
                                  mcff2*rubar(i,j,0,kstp)-
                                  mcff3*rubar(i,j,0,ptsk)))*Dnew_avg * mask;
        } else if constexpr (Tiled) {
            // The original predictor rounds the forcing product before the FMA.
            ubar(i,j,0,knew) = std::fma(old_speed, Dstp_sum, cff*mcff1*rhs)
                              * Dnew_avg * mask;
        } else {
            ubar(i,j,0,knew)=(old_speed*Dstp_sum+
                              cff*mcff1*rhs)*Dnew_avg * mask;
        }
        if (is_pred) {
            rubar(i,j,0,krhs)=rhs;
        }
    }

    template <bool Tiled = false, bool pipeline = false, class T1>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void step_v (int i, int j, Real rhs, T1 am3, bool is_pred,
                 Real tile_mask = one, StageBoundary const& bd = {}) const noexcept
    {
        const Real mask = Tiled ? tile_mask : mskv(i,j,0);
        const Real cff = Tiled
            ? (pm(i,j,0)+pm(i,j-1,0))*(pn(i,j,0)+pn(i,j-1,0)) : pmn4_v(i,j,0);
        Real Dnew_avg=one/(Dnew(i,j,0)+Dnew(i,j-1,0));
        const Real Dstp_sum = Tiled ? old_depth(i,j,0)+old_depth(i,j-1,0)
            : (bd.surface<pipeline>(zeta,i,j,kstp,krhs)+h(i,j,0)) +
              (bd.surface<pipeline>(zeta,i,j-1,kstp,krhs)+h(i,j-1,0));
        const Real old_speed = bd.speed<pipeline,1>(vbar,i,j,kstp);
        if (am3.value) {
            vbar(i,j,0,knew)=(old_speed*Dstp_sum+
                             cff*(mcff1*rhs+
                                  mcff2*rvbar(i,j,0,kstp)-
                                  mcff3*rvbar(i,j,0,ptsk)))*Dnew_avg * mask;
        } else if constexpr (Tiled) {
            vbar(i,j,0,knew) = std::fma(old_speed, Dstp_sum, cff*mcff1*rhs)
                              * Dnew_avg * mask;
        } else {
            vbar(i,j,0,knew)=(old_speed*Dstp_sum+
                              cff*mcff1*rhs)*Dnew_avg * mask;
        }
        if (is_pred) {
            rvbar(i,j,0,krhs)=rhs;
        }
    }
};
} // namespace

/**
 * Whether the boundary conditions of ubar and vbar leave every ghost face inside the domain equal
 * to the value its own box holds, so that no exchange has to follow them. Only the conditions on
 * the velocity normal to a side write faces of the domain itself. The fixed-value and gradient
 * ones also fill the box's outermost ghost rows (face_shrink in impose_xvel_bcs), and the
 * reflecting ones leave the domain face alone. Radiation conditions and those that read boundary
 * data do not fill the outermost rows.
 */
bool
REMORA::uvbar_bcs_fill_ghost_faces () const
{
    const auto local = [] (int type) {
        return type == REMORABCType::ext_dir || type == REMORABCType::foextrap
            || type == REMORABCType::reflect_even || type == REMORABCType::reflect_odd;
    };
    for (int dir = 0; dir < 2; ++dir) {
        if (geom[0].isPeriodic(dir)) { continue; }
        const BCRec& bc = domain_bcs_type[(dir == 0) ? ubar_bc() : vbar_bc()];
        if (!local(bc.lo(dir)) || !local(bc.hi(dir))) { return false; }
    }
    return true;
}

/** Nonlinear shallow-water rpimitive equations predictor (Leap-frog) and
 * corrector (Adams-Moulton) time-stepping engine. Corresponds to Nonlinear/step2d_LF_AM3.h
 * in ROMS.
 *
 * @param[in   ] lev        level of refinement (coarsest level is 0)
 * @param[in   ] mf_rhoS    density perturbation
 * @param[in   ] mf_rhoA    vertically-averaged density
 * @param[inout] mf_ru2d    RHS contributions to 2D u-momentum
 * @param[inout] mf_rv2d    RHS contribtuions to 2D v-momentum
 * @param[inout] mf_rufrc   before first predictor, vertical integral of 3D RHS for uvel, converted to forcing terms
 * @param[inout] mf_rvfrc   before first predictor, vertical integral of 3D RHS for vvel, converted to forcing term
 * @param[inout] mf_Zt_avg1 average of sea surface height over all fast steps
 * @param[inout] mf_DU_avg1 time-averaged u-flux for 2D equations
 * @param[inout] mf_DU_avg2 time-averaged u-flux for 3D equation coupling
 * @param[inout] mf_DV_avg1 time-averaged v-flux for 2D equations
 * @param[inout] mf_DV_avg2 time-averaged v-flux for 3D equation coupling
 * @param[inout] mf_rubar   RHS of vertically integrated u-momentum
 * @param[inout] mf_rvbar   RHS of vertically integrated v-momentum
 * @param[inout] mf_rzeta   RHS of sea surface height
 * @param[inout] mf_ubar    vertically integrated u-momentum
 * @param[inout] mf_vbar    vertically integrated v-momentum
 * @param[inout] mf_zeta    Sea-surface height
 * @param[in   ] mf_h       Bathymetry
 * @param[in   ] mf_pm      1 / dx
 * @param[in   ] mf_pn      1 / dy
 * @param[in   ] mf_fcor    Coriolis factor
 * @param[inout] mf_visc2_p Harmonic viscosity at psi points
 * @param[inout] mf_visc2_r Harmoic viscosity at rho points
 * @param[in   ] mf_mskr    Land-sea mask at rho-points
 * @param[in   ] mf_msku    Land-sea mask at u-points
 * @param[in   ] mf_mskv    Land-sea mask at v-points
 * @param[in   ] mf_mskp    Land-sea mask at psi-points
 * @param[in   ] dtfast_lev Length of current barotropic step
 * @param[in   ] predictor_2d_step Is this a predictor step?
 * @param[in   ] first_2d_step Is this the first barotropic step?
 * @param[in   ] my_iif     Which barotropic predictor-corrector pair?
 * @param[inout] next_indx1 Cached time index for the corrector
 * @param[in   ] first_replay First pair deferring its interface fill, or -1
 */

void
REMORA::advance_2d (int lev,
                   MultiFab const* mf_rhoS,
                   MultiFab const* mf_rhoA,
                   MultiFab      * mf_ru2d,
                   MultiFab      * mf_rv2d,
                   MultiFab      * mf_rufrc,
                   MultiFab      * mf_rvfrc,
                   MultiFab      * mf_Zt_avg1,
                   std::unique_ptr<MultiFab>& mf_DU_avg1,
                   std::unique_ptr<MultiFab>& mf_DU_avg2,
                   std::unique_ptr<MultiFab>& mf_DV_avg1,
                   std::unique_ptr<MultiFab>& mf_DV_avg2,
                   std::unique_ptr<MultiFab>& mf_rubar,
                   std::unique_ptr<MultiFab>& mf_rvbar,
                   std::unique_ptr<MultiFab>& mf_rzeta,
                   std::unique_ptr<MultiFab>& mf_ubar,
                   std::unique_ptr<MultiFab>& mf_vbar,
                   MultiFab      * mf_zeta,
                   MultiFab const* mf_h,
                   MultiFab const* mf_pm,
                   MultiFab const* mf_pn,
                   MultiFab const* mf_fcor,
                   MultiFab const* mf_visc2_p,
                   MultiFab const* mf_visc2_r,
                   MultiFab const* mf_mskr,
                   MultiFab const* mf_msku,
                   MultiFab const* mf_mskv,
                   MultiFab const* mf_mskp,
                   Real dtfast_lev,
                   bool predictor_2d_step,
                   bool first_2d_step, int my_iif,
                   int & next_indx1, int first_replay)
{
    BL_PROFILE("REMORA::advance_2d()");
    int iic = istep[lev];
    int ntfirst = 0;

    int knew = 3;
    int krhs = (my_iif + iic) % 2 + 1;
    int kstp = my_iif <=1 ? iic % 2 + 1 : (iic % 2 + my_iif % 2 + 1) % 2 + 1;
    int indx1 = krhs;
    if (predictor_2d_step) {
        next_indx1 = 3 - indx1;
    } else {
        knew = next_indx1;
        kstp = 3 - knew;
        krhs = 3;
        //If it's not the auxiliary time step, set indx1 to next_indx1
        // NOTE: should this ever not execute?
        // Include indx1 updates for diagnostic purposes?
        //        if (my_iif<nfast+1)
        //            indx1=next_indx1;
    }
    int ptsk = 3-kstp;
    knew-=1;
    krhs-=1;
    kstp-=1;
    // Include indx1 updates for diagnostic purposes?
    //indx1-=1;
    ptsk-=1;
    // Split passes use global scratch to connect the stages of one update.
    // Tiled passes use shared memory instead. An isolated fine patch can
    // keep two sets of transports, reading one as it writes the next.
    MultiFab& mf_DUon = *vec_DUon[lev];
    MultiFab& mf_DVom = *vec_DVom[lev];

    // What one pass hands the next: the cell fields the face pass reads from both sides of
    // a face, and the momentum right-hand sides (face-centred, stored at their face index).
    // The rest of what the step used to stage here (Drhs, Dstp, fomn, rhs_zeta, zeta_new)
    // is recomputed where it is read, with the expression and operand order of the kernels
    // it replaces, so the results are unchanged.
    static_assert(n_scratch_comps == n_scratch_2d);
    MultiFab& mf = *vec_scratch_2d[lev];

    //  Time-averaging weights
    auto weight1 = vec_weight1.dataPtr();
    auto weight2 = vec_weight2.dataPtr();
    const int avg_mode = predictor_2d_step ? (first_2d_step ? avg_first_pred : avg_pred)
                                           : avg_corr;
    Real cff1_wt1 = zero;
    Real cff2_wt  = zero;
    if (avg_mode == avg_first_pred) {
        cff2_wt = (Real(-1.0)/Real(12.0))*weight2[my_iif+1];
    } else if (avg_mode == avg_pred) {
        cff1_wt1 = weight1[my_iif-1];
        cff2_wt  = (Real(8.0)/Real(12.0))*weight2[my_iif]-
                   (one/Real(12.0))*weight2[my_iif+1];
    } else if (first_2d_step) {
        cff2_wt = weight2[my_iif];
    } else {
        cff2_wt = Real(5.0)/Real(12.0)*weight2[my_iif];
    }

    // Whether set_2d_cf_flux may replace the fluxes on the coarse-fine interface faces below
    const bool cf_flux = cf_impose_flux && lev > 0;

    // Average the transport only after all exchanges and interface corrections.
    // On an isolated first predictor, FillBoundary has no other copy to supply.
    bool local_flux = false;
#ifdef AMREX_USE_CUDA
    local_flux = first_2d_step && predictor_2d_step && Gpu::inLaunchRegion()
        && ParallelDescriptor::NProcs() == 1 && !geom[lev].isAnyPeriodic()
        && mf_DUon.boxArray().size() == 1 && mf_DVom.boxArray().size() == 1;
#endif
    const bool exchange_flux = cf_flux || (!local_flux && !uvbar_exchanged_after_bcs[lev][krhs]);
#ifdef AMREX_USE_CUDA
    // The complete cache test is invariant throughout this fast loop.
    // For an isolated nonperiodic box the mask is a subset of the ghost
    // band. Equal counts imply every ghost is supplied by the parent.
    bool pipelined = false;
    constexpr int alt_u = n_coeff, alt_v = alt_u+1;
#endif

    // Barotropic mass fluxes DUon and DVom: ubar and vbar times the depth zeta(krhs) + h
    // averaged to the face and the face length, both directions in one launch, with their
    // time averages unless the fluxes are exchanged afterwards. The predictor's time average
    // of the free surface, which reads only zeta(krhs), goes in the same launch.
    //
    // This loop and the main one below read and write only each box's own data, so on GPU
    // they share one synchronization at either end unless the fluxes are exchanged or reset,
    // or the climatology is read, in between.
    BL_PROFILE_VAR("REMORA::advance_2d()::flux",pflux);
    std::optional<BoxLocalLoops> box_local(std::in_place);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*mf_rhoS, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real const> const& ubar = mf_ubar->const_array(mfi);
        Array4<Real const> const& vbar = mf_vbar->const_array(mfi);
        Array4<Real const> const& zeta = mf_zeta->const_array(mfi);
        Array4<Real const> const& h    = mf_h->const_array(mfi);

        Array4<Real const> const& on_u = vec_metric_u[lev]->const_array(mfi,MetricU::on_u);
        Array4<Real const> const& om_v = vec_metric_v[lev]->const_array(mfi,MetricV::om_v);

        auto DUon = mf_DUon.array(mfi);
        auto DVom = mf_DVom.array(mfi);
        Array4<Real> const& DU_avg1 = mf_DU_avg1->array(mfi);
        Array4<Real> const& DU_avg2 = mf_DU_avg2->array(mfi);
        Array4<Real> const& DV_avg1 = mf_DV_avg1->array(mfi);
        Array4<Real> const& DV_avg2 = mf_DV_avg2->array(mfi);
        Array4<Real> const& Zt_avg1 = mf_Zt_avg1->array(mfi);
#ifdef AMREX_USE_CUDA
        if (first_replay >= 1 && my_iif >= first_replay && my_iif < nfast
            && std::is_same_v<Real,double> && Gpu::inLaunchRegion() && NGROW == 2
            && solverChoice.use_coriolis && solverChoice.use_curvilinear_grid
            && solverChoice.uv_Hadv_scheme == AdvectionScheme::upstream3
            && mf.nComp() > alt_v) {
            const auto& cache = cf_2d_cache[lev];
            const auto& band = cf_band[lev];
            pipelined = cache[0].pts.size(mfi) == band[0].size(mfi)
                      && cache[1].pts.size(mfi) == band[1].size(mfi)
                      && cache[2].pts.size(mfi) == band[2].size(mfi);
            AMREX_ALWAYS_ASSERT(!exchange_flux && Gpu::inStreamOrderedRegion() && lev > 0);
            if (pipelined && (!predictor_2d_step || my_iif > first_replay)) { continue; }
        }
        if (first_replay >= 0 && (!predictor_2d_step || my_iif > first_replay)) {
            // The first predictor uses the completed unbatched fill. Here
            // krhs is the previous stage's knew, including for the final
            // averaging-only predictor. Its know was the predictor's krhs
            // (current corrector's kstp) or the other leapfrog slot.
            AMREX_ALWAYS_ASSERT(!exchange_flux && Gpu::inStreamOrderedRegion() && lev > 0);
            const int know = predictor_2d_step ? 1-krhs : kstp;
            const auto& cache = cf_2d_cache[lev];
            const auto& flux = cf_iface_flux[lev];
            const auto field = [&] (MultiFab& dst, int slot) {
                return TransportReplay::Field{dst.array(mfi), cache[slot].vals->const_array(mfi),
                                               cache[slot].mask->const_array(mfi)};
            };
            const Box valid = makeSlab(mfi.tilebox(),2,0);
            const TransportReplay op{
                field(*mf_zeta,2), h, Zt_avg1,
                {field(*mf_ubar,0), FPr_ubar[lev-1].KeptFaces().second.const_array(mfi),
                 flux.u->const_array(mfi), mf_msku->const_array(mfi), on_u, DUon, DU_avg1, DU_avg2},
                {field(*mf_vbar,1), FPr_vbar[lev-1].KeptFaces().second.const_array(mfi),
                 flux.v->const_array(mfi), mf_mskv->const_array(mfi), om_v, DVom, DV_avg1, DV_avg2},
                amrex::lbound(valid), amrex::ubound(valid), know, krhs, cff1_wt1, cff2_wt};
            const Box outer = grow(valid,IntVect(NGROW+1,NGROW+1,0));
            if (predictor_2d_step) {
                ParallelFor(outer, [=] AMREX_GPU_DEVICE (int i,int j,int) { op.run<avg_pred>(i,j); });
            } else {
                ParallelFor(outer, [=] AMREX_GPU_DEVICE (int i,int j,int) { op.run<avg_corr>(i,j); });
            }
            continue;
        }
#else
        amrex::ignore_unused(first_replay);
#endif

        // Empty unless this is a predictor step
        const Box zbx = predictor_2d_step
                      ? makeSlab(mfi.growntilebox(IntVect(NGROW+1,NGROW+1,0)),2,0) : Box();

        AnyCTO(TypeList<CompileTimeOptions<avg_none,avg_first_pred,avg_pred,avg_corr>,
                        CompileTimeOptions<0,1>>{},
               {exchange_flux ? int(avg_none) : avg_mode, first_2d_step ? 1 : 0},
        [&] (auto const& fu, auto const& fv, auto const& fz) {
            ParallelFor(makeSlab(mfi.grownnodaltilebox(0, IntVect(NGROW,NGROW,0)),2,0),
                        makeSlab(mfi.grownnodaltilebox(1, IntVect(NGROW,NGROW,0)),2,0),
                        zbx, fu, fv, fz);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int, auto mode, auto)
        {
            Real cff1= Real(0.5) * on_u(i,j,0) *((zeta(i,j,0,krhs)+h(i,j,0))+
                                                (zeta(i-1,j,0,krhs)+h(i-1,j,0)));
            const Real DU = ubar(i,j,0,krhs)*cff1;
            DUon(i,j,0) = DU;
            accumulate_flux_avg<decltype(mode)::value>(i, j, DU, DU_avg1, DU_avg2, cff1_wt1, cff2_wt);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int, auto mode, auto)
        {
            Real cff1= Real(0.5) * om_v(i,j,0) * ((zeta(i,j,0,krhs)+h(i,j,0))+
                                                 (zeta(i,j-1,0,krhs)+h(i,j-1,0)));
            const Real DV = vbar(i,j,0,krhs)*cff1;
            DVom(i,j,0) = DV;
            accumulate_flux_avg<decltype(mode)::value>(i, j, DV, DV_avg1, DV_avg2, cff1_wt1, cff2_wt);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int, auto, auto first)
        {
            if (first.value) {
                Zt_avg1(i,j,0)=zero;
            } else {
                Zt_avg1(i,j,0) += cff1_wt1*zeta(i,j,0,krhs);
            }
        });
    }

    BL_PROFILE_VAR_STOP(pflux);

    // The loop above also computes each box's ghost faces of the fluxes from the ghost cells
    // of its inputs. On faces another box owns these match that box's values bit for bit,
    // so the exchange changes nothing, provided that
    //  - ubar and vbar component krhs were exchanged after their boundary conditions
    //    (uvbar_exchanged_after_bcs). The conditions set the velocity on a non-periodic
    //    domain face everywhere except in the box's outermost ghost row, which keeps the
    //    neighbour's value from before the neighbour applied its own conditions until a later
    //    exchange replaces it. zeta, h and the metrics need no such condition: their ghost
    //    cells inside the domain come from exchanges, and their boundary conditions write
    //    only outside it; and
    //  - set_2d_cf_flux has not changed any face, since it writes only each box's own faces.
    bool clim_update = false;
#ifdef REMORA_USE_NETCDF
    clim_update = solverChoice.do_m2_clim_nudg;
#endif
    BL_PROFILE_VAR("REMORA::advance_2d()::flux_exchange",pfluxex);
    if (cf_flux || exchange_flux || clim_update) { box_local.reset(); }
    if (cf_flux) {
        // The fluxes are those of component krhs: the start of the fast step in a predictor,
        // its end in a corrector
        const int iif_flux = predictor_2d_step ? my_iif : my_iif+1;
        set_2d_cf_flux(lev, t_old[lev], mf_DUon, mf_DVom, Real(iif_flux)/Real(ndtfast));
    }
    if (exchange_flux) {
        // One exchange for both so their messages are in flight together
        amrex::FillBoundary(Vector<MultiFab*>{&mf_DUon, &mf_DVom}, geom[lev].periodicity());
    }

#ifdef REMORA_USE_NETCDF
    if (solverChoice.do_m2_clim_nudg) {
        ubar_clim_data_from_file->update_interpolated_to_time(model_time(t_new[lev]), lev, vec_ubar[lev].get(), geom, ref_ratio);
        vbar_clim_data_from_file->update_interpolated_to_time(model_time(t_new[lev]), lev, vec_vbar[lev].get(), geom, ref_ratio);
    }
#endif
    if (!box_local) { box_local.emplace(); }
    BL_PROFILE_VAR_STOP(pfluxex);

    // The passes below each run over one box with a branch-free body: run-time choices
    // (time-stepping scheme, advection scheme, optional terms) are compile-time options,
    // so every loop vectorizes on CPU and each pass is one kernel on GPU. Passes are not
    // fused further where that slows the CPU: advection and viscosity fluxes, and the two
    // halves of the momentum right-hand side, ran 10-40% slower in one body than apart
    // (each loop then reads 20-35 arrays at once, and a body with per-cell region tests
    // does not vectorize at all). On GPU, where each launch and each pass over memory costs
    // more than such tests, the same bodies run in fewer kernels: the free-surface step with
    // all the momentum fluxes, and the momentum right-hand side with the time step.

    //
    //  Do not perform the actual time stepping during the auxiliary
    //  (nfast(ng)+1) time step: only the time averages are accumulated.
    //
    const bool do_step = (my_iif < nfast);

    //
    //  During the first time-step, the predictor step is Forward-Euler and the corrector
    //  step is Backward-Euler. Otherwise, the predictor step is Leap-frog and the corrector
    //  step is Adams-Moulton.
    //
    const int scheme = (my_iif == 0) ? first_step
                                     : (predictor_2d_step ? leapfrog : adams_moulton);
    Real zcff1 = zero, zcff2 = zero, zcff3 = zero, zcff4 = zero, zcff5 = zero;
    Real mcff1 = zero, mcff2 = zero, mcff3 = zero;
    if (scheme == first_step) {
        zcff1 = dtfast_lev;
        mcff1 = Real(0.5)*dtfast_lev;
    } else if (scheme == leapfrog) {
        zcff1 = two * dtfast_lev;
        zcff4 = Real(4.0) / Real(25.0);
        zcff5 = one - two*zcff4;
        mcff1 = dtfast_lev;
    } else {
        zcff1 = dtfast_lev * Real(5.0)/Real(12.0);
        zcff2 = dtfast_lev * Real(8.0)/Real(12.0);
        zcff3 = dtfast_lev * one/Real(12.0);
        zcff4 = two/Real(5.0);
        zcff5 = one-zcff4;
        mcff1 = Real(0.5)*dtfast_lev*Real(5.0)/Real(12.0);
        mcff2 = Real(0.5)*dtfast_lev*Real(8.0)/Real(12.0);
        mcff3 = Real(0.5)*dtfast_lev*one/Real(12.0);
    }
    const Real fac = Real(1000.0)/solverChoice.rho0;
    const int  pred = predictor_2d_step ? 1 : 0;

    //  Coupling from 3D to 2D on the first predictor step: the first 3D step, the second,
    //  or AB3 after that. Every other fast step just adds the 3D forcing.
    int couple = couple_none;
    if (first_2d_step && predictor_2d_step) {
        couple = (iic==ntfirst) ? couple_first
                                : ((iic==(ntfirst+1)) ? couple_second : couple_ab3);
    }
    const int add_frc = (couple == couple_none) ? 1 : 0;

    const Real g_half = Real(0.5) * solverChoice.g;
    const Real sixth  = one / Real(6.0);

    const int upstream3 = (solverChoice.uv_Hadv_scheme == AdvectionScheme::upstream3) ? 1 : 0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(upstream3 == 1 ||
                                     solverChoice.uv_Hadv_scheme == AdvectionScheme::centered2,
                                     "advance_2d: momentum advection scheme is not upstream3 or centered2");
    const int use_cor   = solverChoice.use_coriolis ? 1 : 0;
    const int use_curv  = solverChoice.use_curvilinear_grid ? 1 : 0;

    // Boundary handling of the third-order advection
    const Box& domain = geom[lev].Domain();
    const auto dlo = amrex::lbound(domain);
    const auto dhi = amrex::ubound(domain);
    const bool is_periodic_in_x = geom[0].isPeriodic(0);
    const bool is_periodic_in_y = geom[0].isPeriodic(1);

    // One region for the free-surface step and the momentum right-hand side and step: a tile
    // of either takes some 10 us, so timing every tile would cost a visible share of it
    BL_PROFILE_VAR("REMORA::advance_2d()::step",pstep);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*mf_rhoS, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real const> const& h    = mf_h->const_array(mfi);

        Array4<Real      > const& rufrc   = mf_rufrc->array(mfi);
        Array4<Real      > const& rvfrc   = mf_rvfrc->array(mfi);
        Array4<Real      > const& ubar    = mf_ubar->array(mfi);
        Array4<Real      > const& vbar    = mf_vbar->array(mfi);
        Array4<Real      > const& zeta = mf_zeta->array(mfi);
        Array4<Real      > const& DU_avg1 = (mf_DU_avg1)->array(mfi);
        Array4<Real      > const& DU_avg2 = (mf_DU_avg2)->array(mfi);
        Array4<Real      > const& DV_avg1 = (mf_DV_avg1)->array(mfi);
        Array4<Real      > const& DV_avg2 = (mf_DV_avg2)->array(mfi);
        Array4<Real      > const& ru2d = (mf_ru2d)->array(mfi);
        Array4<Real      > const& rv2d = (mf_rv2d)->array(mfi);




        auto DUon = mf_DUon.const_array(mfi);
        auto DVom = mf_DVom.const_array(mfi);
#ifdef AMREX_USE_CUDA
        if (pipelined && !predictor_2d_step) {
            DUon = mf.const_array(mfi,alt_u);
            DVom = mf.const_array(mfi,alt_v);
        }
#endif

        auto rhs_ubar = mf.array(mfi,rhs_ubar_comp);
        auto rhs_vbar = mf.array(mfi,rhs_vbar_comp);

        Box bxD  = makeSlab(mfi.tilebox(),2,0);
        Box xbxD = makeSlab(mfi.nodaltilebox(0),2,0);
        Box ybxD = makeSlab(mfi.nodaltilebox(1),2,0);

        //
        // Time averages of the barotropic fluxes after their exchange
        //
        if (exchange_flux) {
            AnyCTO(TypeList<CompileTimeOptions<avg_first_pred,avg_pred,avg_corr>>{}, {avg_mode},
            [&] (auto const& fu, auto const& fv) {
                ParallelFor(makeSlab(mfi.grownnodaltilebox(0, IntVect(NGROW,NGROW,0)),2,0),
                            makeSlab(mfi.grownnodaltilebox(1, IntVect(NGROW,NGROW,0)),2,0), fu, fv);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto mode)
            {
                accumulate_flux_avg<decltype(mode)::value>(i, j, DUon(i,j,0), DU_avg1, DU_avg2, cff1_wt1, cff2_wt);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto mode)
            {
                accumulate_flux_avg<decltype(mode)::value>(i, j, DVom(i,j,0), DV_avg1, DV_avg2, cff1_wt1, cff2_wt);
            });
        }

        if (!do_step) { continue; }

        //
        //  Free-surface step and the pressure-gradient fields, on the tile grown by one
        //  (tbxp1D). The new free surface and the predictor's right-hand side go into
        //  zeta(knew) and rzeta(krhs) only on growntilebox(1) (gbx1D), so that no two tiles of
        //  a box store the same cell. When the tile is its whole box (always on GPU) the two
        //  boxes coincide and the pass stores into the state directly; otherwise it writes a
        //  buffer private to the tile, which is copied into the state on gbx1D afterwards.
        //
        Box tbxp1D = makeSlab(grow(mfi.tilebox(),IntVect(NGROW-1,NGROW-1,0)),2,0);
        Box gbx1D  = makeSlab(mfi.growntilebox(IntVect(NGROW-1,NGROW-1,0)),2,0);
        const int direct = (tbxp1D == gbx1D) ? 1 : 0;
        const bool store_rhs = predictor_2d_step;
        FArrayBox fab_znew;
        if (!direct) { fab_znew.resize(tbxp1D, 2, The_Async_Arena()); }
        auto znew = fab_znew.array();
        auto rzeta = mf_rzeta->array(mfi);

        FreeSurfaceAndFluxes fs;
        fs.scr = mf.array(mfi);
        fs.ubar = ubar;
        fs.vbar = vbar;
        fs.h = h;
        fs.rhoS = mf_rhoS->const_array(mfi);
        fs.rhoA = mf_rhoA->const_array(mfi);
        fs.pm = mf_pm->const_array(mfi);
        fs.pn = mf_pn->const_array(mfi);
        fs.metr = vec_metric_r[lev]->const_array(mfi);
        fs.metp = vec_metric_p[lev]->const_array(mfi);
        fs.visc2_r = mf_visc2_r->const_array(mfi);
        fs.visc2_p = mf_visc2_p->const_array(mfi);
        fs.mskr = mf_mskr->const_array(mfi);
        fs.mskp = mf_mskp->const_array(mfi);
        fs.DUon = DUon;
        fs.DVom = DVom;
        if (use_curv) {
            fs.dndx = vec_dndx[lev]->const_array(mfi);
            fs.dmde = vec_dmde[lev]->const_array(mfi);
        }
        fs.zeta = zeta;
        fs.rzeta = mf_rzeta->array(mfi);
        fs.znew = fab_znew.array();
        fs.flx = {};
        fs.dlo = dlo;
        fs.dhi = dhi;
        fs.zcff1 = zcff1;
        fs.zcff2 = zcff2;
        fs.zcff3 = zcff3;
        fs.zcff4 = zcff4;
        fs.zcff5 = zcff5;
        fs.fac = fac;
        fs.sixth = sixth;
        fs.krhs = krhs;
        fs.kstp = kstp;
        fs.knew = knew;
        fs.ptsk = ptsk;
        fs.store_rhs = predictor_2d_step;
        fs.is_periodic_in_x = is_periodic_in_x;
        fs.is_periodic_in_y = is_periodic_in_y;

        // Rho points around the tile, and the psi points on [lo:hi+1]^2. The psi box is grown
        // from the cell tile box, because a nodal tile box includes the high face only on a
        // box's last tile, and every tile's right-hand side reads the psi points on its high
        // edge.
        MomentumStep ms;
        ms.scr = mf.array(mfi);
        ms.h = h;
        ms.rhoA = mf_rhoA->const_array(mfi);
        ms.fcor = mf_fcor->const_array(mfi);
        ms.pm = mf_pm->const_array(mfi);
        ms.pn = mf_pn->const_array(mfi);
        ms.metr = vec_metric_r[lev]->const_array(mfi);
        ms.metu = vec_metric_u[lev]->const_array(mfi);
        ms.metv = vec_metric_v[lev]->const_array(mfi);
        ms.msku = mf_msku->const_array(mfi);
        ms.mskv = mf_mskv->const_array(mfi);
        ms.flx = {};
        ms.zeta = zeta;
        ms.rufrc = rufrc;
        ms.rvfrc = rvfrc;
        ms.ubar = ubar;
        ms.vbar = vbar;
        ms.rubar = mf_rubar->array(mfi);
        ms.rvbar = mf_rvbar->array(mfi);
        ms.g_half = g_half;
        ms.mcff1 = mcff1;
        ms.mcff2 = mcff2;
        ms.mcff3 = mcff3;
        ms.krhs = krhs;
        ms.kstp = kstp;
        ms.knew = knew;
        ms.ptsk = ptsk;

        const int am3_opt = (scheme == adams_moulton) ? 1 : 0;

#ifdef AMREX_USE_GPU
        bool nudge = false;
#ifdef REMORA_USE_NETCDF
        nudge = solverChoice.do_m2_clim_nudg;
#endif
#endif

        const Box rbx = grow(bxD,IntVect(1,1,0));
        const Box pbx = growHi(growHi(bxD,0,1),1,1);
#ifdef AMREX_USE_CUDA
        // Without nudging, the first predictor can couple each face on its
        // owning thread. The two stencils communicate through the scratch and
        // flux data. Recompute their one-cell overlap in each block, keeping
        // the 17 temporary planes in shared memory. Each output, including the
        // ghost ring of zeta, has one owner. Only that thread may use its
        // new value for the next transport or the time averages.
        if (Gpu::inLaunchRegion() && std::is_same_v<Real,double> && direct
            && !nudge && use_cor && use_curv && upstream3
            && knew != kstp && knew != krhs && tbxp1D == rbx
            && (kstp == 0 || kstp == 1) && ptsk == 1-kstp
            && (scheme == first_step || (predictor_2d_step
                ? (krhs == ptsk && knew == 2) : (knew == ptsk && krhs == 2)))) {
            // One warp supplies the lower halo and the opposite corners.
            // Eight rows remain for the faces. Limit register use so three
            // blocks can share a multiprocessor when shared memory permits.
            constexpr int nx = 32;
            constexpr int ny = 9;
            constexpr int threads = nx * ny;
            const int blocks_x = (bxD.length(0) + nx - 1) / (nx - 1);
            const int blocks_y = (bxD.length(1) + ny - 1) / (ny - 1);
            const Dim3 lo = amrex::lbound(bxD);
            const Dim3 hi = amrex::ubound(bxD);
            // Both stages use these same coefficient fields for every pair
            // including the first. advance_2d_onestep always calls the predictor
            // first. Box layout, advection, forcing options and GPU launch
            // mode are fixed until this level returns to the 3D equations.
            // On a pipelined level the two remaining global planes
            // alternate with the face fields across stages.
            static_assert(int(n_coeff) <= int(n_scratch_comps));
            const StagePlane<Real const> coeff = mf.const_array(mfi);
            if (first_2d_step && predictor_2d_step) {
                const auto out = mf.array(mfi);
                const auto mr = fs.metr, mp = fs.metp;
                const auto vr = fs.visc2_r, vp = fs.visc2_p, f = ms.fcor;
                const auto r = fs.mskr, p = fs.mskp, u = ms.msku, v = ms.mskv;
                ParallelFor(rbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
                {
                    const Real on = mr(i,j,0,MetricR::on_r);
                    const Real om = mr(i,j,0,MetricR::om_r);
                    out(i,j,0,viscosity_x_r) = on*on*vr(i,j,0);
                    out(i,j,0,viscosity_y_r) = om*om*vr(i,j,0);
                    const bool interior = i >= lo.x && j >= lo.y;
                    const bool corner = i <= hi.x && j <= hi.y;
                    out(i,j,0,mask_word) = TileMasks::pack(r(i,j,0), corner ? p(i+1,j+1,0) : zero,
                        interior && j <= hi.y ? u(i,j,0) : zero,
                        interior && i <= hi.x ? v(i,j,0) : zero);
                    out(i,j,0,coriolis_area) = f(i,j,0)*mr(i,j,0,MetricR::omn);
                    if (i >= lo.x && j >= lo.y) {
                        const Real omp = mp(i,j,0,MetricP::om_p);
                        const Real onp = mp(i,j,0,MetricP::on_p);
                        out(i,j,0,viscosity_y_p) = omp*omp*vp(i,j,0);
                        out(i,j,0,viscosity_x_p) = onp*onp*vp(i,j,0);
                    }
                });
            }
            // Specialize the two choices of kstp. Only after the first
            // pair do they also determine the read and write slots.
            ChildTransport next{};
            const int tiles = blocks_x * blocks_y;
            int total_blocks = tiles;
            if (pipelined) {
                const auto& cache = cf_2d_cache[lev];
                const auto& flux = cf_iface_flux[lev];
                next.u = {cache[0].vals->const_array(mfi),
                    FPr_ubar[lev-1].KeptFaces().second.const_array(mfi),
                    flux.u->const_array(mfi), ms.msku, vec_metric_u[lev]->const_array(mfi,MetricU::on_u),
                    predictor_2d_step ? mf.array(mfi,alt_u) : mf_DUon.array(mfi), DU_avg1,DU_avg2,ubar};
                next.v = {cache[1].vals->const_array(mfi),
                    FPr_vbar[lev-1].KeptFaces().second.const_array(mfi),
                    flux.v->const_array(mfi), ms.mskv, vec_metric_v[lev]->const_array(mfi,MetricV::om_v),
                    predictor_2d_step ? mf.array(mfi,alt_v) : mf_DVom.array(mfi), DV_avg1,DV_avg2,vbar};
                next.parent_zeta = cache[2].vals->const_array(mfi);
                next.zeta = zeta;
                next.h = h;
                next.avg = mf_Zt_avg1->array(mfi);
                next.lo = lo;
                next.hi = hi;
                // Use the weights of the following stage. The auxiliary
                // predictor applies its own weights in the replay.
                if (predictor_2d_step) {
                    next.w2 = Real(5.0)/Real(12.0)*weight2[my_iif];
                } else if (my_iif+1 < nfast) {
                    next.w1 = weight1[my_iif];
                    next.w2 = (Real(8.0)/Real(12.0))*weight2[my_iif+1]
                             -(one/Real(12.0))*weight2[my_iif+2];
                }
                const int g = NGROW+1;
                const int exterior = 2*g*(bxD.length(0)+bxD.length(1)+2*g);
                total_blocks += (exterior + threads-1) / threads;
            }
            // The last corrector lets the auxiliary step restore all
            // three ghost and interface slots before the 3D advance.
            const bool last = !predictor_2d_step && my_iif+1 == nfast;
            AnyCTO(TypeList<CompileTimeOptions<first_step,leapfrog,adams_moulton>,
                            CompileTimeOptions<0,1>, CompileTimeOptions<0,1>>{},
                   {scheme,kstp,int(pipelined)},
            [&] (auto const& f) {
                amrex::launch_global<threads,3>
                    <<<total_blocks, threads, 0, Gpu::gpuStream()>>>(f);
                AMREX_GPU_ERROR_CHECK();
            },
            [=] AMREX_GPU_DEVICE (auto sch, auto start, auto pipe) noexcept
            {
                constexpr int curr = decltype(start)::value;
                constexpr bool pred = decltype(sch)::value == leapfrog;
                __shared__ Real temp[threads * (rhs_ubar_comp + n_tile_flux)];
                const int tx = threadIdx.x % nx;
                const int ty = threadIdx.x / nx;
                const int block = static_cast<int>(blockIdx.x);
                constexpr bool fused = decltype(pipe)::value && decltype(sch)::value != first_step;
                constexpr int dest = pred ? 2 : 1-curr;
                constexpr int know = pred ? 1-curr : curr;
                constexpr int mode = pred ? avg_corr : avg_pred;
                const StageBoundary bd{lo, hi, next.u.saved, next.v.saved};
                if (fused && block >= tiles) {
                    if (!last) {
                        next.exterior<mode,dest>((block-tiles)*threads + int(threadIdx.x));
                    }
                    return;
                }
                const int x0 = lo.x + (block % blocks_x) * (nx - 1) - 1;
                const int y0 = lo.y + (block / blocks_x) * (ny - 1) - 1;
                const int i = x0 + tx;
                const int j = y0 + ty;
                const Dim3 first{x0, y0, 0};
                const Dim3 end{x0 + nx, y0 + ny, 1};
                auto s = fs;
                s.kstp = curr;
                s.ptsk = 1 - curr;
                if (decltype(sch)::value != first_step) {
                    s.krhs = pred ? 1 - curr : 2;
                    s.knew = pred ? 2 : 1 - curr;
                    s.store_rhs = pred;
                }
                s.scr = Array4<Real>(temp, first, end, rhs_ubar_comp);
                s.flx = Array4<Real>(temp + threads * rhs_ubar_comp, first, end, n_tile_flux);
                constexpr std::integral_constant<int,1> on{};
                Real masks = one;
                if (i <= hi.x + 1 && j <= hi.y + 1) {
                    const bool save = (tx > 0 || i < lo.x)
                                   && (ty > 0 || j < lo.y);
                    masks = coeff(i,j,0,mask_word);
                    s.zeta_step<true,fused>(i, j, sch, on, save,
                        TileMasks::get<TileMasks::rho>(masks, s.mskr, i, j), bd);
                    if (fused && !last && !pred && save && i >= lo.x && i <= hi.x
                        && j >= lo.y && j <= hi.y) {
                        next.avg(i,j,0) += next.w1*s.zeta(i,j,0,dest);
                    }
                    if (j >= lo.y && j <= hi.y) { s.adv_u_rho(i, j, on); }
                    if (i >= lo.x && i <= hi.x) { s.adv_v_rho(i, j, on); }
                    s.visc_rho<true>(i, j, coeff);
                    s.curv_rho<true>(i, j);
                    s.flx(i,j,0,depth_f) = Real(0.5)*(s.zeta(i,j,0,s.krhs)+s.h(i,j,0))
                                         * coeff(i,j,0,coriolis_area);
                    // A thread builds its rho terms and the northeast psi terms from
                    // overlapping inputs. The corner planes start one point higher in x and y.
                    // The old and next velocity stages still have distinct owners.
                    if (i <= hi.x && j <= hi.y) {
                        auto corners = s;
                        const Dim3 lower{x0+1, y0+1, 0};
                        const Dim3 upper{x0+nx+1, y0+ny+1, 1};
                        corners.flx = Array4<Real>(temp + threads * rhs_ubar_comp, lower, upper, n_tile_flux);
                        corners.adv_u_psi(i+1, j+1, on);
                        corners.adv_v_psi(i+1, j+1, on);
                        corners.visc_psi<true>(i+1, j+1, coeff,
                            TileMasks::get<TileMasks::psi>(masks, s.mskp, i+1, j+1));
                    }
                }
                __syncthreads();
                if (tx > 0 && ty > 0) {
                    auto m = ms;
                    m.kstp = s.kstp;
                    m.ptsk = s.ptsk;
                    m.knew = s.knew;
                    m.krhs = s.krhs;
                    m.scr = s.scr;
                    m.flx = s.flx;
                    constexpr std::integral_constant<int,decltype(sch)::value == adams_moulton> am3{};
                    const bool is_pred = decltype(sch)::value == first_step
                                       ? predictor_2d_step : decltype(sch)::value == leapfrog;
                    if (i <= hi.x+1 && j <= hi.y) {
                        Real rhs = m.rhs_u_more<true>(i, j, m.rhs_u_pgadv<true>(i, j),
                                                      on, on);
                        if (decltype(sch)::value == first_step) {
                            rhs = combine_forcing(i,j,rhs,couple,rufrc,ru2d);
                        } else {
                            rhs += m.rufrc(i,j,0);
                        }
                        m.step_u<true,fused>(i, j, rhs, am3, is_pred,
                            TileMasks::get<TileMasks::u>(masks, m.msku, i, j), bd);
                        if (fused && !last) {
                            next.face<0,mode,dest,know>(i,j,next.u,m.Dnew(i,j,0),m.Dnew(i-1,j,0));
                        }
                    }
                    if (i <= hi.x && j <= hi.y+1) {
                        Real rhs = m.rhs_v_more<true>(i, j, m.rhs_v_pgadv<true>(i, j),
                                                      on, on);
                        if (decltype(sch)::value == first_step) {
                            rhs = combine_forcing(i,j,rhs,couple,rvfrc,rv2d);
                        } else {
                            rhs += m.rvfrc(i,j,0);
                        }
                        m.step_v<true,fused>(i, j, rhs, am3, is_pred,
                            TileMasks::get<TileMasks::v>(masks, m.mskv, i, j), bd);
                        if (fused && !last) {
                            next.face<1,mode,dest,know>(i,j,next.v,m.Dnew(i,j,0),m.Dnew(i,j-1,0));
                        }
                    }
                }
            });
            continue;
        }
        AMREX_ALWAYS_ASSERT(!pipelined);
#endif

        // The split passes need a per-tile flux array for advection,
        // viscosity and curvature. The fused kernel already supplied its
        // own shared storage and never uses an arena allocation.
        FArrayBox fab_flx(grow(bxD,IntVect(1,1,0)), n_flux_comps, The_Async_Arena());
        fs.flx = fab_flx.array();
        ms.flx = fs.flx;

#ifdef AMREX_USE_GPU
        if (Gpu::inLaunchRegion()) {
            // On GPU the tile is the whole box, so the free-surface step stores directly and
            // every flux box above lies in rbx: one kernel does all of this, each part on the
            // points its own pass covers. None reads what another writes.
            static_assert(NGROW == 2, "the free-surface box tbxp1D must be the tile grown by one");
            const auto same_cells = [] (Box const& a, Box const& b) {
                return a.smallEnd() == b.smallEnd() && a.bigEnd() == b.bigEnd();
            };
            AMREX_ALWAYS_ASSERT(direct && tbxp1D == rbx && same_cells(growHi(xbxD,1,1), pbx)
                                && same_cells(growHi(ybxD,0,1), pbx));
            const auto blo = amrex::lbound(bxD);
            const auto bhi = amrex::ubound(bxD);
            AnyCTO(TypeList<CompileTimeOptions<first_step,leapfrog,adams_moulton>,
                            CompileTimeOptions<0,1>,CompileTimeOptions<0,1>>{},
                   {scheme, upstream3, use_curv},
            [&] (auto const& f) { ParallelFor(rbx, f); },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto sch, auto up3, auto curv)
            {
                fs.zeta_step(i, j, sch, std::integral_constant<int,1>{});
                if (j >= blo.y && j <= bhi.y) { fs.adv_u_rho(i, j, up3); }
                if (i >= blo.x && i <= bhi.x) { fs.adv_v_rho(i, j, up3); }
                fs.visc_rho(i, j);
                if (curv.value) { fs.curv_rho(i, j); }
                if (i >= blo.x && j >= blo.y) {
                    fs.adv_u_psi(i, j, up3);
                    fs.adv_v_psi(i, j, up3);
                    fs.visc_psi(i, j);
                }
            });
        } else
#endif
        {
            AnyCTO(TypeList<CompileTimeOptions<first_step,leapfrog,adams_moulton>,
                            CompileTimeOptions<0,1>>{}, {scheme, direct},
            [&] (auto const& f) { ParallelFor(tbxp1D, f); },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto sch, auto store_direct)
            {
                fs.zeta_step(i, j, sch, store_direct);
            });

            //  Load the new free surface into the state at both predictor and corrector
            //  steps, and the predictor's right-hand side.
            if (!direct) {
                ParallelFor(gbx1D, [=] AMREX_GPU_DEVICE (int i, int j, int)
                {
                    zeta(i,j,0,knew) = znew(i,j,0,0);
                    if (store_rhs) { rzeta(i,j,0,krhs) = znew(i,j,0,1); }
                });
            }

            AnyCTO(TypeList<CompileTimeOptions<0,1>>{}, {upstream3},
            [&] (auto const& f) { ParallelForXY(growLo(xbxD,0,1), growLo(ybxD,1,1), f); },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto dir, auto up3)
            {
                if (dir.value == 0) { fs.adv_u_rho(i, j, up3); } else { fs.adv_v_rho(i, j, up3); }
            });

            ParallelFor(rbx, [=] AMREX_GPU_DEVICE (int i, int j, int) { fs.visc_rho(i, j); });

            AnyCTO(TypeList<CompileTimeOptions<0,1>>{}, {upstream3},
            [&] (auto const& f) { ParallelForXY(growHi(xbxD,1,1), growHi(ybxD,0,1), f); },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto dir, auto up3)
            {
                if (dir.value == 0) { fs.adv_u_psi(i, j, up3); } else { fs.adv_v_psi(i, j, up3); }
            });

            ParallelFor(pbx, [=] AMREX_GPU_DEVICE (int i, int j, int) { fs.visc_psi(i, j); });

            if (use_curv) {
                ParallelFor(rbx, [=] AMREX_GPU_DEVICE (int i, int j, int) { fs.curv_rho(i, j); });
            }
        }

#ifdef AMREX_USE_GPU
        if (Gpu::inLaunchRegion() && couple == couple_none && !nudge) {
            // Without the coupling step or nudging, which change the right-hand side between
            // its terms and the time step, each face runs through all of it in one kernel, the
            // 3D forcing added before the step.
            AnyCTO(TypeList<CompileTimeOptions<0,1>,CompileTimeOptions<0,1>,
                            CompileTimeOptions<0,1>,CompileTimeOptions<0,1>>{},
                   {use_cor, use_curv, am3_opt, pred},
            [&] (auto const& f) { ParallelForXY(xbxD, ybxD, f); },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto dir, auto cor, auto curv, auto am3,
                                  auto is_pred)
            {
                if (dir.value == 0) {
                    Real rhs = ms.rhs_u_more(i, j, ms.rhs_u_pgadv(i, j), cor, curv);
                    rhs += ms.rufrc(i,j,0);
                    ms.step_u(i, j, rhs, am3, is_pred);
                } else {
                    Real rhs = ms.rhs_v_more(i, j, ms.rhs_v_pgadv(i, j), cor, curv);
                    rhs += ms.rvfrc(i,j,0);
                    ms.step_v(i, j, rhs, am3, is_pred);
                }
            });
            continue;
        }
#endif

        // Otherwise the right-hand side is staged in rhs_ubar and rhs_vbar, and the forcing is
        // added on every fast step but the coupling one.
        ParallelForXY(xbxD, ybxD, [=] AMREX_GPU_DEVICE (int i, int j, int, auto dir)
        {
            if (dir.value == 0) {
                rhs_ubar(i,j,0) = ms.rhs_u_pgadv(i, j);
            } else {
                rhs_vbar(i,j,0) = ms.rhs_v_pgadv(i, j);
            }
        });

        AnyCTO(TypeList<CompileTimeOptions<0,1>,CompileTimeOptions<0,1>>{}, {use_cor, use_curv},
        [&] (auto const& f) { ParallelForXY(xbxD, ybxD, f); },
        [=] AMREX_GPU_DEVICE (int i, int j, int, auto dir, auto cor, auto curv)
        {
            if (dir.value == 0) {
                rhs_ubar(i,j,0) = ms.rhs_u_more(i, j, rhs_ubar(i,j,0), cor, curv);
            } else {
                rhs_vbar(i,j,0) = ms.rhs_v_more(i, j, rhs_vbar(i,j,0), cor, curv);
            }
        });

#ifdef REMORA_USE_NETCDF
        if (solverChoice.do_m2_clim_nudg) {
            Array4<Real const> const& ubar_krhs = mf_ubar->const_array(mfi, krhs);
            Array4<Real const> const& vbar_krhs = mf_vbar->const_array(mfi, krhs);
            Array4<const Real> const& ubar_clim = ubar_clim_data_from_file->get_interpolated_mf(lev)->const_array(mfi);
            Array4<const Real> const& vbar_clim = vbar_clim_data_from_file->get_interpolated_mf(lev)->const_array(mfi);
            Array4<const Real> const& ubar_nudg_coeff = vec_nudg_coeff[bdy_ubar()][lev]->const_array(mfi);
            Array4<const Real> const& vbar_nudg_coeff = vec_nudg_coeff[bdy_vbar()][lev]->const_array(mfi);
            // Drhs, the depth the nudging is weighted with, at rho points around the tile
            FArrayBox fab_Drhs(grow(bxD,IntVect(1,1,0)),1,The_Async_Arena());
            auto Drhs = fab_Drhs.array();
            ParallelFor(grow(bxD,IntVect(1,1,0)), [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                Drhs(i,j,0) = zeta(i,j,0,krhs)+h(i,j,0);
            });
            // Boxes are like this to match the ROMS loops i=IstrU..Iend, j=JstrV..Jend, which
            // exclude the u-face on the west/east domain edges and the v-face on south/north
            Box xbxD_adj = clim_nudg_momentum_box(mfi.nodaltilebox(0), 0,
                                                  Geom(lev).Domain(), Geom(lev).isPeriodic(0));
            xbxD_adj.makeSlab(2,0);
            Box ybxD_adj = clim_nudg_momentum_box(mfi.nodaltilebox(1), 1,
                                                  Geom(lev).Domain(), Geom(lev).isPeriodic(1));
            ybxD_adj.makeSlab(2,0);
            apply_clim_nudg(xbxD_adj, 1, 0, rhs_ubar, ubar_krhs, ubar_clim, ubar_nudg_coeff, Drhs,
                            vec_metric_u[lev]->const_array(mfi,MetricU::om_u),
                            vec_metric_u[lev]->const_array(mfi,MetricU::on_u));
            apply_clim_nudg(ybxD_adj, 0, 1, rhs_vbar, vbar_krhs, vbar_clim, vbar_nudg_coeff, Drhs,
                            vec_metric_v[lev]->const_array(mfi,MetricV::om_v),
                            vec_metric_v[lev]->const_array(mfi,MetricV::on_v));
        }
#endif

        //
        // Coupling from 3d to 2d on the first predictor step
        //
        if (couple != couple_none) {
            AnyCTO(TypeList<CompileTimeOptions<couple_first,couple_second,couple_ab3>>{}, {couple},
            [&] (auto const& fu, auto const& fv) { ParallelFor(xbxD, ybxD, fu, fv); },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto cpl)
            {
                rhs_ubar(i,j,0) = combine_forcing(i,j,rhs_ubar(i,j,0),cpl.value,rufrc,ru2d);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int, auto cpl)
            {
                rhs_vbar(i,j,0) = combine_forcing(i,j,rhs_vbar(i,j,0),cpl.value,rvfrc,rv2d);
            });
        }

        AnyCTO(TypeList<CompileTimeOptions<0,1>,CompileTimeOptions<0,1>,CompileTimeOptions<0,1>>{},
               {am3_opt, pred, add_frc},
        [&] (auto const& f) { ParallelForXY(xbxD, ybxD, f); },
        [=] AMREX_GPU_DEVICE (int i, int j, int, auto dir, auto am3, auto is_pred, auto frc)
        {
            if (dir.value == 0) {
                Real rhs = rhs_ubar(i,j,0);
                if (frc.value) { rhs += ms.rufrc(i,j,0); }
                ms.step_u(i, j, rhs, am3, is_pred);
            } else {
                Real rhs = rhs_vbar(i,j,0);
                if (frc.value) { rhs += ms.rvfrc(i,j,0); }
                ms.step_v(i, j, rhs, am3, is_pred);
            }
        });
    }

    BL_PROFILE_VAR_STOP(pstep);

    // The rest exchanges ghost cells and applies the boundary, coarse-fine and river
    // conditions. On GPU it starts with the wait for the kernels launched above.
    BL_PROFILE_VAR("REMORA::advance_2d()::fill",pfill);
    box_local.reset();

#ifdef AMREX_USE_CUDA
    // The following transport handles the fill, either in the stencil
    // itself or in the replay. The auxiliary predictor always replays.
    if (first_replay >= 0 && my_iif < nfast) {
        uvbar_exchanged_after_bcs[lev][knew] = 1;
        return;
    }
#endif
    // Don't do the FillPatch or rivers at the last truncated predictor step.
    // We may need to move the zeta FillPatch further up
    if (my_iif<nfast) {
        int know;
        Real dt2d;
        if (my_iif==0) {
            know = krhs;
            dt2d = dtfast_lev;
        } else if (predictor_2d_step) {
            know = krhs;
            dt2d = two * dtfast_lev;
        } else {
            know = kstp;
            dt2d = dtfast_lev;
        }

        // Cleared until the refill below ends with an exchange after the boundary conditions
        uvbar_exchanged_after_bcs[lev][knew] = 0;

        MultiFab ubar_know(*vec_ubar[lev], make_alias, know, 1);
        MultiFab vbar_know(*vec_vbar[lev], make_alias, know, 1);
        MultiFab zeta_know(*vec_zeta[lev], make_alias, know, 1);

        // At level 0, zeta's periodic corners are filled together with the ubar/vbar exchange
        // below; this records that they are still to be filled
        bool zeta_corners_pending = false;

        // Whether to impose the coarse-fine interface condition (set_2d_cf_bcs) below.
        //
        // cf_set_2d_bcs = 2 imposes it only on the first fast step, where ROMS calls
        // put_refine2d (main3d.F, before the barotropic loop; inside it only composite grids
        // and the NESTING_DEBUG check run). Every fast step instead re-applies the parent's
        // step-averaged transport twenty times per step rather than letting the barotropic
        // solver carry the interface.
        const bool set_2d_now =
            (cf_set_2d_bcs == 1) || (cf_set_2d_bcs == 2 && my_iif == 0);

        // On a fine level clear of the domain boundary (cf_2d_interior), set_2d_cf_bcs runs
        // just before the replayed fill's exchange, so that one exchange carries the interface
        // faces too. The result is the same as setting them after the boundary conditions:
        // - the boundary conditions and periodic corner fill write nothing on such a level;
        // - set_2d_cf_bcs reads only zeta's know component, h and the mask, which the
        //   exchange does not change, and writes only valid interface faces;
        // - either way, the exchange leaves every ghost copy of a face equal to its owner.
        // Rivers rewrite ubar and vbar after this, so with rivers the order is unchanged.
        bool rivers = false;
#ifdef REMORA_USE_NETCDF
        rivers = solverChoice.do_rivers;
#endif
        const bool set_before_exchange = lev > 0 && set_2d_now && !rivers && cf_2d_interior(lev);
        // Component knew is at the end of the fast step
        const Real cf_frac = Real(my_iif+1) / Real(ndtfast);
        bool bands_filled = false;
        const auto set_interface = [&] (bool copied_bands) {
            bands_filled = copied_bands;
            // With the fill cache on, the parent's interface flux and the ghost band are kept
            // and rebuilt, with exchanges, only when their inputs change. Building them first
            // leaves loops that read and write only each box's own data.
            std::optional<BoxLocalLoops> iface_local;
            if (cf_2d_fill_cache == 1) {
                cf_interface_flux(lev, t_old[lev], cf_frac);
                if (cf_fill_all_kcomp && !bands_filled) { cf_ghost_band(lev, 2, *vec_zeta[lev]); }
                iface_local.emplace();
            }
            if (cf_fill_all_kcomp && !bands_filled) {
                fill_ghost_kcomps(*vec_zeta[lev], knew, cf_ghost_band(lev, 2, *vec_zeta[lev]));
            }
            set_2d_cf_bcs(lev, t_old[lev], know, knew, cf_frac);
        };
        bool interface_set = false;

        if (lev == 0) {
            // At level 0 FillPatch is one exchange of component knew followed by the
            // boundary conditions, and those read only `know` components (the field's own,
            // and zeta's for Flather and Chapman), h and the masks -- nothing the exchange
            // of knew changes. Post the three exchanges together so their messages are in
            // flight at once -- this runs every fast step -- then apply the conditions in
            // the same order as before.
            const Periodicity& per = geom[lev].periodicity();
            exchange_then_sync(vec_ubar[lev]->boxArray().size(), per, [&] {
                amrex::FillBoundary(Vector<MultiFab*>{vec_ubar[lev].get(), vec_vbar[lev].get(),
                                                      vec_zeta[lev].get()},
                                    Vector<int>{knew, knew, knew}, Vector<int>{1, 1, 1},
                                    Vector<IntVect>{vec_ubar[lev]->nGrowVect(),
                                                    vec_vbar[lev]->nGrowVect(),
                                                    vec_zeta[lev]->nGrowVect()},
                                    Vector<Periodicity>{per, per, per});
            });
#if defined(AMREX_USE_CUDA) && defined(REMORA_USE_NETCDF)
            // The file fills read zeta at know and only their own field at
            // knew. On the three-cell surface halo a warp can finish
            // both strips at a corner. Narrow domains use the ordered fills.
            const auto& base = geom[lev].Domain();
            const bool together = base.length(0) >= 7 && base.length(1) >= 7
                && vec_zeta[lev]->nGrowVect() == IntVect(3,3,0);
            if (Gpu::inLaunchRegion() && Gpu::inStreamOrderedRegion()
                && solverChoice.boundary_from_netcdf && know != knew
                && physbcs[lev]->fill_barotropic_walls(*vec_ubar[lev], *vec_vbar[lev],
                    *vec_zeta[lev], *vec_msku[lev], *vec_mskv[lev], *vec_mskr[lev], knew, together)) {
                if (!fill_barotropic_open_edges(knew, know, dt2d, together)) {
                    fill_from_bdyfiles(lev, *vec_ubar[lev], *vec_msku[lev], t_old[lev],
                                       ubar_bc(), bdy_ubar(), knew, know, ubar_know, dt2d);
                    fill_from_bdyfiles(lev, *vec_vbar[lev], *vec_mskv[lev], t_old[lev],
                                       vbar_bc(), bdy_vbar(), knew, know, vbar_know, dt2d);
                    fill_from_bdyfiles(lev, *vec_zeta[lev], *vec_mskr[lev], t_old[lev],
                                       zeta_bc(), bdy_zeta(), knew, know, zeta_know, dt2d);
                }
            } else
#endif
            {
                // Without boundary data from files, the conditions read and write only each
                // box's own data
                std::optional<BoxLocalLoops> bc_local;
                if (!solverChoice.boundary_from_netcdf) { bc_local.emplace(); }
                FillPatchBCs(lev, t_old[lev], *vec_ubar[lev], ubar_bc(), bdy_ubar(),
                             knew, 1, 0, know, dt2d, ubar_know);
                FillPatchBCs(lev, t_old[lev], *vec_vbar[lev], vbar_bc(), bdy_vbar(),
                             knew, 1, 0, know, dt2d, vbar_know);
                // zeta's corners are filled with the ubar/vbar exchange; nothing before it reads
                // them or writes zeta
                FillPatchBCs(lev, t_old[lev], *vec_zeta[lev], zeta_bc(), bdy_zeta(),
                             knew, 1, 0, know, dt2d, zeta_know, false);
                zeta_corners_pending = !Gpu::inStreamOrderedRegion() || per.isAnyPeriodic();
            }
        } else if (replay_cf_2d_fills(lev, t_old[lev], knew, know, dt2d,
                                      ubar_know, vbar_know, zeta_know, bands_filled,
                                      set_before_exchange ? std::function<void(bool)>(set_interface)
                                                          : std::function<void(bool)>())) {
            interface_set = set_before_exchange;
        } else {
            fill_2d_from_parent(lev, t_old[lev], knew, know, dt2d,
                                ubar_know, vbar_know, zeta_know);
        }

        // See fill_ghost_kcomps: without this the components the solver reads in the ghost
        // band lag the one FillPatch just wrote by a whole parent step.
        if (lev > 0 && cf_fill_all_kcomp && !bands_filled) {
            // A band is built, with an exchange, when the layout changes: before the box-local
            // loops
            const MaskPoints& band_z = cf_ghost_band(lev, 2, *vec_zeta[lev]);
            const MaskPoints& band_u = cf_ghost_band(lev, 0, *vec_ubar[lev]);
            const MaskPoints& band_v = cf_ghost_band(lev, 1, *vec_vbar[lev]);
            BoxLocalLoops band_local;
            if (!interface_set) {
                fill_ghost_kcomps(*vec_zeta[lev], knew, band_z);
            }
            fill_ghost_kcomps_uv(*vec_ubar[lev], band_u, *vec_vbar[lev], band_v, knew);
        }

        // Replace the interface faces the FillPatchers just set from the parent's ubar with
        // the parent's mass flux, which conserves mass. Must follow the FillPatch. On level 0,
        // where set_2d_cf_bcs does nothing, the exchange is needed only when the boundary
        // conditions leave ghost faces that differ from their owners' values.
        if ((set_2d_now && interface_set) || (lev == 0 && uvbar_bcs_fill_ghost_faces())) {
            uvbar_exchanged_after_bcs[lev][knew] = 1;
        } else if (set_2d_now) {
            set_2d_cf_bcs(lev, t_old[lev], know, knew, cf_frac);
            // set_2d_cf_bcs writes each box's own interface faces. Where a box boundary meets
            // the interface, the neighbouring box's ghost copy of that face still holds the
            // FillPatch value, and the shared face between the two boxes would be advanced
            // from different neighbours -- the answer then depends on the box layout. On
            // level 0 set_2d_cf_bcs does nothing, but this exchange still follows the boundary
            // conditions, which lets the next flux pass skip exchanging the fluxes.
            exchange_uvbar_and_zeta_corners(*vec_ubar[lev], *vec_vbar[lev],
                                            zeta_corners_pending ? vec_zeta[lev].get() : nullptr,
                                            knew, geom[lev].periodicity());
            zeta_corners_pending = false;
            // The rivers below rewrite knew, but an exchange follows them (FillBoundary at
            // level 0, FillPatchNoBC above it), so the flag still holds
            uvbar_exchanged_after_bcs[lev][knew] = 1;
        }
        if (zeta_corners_pending) {
            vec_zeta[lev]->EnforcePeriodicity(geom[lev].periodicity());
        }

#ifdef REMORA_USE_NETCDF
        if (solverChoice.do_rivers) {
            river_source_transportbar->update_interpolated_to_time(model_time(t_old[lev]));
            int* river_direction_d = river_direction.data();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(*mf_rhoS, TilingIfNotGPU()); mfi.isValid(); ++mfi )
            {
                Array4<const int > const& river_pos = vec_river_position[lev]->const_array(mfi);
                Array4<const Real> const& river_transportbar = river_source_transportbar->fab_interp->array();
                Array4<Real      > const& ubar    = mf_ubar->array(mfi);
                Array4<Real      > const& vbar    = mf_vbar->array(mfi);
                Array4<Real const> const& zeta    = mf_zeta->const_array(mfi);
                Array4<Real const> const& h       = mf_h->const_array(mfi);
                Array4<Real const> const& on_u    = vec_metric_u[lev]->const_array(mfi,MetricU::on_u);
                Array4<Real const> const& om_v    = vec_metric_v[lev]->const_array(mfi,MetricV::om_v);

                Box gbx1D = mfi.growntilebox(IntVect(NGROW-1,NGROW-1,0));
                gbx1D.makeSlab(2,0);

                ParallelFor(gbx1D, [=] AMREX_GPU_DEVICE (int i, int j, int )
                {
                    int iriver = river_pos(i,j,0);
                    if (iriver >= 0) {
                        if (river_direction_d[iriver] == 0) {
                            Real cff = one / (on_u(i,j,0) * Real(0.5) * (zeta(i-1,j,0,knew) + h(i-1,j,0) +
                                        zeta(i,j,0,knew) + h(i,j,0)));
                            ubar(i,j,0,knew) = river_transportbar(iriver,0,0) * cff;
                        } else {
                            Real cff = one / (om_v(i,j,0) * Real(0.5) * (zeta(i,j-1,0,knew) + h(i,j-1,0) +
                                        zeta(i,j,0,knew) + h(i,j,0)));
                            vbar(i,j,0,knew) = river_transportbar(iriver,0,0) * cff;
                        }
                    }
                });
            }
            if (lev == 0) {
                // FillPatchNoBC at level 0 is just the exchange: do both in one
                const Periodicity& per = geom[lev].periodicity();
                amrex::FillBoundary(Vector<MultiFab*>{vec_ubar[lev].get(), vec_vbar[lev].get()},
                                    Vector<int>{knew, knew}, Vector<int>{1, 1},
                                    Vector<IntVect>{vec_ubar[lev]->nGrowVect(),
                                                    vec_vbar[lev]->nGrowVect()},
                                    Vector<Periodicity>{per, per});
            } else {
                FillPatchNoBC(lev, t_old[lev], *vec_ubar[lev], GetVecOfPtrs(vec_ubar), bdy_ubar(),
                          knew, false,false);
                FillPatchNoBC(lev, t_old[lev], *vec_vbar[lev], GetVecOfPtrs(vec_vbar), bdy_vbar(),
                          knew, false,false);
            }
        }
#endif
    }
}

/**
 * The coarse-fine ghost band of one of a fine level's barotropic fields (slot 0 ubar, 1 vbar,
 * 2 zeta), as fill_ghost_kcomps writes it: 1 on the ghost cells no other box of the level
 * covers, except those beyond a non-periodic domain face, which the physical boundary
 * conditions own. It depends only on the layout, so it is built when that changes.
 *
 * Covered ghosts are found by marking the valid region and calling FillBoundary: ghosts
 * another box covers pick up a 1. A ghost beyond a periodic edge stays in the band unless so
 * covered: if the level wraps onto itself the exchange marks it, and if it does not -- a patch
 * covering part of the periodic width -- it is an ordinary coarse-fine ghost.
 *
 * The band is kept as the list of its cells in each box (MaskPoints), the work list of
 * fill_ghost_kcomps.
 *
 * @param[in] lev   fine level
 * @param[in] slot  field: 0 ubar, 1 vbar, 2 zeta
 * @param[in] mf    the field, for its layout
 */
const MaskPoints&
REMORA::cf_ghost_band (int lev, int slot, const MultiFab& mf)
{
    if (int(cf_band.size()) <= lev) { cf_band.resize(lev+1); }
    MaskPoints& pts = cf_band[lev][slot];
    if (pts.matches(mf)) { return pts; }

    // Building the band exchanges data between boxes and reads it on the host, so it must not
    // run inside a BoxLocalLoops scope; callers there build it first
#ifdef AMREX_USE_GPU
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!Gpu::inNoSyncRegion(),
        "cf_ghost_band: the band must be built outside a BoxLocalLoops scope");
#endif
    const Geometry& gm = geom[lev];
    iMultiFab covered(mf.boxArray(), mf.DistributionMap(), 1, mf.nGrowVect());
    covered.setVal(0);
    covered.setVal(1, 0, 1, 0);
    covered.FillBoundary(gm.periodicity());

    iMultiFab band(mf.boxArray(), mf.DistributionMap(), 1, mf.nGrowVect());

    const Box dom = amrex::convert(gm.Domain(), mf.boxArray().ixType());
    const auto dlo = amrex::lbound(dom);
    const auto dhi = amrex::ubound(dom);
    const bool per_x = gm.isPeriodic(0);
    const bool per_y = gm.isPeriodic(1);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(band, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& b  = band.array(mfi);
        const auto& cv = covered.const_array(mfi);
        ParallelFor(mfi.growntilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            const bool outside = (!per_x && (i < dlo.x || i > dhi.x))
                              || (!per_y && (j < dlo.y || j > dhi.y));
            b(i,j,k) = (cv(i,j,k) == 0 && !outside) ? 1 : 0;
        });
    }
    pts.define(band, 1);
    return pts;
}

/**
 * Whether every box of level lev, grown by the ghost cells of ubar, vbar and zeta plus one
 * cell (so that no domain-boundary face is among their faces), lies inside the domain. On
 * such a level the physical boundary conditions (REMORAPhysBCFunct acts only on boxes not
 * inside the domain), the boundary data from files and the periodic corner fill write
 * nothing in those fields, and no ghost cell has a periodic image.
 *
 * @param[in] lev  level
 */
bool
REMORA::cf_2d_interior (int lev) const
{
    IntVect ng = vec_ubar[lev]->nGrowVect();
    ng.max(vec_vbar[lev]->nGrowVect());
    ng.max(vec_zeta[lev]->nGrowVect());
    const Box& dom = geom[lev].Domain();
    Box b = vec_zeta[lev]->boxArray().minimalBox();
    b.grow(0, ng[0]+1).grow(1, ng[1]+1);
    b.setSmall(2, dom.smallEnd(2)).setBig(2, dom.smallEnd(2));
    return dom.contains(b);
}

/**
 * The barotropic fills of a fine level in advance_2d, one FillPatch each: ubar and vbar with
 * FillSet, zeta without, component knew at time.
 *
 * @param[in] lev        fine level
 * @param[in] time       fill time
 * @param[in] knew       component to fill
 * @param[in] know       component the boundary conditions read
 * @param[in] dt2d       barotropic step the boundary conditions use
 * @param[in] ubar_know  component know of ubar, for the boundary conditions
 * @param[in] vbar_know  component know of vbar
 * @param[in] zeta_know  component know of zeta
 */
void
REMORA::fill_2d_from_parent (int lev, Real time, int knew, int know, Real dt2d,
                             const MultiFab& ubar_know, const MultiFab& vbar_know,
                             const MultiFab& zeta_know)
{
    BL_PROFILE("REMORA::fill_2d_from_parent()");
#ifdef AMREX_USE_CUDA
    // On a cache miss the set faces and all three ghost slots still
    // need fresh values. Once the layout and point lists exist, those
    // kernels can run in order without a host wait after each pass.
    OrderedPatchLoops local(grids[lev].size(),geom[lev].periodicity());
    const auto ready = [&] () {
        if (!can_order_fine_fills(lev) || !cf_2d_interior(lev)
            || int(cf_crse_gen.size()) < lev || int(cf_2d_cache.size()) <= lev
            || !FPr_ubar[lev-1].SetStorageReady(*vec_ubar[lev])
            || !FPr_vbar[lev-1].SetStorageReady(*vec_vbar[lev])) { return false; }
        const MultiFab* mfs[] = {vec_ubar[lev].get(), vec_vbar[lev].get(), vec_zeta[lev].get()};
        for (int n = 0; n < 3; ++n) {
            const auto& c = cf_2d_cache[lev][n];
            if (!c.vals || c.vals->nComp() != mfs[n]->nComp() ||
                !c.pts.matches(*mfs[n])) { return false; }
        }
#ifdef REMORA_USE_NETCDF
        if (solverChoice.boundary_from_netcdf) {
            for (int field : {bdy_ubar(), bdy_vbar(), bdy_zeta()}) {
                if (!boundary_series[lev][field]->can_defer_interpolation(model_time(time))) {
                    return false;
                }
            }
        }
#endif
        return true;
    };
    local.start(ready());
#endif
    // The last argument names the cf_2d_cache slot: within a parent step these fills
    // repeat for the same few (component, time) pairs
    FillPatch(lev, time, *vec_ubar[lev], GetVecOfPtrs(vec_ubar), ubar_bc(), bdy_ubar(),
              knew, false,true, 0,know, dt2d, ubar_know, {}, {}, 0);
    FillPatch(lev, time, *vec_vbar[lev], GetVecOfPtrs(vec_vbar), vbar_bc(), bdy_vbar(),
              knew, false,true, 0,know, dt2d, vbar_know, {}, {}, 1);
    // With the snapshot pair the coarse contribution is interpolated onto the fill time,
    // which timeStep guarantees lies inside the parent's step; without it FillPatch falls
    // back to the parent frozen at the end of that step. See roll_2d_snapshot.
    if (zeta_fill_from_snapshots(lev)) {
        FillPatch(lev, time, *vec_zeta[lev], GetVecOfPtrs(vec_zeta), zeta_bc(), bdy_zeta(),
                  knew, false,false, 0,know, dt2d, zeta_know,
                  GetVecOfPtrs(vec_zeta_crse_old), GetVecOfPtrs(vec_zeta_crse_new), 2);
    } else {
        FillPatch(lev, time, *vec_zeta[lev], GetVecOfPtrs(vec_zeta), zeta_bc(), bdy_zeta(),
                  knew, false,false, 0,know, dt2d, zeta_know, {}, {}, 2);
    }
}

/**
 * @param[in] lev  fine level
 * @return true once the parent has stored the snapshot pair and remora.cf_time_interp_zeta is on
 */
bool
REMORA::zeta_fill_from_snapshots (int lev) const
{
    return cf_time_interp_zeta && int(vec_zeta_crse_old.size()) >= lev
        && vec_zeta_crse_old[lev-1] && vec_zeta_crse_new[lev-1];
}
