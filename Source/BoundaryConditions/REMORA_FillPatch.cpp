#include <REMORA.H>
#include <REMORA_PhysBCFunct.H>
#include <REMORA_IndexDefines.H>
#include <REMORA_TimeInterpolatedData.H>
#include <REMORA_BitwiseDiff.H>
#include <REMORA_BoxLocalLoops.H>
#include <REMORA_MaskPoints.H>
#include <REMORA_InterfaceVelocity.H>
#include <REMORA_BoundaryCorners.H>
#include <AMReX_Interp_C.H>
#include <AMReX_MFInterp_C.H>

#include <optional>

using namespace amrex;

PhysBCFunctNoOp null_bc;

namespace {
#ifdef AMREX_USE_GPU
// The four disjoint strips of an aligned, horizontally refined patch.
// Include the corners in the y strips and leave the full vertical column intact.
struct GhostBand
{
    Dim3 lo, hi;
    int nx, ny, gx, gy, side, row;

    GhostBand (const Box& b, int x, int y)
        : lo(amrex::lbound(b)), hi(amrex::ubound(b)),
          nx(b.length(0)), ny(b.length(1)), gx(x), gy(y),
          side(2*gx*ny), row(side+2*gy*(nx+2*gx)) {}

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Dim3 operator() (Long p) const noexcept
    {
        const int k = lo.z + int(p / row);
        const int a = int(p % row);
        if (a < side) {
            const int u = a % (2*gx);
            return {lo.x-gx+u+(u >= gx ? nx : 0), lo.y+a/(2*gx), k};
        }
        const int v = (a-side) / (nx+2*gx);
        return {lo.x-gx+(a-side)%(nx+2*gx), lo.y-gy+v+(v >= gy ? ny : 0), k};
    }
};

// On an aligned interior patch, only a ring of coarse slopes is needed.
// Keep AMReX's component-wise limiter and reconstruction in separate passes.
void fill_cell_band (const Box& valid, const IntVect& ng, const IntVect& ratio,
                     int nc, const Box& dom, const Array4<const Real>& coarse,
                     const Array4<Real>& dest)
{
    const int x = (ng[0]+ratio[0]-1)/ratio[0];
    const int y = (ng[1]+ratio[1]-1)/ratio[1];
    const Box inner = amrex::coarsen(valid,ratio);
    const GhostBand first(inner,x,y);
    const GhostBand second(valid,ng[0],ng[1]);
    FArrayBox slopes(amrex::grow(inner,IntVect(x,y,0)),3*nc,The_Async_Arena());
    const auto tmp = slopes.array();
    const auto ctmp = slopes.const_array();
    // The donor includes one extra cell, so no slope touches a physical edge.
    const BCRec interior(BCType::int_dir,BCType::int_dir,BCType::int_dir,
                         BCType::int_dir,BCType::int_dir,BCType::int_dir);
    const GpuArray<BCRec,3> bcs{interior,interior,interior};
    ParallelFor(Long(first.row)*valid.length(2), [=] AMREX_GPU_DEVICE (Long p) {
        const auto [i,j,k] = first(p);
        for (int n = 0; n < nc; ++n) {
            amrex::mf_cell_cons_lin_interp_mcslope(i,j,k,n,tmp,coarse,0,nc,dom,ratio,bcs.data());
        }
    });
    ParallelFor(Long(second.row)*valid.length(2), [=] AMREX_GPU_DEVICE (Long p) {
        const auto [i,j,k] = second(p);
        for (int n = 0; n < nc; ++n) {
            amrex::mf_cell_cons_lin_interp(i,j,k,n,dest,0,ctmp,coarse,0,nc,ratio);
        }
    });
}

// For a single interior fine box the solve mask is known. Fill only ghosts,
// preserving the adjacent valid faces used in the second interpolation pass.
bool fill_interior_ghosts (MultiFab& dst, const MultiFab& fine, int comp, int nc,
                          const Vector<MultiFab*>& cmf, const Vector<Real>& ct,
                          Real time, const Geometry& cg, const Geometry& fg,
                          const IntVect& ratio, const Interpolater* mapper)
{
    if (!Gpu::inLaunchRegion() || (Gpu::inNoSyncRegion() && !Gpu::inStreamOrderedRegion())
        || ParallelDescriptor::NProcs() != 1
        || cg.isAnyPeriodic() || fg.isAnyPeriodic() || ratio[2] != 1
        || fine.boxArray().size() != 1 || cmf[0]->boxArray().size() != 1
        || cmf[1]->boxArray() != cmf[0]->boxArray() || dst.boxArray() != fine.boxArray()
        || comp < 0 || nc <= 0 || comp + nc > dst.nComp()
        || fine.nComp() != dst.nComp() || cmf[0]->nComp() != dst.nComp()
        || cmf[1]->nComp() != dst.nComp()) {
        return false;
    }
    const Box valid = fine.boxArray()[0];
    const int dir = valid.type(0) == IndexType::NODE ? 0 : 1;
    const bool cell = valid.cellCentered();
    const bool zface = valid.ixType() == IndexType(IntVect(0,0,1));
    const bool side = !cell && !zface;
    // A vertical-face fill can address a subset of the mixing coefficients.
    // Offset the array views together, leaving every other component untouched.
    if (!zface && (comp != 0 || nc != dst.nComp())) { return false; }
    const auto& ng = fine.nGrowVect();
    if (ng[0] <= 0 || ng[1] <= 0 || ng != dst.nGrowVect()
        || (cell && (mapper != &cell_cons_interp || nc > 3))
        || (!cell && mapper != &face_cons_linear_interp)
        || (side && (valid.length(dir) <= 2
            || valid.ixType() != IndexType(dir == 0 ? IntVect(1,0,0) : IntVect(0,1,0))))
        || valid.ixType() != cmf[0]->ixType()
        || !amrex::enclosedCells(valid).coarsenable(ratio)
        || valid.smallEnd(2) != fg.Domain().smallEnd(2)
        || (zface && ng[2] != 0)
        || (valid.length(2) != fg.Domain().length(2)+int(zface)
            && (valid.length(2) != 1 || ng[2] != 0))) {
        return false;
    }
    // Include the two bracketing faces when a ghost width is not a multiple
    // of the refinement ratio. Tangential interpolation uses one extra donor.
    IntVect pad(ng[0],ng[1],0);
    if (side) { pad[dir] = ((ng[dir]+ratio[dir]-1)/ratio[dir])*ratio[dir]; }
    Box outer = amrex::grow(valid,pad);
    Box donor = amrex::coarsen(outer,ratio);
    donor.grow(1-dir,1);
    if (!side) { donor.grow(dir,1); }
    const Box dom = cg.Domain();
    if (!cmf[0]->boxArray()[0].contains(donor)
        || !dom.contains(amrex::enclosedCells(donor))) { return false; }

    BL_PROFILE("REMORA::fill_interior_ghosts()");
    const auto src = fine.const_array(0,comp);
    const auto dest = dst.array(0,comp);
    const bool blend = time != ct[0] && time != ct[1] && !amrex::almostEqual(ct[0],ct[1]);
    auto coarse = cmf[time != ct[0] && time == ct[1] ? 1 : 0]->const_array(0,comp);
    FArrayBox interp;
    if (blend) {
        // Same weights and evaluation order as FillPatchSingleLevel.
        interp.resize(donor, nc, The_Async_Arena());
        const auto work = interp.array();
        const auto a = cmf[0]->const_array(0,comp);
        const auto b = cmf[1]->const_array(0,comp);
        const Real alpha = (ct[1]-time)/(ct[1]-ct[0]);
        const Real beta = (time-ct[0])/(ct[1]-ct[0]);
        ParallelFor(donor,nc,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
            work(i,j,k,n) = alpha*a(i,j,k,n) + beta*b(i,j,k,n);
        });
        coarse = interp.const_array();
    }

    if (zface) {
        // With no vertical refinement every z face is coarse-aligned.
        // The normal interpolation pass is the identity, including at the top.
        const GhostBand band(valid,ng[0],ng[1]);
        ParallelFor(Long(band.row)*valid.length(2), [=] AMREX_GPU_DEVICE (Long p) {
            const auto [i,j,k] = band(p);
            for (int n = 0; n < nc; ++n) {
                amrex::face_cons_linear_face_interp(i,j,k,n,dest,coarse,{},ratio,dom,2);
            }
        });
        Gpu::streamSyncUnlessNoSync();
        return true;
    }
    if (cell) {
        fill_cell_band(valid,ng,ratio,nc,dom,coarse,dest);
        Gpu::streamSyncUnlessNoSync();
        return true;
    }
    FArrayBox stage(outer, nc, The_Async_Arena());
    const auto aligned = stage.array();
    // Include one valid face in the normal direction for the second pass.
    Box inside = valid;
    inside.grow(dir,-1);
    const GhostBand first(inside, pad[0]+(dir==0), pad[1]+(dir==1));
    const GhostBand second(valid, ng[0], ng[1]);
    ParallelFor(Long(first.row)*valid.length(2), [=] AMREX_GPU_DEVICE (Long p) {
        const auto [i,j,k] = first(p);
        for (int n = 0; n < nc; ++n) {
            if (valid.contains(i,j,k)) {
                aligned(i,j,k,n) = src(i,j,k,n);
            } else {
                amrex::face_cons_linear_face_interp(i,j,k,n,aligned,coarse,{},ratio,dom,dir);
            }
        }
    });
    ParallelFor(Long(second.row)*valid.length(2), [=] AMREX_GPU_DEVICE (Long p) {
        const auto [i,j,k] = second(p);
        for (int n = 0; n < nc; ++n) {
            dest(i,j,k,n) = dir == 0
                ? amrex::face_linear_interp_safe_x(i,j,k,n,aligned,ratio)
                : amrex::face_linear_interp_safe_y(i,j,k,n,aligned,ratio);
        }
    });
    Gpu::streamSyncUnlessNoSync();
    return true;
}

/** \brief Replay a barotropic field on either valid set faces or an exterior ghost band.
 *
 * Each face in FillSetKept gets all three stored components. Each ghost gets the
 * interpolated value of knew in all three components. Where the interpolation did
 * not write a ghost, copy its current knew as fill_ghost_kcomps would do.
 */
struct ReplayBand
{
    Array4<Real> dst;
    Array4<Real const> src;
    Array4<int const> mask;
    const Dim3* pts;
    int end;

    /** \brief One point in this list. Keep the list index static in the device code. */
    template <bool Valid>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void copy (int p, int knew) const noexcept
    {
        const auto [i,j,k] = pts[p];
        if constexpr (Valid) {
            for (int m = 0; m < 3; ++m) { dst(i,j,k,m) = src(i,j,k,m); }
        } else {
            const bool filled = mask(i,j,k);
            const Real v = filled ? src(i,j,k,knew) : dst(i,j,k,knew);
            // An interface face can read an unfilled ghost's knew concurrently.
            for (int m = 0; m < 3; ++m) {
                if (filled || m != knew) { dst(i,j,k,m) = v; }
            }
        }
    }
};

/** \brief All five lists are disjoint by field or by valid versus ghost index. */
struct ReplayBands
{
    GpuArray<ReplayBand,5> lists;
    int knew;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void operator() (int p) const noexcept
    {
        if (p < lists[0].end) {
            lists[0].copy<true>(p, knew);
        } else if (p < lists[1].end) {
            lists[1].copy<true>(p - lists[0].end, knew);
        } else if (p < lists[2].end) {
            lists[2].copy<false>(p - lists[1].end, knew);
        } else if (p < lists[3].end) {
            lists[3].copy<false>(p - lists[2].end, knew);
        } else {
            lists[4].copy<false>(p - lists[3].end, knew);
        }
    }
};

/** \brief Restore the time slots and apply the parent's transport in one pass.
 *
 * The valid face and flux masks are constructed from the same face layout and
 * set width. Assign each face to its replay thread. Its two depths must see the
 * surface after the ghost copy. Read that value from the cache or from an
 * unchanged slot, never from a slot another thread may be writing.
 */
struct ReplayWithTransport
{
    ReplayBands bands;
    Array4<Real const> h;
    GpuArray<Array4<Real const>,2> flux, mask;
    Box valid;
    int know;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real surface (int i, int j) const noexcept
    {
        const auto& z = bands.lists[4];
        if (valid.contains(i,j,0)) { return z.dst(i,j,0,know); }
        return z.mask(i,j,0) ? z.src(i,j,0,bands.knew) : z.dst(i,j,0,bands.knew);
    }

    template <int Dir>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void face (int p) const noexcept
    {
        const ReplayBand& b = bands.lists[Dir];
        b.copy<true>(p,bands.knew);
        const auto [i,j,k] = b.pts[p];
        const int x = i - (Dir == 0);
        const int y = j - (Dir == 1);
        remora_boundary::apply_transport(b.dst(i,j,k,bands.knew), flux[Dir], mask[Dir], i, j,
                                         h(x,y,0), surface(x,y), h(i,j,0), surface(i,j));
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void operator() (int p) const noexcept
    {
        if (p < bands.lists[0].end) {
            face<0>(p);
        } else if (p < bands.lists[1].end) {
            face<1>(p-bands.lists[0].end);
        } else {
            bands(p);
        }
    }
};
#endif

/** \brief d = a at the listed cells */
struct CopyOnMask
{
    Array4<Real> d;
    Array4<Real const> a;
    const Dim3* pts;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void operator() (int p) const noexcept
    {
        const Dim3 c = pts[p];
        d(c.x,c.y,c.z) = a(c.x,c.y,c.z);
    }
};

/** \brief CopyOnMask for three fields in one loop: points [0, n0) of f0, then [n0, n01) of f1,
 *         then those of f2 */
struct CopyOnMask3
{
    CopyOnMask f0;
    CopyOnMask f1;
    CopyOnMask f2;
    int n0;
    int n01;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void operator() (int p) const noexcept
    {
        if (p < n0) {
            f0(p);
        } else if (p < n01) {
            f1(p - n0);
        } else {
            f2(p - n01);
        }
    }
};

/** \brief dst(comp) = src(comp) at the cells of pts (where the mask it lists is set), ghost
 *         cells included */
void copy_on_mask (MultiFab& dst, const MultiFab& src, const MaskPoints& pts, int comp)
{
    BL_PROFILE("copy_on_mask()");
    AMREX_ASSERT(pts.matches(dst) && pts.matches(src));
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst); mfi.isValid(); ++mfi) {
        ParallelFor(pts.size(mfi), CopyOnMask{dst.array(mfi, comp), src.const_array(mfi, comp),
                                              pts.data(mfi)});
    }
}

/** \brief copy_on_mask for three fields on one layout (any index types). On GPU one launch
 *         per box covers all three. */
void copy_on_mask3 (MultiFab* const dst[3], const MultiFab* const src[3],
                    const MaskPoints* const pts[3], int comp)
{
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        BL_PROFILE("copy_on_mask3()");
        // Box b of every field runs in the same launch, on box b's stream
        for (int n = 1; n < 3; ++n) {
            AMREX_ASSERT(amrex::convert(dst[n]->boxArray(), IntVect(0))
                             == amrex::convert(dst[0]->boxArray(), IntVect(0))
                         && dst[n]->DistributionMap() == dst[0]->DistributionMap());
        }
        for (int n = 0; n < 3; ++n) {
            AMREX_ASSERT(pts[n]->matches(*dst[n]) && pts[n]->matches(*src[n]));
        }
        for (MFIter mfi(*dst[0]); mfi.isValid(); ++mfi) {
            const int b = mfi.index();
            const int n0 = pts[0]->size(mfi);
            const int n01 = n0 + pts[1]->size(mfi);
            ParallelFor(n01 + pts[2]->size(mfi),
                        CopyOnMask3{CopyOnMask{dst[0]->array(b, comp), src[0]->const_array(b, comp),
                                               pts[0]->data(mfi)},
                                    CopyOnMask{dst[1]->array(b, comp), src[1]->const_array(b, comp),
                                               pts[1]->data(mfi)},
                                    CopyOnMask{dst[2]->array(b, comp), src[2]->const_array(b, comp),
                                               pts[2]->data(mfi)},
                                    n0, n01});
        }
        return;
    }
#endif
    for (int n = 0; n < 3; ++n) {
        copy_on_mask(*dst[n], *src[n], *pts[n], comp);
    }
}

/** \brief number of cells where mask is set and a(comp) and b(comp) differ in value
 *         (two NaNs count as equal), over all ranks */
Long count_mask_diff (const MultiFab& a, const MultiFab& b, const iMultiFab& mask, int comp)
{
    ReduceOps<ReduceOpSum> reduce_op;
    ReduceData<Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (MFIter mfi(a); mfi.isValid(); ++mfi) {
        auto x = a.const_array(mfi, comp);
        auto y = b.const_array(mfi, comp);
        auto m = mask.const_array(mfi);
        reduce_op.eval(mfi.fabbox(), reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            // Outside the mask the cells may never have been written (a signalling NaN in a
            // debug build), so do not even compare them
            if (!m(i,j,k)) { return { Long(0) }; }
            const Real xv = x(i,j,k);
            const Real yv = y(i,j,k);
            const bool same = (xv == yv) || (xv != xv && yv != yv);
            return { same ? Long(0) : Long(1) };
        });
    }
    Long n = amrex::get<0>(reduce_data.value(reduce_op));
    ParallelDescriptor::ReduceLongSum(n);
    return n;
}

/**
 * ba with each box extended outward by ng across the non-periodic domain faces it touches.
 * The result is kept and handed out again for the same ba, so a MultiFab built on it has the
 * same BoxArray from call to call and FillBoundary reuses its communication pattern rather
 * than rebuilding it on every fill. The few layouts a run uses at a time are kept; the cache
 * is emptied at finalize, before AMReX is torn down.
 */
BoxArray
extended_boxarray (const BoxArray& ba, const Geometry& geom, const IntVect& ng)
{
    struct Entry { BoxArray ba; Box dom; IntVect ng; BoxArray ext; };
    static Vector<Entry> cache;
    static bool registered = false;
    if (!registered) {
        amrex::ExecOnFinalize([] () { cache.clear(); });
        registered = true;
    }

    const Box dom = amrex::convert(geom.Domain(), ba.ixType());
    for (const auto& e : cache) {
        if (e.ng == ng && e.dom == dom && e.ba == ba) { return e.ext; }
    }

    BoxList bl(ba.ixType());
    for (int i = 0; i < ba.size(); ++i) {
        Box b = ba[i];
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (geom.isPeriodic(d)) { continue; }
            if (b.smallEnd(d) <= dom.smallEnd(d)) { b.growLo(d, ng[d]); }
            if (b.bigEnd(d)   >= dom.bigEnd(d))   { b.growHi(d, ng[d]); }
        }
        bl.push_back(b);
    }
    BoxArray ext(std::move(bl));

    constexpr int max_entries = 16;
    if (cache.size() >= max_entries) { cache.erase(cache.begin()); }
    cache.push_back({ba, dom, ng, ext});
    return ext;
}

/**
 * A copy of mf whose ghost cells beyond a non-periodic domain face agree with their periodic
 * images, for a copy that reads ghost cells with periodicity.
 *
 * FillBoundary copies only from valid cells, so a ghost cell that lies outside the domain in
 * a non-periodic direction and beyond a periodic edge -- a corner where a periodic seam meets
 * a wall, or the vertical ghosts at a seam -- keeps whatever the boundary conditions put there,
 * which need not match the cell it images. Face data normal to a periodic direction has the
 * same problem one step earlier: below a wall, the faces at the two ends of the periodic width
 * are both owned by a box and need not agree either. InterpFromCoarseLevel copies coarse ghost
 * cells with periodicity, so such a cell then has two sources, the box's own ghost and its
 * periodic image. ParallelCopy does not say which one wins. On a CPU the order is fixed, but on
 * a GPU whichever thread gets there first wins, so the result varies from run to run (#768).
 *
 * Here each box is extended outward across its non-periodic domain faces, so those ghosts
 * become valid cells of a temporary. OverrideSync makes the shared periodic faces agree, and
 * FillBoundary then fills the images. The result goes into scratch rather than back into mf,
 * so the coarse level's own ghost cells are left as they were.
 *
 * Doing this with AMReX calls alone gets most of the way. EnforcePeriodicity takes its
 * sources from each box grown by its ghost cells -- Periodicity::Domain() is unbounded in the
 * non-periodic directions -- so on a copy of mf, FillBoundary followed by EnforcePeriodicity
 * already makes cell-centered ghosts beyond a wall match their images. On Channel_Test_ML_seam
 * that gives a plotfile bitwise identical to this function's. It does not cover face data
 * normal to a periodic direction: faces 0 and nx both lie inside the nodal periodic domain, so
 * EnforcePeriodicity never writes them, and OverrideSync reconciles only their valid copies.
 * Below a wall the two then still differ (up to 3e-15 for xvel in that test), leaving two
 * sources. The extended temporary makes those faces valid so OverrideSync reaches them.
 *
 * @param[in   ] mf       data to read, its ghost cells already FillBoundary'd
 * @param[in   ] geom     geometry of mf's level
 * @param[inout] scratch  storage for the copy, used only when one is needed
 * @return mf itself when no ghost cell can have two sources, otherwise scratch
 */
const MultiFab&
periodic_consistent_ghosts (const MultiFab& mf, const Geometry& geom, MultiFab& scratch)
{
    const IntVect ng = mf.nGrowVect();
    bool any_periodic = false;
    bool any_outside  = false;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (geom.isPeriodic(d)) {
            any_periodic = any_periodic || ng[d] > 0;
        } else {
            any_outside  = any_outside  || ng[d] > 0;
        }
    }
    if (!any_periodic || !any_outside) { return mf; }

    const BoxArray& ba = mf.boxArray();
    IntVect per_ng(0);
    bool nodal_periodic = false;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (geom.isPeriodic(d)) {
            per_ng[d] = ng[d];
            nodal_periodic = nodal_periodic || mf.ixType().nodeCentered(d);
        }
    }

    // The temporary's ghosts start from mf's too: FillBoundary leaves alone a ghost with no
    // valid cell to copy from -- one at a coarse-fine interface of a level that does not span
    // the domain -- and that must come out as it went in, not as uninitialized memory.
    MultiFab ext(extended_boxarray(ba, geom, ng), mf.DistributionMap(), mf.nComp(), per_ng);
    const int ncomp = mf.nComp();
    for (MFIter mfi(ext); mfi.isValid(); ++mfi) {
        const auto& e = ext.array(mfi);
        const auto& a = mf.const_array(mfi);
        ParallelFor(mfi.fabbox(), ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
        {
            e(i,j,k,n) = a(i,j,k,n);
        });
    }
    if (nodal_periodic) { ext.OverrideSync(geom.periodicity()); }
    ext.FillBoundary(geom.periodicity());

    // Ghosts the temporary does not cover -- those of a box away from the domain faces --
    // come from mf unchanged.
    scratch.define(ba, mf.DistributionMap(), ncomp, ng);
    MultiFab::Copy(scratch, mf, 0, 0, ncomp, ng);
    for (MFIter mfi(ext); mfi.isValid(); ++mfi) {
        const auto& e = ext.const_array(mfi);
        const auto& a = scratch.array(mfi);
        ParallelFor(mfi.fabbox(), ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
        {
            a(i,j,k,n) = e(i,j,k,n);
        });
    }
    return scratch;
}
// Keep an independent comparison with the general fill in cache-check
// mode. It also checks valid faces and unmodified vertical ghost cells.
void fill_two_levels (MultiFab& mf, Real time, const Vector<MultiFab*>& cmf,
                      const Vector<Real>& ct, const Vector<MultiFab*>& fmf,
                      const Vector<Real>& ft, int comp, int nc, const Geometry& cg,
                      const Geometry& fg, const IntVect& ratio, Interpolater* mapper,
                      const Vector<BCRec>& bcs, int bccomp, int cache_mode)
{
    auto standard = [&] {
#ifdef AMREX_USE_GPU
        SynchronousFill sync;
#endif
        amrex::FillPatchTwoLevels(mf, mf.nGrowVect(), IntVect(0), time, cmf, ct, fmf, ft,
                                  comp, comp, nc, cg, fg, ratio, mapper, bcs, bccomp);
    };
#ifdef AMREX_USE_GPU
    if (cache_mode > 0 && Gpu::inLaunchRegion()
        && fmf[0] == &mf && fmf[1] == &mf
        && ((comp == 0 && nc == mf.nComp()) || mf.ixType() == IndexType(IntVect(0,0,1)))
        && mf.boxArray().size() == 1 && ParallelDescriptor::NProcs() == 1) {
        const bool check = cache_mode == 2;
        MultiFab test;
        if (check) {
            test.define(mf.boxArray(),mf.DistributionMap(),mf.nComp(),mf.nGrowVect());
            MultiFab::Copy(test,mf,0,0,mf.nComp(),mf.nGrowVect());
        }
        if (fill_interior_ghosts(check ? test : mf, mf, comp, nc, cmf, ct, time, cg, fg, ratio, mapper)) {
            if (check) {
                standard();
                if (count_bitwise_diff(mf,test,mf.nComp(),mf.nGrowVect()) != 0) {
                    amrex::Abort("Direct ghost interpolation differs from FillPatchTwoLevels");
                }
            }
            return;
        }
    }
#else
    amrex::ignore_unused(cache_mode);
#endif
    standard();
}
} // namespace

// Only persistent level data and stream-ordered scratch participate in
// these fills. A nonperiodic one-box parent needs no periodic ghost copy.
bool
REMORA::can_order_fine_fills (int lev) const
{
#ifdef AMREX_USE_CUDA
    return lev > 0 && Gpu::inLaunchRegion() && !Gpu::inNoSyncRegion()
        && ParallelDescriptor::NProcs() == 1 && cf_2d_fill_cache == 1
        && cf_width == 0 && cf_set_width == 0
        && grids[lev-1].size() == 1 && !geom[lev-1].isAnyPeriodic()
        && grids[lev].size() == 1 && !geom[lev].isAnyPeriodic()
        && refRatio(lev-1)[2] == 1 && grids[lev][0].coarsenable(refRatio(lev-1))
        && geom[lev].Domain().contains(amrex::grow(grids[lev][0],IntVect(NGROW+1,NGROW+1,0)));
#else
    amrex::ignore_unused(lev);
    return false;
#endif
}

/**
 * Coarse data ready for a coarse-to-fine interpolation (FillPatchTwoLevels,
 * InterpFromCoarseLevel), which copies the coarse cells, ghost cells included, with
 * periodicity. The ghost cells are exchanged across grids and periodic edges, and those that
 * also lie beyond a non-periodic domain face are made to agree with their periodic images
 * (periodic_consistent_ghosts), so that no cell of the copy has two different sources (#768,
 * #774, #776). Every coarse-to-fine fill goes through here.
 *
 * The ghost cells beyond a wall are otherwise taken as the coarse level's own fill left them;
 * they are not refilled from the boundary conditions here.
 *
 * While crse_lev is frozen (freeze_coarse_level) and reuse is set, the result for a given
 * crse is made once and handed out again: crse does not change in between, so its exchange
 * would change nothing and the copy would come out the same. The copy then lives in the
 * freeze's entry rather than in scratch. Only pass reuse for level data that lives through
 * the freeze, since entries are found by address. remora.cf_2d_fill_cache = 0 turns the
 * reuse off, and 2 makes the result afresh on every reuse as well and aborts if it differs.
 *
 * @param[in   ] crse_lev  level of crse
 * @param[inout] crse      coarse data; its ghost cells are exchanged in place
 * @param[inout] scratch   storage for a consistent copy, used only when one is needed
 * @param[in   ] reuse     whether the result may be kept and reused while crse_lev is frozen
 * @return crse itself, or the consistent copy
 */
MultiFab&
REMORA::coarse_for_interp (int crse_lev, MultiFab& crse, MultiFab& scratch, bool reuse)
{
    CrseInterpEntry* e = reuse ? crse_interp_entry(crse_lev, crse) : nullptr;
    if (e && e->ready) {
        MultiFab& kept = e->copy ? *e->copy : crse;
        if (cf_2d_fill_cache == 2) {
            exchange_coarse(crse_lev, crse, reuse);
            const MultiFab& fresh = periodic_consistent_ghosts(crse, geom[crse_lev], scratch);
            const bool same = (&fresh == &crse) ? !e->copy
                : (e->copy && count_bitwise_diff(fresh, kept, kept.nComp(),
                                                 kept.nGrowVect()) == 0);
            if (!same) {
                amrex::Abort("remora.cf_2d_fill_cache = 2: the coarse data kept for level "
                             + std::to_string(crse_lev) + " during its freeze differs from "
                             "a fresh copy");
            }
        }
        return kept;
    }

    exchange_coarse(crse_lev, crse, reuse);
    MultiFab& dst = e ? *(e->copy = std::make_unique<MultiFab>()) : scratch;
    const MultiFab& src = periodic_consistent_ghosts(crse, geom[crse_lev], dst);
    if (e) {
        e->ready = true;
        if (&src == &crse) { e->copy.reset(); }
    }
    return (&src == &crse) ? crse : dst;
}

/**
 * @param[in   ] crse_lev  level of crse
 * @param[inout] crse      coarse data; its ghost cells are exchanged in place
 * @param[in   ] reuse     whether an exchange already made while crse_lev is frozen counts
 *                         (with remora.cf_2d_fill_cache = 2, checked by exchanging a copy)
 */
void
REMORA::exchange_coarse (int crse_lev, MultiFab& crse, bool reuse)
{
    CrseInterpEntry* e = reuse ? crse_interp_entry(crse_lev, crse) : nullptr;
    if (e && e->exchanged) {
        if (cf_2d_fill_cache == 2) {
            MultiFab fresh(crse.boxArray(), crse.DistributionMap(), crse.nComp(), crse.nGrowVect());
            MultiFab::Copy(fresh, crse, 0, 0, crse.nComp(), crse.nGrowVect());
            fresh.FillBoundary(geom[crse_lev].periodicity());
            const Long ndiff = count_bitwise_diff(fresh, crse, crse.nComp(), crse.nGrowVect());
            if (ndiff > 0) {
                amrex::Abort("remora.cf_2d_fill_cache = 2: exchanging coarse data of level "
                             + std::to_string(crse_lev) + " again during its freeze changes "
                             + std::to_string(ndiff) + " points");
            }
        }
        return;
    }
    crse.FillBoundary(geom[crse_lev].periodicity());
    if (e) { e->exchanged = true; }
}

/**
 * timeStep freezes a level while its child substeps: the parent has finished its step, and
 * nothing writes it again until the refluxing and averaging down that follow the substeps.
 * Ending the freeze drops what coarse_for_interp kept.
 *
 * @param[in   ] crse_lev  level to freeze or thaw
 * @param[in   ] on        true to freeze
 */
void
REMORA::freeze_coarse_level (int crse_lev, bool on)
{
    if (int(crse_frozen.size()) <= crse_lev) {
        crse_frozen.resize(crse_lev+1, 0);
        crse_interp_entries.resize(crse_lev+1);
    }
    crse_frozen[crse_lev] = on ? 1 : 0;
    crse_interp_entries[crse_lev].clear();
}

/**
 * @param[in   ] crse_lev  coarse level
 * @param[in   ] crse      coarse data
 * @return the entry for crse if crse_lev is frozen and remora.cf_2d_fill_cache is not 0,
 *         else nullptr
 */
REMORA::CrseInterpEntry*
REMORA::crse_interp_entry (int crse_lev, const MultiFab& crse)
{
    if (cf_2d_fill_cache == 0) { return nullptr; }
    if (crse_lev >= int(crse_frozen.size()) || !crse_frozen[crse_lev]) { return nullptr; }
    // The first local FAB's storage tells a MultiFab freed and another made at the same
    // address apart; only level data that lives through the freeze may pass reuse.
    const void* data = (crse.local_size() > 0) ? crse.atLocalIdx(0).dataPtr() : nullptr;
    auto& entries = crse_interp_entries[crse_lev];
    for (auto& e : entries) {
        if (e.src == &crse && e.ba == crse.boxArray() && e.dm == crse.DistributionMap()) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(e.data == data,
                "coarse_for_interp: a MultiFab passed with reuse did not live through the freeze");
            return &e;
        }
    }
    entries.emplace_back();
    CrseInterpEntry& e = entries.back();
    e.src = &crse;
    e.data = data;
    e.ba  = crse.boxArray();
    e.dm  = crse.DistributionMap();
    return &e;
}

/**
 * Fill valid and ghost data in the MultiFab "mf"
 * This version fills the MultiFab mf_to_fill in valid regions with
 * the "state data" at the given time;
 * values in mf when it is passed in are *not* used.
 *
 * @param[in   ] lev            level to FillPatch on
 * @param[in   ] time           current time
 * @param[inout] mf_to_fill     MultiFab to fill
 * @param[in   ] mfs            vector over levels of multifabs associated with mf_to_fill
 * @param[in   ] bccomp         index into domain_bcs_type
 * @param[in   ] bdy_var_type   when filling from NetCDF, which boundary data
 * @param[in   ] icomp          component to fill
 * @param[in   ] fill_all       whether to fill all components
 * @param[in   ] fill_set       whether to use FillPatchers
 * @param[in   ] icomp_calc     component to use in RHS boundary calculation
 * @param[in   ] dt_lev         time step at this level
 * @param[in   ] mf_calc        data to use in RHS boundary calculation
 */
void
REMORA::FillPatch (int lev, Real time, MultiFab& mf_to_fill, Vector<MultiFab*> const& mfs,
                  const int  bccomp,
                  const int  bdy_var_type,
                  const int  icomp,
                  const bool fill_all,
                  const bool fill_set,
                  const int  n_not_fill,
                  const int  icomp_calc,
                  const Real dt_lev,
                  const MultiFab& mf_calc,
                  Vector<MultiFab*> const& mfs_crse_old,
                  Vector<MultiFab*> const& mfs_crse_new,
                  const int cf_cache_slot)
{
    BL_PROFILE_VAR("REMORA::FillPatch()",REMORA_FillPatch);
    amrex::Interpolater* mapper = nullptr;

    Box mf_box(mf_to_fill.boxArray()[0]);
    bool is_2d = mf_box.length(2) == 1;

    //
    // ***************************************************************************
    // The first thing we do is interpolate the momenta on the "valid" faces of
    // the fine grids (where the interface is coarse/fine not fine/fine) -- this
    // will not be over-written below because the FillPatch operators see these as
    // valid faces.
    // ***************************************************************************
    if (lev>0 && fill_set) {
        if (cf_set_width > 0 &&
            mf_box.ixType() == IndexType(IntVect(0,0,0))) {
            FPr_c[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
        } else if (cf_set_width >= 0) {
            if (!is_2d) {
                if (mf_box.ixType() == IndexType(IntVect(1,0,0))) {
                    FPr_u[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                } else if (mf_box.ixType() == IndexType(IntVect(0,1,0))) {
                    FPr_v[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                } else if (mf_box.ixType() == IndexType(IntVect(0,0,1))) {
                    FPr_w[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                }
            } else if (cf_cache_slot >= 0 && cf_2d_fill_cache > 0) {
                // The cached barotropic fills repeat at one time: keep FillSet's values too
                const bool check = cf_2d_fill_cache == 2;
                if (mf_box.ixType() == IndexType(IntVect(1,0,0))) {
                    FPr_ubar[lev-1].FillSetKept(mf_to_fill, time, domain_bcs_type, check);
                } else if (mf_box.ixType() == IndexType(IntVect(0,1,0))) {
                    FPr_vbar[lev-1].FillSetKept(mf_to_fill, time, domain_bcs_type, check);
                }
            } else {
                if (mf_box.ixType() == IndexType(IntVect(1,0,0))) {
                    FPr_ubar[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                } else if (mf_box.ixType() == IndexType(IntVect(0,1,0))) {
                    FPr_vbar[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                }
            }
        }
    }

    int ncomp;
    if (fill_all) {
        ncomp = mf_to_fill.nComp();
    } else {
        ncomp = 1;
    }

    if (mf_box.ixType() == IndexType(IntVect(0,0,0)))
    {
        mapper = &cell_cons_interp;
    }
    else {
        mapper = &face_cons_linear_interp;
    }

    if (lev == 0)
    {
        Vector<MultiFab*> fmf = {mfs[lev], mfs[lev]};
        Vector<Real> ftime    = {t_old[lev], t_new[lev]};
        amrex::FillPatchSingleLevel(mf_to_fill, time, fmf, ftime, icomp, icomp, ncomp,
                                    geom[lev], null_bc, bccomp);
    }
    else
    {
        // The barotropic fills (advance_2d) repeat within a parent step for a handful of
        // (component, time) pairs, and what the two-level fill leaves in the coarse-fine
        // ghost cells depends only on the parent's data (fixed until register_coarse_data
        // replaces it), the component and the time -- for faces also on the fine interface
        // faces, which FillSet has just set from the same parent data and time. So keep the
        // result per pair and replay it with the fine-fine exchange that ends the fill,
        // instead of exchanging and interpolating the parent again on every fast step.
        const bool cacheable = cf_2d_cacheable(lev, cf_cache_slot, mf_to_fill, ncomp, fill_set);
        // What the fill interpolates from, which the cached values must have come from too
        const bool crse_pair = int(mfs_crse_old.size()) >= lev
                               && int(mfs_crse_new.size()) >= lev;
        const MultiFab* crse_src = crse_pair ? mfs_crse_old[lev-1] : mfs[lev-1];
        CF2DCache* cache = nullptr;
        long gen = 0;
        bool hit = false;
        if (cacheable) {
            cf_2d_cache_entry(lev, cf_cache_slot, mf_to_fill, *mfs[lev-1], time, mapper, bccomp);
            cache = &cf_2d_cache[lev][cf_cache_slot];
            gen = cf_crse_gen[lev-1];
            hit = (cache->gen[icomp] == gen) && (cache->time[icomp] == time)
                  && (cache->src[icomp] == crse_src);
        }

        if (hit && cf_2d_fill_cache == 1) {
            copy_on_mask(mf_to_fill, *cache->vals, cache->pts, icomp);
            mf_to_fill.FillBoundary(icomp, 1, mf_to_fill.nGrowVect(), geom[lev].periodicity());
        } else {
            Vector<MultiFab*> fmf = {mfs[lev], mfs[lev]};
            Vector<Real> ftime    = {t_old[lev], t_new[lev]};
            // A subcycled fine level asks for times inside the parent's step, so the coarse
            // contribution has to be interpolated. Passing one MultiFab twice makes
            // FillPatchTwoLevels return it whatever the time, which is right only when the
            // parent is already at that time.
            MultiFab crse_scratch, crse_old_scratch, crse_new_scratch;
            Vector<MultiFab*> cmf;
            Vector<Real> ctime;
            if (crse_pair) {
                cmf   = {&coarse_for_interp(lev-1, *mfs_crse_old[lev-1], crse_old_scratch, true),
                         &coarse_for_interp(lev-1, *mfs_crse_new[lev-1], crse_new_scratch, true)};
                ctime = {t_old[lev-1], t_new[lev-1]};
                exchange_coarse(lev-1, *mfs[lev-1], true);
            } else {
                MultiFab& crse = coarse_for_interp(lev-1, *mfs[lev-1], crse_scratch, true);
                cmf   = {&crse, &crse};
                ctime = {time, time};
            }

            // On one interior box there is no other fine box to exchange with.
            // For a face field FillSetKept has already restored all components
            // on its perimeter. The face interpolater and cell_cons_interp (the
            // component-wise limiter) can therefore fill all three time slots at
            // once. Give each slot the boundary record of this one variable.
            // Fill the cache, leaving all but the requested slot of the live
            // field untouched. Mode 2 checks every use against the scalar fill.
            bool batched = false;
#ifdef AMREX_USE_GPU
            if (cacheable && !hit && mf_to_fill.nComp() == 3 && Gpu::inLaunchRegion()
                && ParallelDescriptor::NProcs() == 1 && mf_to_fill.boxArray().size() == 1
                && !geom[lev].isAnyPeriodic() && cf_2d_interior(lev)
                && vec_zeta[lev]->boxArray()[0].coarsenable(refRatio(lev-1))
                && cmf[0]->nComp() == 3 && cmf[1]->nComp() == 3
                && fmf[0] == &mf_to_fill && cf_set_width == 0
                && (cf_cache_slot == 2 ||
                    (cf_cache_slot == 0 && FPr_ubar[lev-1].CanReplaySet(mf_to_fill, time)) ||
                    (cf_cache_slot == 1 && FPr_vbar[lev-1].CanReplaySet(mf_to_fill, time)))) {
                if (!fill_interior_ghosts(*cache->vals, mf_to_fill, 0, 3, cmf, ctime, time,
                                          geom[lev-1], geom[lev], refRatio(lev-1), mapper)) {
                    SynchronousFill sync;
                    const Vector<BCRec> bcs(3, domain_bcs_type[bccomp]);
                    amrex::FillPatchTwoLevels(*cache->vals, mf_to_fill.nGrowVect(), IntVect(0),
                                              time, cmf, ctime, fmf, ftime, 0, 0, 3,
                                              geom[lev-1], geom[lev], refRatio(lev-1), mapper, bcs, 0);
                }
                for (int n = 0; n < 3; ++n) {
                    cache->gen[n] = gen;
                    cache->time[n] = time;
                    cache->src[n] = crse_src;
                }
                hit = true;
                batched = cf_2d_fill_cache == 1;
            }
#endif
            if (batched) {
                copy_on_mask(mf_to_fill, *cache->vals, cache->pts, icomp);
            } else {
                fill_two_levels(mf_to_fill,time,cmf,ctime,fmf,ftime,icomp,ncomp,
                                geom[lev-1],geom[lev],refRatio(lev-1),mapper,
                                domain_bcs_type,bccomp,cacheable ? 0 : cf_2d_fill_cache);
            }

            if (cacheable && hit && !batched) {
                const Long ndiff = count_mask_diff(mf_to_fill, *cache->vals, *cache->mask, icomp);
                if (ndiff > 0) {
                    amrex::Abort("remora.cf_2d_fill_cache = 2: the cached coarse-fine fill differs "
                                 "from a fresh one in " + std::to_string(ndiff) + " cells (level "
                                 + std::to_string(lev) + ", slot " + std::to_string(cf_cache_slot)
                                 + ")");
                }
            } else if (cacheable && !batched) {
                copy_on_mask(*cache->vals, mf_to_fill, cache->pts, icomp);
                cache->gen[icomp]  = gen;
                cache->time[icomp] = time;
                cache->src[icomp]  = crse_src;
            }
        }
    } // lev > 0

    FillPatchBCs(lev, time, mf_to_fill, bccomp, bdy_var_type, icomp, ncomp, n_not_fill,
                 icomp_calc, dt_lev, mf_calc);
}

/**
 * Put the values a field had on a level's old grids back on its new ones, after a fill that
 * recomputed faces on the domain edge and ghost cells from the boundary conditions.
 *
 * The valid cells of the old grids go to every copy of them on the new grids, ghost cells
 * included, together with the ghost cells straight beyond the domain edge. With ghosts, the
 * old ghost cells that the new grids do not cover are kept as well, but only at the same
 * index: a coarse-fine ghost cell need not equal the cell it wraps to across a periodic edge
 * (ubar and vbar differ there by up to 3e-4), so taking either copy would make the answer
 * depend on the box layout.
 *
 * Old boxes that share a valid point, or a ghost point straight beyond the domain edge, must
 * hold the same value there, since the copies take either. Where the ghost cells of two boxes
 * overlap elsewhere they agree, except beyond a wall: there one box's ghost cells of ubar can
 * differ from the edge ghost cells of the box whose valid columns they lie in. The last copy
 * writes those points from the box that owns the column, so it does not matter which value the
 * first copy took.
 *
 * @param[in   ] lev     level being remade
 * @param[inout] dst     field on the new grids, already filled
 * @param[in   ] old     the same field on the old grids
 * @param[in   ] ghosts  whether to keep the other old ghost cells too
 */
void
REMORA::keep_old_values (int lev, MultiFab& dst, const MultiFab& old, bool ghosts) const
{
    BL_PROFILE("REMORA::keep_old_values()");
    const int ncomp = dst.nComp();
    const IntVect no_ghost(0);
    const IntVect ng = dst.nGrowVect();
    AMREX_ASSERT(old.nComp() == ncomp && old.nGrowVect() == ng);
    const Periodicity per = geom[lev].periodicity();

    // A copy of mf in which the ghost cells beyond the domain edge are valid
    auto with_edge_ghosts = [&] (const MultiFab& mf)
    {
        MultiFab ext(extended_boxarray(mf.boxArray(), geom[lev], ng), mf.DistributionMap(), ncomp, 0);
        for (MFIter mfi(ext); mfi.isValid(); ++mfi) {
            ext[mfi].copy<RunOn::Device>(mf[mfi], mfi.validbox());
        }
        return ext;
    };

    if (ghosts) {
        // All the old values, then the fill again wherever the new grids are valid
        const MultiFab fill = with_edge_ghosts(dst);
        dst.ParallelCopy(old, 0, 0, ncomp, ng, ng, Periodicity::NonPeriodic());
        dst.ParallelCopy(fill, 0, 0, ncomp, no_ghost, ng, per);
    }
    dst.ParallelCopy(with_edge_ghosts(old), 0, 0, ncomp, no_ghost, ng, per);
}

/**
 * Whether FillPatch may keep and replay the coarse-fine fill of mf in cf_2d_cache. Faces
 * qualify only when FillSet has rewritten the interface faces the fill reads first.
 *
 * @param[in] lev       fine level
 * @param[in] slot      cache slot, or -1 for none
 * @param[in] mf        the MultiFab filled
 * @param[in] ncomp     number of components filled
 * @param[in] fill_set  whether the fill starts with FillSet
 */
bool
REMORA::cf_2d_cacheable (int lev, int slot, const MultiFab& mf, int ncomp, bool fill_set) const
{
    const bool is_face = mf.ixType() != IndexType(IntVect(0,0,0));
    return slot >= 0 && cf_2d_fill_cache > 0
        && ncomp == 1 && int(cf_crse_gen.size()) >= lev
        && (!is_face || (fill_set && cf_width >= 0 && cf_set_width >= 0));
}

/**
 * The barotropic fills of a fine level in advance_2d -- ubar and vbar with FillSet, zeta
 * without, component knew at time -- done together when all three are cache hits. That is
 * what FillPatch does for each in turn, with the three fine-fine exchanges posted together
 * in one FillBoundary, as at level 0. The reordering changes no value: FillSet writes only
 * its own field (the interface faces, in every component), the replay only its field's knew
 * ghost cells, and an exchange only its own field; the boundary conditions of each field read
 * only that field, zeta's know component (Flather and Chapman), h and the masks, and still
 * run in the same order, each after its own field's FillSet, replay and exchange.
 *
 * before_exchange, if given, runs between the replay and the exchange. advance_2d uses it to
 * set the interface faces (set_2d_cf_bcs) so that this exchange carries them; see there for
 * when that is exact.
 *
 * With remora.cf_2d_fill_cache = 2 the fills are first made by fill_2d_from_parent, which
 * recomputes what it replays and checks it, and then, if given, before_exchange and an
 * exchange of ubar and vbar, in the order advance_2d uses without the replay. The fields are
 * then put back as they were and replayed here, and the run aborts unless the two results
 * agree bit for bit.
 *
 * @param[in] lev        fine level
 * @param[in] time       fill time
 * @param[in] knew       component to fill
 * @param[in] know       component the boundary conditions read
 * @param[in] dt2d       barotropic step the boundary conditions use
 * @param[in] ubar_know  component know of ubar, for the boundary conditions
 * @param[in] vbar_know  component know of vbar
 * @param[in] zeta_know  component know of zeta
 * @param[out] bands_filled  set true if the combined replay applies the interface flux
 * @param[in] before_exchange  work before the exchange, or empty. Receives true if all
 *                             ghost components have already been filled.
 * @return whether the fills were done; if false nothing was changed
 */
bool
REMORA::replay_cf_2d_fills (int lev, Real time, int knew, int know, Real dt2d,
                            const MultiFab& ubar_know, const MultiFab& vbar_know,
                            const MultiFab& zeta_know, bool& bands_filled,
                            const std::function<void(bool)>& before_exchange)
{
    amrex::ignore_unused(bands_filled);
    if (cf_2d_fill_cache == 0) { return false; }

    MultiFab* mfs[3]     = {vec_ubar[lev].get(), vec_vbar[lev].get(), vec_zeta[lev].get()};
    MultiFab* crse[3]    = {vec_ubar[lev-1].get(), vec_vbar[lev-1].get(), vec_zeta[lev-1].get()};
    const int bccomp[3]  = {ubar_bc(), vbar_bc(), zeta_bc()};
    const int bdy[3]     = {bdy_ubar(), bdy_vbar(), bdy_zeta()};
    const bool fset[3]   = {true, true, false};
    const MultiFab* mf_calc[3] = {&ubar_know, &vbar_know, &zeta_know};

    // The coarse data each fill would interpolate from (see FillPatch)
    const MultiFab* src[3] = {crse[0], crse[1],
                              zeta_fill_from_snapshots(lev) ? vec_zeta_crse_old[lev-1].get()
                                                            : crse[2]};

    CF2DCache* cache[3];
    for (int n = 0; n < 3; ++n) {
        if (!cf_2d_cacheable(lev, n, *mfs[n], 1, fset[n])) { return false; }
        Interpolater* mapper = (mfs[n]->ixType() == IndexType(IntVect(0,0,0)))
                             ? static_cast<Interpolater*>(&cell_cons_interp)
                             : static_cast<Interpolater*>(&face_cons_linear_interp);
        cf_2d_cache_entry(lev, n, *mfs[n], *crse[n], time, mapper, bccomp[n]);
        cache[n] = &cf_2d_cache[lev][n];
        if (cache[n]->gen[knew] != cf_crse_gen[lev-1] || cache[n]->time[knew] != time
            || cache[n]->src[knew] != src[n]) {
            return false;
        }
    }

    BL_PROFILE("REMORA::replay_cf_2d_fills()");
    const bool check = cf_2d_fill_cache == 2;
    std::array<std::unique_ptr<MultiFab>,3> fresh;
    if (check) {
        std::array<std::unique_ptr<MultiFab>,3> before;
        for (int n = 0; n < 3; ++n) {
            before[n] = std::make_unique<MultiFab>(mfs[n]->boxArray(), mfs[n]->DistributionMap(),
                                                   mfs[n]->nComp(), mfs[n]->nGrowVect());
            MultiFab::Copy(*before[n], *mfs[n], 0, 0, mfs[n]->nComp(), mfs[n]->nGrowVect());
        }
        fill_2d_from_parent(lev, time, knew, know, dt2d, ubar_know, vbar_know, zeta_know);
        if (before_exchange) {
            before_exchange(false);
            const Periodicity& per = geom[lev].periodicity();
            amrex::FillBoundary(Vector<MultiFab*>{mfs[0], mfs[1]}, Vector<int>{knew, knew},
                                Vector<int>{1, 1},
                                Vector<IntVect>{mfs[0]->nGrowVect(), mfs[1]->nGrowVect()},
                                Vector<Periodicity>{per, per});
        }
        for (int n = 0; n < 3; ++n) {
            fresh[n] = std::make_unique<MultiFab>(mfs[n]->boxArray(), mfs[n]->DistributionMap(),
                                                  mfs[n]->nComp(), mfs[n]->nGrowVect());
            MultiFab::Copy(*fresh[n], *mfs[n], 0, 0, mfs[n]->nComp(), mfs[n]->nGrowVect());
            MultiFab::Copy(*mfs[n], *before[n], 0, 0, mfs[n]->nComp(), mfs[n]->nGrowVect());
        }
    }

#ifdef AMREX_USE_GPU
    // A single interior box on one stream has no exchange or physical boundary
    // writes. This makes every exterior zeta point a ghost-band point.
    if (!check && before_exchange && cf_fill_all_kcomp && Gpu::inStreamOrderedRegion()
        && Gpu::inLaunchRegion() && mfs[2]->boxArray().size() == 1 && !geom[lev].isAnyPeriodic()
        && int(cf_band.size()) > lev && cf_band[lev][0].matches(*mfs[0])
        && cf_band[lev][1].matches(*mfs[1]) && cf_band[lev][2].matches(*mfs[2])
        && FPr_ubar[lev-1].CanReplaySet(*mfs[0], time)
        && FPr_vbar[lev-1].CanReplaySet(*mfs[1], time)) {
        const auto [up, u] = FPr_ubar[lev-1].KeptFaces();
        const auto [vp, v] = FPr_vbar[lev-1].KeptFaces();
        AMREX_ASSERT(u.nComp() == 3 && v.nComp() == 3);
        const bool combine = !cf_flux_trend && cf_print_iface < 0 && cf_set_2d_bcs == 1
            && cf_set_width >= 0 && cf_2d_fill_cache == 1
            && mfs[2]->nGrow(0) >= 1 && mfs[2]->nGrow(1) >= 1;
        for (MFIter mfi(*mfs[2]); mfi.isValid(); ++mfi) {
            const int b = mfi.index();
            ReplayBands replay;
            replay.knew = knew;
            int end = up.size(mfi);
            replay.lists[0] = {mfs[0]->array(b), u.const_array(b), {}, up.data(mfi), end};
            end += vp.size(mfi);
            replay.lists[1] = {mfs[1]->array(b), v.const_array(b), {}, vp.data(mfi), end};
            for (int n = 0; n < 3; ++n) {
                const auto& band = cf_band[lev][n];
                end += band.size(mfi);
                replay.lists[2+n] = {mfs[n]->array(b), cache[n]->vals->const_array(b),
                                     cache[n]->mask->const_array(b), band.data(mfi), end};
            }
            if (combine) {
                // With no flux trend cf_interface_flux reads the start value only.
                // Advance has already checked the time, generation and registration.
                const auto [fu, fv] = cf_interface_flux(lev, time, zero);
                ReplayWithTransport op{replay, vec_h[lev]->const_array(b),
                    {fu->const_array(b), fv->const_array(b)},
                    {vec_msku[lev]->const_array(b), vec_mskv[lev]->const_array(b)},
                    mfs[2]->box(b), know};
                ParallelFor<remora_boundary::strip_threads>(end, op);
            } else {
                ParallelFor<remora_boundary::strip_threads>(end, replay);
            }
        }
        if (combine) {
            bands_filled = true;
        } else {
            before_exchange(true);
        }
        return true;
    }
#endif
    if (cf_set_width >= 0) {
        FPr_ubar[lev-1].FillSetKept(*mfs[0], time, domain_bcs_type, check);
        FPr_vbar[lev-1].FillSetKept(*mfs[1], time, domain_bcs_type, check);
    }
    {
        BoxLocalLoops copy_local;
        const MultiFab* vals[3]   = {cache[0]->vals.get(), cache[1]->vals.get(), cache[2]->vals.get()};
        const MaskPoints* pts[3]  = {&cache[0]->pts, &cache[1]->pts, &cache[2]->pts};
        copy_on_mask3(mfs, vals, pts, knew);
    }
    if (before_exchange) { before_exchange(false); }
    const Periodicity& per = geom[lev].periodicity();
    // before_exchange is used only on a fine level clear of the physical boundary.
    // The earlier fills at this time already updated the boundary time series.
    if (Gpu::inStreamOrderedRegion() && before_exchange && !check &&
        mfs[2]->boxArray().size() == 1 && !per.isAnyPeriodic()) {
        return true;
    }
    exchange_then_sync(mfs[2]->boxArray().size(), per, [&] {
        amrex::FillBoundary(Vector<MultiFab*>{mfs[0], mfs[1], mfs[2]},
                            Vector<int>{knew, knew, knew}, Vector<int>{1, 1, 1},
                            Vector<IntVect>{mfs[0]->nGrowVect(), mfs[1]->nGrowVect(),
                                            mfs[2]->nGrowVect()},
                            Vector<Periodicity>{per, per, per});
    });
    {
        // Without boundary data from files, the conditions read and write only each box's own
        // data. zeta's periodic corners, which FillPatchBCs would fill last, are an exchange, so
        // they are filled after these loops.
        std::optional<BoxLocalLoops> bc_local;
        if (!solverChoice.boundary_from_netcdf) { bc_local.emplace(); }
        for (int n = 0; n < 3; ++n) {
            FillPatchBCs(lev, time, *mfs[n], bccomp[n], bdy[n], knew, 1, 0, know, dt2d,
                         *mf_calc[n], false);
        }
    }
    mfs[2]->EnforcePeriodicity(per);

    if (check) {
        for (int n = 0; n < 3; ++n) {
            const Long ndiff = count_bitwise_diff(*mfs[n], *fresh[n], mfs[n]->nComp(),
                                                  mfs[n]->nGrowVect());
            if (ndiff > 0) {
                amrex::Abort("remora.cf_2d_fill_cache = 2: the batched barotropic fill differs "
                             "from the separate fills in " + std::to_string(ndiff)
                             + " points (level " + std::to_string(lev) + ", slot "
                             + std::to_string(n) + ")");
            }
        }
    }
    return true;
}

/**
 * Fit cf_2d_cache[lev][slot] to mf's layout. When the layout changes, the cached values are
 * dropped and the mask is rebuilt: the ghost cells a two-level fill of mf writes, which is
 * the coarse-fine ghost region together with whatever the interpolater's patches overlap.
 * Rather than restate AMReX's region logic, run the same fill on a probe whose ghost cells
 * hold a sentinel no fill can produce (valid cells 0, parent 1) and mark what changed. The
 * record and replay copy only the cells so marked, from a list of them (CF2DCache::pts); the
 * mask itself stays for the checks of remora.cf_2d_fill_cache = 2.
 *
 * @param[in] lev     fine level
 * @param[in] slot    cache slot (0 ubar, 1 vbar, 2 zeta)
 * @param[in] mf      the MultiFab the fills write
 * @param[in] crse    the parent level's MultiFab of the same field, for its layout
 * @param[in] time    a fill time (only the layout matters)
 * @param[in] mapper  the interpolater the fills use
 * @param[in] bccomp  index into domain_bcs_type the fills use
 */
void
REMORA::cf_2d_cache_entry (int lev, int slot, const MultiFab& mf, const MultiFab& crse,
                           Real time, Interpolater* mapper, int bccomp)
{
    if (int(cf_2d_cache.size()) <= lev) { cf_2d_cache.resize(lev+1); }
    CF2DCache& c = cf_2d_cache[lev][slot];
    if (c.vals && c.vals->boxArray() == mf.boxArray()
               && c.vals->DistributionMap() == mf.DistributionMap()
               && c.vals->nComp() == mf.nComp() && c.vals->nGrowVect() == mf.nGrowVect()) {
        return;
    }

    c.vals = std::make_unique<MultiFab>(mf.boxArray(), mf.DistributionMap(), mf.nComp(),
                                        mf.nGrowVect());
    c.mask = std::make_unique<iMultiFab>(mf.boxArray(), mf.DistributionMap(), 1,
                                         mf.nGrowVect());
    c.time.assign(mf.nComp(), zero);
    c.gen.assign(mf.nComp(), -1);
    c.src.assign(mf.nComp(), nullptr);

    constexpr Real sentinel = Real(-1.0e30);
    MultiFab probe(mf.boxArray(), mf.DistributionMap(), 1, mf.nGrowVect());
    probe.setVal(sentinel);
    probe.setVal(zero, 0, 1, 0);
    MultiFab cprobe(crse.boxArray(), crse.DistributionMap(), 1, crse.nGrowVect());
    cprobe.setVal(one);

    Vector<MultiFab*> fmf = {&probe, &probe};
    Vector<Real> ftime    = {time, time};
    Vector<MultiFab*> cmf = {&cprobe, &cprobe};
    Vector<Real> ctime    = {time, time};
    amrex::FillPatchTwoLevels(probe, probe.nGrowVect(), IntVect(0,0,0),
                              time, cmf, ctime, fmf, ftime,
                              0, 0, 1, geom[lev-1], geom[lev],
                              refRatio(lev-1),
                              mapper, domain_bcs_type, bccomp);

    // Ghost cells another fine box covers are left out: the exchange that ends every fill
    // overwrites them with that box's current values, whatever the interpolation put there.
    iMultiFab covered(mf.boxArray(), mf.DistributionMap(), 1, mf.nGrowVect());
    covered.setVal(0);
    covered.setVal(1, 0, 1, 0);
    covered.FillBoundary(geom[lev].periodicity());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*c.mask, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto m = c.mask->array(mfi);
        auto cv = covered.const_array(mfi);
        auto pr = probe.const_array(mfi);
        ParallelFor(mfi.growntilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            m(i,j,k) = (cv(i,j,k) == 0 && pr(i,j,k) != sentinel) ? 1 : 0;
        });
    }
    c.pts.define(*c.mask, 1);
}

/**
 * The boundary-condition half of FillPatch, for a MultiFab whose fine-fine (and, above
 * level 0, coarse-fine) ghost cells are already filled: physical boundary conditions,
 * boundary data from NetCDF files, periodic corners, and free-slip at the top for the
 * face-centered velocities. Split out so that several fields can share one exchange and
 * then take their conditions in turn (advance_2d does this for ubar, vbar and zeta).
 *
 * @param[in   ] lev            level to fill on
 * @param[in   ] time           current time
 * @param[inout] mf_to_fill     MultiFab to fill
 * @param[in   ] bccomp         index into domain_bcs_type
 * @param[in   ] bdy_var_type   when filling from NetCDF, which boundary data
 * @param[in   ] icomp          first component to fill
 * @param[in   ] ncomp          number of components to fill
 * @param[in   ] n_not_fill     number of ghost cells not to fill
 * @param[in   ] icomp_calc     component to use in RHS boundary calculation
 * @param[in   ] dt_lev         time step at this level
 * @param[in   ] mf_calc        data to use in RHS boundary calculation
 * @param[in   ] enforce_periodicity  whether to fill the periodic corners of cell data here;
 *                                    without it the caller must, before they are read
 */
void
REMORA::FillPatchBCs (int lev, Real time, MultiFab& mf_to_fill,
                      const int  bccomp,
                      const int  bdy_var_type,
                      const int  icomp,
                      const int  ncomp,
                      const int  n_not_fill,
                      const int  icomp_calc,
                      const Real dt_lev,
                      const MultiFab& mf_calc,
                      const bool enforce_periodicity)
{
    BL_PROFILE("REMORA::FillPatchBCs()");
    Box mf_box(mf_to_fill.boxArray()[0]);

    MultiFab* mask;
    if (mf_box.ixType() == IndexType(IntVect(1,0,0))) {
        mask = vec_msku[lev].get();
    } else if (mf_box.ixType() == IndexType(IntVect(0,1,0))) {
        mask = vec_mskv[lev].get();
    } else {
        mask = vec_mskr[lev].get();
    }

    // ***************************************************************************
    // Physical bc's at domain boundary
    // ***************************************************************************

    // Enforce physical boundary conditions
    (*physbcs[lev])(mf_to_fill,*mask,icomp,ncomp,mf_to_fill.nGrowVect(),time,bccomp,n_not_fill,mf_calc,
            *vec_msku[lev].get(), *vec_mskv[lev].get());

#ifdef REMORA_USE_NETCDF
    // Fill the data which is stored in the boundary data read from netcdf files
    if ( (solverChoice.boundary_from_netcdf) && (bdy_var_type != BdyVars::null) )
    {
        fill_from_bdyfiles(lev, mf_to_fill,*mask,time,bccomp,bdy_var_type, icomp,icomp_calc,mf_calc,dt_lev);
    }
#else
    amrex::ignore_unused(bdy_var_type, icomp_calc, dt_lev);
#endif
    // Fill corners of the domain with periodic data
    if  ( enforce_periodicity && mf_box.ixType() == IndexType(IntVect(0,0,0)) ) {
        mf_to_fill.EnforcePeriodicity(geom[lev].periodicity());
    }

    // Also enforce free-slip at top boundary (on xvel or yvel). Without ghost cells in z
    // (ubar and vbar) there is nothing above the top to set, so skip the loop and the
    // device synchronization that comes with it.
    if ( ((mf_box.ixType() == IndexType(IntVect(1,0,0))) ||
          (mf_box.ixType() == IndexType(IntVect(0,1,0)))) && mf_to_fill.nGrowVect()[2] > 0 )
    {
        int khi = geom[lev].Domain().bigEnd(2);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(mf_to_fill); mfi.isValid(); ++mfi)
        {
            Box gbx  = mfi.growntilebox(); // Note this is face-centered since vel is
            gbx.setSmall(2,khi+1);
            if (gbx.ok()) {
                Array4<Real> vel_arr = mf_to_fill.array(mfi);
                ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    vel_arr(i,j,k) = vel_arr(i,j,khi);
                });
            }
        }
    }
}

/**
 * Fill valid and ghost data in the MultiFab "mf"
 * This version fills the MultiFab mf_to_fill in valid regions with
 * the "state data" at the given time;
 * values in mf when it is passed in are *not* used.
 * Unlike FillPatch, FillPatchNoBC does not apply boundary conditions
 *
 * @param[in   ] lev            level to FillPatch on
 * @param[in   ] time           current time
 * @param[inout] mf_to_fill     MultiFab to fill
 * @param[in   ] mfs            vector over levels of multifabs associated with mf_to_fill
 * @param[in   ] bdy_var_type   when filling from NetCDF, which boundary data
 * @param[in   ] icomp          component to fill
 * @param[in   ] fill_all       whether to fill all components
 * @param[in   ] fill_set       whether to use FillPatchers
 */
void
REMORA::FillPatchNoBC (int lev, Real time, MultiFab& mf_to_fill, Vector<MultiFab*> const& mfs,
#ifdef REMORA_USE_NETCDF
                  const int /*bdy_var_type*/,
#else
                  const int /*bdy_var_type*/,
#endif
                  const int  icomp,
                  const bool fill_all,
                  const bool fill_set,
                  Vector<MultiFab*> const& mfs_crse_old,
                  Vector<MultiFab*> const& mfs_crse_new)
{
    // HACK: Note that this is hacky; should be able to have a single call to FillPatch with a
    // flag for bcs, but for some reason it was acting weird, so we're splitting this out into
    // two functions with repeated code for the time being
    BL_PROFILE_VAR("REMORA::FillPatchNoBC()",REMORA_FillPatch);
    int bccomp;
    amrex::Interpolater* mapper = nullptr;

    Box mf_box(mf_to_fill.boxArray()[0]);
    bool is_2d = mf_box.length(2) == 1;

    //
    // ***************************************************************************
    // The first thing we do is interpolate the momenta on the "valid" faces of
    // the fine grids (where the interface is coarse/fine not fine/fine) -- this
    // will not be over-written below because the FillPatch operators see these as
    // valid faces.
    // ***************************************************************************
    if (lev>0 && fill_set) {
        if (cf_set_width > 0 &&
            mf_box.ixType() == IndexType(IntVect(0,0,0))) {
            FPr_c[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
        } else if (cf_set_width >= 0) {
            if (!is_2d) {
                if (mf_box.ixType() == IndexType(IntVect(1,0,0))) {
                    FPr_u[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                } else if (mf_box.ixType() == IndexType(IntVect(0,1,0))) {
                    FPr_v[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                } else if (mf_box.ixType() == IndexType(IntVect(0,0,1))) {
                    FPr_w[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                }
            } else {
                if (mf_box.ixType() == IndexType(IntVect(1,0,0))) {
                    FPr_ubar[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                } else if (mf_box.ixType() == IndexType(IntVect(0,1,0))) {
                    FPr_vbar[lev-1].FillSet(mf_to_fill, time, null_bc, domain_bcs_type);
                }
            }
        }
    }

    int ncomp;
    if (fill_all) {
        ncomp = mf_to_fill.nComp();
    } else {
        ncomp = 1;
    }

    if (mf_box.ixType() == IndexType(IntVect(0,0,0)))
    {
        bccomp = 0;
        mapper = &cell_cons_interp;
    }
    else if (mf_box.ixType() == IndexType(IntVect(1,0,0)))
    {
        bccomp = xvel_bc();
        mapper = &face_cons_linear_interp;
    }
    else if (mf_box.ixType() == IndexType(IntVect(0,1,0)))
    {
        bccomp = yvel_bc();
        mapper = &face_cons_linear_interp;
    }
    else {
        bccomp = zvel_bc();
        mapper = &face_cons_linear_interp;
    }

    if (lev == 0)
    {
        Vector<MultiFab*> fmf = {mfs[lev], mfs[lev]};
        Vector<Real> ftime    = {t_old[lev], t_new[lev]};
        amrex::FillPatchSingleLevel(mf_to_fill, time, fmf, ftime, icomp, icomp, ncomp,
                                    geom[lev], null_bc, bccomp);
    }
    else
    {
        Vector<MultiFab*> fmf = {mfs[lev], mfs[lev]};
        Vector<Real> ftime    = {t_old[lev], t_new[lev]};
        // A subcycled fine level asks for times inside the parent's step, so the coarse
        // contribution has to be interpolated. Passing one MultiFab twice makes
        // FillPatchTwoLevels return it whatever the time, which is right only when the
        // parent is already at that time.
        MultiFab crse_scratch, crse_old_scratch, crse_new_scratch;
        Vector<MultiFab*> cmf;
        Vector<Real> ctime;
        if (int(mfs_crse_old.size()) >= lev && int(mfs_crse_new.size()) >= lev) {
            cmf   = {&coarse_for_interp(lev-1, *mfs_crse_old[lev-1], crse_old_scratch, true),
                     &coarse_for_interp(lev-1, *mfs_crse_new[lev-1], crse_new_scratch, true)};
            ctime = {t_old[lev-1], t_new[lev-1]};
            exchange_coarse(lev-1, *mfs[lev-1], true);
        } else {
            MultiFab& crse = coarse_for_interp(lev-1, *mfs[lev-1], crse_scratch, true);
            cmf   = {&crse, &crse};
            ctime = {time, time};
        }

        fill_two_levels(mf_to_fill,time,cmf,ctime,fmf,ftime,icomp,ncomp,
                        geom[lev-1],geom[lev],refRatio(lev-1),mapper,
                        domain_bcs_type,bccomp,cf_2d_fill_cache);
    } // lev > 0
}


// utility to copy in data from old/new data into a struct that holds data for FillPatching
TimeInterpolatedData
REMORA::GetDataAtTime (int /*lev*/, Real /*time*/)
{
    BL_PROFILE_VAR("GetDataAtTime()",GetDataAtTime);
    TimeInterpolatedData data;

// HACK HACK HACK
#if 0
    const Real teps = (t_new[lev] - t_old[lev]) * 1.e-3_rt;

    if (time > t_new[lev] - teps && time < t_new[lev] + teps)
    {
        for (int i = 0; i < Vars::NumTypes; ++i) {
            data.add_var(&vars_new[lev][i], data.non_owning);
        }
        data.set_time(t_new[lev]);
    }
    else if (time > t_old[lev] - teps && time < t_old[lev] + teps)
    {
        for (int i = 0; i < Vars::NumTypes; ++i) {
            data.add_var(&vars_old[lev][i], data.non_owning);
        }
        data.set_time(t_old[lev]);
    }
    else if (time > t_old[lev] && time < t_new[lev])
    {
        // do first order interpolation in time between [t_old[lev], t_new[lev]]
        // time interpolation includes the ghost cells
        for (int i = 0; i < Vars::NumTypes; ++i) {
            MultiFab* mf_tmp = new MultiFab(vars_new[lev][i].boxArray(),
                                            vars_new[lev][i].DistributionMap(),
                                            vars_new[lev][i].nComp(), vars_new[lev][i].nGrowVect());
            mf_tmp->setVal(0.0_rt);

            const Real dt_fraction = (time - t_old[lev]) / (t_new[lev] - t_old[lev]);
            MultiFab::Saxpy(*mf_tmp, 1.0_rt - dt_fraction, vars_old[lev][i], 0, 0, mf_tmp->nComp(), mf_tmp->nGrowVect());
            MultiFab::Saxpy(*mf_tmp,          dt_fraction, vars_new[lev][i], 0, 0, mf_tmp->nComp(), mf_tmp->nGrowVect());

            data.add_var(mf_tmp, data.owning);
        }
        data.set_time(time);
    }
    else
    {
        amrex::Error("Requested data at a time outside the interval [t_old, t_new]");
    }

    // We need to make sure to fill these before we compute the viscosity
    for (int i = 0; i < Vars::NumTypes; ++i) {
        data.get_var(Vars::xvel).FillBoundary(geom[lev].periodicity());
        data.get_var(Vars::yvel).FillBoundary(geom[lev].periodicity());
        data.get_var(Vars::zvel).FillBoundary(geom[lev].periodicity());
        data.get_var(Vars::cons).FillBoundary(geom[lev].periodicity());
    }
#endif
    return data;
}


/**
 * Like FillCoarsePatch but uses piecewise constant interpolater
 *
 * @param[in   ] lev            level to FillPatch on
 * @param[in   ] time           current time
 * @param[inout] mf_to_fill     MultiFab to fill
 * @param[inout] mf_crse        MultiFab of coarse data
 * @param[in   ] bccomp         index into domain_bcs_type
 * @param[in   ] bdy_var_type   when filling from NetCDF, which boundary data
 * @param[in   ] icomp          component to fill
 * @param[in   ] fill_all       whether to fill all components
 * @param[in   ] icomp_calc     component to use in RHS boundary calculation
 * @param[in   ] dt_lev         time step at this level
 * @param[in   ] mf_calc        data to use in RHS boundary calculation
 */
void
REMORA::FillCoarsePatchPC (int lev, Real time, MultiFab* mf_to_fill,
                           MultiFab* mf_crse,
                           const int bccomp,
                           const int bdy_var_type,
                           const int  icomp,
                           const bool fill_all,
                           const int  n_not_fill,
                           const int  icomp_calc,
                           const Real dt_lev,
                           const MultiFab& mf_calc) {
    amrex::Interpolater* mapper = &pc_interp;
    FillCoarsePatchMap(lev, time, mf_to_fill, mf_crse, bccomp, bdy_var_type,icomp,
                    fill_all, n_not_fill, icomp_calc, dt_lev, mf_calc, mapper);
}

/**
 * Fill an entire multifab by interpolating from the coarser level --
 * this is used only when a new level of refinement is being created
 * during a run (i.e not at initialization)
 * This will never be used with static refinement.
 *
 * @param[in   ] lev            level to FillPatch on
 * @param[in   ] time           current time
 * @param[inout] mf_to_fill     MultiFab to fill
 * @param[inout] mf_crse        MultiFab of coarse data
 * @param[in   ] bccomp         index into domain_bcs_type
 * @param[in   ] bdy_var_type   when filling from NetCDF, which boundary data
 * @param[in   ] icomp          component to fill
 * @param[in   ] fill_all       whether to fill all components
 * @param[in   ] icomp_calc     component to use in RHS boundary calculation
 * @param[in   ] dt_lev         time step at this level
 * @param[in   ] mf_calc        data to use in RHS boundary calculation
 */
void
REMORA::FillCoarsePatch (int lev, Real time, MultiFab* mf_to_fill,
                         MultiFab* mf_crse,
                         const int bccomp,
                         const int bdy_var_type,
                         const int  icomp,
                         const bool fill_all,
                         const int  n_not_fill,
                         const int  icomp_calc,
                         const Real dt_lev,
                         const MultiFab& mf_calc) {
    amrex::Interpolater* mapper = nullptr;
    FillCoarsePatchMap(lev, time, mf_to_fill, mf_crse, bccomp, bdy_var_type,icomp,
                    fill_all, n_not_fill, icomp_calc, dt_lev, mf_calc, mapper);
}

/**
 * Fill an entire multifab by interpolating from the coarser level --
 * this is used only when a new level of refinement is being created
 * during a run (i.e not at initialization)
 * This will never be used with static refinement.
 *
 * @param[in   ] lev            level to FillPatch on
 * @param[in   ] time           current time
 * @param[inout] mf_to_fill     MultiFab to fill
 * @param[inout] mf_crse        MultiFab of coarse data
 * @param[in   ] bccomp         index into domain_bcs_type
 * @param[in   ] bdy_var_type   when filling from NetCDF, which boundary data
 * @param[in   ] icomp          component to fill
 * @param[in   ] fill_all       whether to fill all components
 * @param[in   ] icomp_calc     component to use in RHS boundary calculation
 * @param[in   ] dt_lev         time step at this level
 * @param[in   ] mf_calc        data to use in RHS boundary calculation
 */
void
REMORA::FillCoarsePatchMap (int lev, Real time, MultiFab* mf_to_fill, MultiFab* mf_crse,
                         const int bccomp,
#ifdef REMORA_USE_NETCDF
                         const int bdy_var_type,
#else
                         const int /*bdy_var_type*/,
#endif
                         const int  icomp,
                         const bool fill_all,
                         const int  n_not_fill,
                         const int  icomp_calc,
                         const Real dt_lev,
                         const MultiFab& mf_calc,
                               amrex::Interpolater* mapper)
{
    BL_PROFILE_VAR("REMORA::FillCoarsePatchMap()",FillCoarsePatch);
    AMREX_ASSERT(lev > 0);

    MultiFab* mask = nullptr;

    int ncomp;
    if (fill_all) {
        ncomp = mf_to_fill->nComp();
    } else {
        ncomp = 1;
    }

    Box box_mf(mf_to_fill->boxArray()[0]);

    if (box_mf.ixType() == IndexType(IntVect(0,0,0)))
    {
        mask = vec_mskr[lev].get();
    }
    else if (box_mf.ixType() == IndexType(IntVect(1,0,0)))
    {
        mask = vec_msku[lev].get();
    }
    else if (box_mf.ixType() == IndexType(IntVect(0,1,0)))
    {
        mask = vec_mskv[lev].get();
    }
    else if (box_mf.ixType() == IndexType(IntVect(0,0,1)))
    {
        mask = vec_mskr[lev].get();
    } else {
          amrex::Abort("Dont recognize this box type in REMORA_FillPatch");
    }

    if (mapper == nullptr) {
        if (box_mf.ixType() == IndexType(IntVect(0,0,0)))
        {
            mapper = &cell_cons_interp;
        }
        else if (box_mf.ixType() == IndexType(IntVect(1,0,0)))
        {
            mapper = &face_cons_linear_interp;
        }
        else if (box_mf.ixType() == IndexType(IntVect(0,1,0)))
        {
            mapper = &face_cons_linear_interp;
        }
        else if (box_mf.ixType() == IndexType(IntVect(0,0,1)))
        {
            mapper = &face_cons_linear_interp;
        } else {
              amrex::Abort("Dont recognize this box type in REMORA_FillPatch");
        }
    }

    // InterpFromCoarseLevel copies the coarse ghost cells with periodicity. When the levels
    // are first made the parent has had no FillPatch yet, so its ghosts beyond a wall and
    // beyond a periodic edge still hold initial values rather than their periodic images.
    // Where the new patch touches the seam the two then compete for one cell of the copy,
    // and on a GPU the winner varies from run to run (Channel_Test_ML_seam, issue #768).
    MultiFab crse_scratch;
    const MultiFab& crse_src = coarse_for_interp(lev-1, *mf_crse, crse_scratch);
    amrex::InterpFromCoarseLevel(*mf_to_fill, mf_to_fill->nGrowVect(), IntVect(0,0,0),
            crse_src, icomp, icomp, ncomp, geom[lev-1], geom[lev],
                                 refRatio(lev-1),
                                 mapper, domain_bcs_type, bccomp);

    // ***************************************************************************
    // Physical bc's at domain boundary
    // ***************************************************************************

    // The radiation conditions compare the field with its previous state (mf_calc),
    // which a level being created does not have. Give them the interpolated field
    // itself: the ghost cells then keep the coarse values and the nudging term,
    // with no time step, is zero. Only the radiation conditions read it, so the
    // copy is made only when one of them is set on this field, and only of the
    // components being filled. It cannot be an alias of the field: the radiation
    // kernels read the along-boundary neighbours of the column they write, so on a
    // GPU a thread could read a cell another thread has already overwritten.
    MultiFab calc_copy;
    const MultiFab* calc = &mf_calc;
    int icomp_calc_used = icomp_calc;
    if (!mf_calc.isDefined()) {
        bool radiation = false;
        for (int n = 0; n < ncomp; ++n) {
            const BCRec& bcr = domain_bcs_type[bccomp+n];
            for (int dir = 0; dir < 2; ++dir) {
                for (int bc : {bcr.lo(dir), bcr.hi(dir)}) {
                    radiation = radiation || bc == REMORABCType::orlanski_rad
                                          || bc == REMORABCType::orlanski_rad_nudge;
                }
            }
        }
        if (radiation) {
            calc_copy.define(mf_to_fill->boxArray(), mf_to_fill->DistributionMap(),
                             ncomp, mf_to_fill->nGrowVect());
            MultiFab::Copy(calc_copy, *mf_to_fill, icomp, 0, ncomp,
                           mf_to_fill->nGrowVect());
            calc = &calc_copy;
            icomp_calc_used = 0;
        }
    }

    // Enforce physical boundary conditions
    (*physbcs[lev])(*mf_to_fill,*mask,icomp,ncomp,mf_to_fill->nGrowVect(),
            time,bccomp,n_not_fill,*calc,
            *vec_msku[lev].get(), *vec_mskv[lev].get());

#ifdef REMORA_USE_NETCDF
    // Fill the data which is stored in the boundary data read from netcdf files
    if ( (solverChoice.boundary_from_netcdf) && (bdy_var_type != BdyVars::null) )
    {
        fill_from_bdyfiles(lev, *mf_to_fill,*mask,time,bccomp,bdy_var_type, icomp,icomp_calc_used,*calc,dt_lev);
    }
#else
    amrex::ignore_unused(icomp_calc_used, dt_lev);
#endif
    // Fill corners of the domain with periodic data
    if  ( box_mf.ixType() == IndexType(IntVect(0,0,0)) ) {
        mf_to_fill->EnforcePeriodicity(geom[lev].periodicity());
    } else {
        // The face-centred analogue. InterpFromCoarseLevel fills a periodic ghost from the
        // coarse level, which for a face tangential to the periodic direction does not
        // reproduce the fine value it wraps to: on a new level of Channel_Test, vbar's x
        // ghosts at the seam differed from their images by 2e-4 to 6e-4 where zeta's,
        // corrected above, were exact. The first barotropic substep then sees different vbar
        // at the two copies of the periodic u-face, and that one-shot asymmetry amplifies into
        // a blow-up. Copying the ghosts from this level's own valid data, as every later
        // FillPatch does, removes it.
        mf_to_fill->FillBoundary(geom[lev].periodicity());
    }

    // Enforce free-slip at top boundary (on xvel or yvel)
    if ( (box_mf.ixType() == IndexType(IntVect(1,0,0))) ||
         (box_mf.ixType() == IndexType(IntVect(0,1,0))) )
    {
        int khi = geom[lev].Domain().bigEnd(2);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*mf_to_fill); mfi.isValid(); ++mfi)
        {
            Box gbx  = mfi.growntilebox(); // Note this is face-centered since vel is
            gbx.setSmall(2,khi+1);
            if (gbx.ok()) {
                Array4<Real> vel_arr = mf_to_fill->array(mfi);
                ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    vel_arr(i,j,k) = vel_arr(i,j,khi);
                });
            }
        }
    }

}

namespace {
/**
 * Sign for reflecting one cell-centered velocity component into a ghost cell.
 * The normal velocity vanishes at a wall or symmetry plane; only a no-slip wall
 * zeroes the tangential ones too. Anything else copies the adjacent valid cell.
 *
 * @param[in   ] bc        physical BC type for that component on that face
 * @param[in   ] is_normal whether the component is normal to the face
 */
Real
cc_vel_bdy_mult (REMORA_BC bc, bool is_normal)
{
    if (is_normal) {
        return ( (bc == REMORA_BC::slip_wall   ) ||
                 (bc == REMORA_BC::no_slip_wall) ||
                 (bc == REMORA_BC::symmetry    ) ) ? -one : one;
    }
    return (bc == REMORA_BC::no_slip_wall) ? -one : one;
}
} // namespace

/**
 * Fill boundary ghost cells for cell-centered velocities. Each component takes
 * the sign implied by its own BC, which with remora.boundary_per_variable can
 * differ between u, v and w on one face.
 *
 * @param[in   ] lev        level to fill at
 * @param[inout] mf_cc_vel  MultiFab of cell-centered velocities
 */
void
REMORA::FillBdyCCVels (int lev, MultiFab& mf_cc_vel)
{
    BL_PROFILE("REMORA::FillBdyCCVels()");
    // Impose bc's at domain boundaries
    Box domain(Geom(lev).Domain());

    int ihi = domain.bigEnd(0);
    int jhi = domain.bigEnd(1);
    int khi = domain.bigEnd(2);

    // Impose periodicity first
    mf_cc_vel.FillBoundary(geom[lev].periodicity());

    // Sign multipliers per face, per velocity component
    GpuArray<GpuArray<Real,AMREX_SPACEDIM>,AMREX_SPACEDIM*2> mult;
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            mult[ori][n] = cc_vel_bdy_mult(phys_bc_type[xvel_bc()+n][ori],
                                           n == ori.coordDir());
        }
    }

    // Callers pass different ghost widths (the plotfile ones carry none in z)
    const IntVect ng = mf_cc_vel.nGrowVect();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(mf_cc_vel, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        // Note that we don't fill corners here -- only the cells that share a face
        //      with interior cells -- this is all that is needed to calculate vorticity
        const Box& bx = mfi.tilebox();
        const Array4<Real>& vel_arr = mf_cc_vel.array(mfi);

        if (!Geom(lev).isPeriodic(0) && ng[0] > 0) {
            // Low-x side
            if (bx.smallEnd(0) <= domain.smallEnd(0)) {
                auto const m = mult[Orientation(Direction::x,Orientation::low)];
                ParallelFor(makeSlab(bx,0,0), [=] AMREX_GPU_DEVICE(int , int j, int k) noexcept
                {
                    vel_arr(-1,j,k,0) = m[0]*vel_arr(0,j,k,0); // u
                    vel_arr(-1,j,k,1) = m[1]*vel_arr(0,j,k,1); // v
                    vel_arr(-1,j,k,2) = m[2]*vel_arr(0,j,k,2); // w
                });
            }

            // High-x side
            if (bx.bigEnd(0) >= domain.bigEnd(0)) {
                auto const m = mult[Orientation(Direction::x,Orientation::high)];
                ParallelFor(makeSlab(bx,0,0), [=] AMREX_GPU_DEVICE(int , int j, int k) noexcept
                {
                    vel_arr(ihi+1,j,k,0) = m[0]*vel_arr(ihi,j,k,0); // u
                    vel_arr(ihi+1,j,k,1) = m[1]*vel_arr(ihi,j,k,1); // v
                    vel_arr(ihi+1,j,k,2) = m[2]*vel_arr(ihi,j,k,2); // w
                });
            }
        } // !periodic

        if (!Geom(lev).isPeriodic(1) && ng[1] > 0) {
            // Low-y side
            if (bx.smallEnd(1) <= domain.smallEnd(1)) {
                auto const m = mult[Orientation(Direction::y,Orientation::low)];
                ParallelFor(makeSlab(bx,1,0), [=] AMREX_GPU_DEVICE(int i, int  , int k) noexcept
                {
                    vel_arr(i,-1,k,0) = m[0]*vel_arr(i,0,k,0); // u
                    vel_arr(i,-1,k,1) = m[1]*vel_arr(i,0,k,1); // v
                    vel_arr(i,-1,k,2) = m[2]*vel_arr(i,0,k,2); // w
                });
            }

            // High-y side
            if (bx.bigEnd(1) >= domain.bigEnd(1)) {
                auto const m = mult[Orientation(Direction::y,Orientation::high)];
                ParallelFor(makeSlab(bx,1,0), [=] AMREX_GPU_DEVICE(int i, int , int k) noexcept
                {
                    vel_arr(i,jhi+1,k,0) = m[0]*vel_arr(i,jhi,k,0); // u
                    vel_arr(i,jhi+1,k,1) = m[1]*vel_arr(i,jhi,k,1); // v
                    vel_arr(i,jhi+1,k,2) = m[2]*vel_arr(i,jhi,k,2); // w
                });
            }
        } // !periodic

        if (!Geom(lev).isPeriodic(2) && ng[2] > 0) {
            // Low-z side
            if (bx.smallEnd(2) <= domain.smallEnd(2)) {
                auto const m = mult[Orientation(Direction::z,Orientation::low)];
                ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    vel_arr(i,j,-1,0) = m[0]*vel_arr(i,j,0,0); // u
                    vel_arr(i,j,-1,1) = m[1]*vel_arr(i,j,0,1); // v
                    vel_arr(i,j,-1,2) = m[2]*vel_arr(i,j,0,2); // w
                });
            }

            // High-z side
            if (bx.bigEnd(2) >= domain.bigEnd(2)) {
                auto const m = mult[Orientation(Direction::z,Orientation::high)];
                ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    vel_arr(i,j,khi+1,0) = m[0]*vel_arr(i,j,khi,0); // u
                    vel_arr(i,j,khi+1,1) = m[1]*vel_arr(i,j,khi,1); // v
                    vel_arr(i,j,khi+1,2) = m[2]*vel_arr(i,j,khi,2); // w
                });
            }
        } // !periodic
    } // MFIter
}
