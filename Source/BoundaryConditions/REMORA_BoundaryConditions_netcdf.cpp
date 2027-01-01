#include "REMORA.H"
#include "REMORA_BoundaryInterpMath.H"

#include <REMORA_BoundaryCorners.H>

using namespace amrex;

#ifdef REMORA_USE_NETCDF
namespace {

// With file data on only one axis, the physical boundary fill has already
// completed the transverse strip. At an end point the same thread can supply
// the value from the new edge and read the other operand one point inwards.
// Restrict this path to a full single-patch ring with one point per corner.
struct EdgeEnds
{
    int first, last;

    template <int Dir, int Inward>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void finish (Array4<Real> const& a, int n, int i, int j, int k) const noexcept
    {
        const int p = Dir == 0 ? j : i;
        if (p != first && p != last) { return; }
        const int shift = p == first ? -1 : 1;
        if constexpr (Dir == 0) {
            a(i,j+shift,k,n) = Real(0.5) * (a(i,j,k,n) + a(i+Inward,j+shift,k,n));
        } else {
            a(i+shift,j,k,n) = Real(0.5) * (a(i+shift,j+Inward,k,n) + a(i,j,k,n));
        }
    }
};

// Evaluate the same boundary stencil for either orientation. Supply the
// two water columns in increasing coordinate order, even on the high side.
template <int Inward>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real flather_value (Real velocity, Real level, Real gravity, Real ha, Real za,
                    Real hb, Real zb, Real mask) noexcept
{
    const Real inverse = one / (Real(0.5) * (ha + za + hb + zb));
    const Real speed = std::sqrt(gravity * inverse);
    const Real delta = Real(0.5) * (za + zb) - level;
    if constexpr (Inward == 1) { return (velocity - speed * delta) * mask; }
    else { return (velocity + speed * delta) * mask; }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real chapman_value (Real previous, Real interior, Real dt, Real gravity, Real ma, Real mb,
                    Real ha, Real za, Real hb, Real zb, Real mask) noexcept
{
    const Real metric = dt * Real(0.5) * (ma + mb);
    const Real speed = std::sqrt(gravity * Real(0.5) * (ha + za + hb + zb));
    const Real c = metric * speed;
    const Real inverse = one / (one + c);
    return inverse * (previous + c * interior) * mask;
}

#ifdef AMREX_USE_CUDA
// One thread per field and transverse index. All three fields read the
// previous zeta, and only Chapman reads its own newly advanced interior.
// The completed wall strips supply the other operand at each corner.
struct OpenBoundary
{
    struct Field {
        Array4<Real> a;
        Array4<Real const> mask;
    };
    Field normal, tangent, surface;
    Array4<Real const> depth, metric;
    Array4<Real const> low_velocity, high_velocity, low_level, high_level;
    int previous, next;
    Real dt, gravity;

    template <int Dir, int Inward, bool Normal, bool Tangent>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void fill (int face, int t, EdgeEnds ends) const noexcept
    {
        if constexpr (Tangent) { ++ends.first; }
        if (t < ends.first || t > ends.last) { return; }
        constexpr int di = Dir == 0 ? Inward : 0;
        constexpr int dj = Dir == 1 ? Inward : 0;
        // The low normal face is nodal. At the high end all three
        // boundary indices coincide.
        const int p = face - int(!Normal && Inward == 1);
        const int i = Dir == 0 ? p : t;
        const int j = Dir == 0 ? t : p;
        auto const& f = Normal ? normal : (Tangent ? tangent : surface);
        const auto& a = f.a;
        const auto& z = surface.a;
        const Real mask = f.mask(i,j,0);
        if constexpr (Normal) {
            const int ia = i - int(Dir == 0), ja = j - int(Dir == 1);
            const auto& velocity = Inward == 1 ? low_velocity : high_velocity;
            const auto& level = Inward == 1 ? low_level : high_level;
            const int iz = Inward == 1 ? ia : i, jz = Inward == 1 ? ja : j;
            a(i,j,0,next) = flather_value<Inward>(velocity(i,j,0), level(iz,jz,0), gravity,
                depth(ia,ja,0), z(ia,ja,0,previous), depth(i,j,0), z(i,j,0,previous), mask);
        } else {
            const int ib = i + di, jb = j + dj;
            const int ia = ib - int(Tangent && Dir == 1), ja = jb - int(Tangent && Dir == 0);
            a(i,j,0,next) = chapman_value(a(i,j,0,previous), a(ib,jb,0,next), dt, gravity,
                metric(ia,ja,0), metric(ib,jb,0), depth(ia,ja,0), z(ia,ja,0,previous),
                depth(ib,jb,0), z(ib,jb,0,previous), mask);
        }
        ends.finish<Dir,Inward>(a, next, i,j,0);
        for (int x = i-di, y = j-dj; a.contains(x,y,0); x -= di, y -= dj) {
            a(x,y,0,next) = a(i,j,0,next);
        }
    }

    template <int Dir, int Inward>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void apply (int face, int p, int stride, EdgeEnds ends) const noexcept
    {
        if (p < stride) {
            fill<Dir,Inward,true,false>(face, ends.first+p, ends);
        } else if (p < 2*stride) {
            fill<Dir,Inward,false,true>(face, ends.first+p-stride, ends);
        } else {
            fill<Dir,Inward,false,false>(face, ends.first+p-2*stride, ends);
        }
    }

    remora_boundary::BarotropicWall x, y;

    // Field 0 is normal to the open edge, 1 tangential, 2 surface.
    // Away from the open edges the same lane handles all three (3).
    template <int Dir>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void wall (int p, int t, Dim3 lo, Dim3 hi, int field) const noexcept
    {
        const int i = Dir == 0 ? p : t, j = Dir == 0 ? t : p;
        if (field == Dir || field == 3) { x.fill<true>(i,j,lo,hi,Dir==1); }
        if (field == 1-Dir || field == 3) { y.fill<false>(i,j,lo,hi,Dir==1); }
        if (field >= 2) {
            const int ix = amrex::min(hi.x,amrex::max(lo.x,i));
            const int jy = amrex::min(hi.y,amrex::max(lo.y,j));
            if (Dir == 0 ? j != jy : i != ix) {
                remora_boundary::wall_surface(surface.a,surface.mask,i,j,ix,jy,next);
            }
        }
    }

    // One 32-thread block owns all intersections of one open strip
    // with a wall at its end, or both walls for a short strip. The reads
    // and writes never depend on another block. Pad to whole warps.
    // Each end covers three ghost columns and two interior columns
    // (one for the low nodal face). The wall spans three ghosts and
    // one end face. The central strips exclude these two columns.
    template <int Dir>
    void perimeter (Box const& domain) const
    {
        const int low = domain.smallEnd(Dir), high = domain.bigEnd(Dir)+1;
        const EdgeEnds ends{domain.smallEnd(1-Dir), domain.bigEnd(1-Dir)};
        const int stride = 32*((domain.length(1-Dir)+31)/32);
        const auto lo = lbound(domain), hi = ubound(domain);
        const int middle = high-low-4;
        const int total = 6*stride + 8*middle;
        const auto edge = *this;
        ParallelFor<32>(total, [=] AMREX_GPU_DEVICE (int q)
        {
            if (q >= 6*stride) {
                const int r = (q-6*stride)/middle;
                const int p = low+2+(q-6*stride)%middle;
                const int t = r < 4 ? ends.first+r-3 : ends.last+r-4;
                edge.wall<Dir>(p,t,lo,hi,3);
                return;
            }
            const bool lower = q < 3*stride;
            const int slot = lower ? q : q-3*stride;
            const int field = slot/stride;
            const int lane = slot%32;
            const int group = slot%stride-lane;
            const int p = (lower ? low-3 : high-2) + lane%5;
            if (group == 0 || group == stride-32) {
                if (lane < 20) {
                    if (group == 0) {
                        edge.wall<Dir>(p,ends.first-3+lane/5,lo,hi,field);
                    }
                    if (group == stride-32) {
                        edge.wall<Dir>(p,ends.last+lane/5,lo,hi,field);
                    }
                }
#ifdef __CUDA_ARCH__
                // The old open velocities supply the deeper corners.
                // Complete those reads and store the adjacent wall
                // values before fill() overwrites the open strip.
                __syncwarp();
#endif
            }
            if (lower) { edge.apply<Dir,1>(low,slot,stride,ends); }
            else { edge.apply<Dir,-1>(high,slot,stride,ends); }
        });
    }

    template <int Dir>
    void launch (Box const& domain) const
    {
        const int low = domain.smallEnd(Dir), high = domain.bigEnd(Dir)+1;
        const EdgeEnds ends{domain.smallEnd(1-Dir), domain.bigEnd(1-Dir)};
        const int stride = 32*((domain.length(1-Dir)+31)/32);
        const auto edge = *this;
        ParallelFor<32>(6*stride, [=] AMREX_GPU_DEVICE (int p)
        {
            if (p < 3*stride) { edge.apply<Dir,1>(low, p, stride, ends); }
            else { edge.apply<Dir,-1>(high, p-3*stride, stride, ends); }
        });
    }
};
#endif

// Opposite strips of a sufficiently wide domain have independent stencils.
// Keep x before y, corners last and the original order for thin domains.
template <class Low, class High>
void fill_opposing_edges (int dir, int merged_type, const Box& low, const Box& high,
                          Low const& apply_low, High const& apply_high)
{
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion() && low.ok() && high.ok()
        && high.smallEnd(dir) - low.bigEnd(dir) > 4) {
        AnyCTO(TypeList<CompileTimeOptions<0,REMORABCType::flather,REMORABCType::chapman>>{},
               {merged_type},
               [&] (auto const& a, auto const& b) { ParallelFor<remora_boundary::strip_threads>(low, high, a, b); },
               apply_low, apply_high);
        return;
    }
#else
    amrex::ignore_unused(dir, merged_type);
#endif
    if (low.ok()) {
        ParallelFor(low, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            apply_low(i,j,k,std::integral_constant<int,0>{});
        });
    }
    if (high.ok()) {
        ParallelFor(high, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            apply_high(i,j,k,std::integral_constant<int,0>{});
        });
    }
}
}

#ifdef AMREX_USE_CUDA
// Called only after fill_barotropic_walls accepted all fields, staggering
// and boundary conditions on the same complete, nonperiodic level-0 box.
bool REMORA::fill_barotropic_open_edges (int knew, int know, Real dt2d, bool walls)
{
    const auto& domain = geom[0].Domain();
    if (domain.length(0) < 7 || domain.length(1) < 7) { return false; }

    const int d = domain_bcs_type[zeta_bc()].lo(0) == REMORABCType::chapman ? 0 : 1;
    const auto dir = d == 0 ? Direction::x : Direction::y;
    const Orientation low(dir,Orientation::low), high(dir,Orientation::high);
    // Retain file interpolation and tidal additions, including the update
    // of the tangent series even though Chapman does not read its values.
    auto& series = boundary_series[0];
    for (int field : {bdy_ubar(), bdy_vbar(), bdy_zeta()}) {
        series[field]->update_interpolated_to_time(model_time(t_old[0]));
    }
    const auto& normal = *series[d == 0 ? bdy_ubar() : bdy_vbar()];
    const auto& level = *series[bdy_zeta()];
    for (MFIter mfi(*vec_zeta[0],false); mfi.isValid(); ++mfi) {
        const OpenBoundary::Field u{vec_ubar[0]->array(mfi), vec_msku[0]->const_array(mfi)};
        const OpenBoundary::Field v{vec_vbar[0]->array(mfi), vec_mskv[0]->const_array(mfi)};
        const OpenBoundary edge{
            d == 0 ? u : v, d == 0 ? v : u,
            {vec_zeta[0]->array(mfi), vec_mskr[0]->const_array(mfi)},
            vec_h[0]->const_array(mfi), (d == 0 ? vec_pm : vec_pn)[0]->const_array(mfi),
            normal.dat_interp(low).const_array(), normal.dat_interp(high).const_array(),
            level.dat_interp(low).const_array(), level.dat_interp(high).const_array(),
            know, knew, dt2d, solverChoice.g,
            {vec_ubar[0]->array(mfi,knew), u.mask,
             m_bc_extdir_vals[ubar_bc()][0], m_bc_extdir_vals[ubar_bc()][3]},
            {vec_vbar[0]->array(mfi,knew), v.mask,
             m_bc_extdir_vals[vbar_bc()][1], m_bc_extdir_vals[vbar_bc()][4]}};
        if (walls) {
            if (d == 0) { edge.perimeter<0>(domain); }
            else { edge.perimeter<1>(domain); }
        } else if (d == 0) { edge.launch<0>(domain); }
        else { edge.launch<1>(domain); }
    }
    return true;
}

// Check the same condition when scheduling an ordered group of fills
// and when applying each fill. Even an unused boundary record must be
// checked on a change of time interval.
bool
REMORA::can_defer_boundary_fill (int lev, const MultiFab& field, Real time,
                                 int bccomp, int ivar, int ncomp) const
{
    if (lev == 0 || cf_2d_fill_cache != 1 || !Gpu::inLaunchRegion() ||
        ParallelDescriptor::NProcs() != 1 || field.boxArray().size() != 1) {
        return false;
    }
    const Box domain = amrex::convert(geom[lev].Domain(),field.ixType());
    const Box fab = amrex::grow(field.boxArray()[0],field.nGrowVect());
    for (int dir = 0; dir < 2; ++dir) {
        if (fab.smallEnd(dir) <= domain.smallEnd(dir) || fab.bigEnd(dir) >= domain.bigEnd(dir)) {
            return false;
        }
    }
    const double t = model_time(time);
    for (int n = 0; n < ncomp; ++n) {
        if (!boundary_series[lev][ivar+n]->can_defer_interpolation(t)) { return false; }
        const auto& bc = domain_bcs_type[bccomp+n];
        for (int dir = 0; dir < 2; ++dir) {
            if (bc.lo(dir) == REMORABCType::flather || bc.hi(dir) == REMORABCType::flather) {
                if (!boundary_series[lev][bdy_zeta()]->can_defer_interpolation(t)) { return false; }
            }
        }
    }
    return true;
}
#endif

/*
 * @param[in   ] lev           level to operate on
 * @param[inout] mf_to_fill    data on which to apply BCs
 * @param[in   ] mf_mask       land-sea mask
 * @param[in   ] time          current time
 * @param[in   ] bccomp        index into both domain_bcs_type_bcr and bc_extdir_vals for icomp=0
 * @param[in   ] bdy_var_type  which netcdf boundary data to fill from
 * @param[in   ] icomp_to_fill component to update
 * @param[in   ] icomp_calc    component to reference from on RHS
 * @param[in   ] mf_calc       data for RHS of calculation
 * @param[in   ] dt_calc       time step for the calculation
 */

void
REMORA::fill_from_bdyfiles (int lev, MultiFab& mf_to_fill, const MultiFab& mf_mask, const Real time, const int bccomp,
                            const int bdy_var_type, const int icomp_to_fill, const int icomp_calc, const MultiFab& mf_calc, const Real dt_calc)
{
    BL_PROFILE("REMORA::fill_from_bdyfiles()");
    // Which variable are we filling
    int ivar = bdy_var_type;

    //
    // Note that "domain" is mapped onto the type of box the data is in
    //
    Box domain = geom[lev].Domain();

    const auto& mf_index_type = mf_to_fill.boxArray().ixType();
    domain.convert(mf_index_type);

    const auto& dom_lo = amrex::lbound(domain);
    const auto& dom_hi = amrex::ubound(domain);

    // A clamped boundary value lies at the center of the level-0 ghost cell. On a refined
    // level, data that is cell-centered across the boundary is placed at the fine ghost-cell
    // center by interpolating between that value and the first interior cell, with weight
    // wx or wy on the interior. Nodal data sits on the face at every level and is copied.
    const Real wx = (mf_index_type[0] == 0)
        ? boundary_interp::clamped_ghost_interior_weight(cum_ref_ratios[lev][0]) : Real(0.0);
    const Real wy = (mf_index_type[1] == 0)
        ? boundary_interp::clamped_ghost_interior_weight(cum_ref_ratios[lev][1]) : Real(0.0);

    int ncomp;

    // A call for the cell-centered tracers covers every component of cons: temp, salt,
    // and any additional passive or biology scalar. This relies on the BdyVars tracer
    // slots being contiguous from BdyVars::t in cons component order, so that
    // boundary_series[lev][ivar+icomp] is the series for cons component icomp.
    if (ivar == BdyVars::t) {
        ncomp = ncons;
    } else {
        ncomp = 1;
    }

    // This must be true for the logic below to work
    AMREX_ALWAYS_ASSERT(Temp_comp == 0);
    AMREX_ALWAYS_ASSERT(Salt_comp == 1);
    AMREX_ALWAYS_ASSERT(BdyVars::cons(Temp_comp) == BdyVars::t);
    AMREX_ALWAYS_ASSERT(mf_to_fill.nComp() >= icomp_to_fill + ncomp);

    const Real eps= Real(1.0e-20);
    // An absent mf_calc is passed as a default-constructed MultiFab
    const bool null_mf_calc = !mf_calc.isDefined();

    const Orientation west(Direction::x, Orientation::low);
    const Orientation east(Direction::x, Orientation::high);
    const Orientation south(Direction::y, Orientation::low);
    const Orientation north(Direction::y, Orientation::high);
    const NCTimeSeriesBoundary& zeta_series = *boundary_series[lev][bdy_zeta()];
#ifdef AMREX_USE_CUDA
    if (can_defer_boundary_fill(lev, mf_to_fill, time, bccomp, ivar, ncomp)) { return; }
#endif

    for (int icomp = 0; icomp < ncomp; icomp++) // This covers every tracer if doing scalars
    {
        // If we're doing zeta, ubar, or vbar, then calc_arr only has a single component
        // corresponding to the component to be used in calculating the boundary
        // value. Since we access icomp + icomp_to_fill_calc, we need icomp_to_fill_calc to be zero.
        // If it's another variable, either we aren't using calc_arr
        // or the components correspond to salt, temp, etc so we leave it as is.
        int icomp_to_fill_calc = (bccomp == zeta_bc() || bccomp == ubar_bc() ||
                              bccomp == vbar_bc()) ? 0 : icomp_to_fill;

        boundary_series[lev][ivar+icomp]->update_interpolated_to_time(model_time(time));

        const NCTimeSeriesBoundary& series = *boundary_series[lev][ivar+icomp];

        const auto& bdatxlo = series.dat_interp(west).const_array();
        const auto& bdatxhi = series.dat_interp(east).const_array();
        const auto& bdatylo = series.dat_interp(south).const_array();
        const auto& bdatyhi = series.dat_interp(north).const_array();

        const auto& bx_bdatxlo = series.dat_interp(west).box();
        const auto& bx_bdatxhi = series.dat_interp(east).box();
        const auto& bx_bdatylo = series.dat_interp(south).box();
        const auto& bx_bdatyhi = series.dat_interp(north).box();

        if (domain_bcs_type[bccomp+icomp].lo(0) == REMORABCType::flather ||
            domain_bcs_type[bccomp+icomp].hi(0) == REMORABCType::flather ||
            domain_bcs_type[bccomp+icomp].lo(1) == REMORABCType::flather ||
            domain_bcs_type[bccomp+icomp].hi(1) == REMORABCType::flather) {
            boundary_series[lev][bdy_zeta()]->update_interpolated_to_time(model_time(time));
        }
        const auto& bdatxlo_zeta = domain_bcs_type[bccomp+icomp].lo(0) == REMORABCType::flather ?
                                   zeta_series.dat_interp(west).const_array() : Array4<Real>();
        const auto& bdatxhi_zeta = domain_bcs_type[bccomp+icomp].hi(0) == REMORABCType::flather ?
                                   zeta_series.dat_interp(east).const_array() : Array4<Real>();
        const auto& bdatylo_zeta = domain_bcs_type[bccomp+icomp].lo(1) == REMORABCType::flather ?
                                   zeta_series.dat_interp(south).const_array() : Array4<Real>();
        const auto& bdatyhi_zeta = domain_bcs_type[bccomp+icomp].hi(1) == REMORABCType::flather ?
                                   zeta_series.dat_interp(north).const_array() : Array4<Real>();

        const bool apply_west  = (domain_bcs_type[bccomp+icomp].lo(0) == REMORABCType::clamped) ||
                                 (domain_bcs_type[bccomp+icomp].lo(0) == REMORABCType::flather) ||
                                 (domain_bcs_type[bccomp+icomp].lo(0) == REMORABCType::chapman) ||
                                 (domain_bcs_type[bccomp+icomp].lo(0) == REMORABCType::orlanski_rad_nudge);
        const bool apply_east  = (domain_bcs_type[bccomp+icomp].hi(0) == REMORABCType::clamped) ||
                                 (domain_bcs_type[bccomp+icomp].hi(0) == REMORABCType::flather) ||
                                 (domain_bcs_type[bccomp+icomp].hi(0) == REMORABCType::chapman) ||
                                 (domain_bcs_type[bccomp+icomp].hi(0) == REMORABCType::orlanski_rad_nudge);
        const bool apply_south = (domain_bcs_type[bccomp+icomp].lo(1) == REMORABCType::clamped) ||
                                 (domain_bcs_type[bccomp+icomp].lo(1) == REMORABCType::flather) ||
                                 (domain_bcs_type[bccomp+icomp].lo(1) == REMORABCType::chapman) ||
                                 (domain_bcs_type[bccomp+icomp].lo(1) == REMORABCType::orlanski_rad_nudge);
        const bool apply_north = (domain_bcs_type[bccomp+icomp].hi(1) == REMORABCType::clamped) ||
                                 (domain_bcs_type[bccomp+icomp].hi(1) == REMORABCType::flather) ||
                                 (domain_bcs_type[bccomp+icomp].hi(1) == REMORABCType::chapman) ||
                                 (domain_bcs_type[bccomp+icomp].hi(1) == REMORABCType::orlanski_rad_nudge);

        const bool cell_centered = (mf_index_type[0] == 0 and mf_index_type[1] == 0);

        const Real obcfac = solverChoice.obcfac;
        const Real l_g    = solverChoice.g;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        // Currently no tiling in order to get the logic right
        for (MFIter mfi(mf_to_fill,false); mfi.isValid(); ++mfi)
        {
            Box mf_box(mf_to_fill[mfi.index()].box());

            // Compute intersections of the FAB to be filled and the bdry data boxes
            Box xlo = bx_bdatxlo & mf_box;
            Box xhi = bx_bdatxhi & mf_box;
            Box ylo = bx_bdatylo & mf_box;
            Box yhi = bx_bdatyhi & mf_box;

            xlo.setSmall(0,lbound(mf_box).x);
            xhi.setBig  (0,ubound(mf_box).x);
            ylo.setSmall(1,lbound(mf_box).y);
            yhi.setBig  (1,ubound(mf_box).y);

            Box xlo_ylo = xlo & ylo;
            Box xlo_yhi = xlo & yhi;
            Box xhi_ylo = xhi & ylo;
            Box xhi_yhi = xhi & yhi;

            Box xlo_edge = xlo; xlo_edge.setSmall(0,ubound(xlo).x); xlo_edge.setBig(0,ubound(xlo).x);
            Box xhi_edge = xhi; xhi_edge.setSmall(0,lbound(xhi).x); xhi_edge.setBig(0,lbound(xhi).x);
            Box ylo_edge = ylo; ylo_edge.setSmall(1,ubound(ylo).y); ylo_edge.setBig(1,ubound(ylo).y);
            Box yhi_edge = yhi; yhi_edge.setSmall(1,lbound(yhi).y); yhi_edge.setBig(1,lbound(yhi).y);

            const Array4<Real>& dest_arr = mf_to_fill.array(mfi);
            const Array4<const Real>& mask_arr = mf_mask.array(mfi);
            const Array4<const Real>& calc_arr = (!null_mf_calc) ? mf_calc.array(mfi) : Array4<amrex::Real>();
            const Array4<const Real>& h_arr = vec_h[lev]->const_array(mfi);
            const Array4<const Real>& zeta_arr = vec_zeta[lev]->const_array(mfi);
            const Array4<const Real>& pm = vec_pm[lev]->const_array(mfi);
            const Array4<const Real>& pn = vec_pn[lev]->const_array(mfi);

            const Array4<const Real>& msku = vec_msku[lev]->const_array(mfi);
            const Array4<const Real>& mskv = vec_mskv[lev]->const_array(mfi);

            // Same ivar+icomp mapping as boundary_series above: the BdyVars tracer slots
            // are contiguous from BdyVars::t in cons component order, so this is the
            // nudging coefficient for cons component icomp rather than temperature's. Only the
            // radiation condition with nudging reads it, and only then is it allocated.
            const auto& nudg_coeff_mf = vec_nudg_coeff[ivar+icomp][lev];
            const Array4<const Real> nudg_coeff_out = nudg_coeff_mf ? nudg_coeff_mf->const_array(mfi)
                                                                    : Array4<const Real>{};

            //
            // We are inside a loop over components so we do one at a time here
            //
            Vector<BCRec> bcrs(1);
            amrex::setBC(mf_box, domain, bccomp+icomp, 0, 1, domain_bcs_type, bcrs);

            // xlo: ori = 0
            // ylo: ori = 1
            // zlo: ori = 2
            // xhi: ori = 3
            // yhi: ori = 4
            // zhi: ori = 5

            auto bcr = bcrs[0];
            const EdgeEnds ends_x{dom_lo.y + mf_index_type[1], dom_hi.y - mf_index_type[1]};
            const EdgeEnds ends_y{dom_lo.x + mf_index_type[0], dom_hi.x - mf_index_type[0]};
            const bool open_x = apply_west && apply_east && !apply_south && !apply_north;
            const bool open_y = apply_south && apply_north && !apply_west && !apply_east;
            const auto simple_pair = [&] (int dir) {
                const int type = bcr.lo(dir);
                return type == bcr.hi(dir)
                    && (type == REMORABCType::flather || type == REMORABCType::chapman);
            };
            // The merged launch below needs both strips. Their tangent end
            // points must abut the four one-cell corner intersections.
            const bool finish_edges = Gpu::inLaunchRegion() && Gpu::inStreamOrderedRegion()
                && lev == 0 && icomp_calc != icomp_to_fill
                && (bccomp == ubar_bc() || bccomp == vbar_bc() || bccomp == zeta_bc())
                && mf_to_fill.boxArray().size() == 1 && !geom[lev].isAnyPeriodic()
                && ((open_x && simple_pair(0)) || (open_y && simple_pair(1)))
                && ends_x.last-ends_x.first > 4 && ends_y.last-ends_y.first > 4
                && xlo_ylo.ok() && xlo_yhi.ok() && xhi_ylo.ok() && xhi_yhi.ok()
                && xlo_ylo.numPts() == 1 && xlo_yhi.numPts() == 1
                && xhi_ylo.numPts() == 1 && xhi_yhi.numPts() == 1
                && xlo.smallEnd(1) == ends_x.first-1 && xlo.bigEnd(1) == ends_x.last+1
                && xhi.smallEnd(1) == ends_x.first-1 && xhi.bigEnd(1) == ends_x.last+1
                && ylo.smallEnd(0) == ends_y.first-1 && ylo.bigEnd(0) == ends_y.last+1
                && yhi.smallEnd(0) == ends_y.first-1 && yhi.bigEnd(0) == ends_y.last+1
                && xlo.bigEnd(0) == ends_y.first-1 && xhi.smallEnd(0) == ends_y.last+1
                && ylo.bigEnd(1) == ends_x.first-1 && yhi.smallEnd(1) == ends_x.last+1;

            fill_opposing_edges(0, finish_edges && open_x ? bcr.lo(0) : 0,
                !xlo.isEmpty() && apply_west ? grow(xlo_edge,IntVect(0,-1,0)) : Box(),
                !xhi.isEmpty() && apply_east ? grow(xhi_edge,IntVect(0,-1,0)) : Box(),
                [=] AMREX_GPU_DEVICE (int i, int j, int k, auto merged)
                {
                    const int type = merged.value ? merged.value : bcr.lo(0);
                    Real bry_val = bdatxlo(ubound(xlo).x,j,k,0);
                    if (type == REMORABCType::clamped) {
                        // Land in the first interior cell leaves the boundary value as it is
                        const Real w = (mask_arr(i+1,j,0) == Real(0.0)) ? Real(0.0) : wx;
                        const Real val = (w == Real(0.0)) ? bry_val
                            : (Real(1.0) - w) * bry_val + w * dest_arr(i+1,j,k,icomp+icomp_to_fill);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = val * mask_arr(i,j,0);
                    } else if (type == REMORABCType::flather) {
                        Real bry_val_zeta = bdatxlo_zeta(ubound(xlo).x-1,j,k,0);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = flather_value<1>(bry_val, bry_val_zeta, l_g,
                            h_arr(dom_lo.x-1,j,0), zeta_arr(dom_lo.x-1,j,0,icomp_calc),
                            h_arr(dom_lo.x,j,0), zeta_arr(dom_lo.x,j,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::chapman) {
                        dest_arr(i,j,k,icomp+icomp_to_fill) = chapman_value(
                            dest_arr(dom_lo.x-1,j,k,icomp_calc), dest_arr(dom_lo.x,j,k,icomp+icomp_to_fill),
                            dt_calc, l_g, pm(dom_lo.x,j-mf_index_type[1],0), pm(dom_lo.x,j,0),
                            h_arr(dom_lo.x,j-mf_index_type[1],0), zeta_arr(dom_lo.x,j-mf_index_type[1],0,icomp_calc),
                            h_arr(dom_lo.x,j,0), zeta_arr(dom_lo.x,j,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::orlanski_rad_nudge) {
                        Real grad_lo_im1   = (calc_arr(dom_lo.x+mf_index_type[0]-1,j  ,k,icomp+icomp_to_fill_calc) - calc_arr(dom_lo.x-1+mf_index_type[0],j-1,k,icomp+icomp_to_fill_calc));
                        Real grad_lo       = (calc_arr(dom_lo.x+mf_index_type[0]  ,j  ,k,icomp+icomp_to_fill_calc) - calc_arr(dom_lo.x  +mf_index_type[0],j-1,k,icomp+icomp_to_fill_calc));
                        Real grad_lo_imjp1 = (calc_arr(dom_lo.x+mf_index_type[0]-1,j+1,k,icomp+icomp_to_fill_calc) - calc_arr(dom_lo.x-1+mf_index_type[0],j  ,k,icomp+icomp_to_fill_calc));
                        Real grad_lo_jp1   = (calc_arr(dom_lo.x+mf_index_type[0]  ,j+1,k,icomp+icomp_to_fill_calc) - calc_arr(dom_lo.x  +mf_index_type[0],j  ,k,icomp+icomp_to_fill_calc));
                        if (cell_centered) {
                                grad_lo_im1   *= mskv(dom_lo.x+mf_index_type[0]-1,j  ,0);
                                grad_lo       *= mskv(dom_lo.x+mf_index_type[0]  ,j  ,0);
                                grad_lo_imjp1 *= mskv(dom_lo.x+mf_index_type[0]-1,j+1,0);
                                grad_lo_jp1   *= mskv(dom_lo.x+mf_index_type[0]  ,j+1,0);
                        }
                        Real dTdt = calc_arr(dom_lo.x+mf_index_type[0],j,k,icomp+icomp_to_fill_calc) - dest_arr(dom_lo.x+mf_index_type[0]  ,j,k,icomp+icomp_to_fill);
                        Real dTdx = dest_arr(dom_lo.x+mf_index_type[0],j,k,icomp+icomp_to_fill) - dest_arr(dom_lo.x+mf_index_type[0]+1,j,k,icomp+icomp_to_fill);
                        Real tau;
                        Real nudg_coeff_out_local = (nudg_coeff_out(i-mf_index_type[0],j-mf_index_type[1],k) +
                                                     nudg_coeff_out(i,j,k)) * Real(0.5);
                        if (dTdt*dTdx < zero) {
                            tau = nudg_coeff_out_local * obcfac * dt_calc;
                            dTdt = zero;
                        } else {
                            tau = nudg_coeff_out_local * dt_calc;
                        }
                        Real dTde = (dTdt * (grad_lo+grad_lo_jp1) > zero) ? grad_lo : grad_lo_jp1;
                        Real cff = std::max(dTdx*dTdx+dTde*dTde,eps);
                        Real Cx = dTdt * dTdx;
                        dest_arr(i,j,k,icomp+icomp_to_fill) = (cff * calc_arr(dom_lo.x-1+mf_index_type[0],j,k,icomp+icomp_to_fill_calc) + Cx * dest_arr(dom_lo.x+mf_index_type[0],j,k,icomp+icomp_to_fill)) / (cff+Cx);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = mask_arr(i,j,0) * (dest_arr(dom_lo.x-1+mf_index_type[0],j,k,icomp+icomp_to_fill) + tau * (bry_val - calc_arr(dom_lo.x-1+mf_index_type[0],j,k,icomp+icomp_to_fill_calc)));
                    }
                    if (merged.value != 0) {
                        ends_x.finish<0,1>(dest_arr, icomp+icomp_to_fill, i,j,k);
                    }
                    // A single thread owns the edge and its outward strip.
                    for (int g = xlo.smallEnd(0); g < i; ++g) {
                        dest_arr(g,j,k,icomp+icomp_to_fill) = dest_arr(i,j,k,icomp+icomp_to_fill);
                    }
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k, auto merged)
                {
                    const int type = merged.value ? merged.value : bcr.hi(0);
                    Real bry_val = bdatxhi(lbound(xhi).x,j,k,0);
                    if (type == REMORABCType::clamped) {
                        // Land in the first interior cell leaves the boundary value as it is
                        const Real w = (mask_arr(i-1,j,0) == Real(0.0)) ? Real(0.0) : wx;
                        const Real val = (w == Real(0.0)) ? bry_val
                            : (Real(1.0) - w) * bry_val + w * dest_arr(i-1,j,k,icomp+icomp_to_fill);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = val * mask_arr(i,j,0);
                    } else if (type == REMORABCType::flather) {
                        Real bry_val_zeta = bdatxhi_zeta(lbound(xhi).x,j,k,0);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = flather_value<-1>(bry_val, bry_val_zeta, l_g,
                            h_arr(dom_hi.x-1,j,0), zeta_arr(dom_hi.x-1,j,0,icomp_calc),
                            h_arr(dom_hi.x,j,0), zeta_arr(dom_hi.x,j,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::chapman) {
                        dest_arr(i,j,k,icomp+icomp_to_fill) = chapman_value(
                            dest_arr(dom_hi.x+1,j,k,icomp_calc), dest_arr(dom_hi.x,j,k,icomp+icomp_to_fill),
                            dt_calc, l_g, pm(dom_hi.x,j-mf_index_type[1],0), pm(dom_hi.x,j,0),
                            h_arr(dom_hi.x,j-mf_index_type[1],0), zeta_arr(dom_hi.x,j-mf_index_type[1],0,icomp_calc),
                            h_arr(dom_hi.x,j,0), zeta_arr(dom_hi.x,j,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::orlanski_rad_nudge) {
                        Real grad_hi      = (calc_arr(dom_hi.x-mf_index_type[0]  ,j  ,k,icomp+icomp_to_fill_calc) - calc_arr(dom_hi.x-mf_index_type[0]  ,j-1,k,icomp+icomp_to_fill_calc));
                        Real grad_hi_ip1  = (calc_arr(dom_hi.x-mf_index_type[0]+1,j  ,k,icomp+icomp_to_fill_calc) - calc_arr(dom_hi.x-mf_index_type[0]+1,j-1,k,icomp+icomp_to_fill_calc));
                        Real grad_hi_jp1  = (calc_arr(dom_hi.x-mf_index_type[0]  ,j+1,k,icomp+icomp_to_fill_calc) - calc_arr(dom_hi.x-mf_index_type[0]  ,j  ,k,icomp+icomp_to_fill_calc));
                        Real grad_hi_ijp1 = (calc_arr(dom_hi.x-mf_index_type[0]+1,j+1,k,icomp+icomp_to_fill_calc) - calc_arr(dom_hi.x-mf_index_type[0]+1,j  ,k,icomp+icomp_to_fill_calc));
                        if (cell_centered) {
                            grad_hi      *= mskv(dom_hi.x-mf_index_type[0]  ,j  ,0);
                            grad_hi_ip1  *= mskv(dom_hi.x-mf_index_type[0]+1,j  ,0);
                            grad_hi_jp1  *= mskv(dom_hi.x-mf_index_type[0]  ,j+1,0);
                            grad_hi_ijp1 *= mskv(dom_hi.x-mf_index_type[0]+1,j+1,0);
                        }
                        Real dTdt = calc_arr(dom_hi.x-mf_index_type[0],j,k,icomp+icomp_to_fill_calc) - dest_arr(dom_hi.x-mf_index_type[0]  ,j,k,icomp+icomp_to_fill);
                        Real dTdx = dest_arr(dom_hi.x-mf_index_type[0],j,k,icomp+icomp_to_fill) - dest_arr(dom_hi.x-mf_index_type[0]-1,j,k,icomp+icomp_to_fill);
                        Real tau;
                        Real nudg_coeff_out_local = (nudg_coeff_out(i-mf_index_type[0],j-mf_index_type[1],k) +
                                                     nudg_coeff_out(i,j,k)) * Real(0.5);
                        if (dTdt*dTdx < zero) {
                            tau = nudg_coeff_out_local * obcfac * dt_calc;
                            dTdt = zero;
                        } else {
                            tau = nudg_coeff_out_local * dt_calc;
                        }
                        if (dTdt * dTdx < zero) dTdt = zero;
                        Real dTde = (dTdt * (grad_hi + grad_hi_jp1) > zero) ? grad_hi : grad_hi_jp1;
                        Real cff = std::max(dTdx*dTdx + dTde*dTde,eps);
                        Real Cx = dTdt * dTdx;
                        dest_arr(i,j,k,icomp+icomp_to_fill) = (cff * calc_arr(dom_hi.x+1-mf_index_type[0],j,k,icomp+icomp_to_fill_calc) + Cx * dest_arr(dom_hi.x-mf_index_type[0],j,k,icomp+icomp_to_fill)) * mask_arr(i,j,0) / (cff+Cx);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = mask_arr(i,j,0) * (dest_arr(dom_hi.x+1-mf_index_type[0],j,k,icomp+icomp_to_fill) + tau * (bry_val - calc_arr(dom_hi.x+1-mf_index_type[0],j,k,icomp+icomp_to_fill_calc)));
                    }
                    if (merged.value != 0) {
                        ends_x.finish<0,-1>(dest_arr, icomp+icomp_to_fill, i,j,k);
                    }
                    // A single thread owns the edge and its outward strip.
                    for (int g = i+1; g <= xhi.bigEnd(0); ++g) {
                        dest_arr(g,j,k,icomp+icomp_to_fill) = dest_arr(i,j,k,icomp+icomp_to_fill);
                    }
                });

            fill_opposing_edges(1, finish_edges && open_y ? bcr.lo(1) : 0,
                !ylo.isEmpty() && apply_south ? grow(ylo_edge,IntVect(-1,0,0)) : Box(),
                !yhi.isEmpty() && apply_north ? grow(yhi_edge,IntVect(-1,0,0)) : Box(),
                [=] AMREX_GPU_DEVICE (int i, int j, int k, auto merged)
                {
                    const int type = merged.value ? merged.value : bcr.lo(1);
                    Real bry_val = bdatylo(i,ubound(ylo).y,k,0);
                    if (type == REMORABCType::clamped) {
                        // Land in the first interior cell leaves the boundary value as it is
                        const Real w = (mask_arr(i,j+1,0) == Real(0.0)) ? Real(0.0) : wy;
                        const Real val = (w == Real(0.0)) ? bry_val
                            : (Real(1.0) - w) * bry_val + w * dest_arr(i,j+1,k,icomp+icomp_to_fill);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = val * mask_arr(i,j,0);
                    } else if (type == REMORABCType::flather) {
                        Real bry_val_zeta = bdatylo_zeta(i,ubound(ylo).y-1,k,0);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = flather_value<1>(bry_val, bry_val_zeta, l_g,
                            h_arr(i,dom_lo.y-1,0), zeta_arr(i,dom_lo.y-1,0,icomp_calc),
                            h_arr(i,dom_lo.y,0), zeta_arr(i,dom_lo.y,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::chapman) {
                        dest_arr(i,j,k,icomp+icomp_to_fill) = chapman_value(
                            dest_arr(i,dom_lo.y-1,k,icomp_calc), dest_arr(i,dom_lo.y,k,icomp+icomp_to_fill),
                            dt_calc, l_g, pn(i-mf_index_type[0],dom_lo.y,0), pn(i,dom_lo.y,0),
                            h_arr(i-mf_index_type[0],dom_lo.y,0), zeta_arr(i-mf_index_type[0],dom_lo.y,0,icomp_calc),
                            h_arr(i,dom_lo.y,0), zeta_arr(i,dom_lo.y,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::orlanski_rad_nudge) {
                        Real grad_lo       = (calc_arr(i  ,dom_lo.y+mf_index_type[1],  k,icomp+icomp_to_fill_calc) - calc_arr(i-1,dom_lo.y+mf_index_type[1]  ,k,icomp+icomp_to_fill_calc));
                        Real grad_lo_jm1   = (calc_arr(i  ,dom_lo.y+mf_index_type[1]-1,k,icomp+icomp_to_fill_calc) - calc_arr(i-1,dom_lo.y+mf_index_type[1]-1,k,icomp+icomp_to_fill_calc));
                        Real grad_lo_ip1   = (calc_arr(i+1,dom_lo.y+mf_index_type[1]  ,k,icomp+icomp_to_fill_calc) - calc_arr(i  ,dom_lo.y+mf_index_type[1]  ,k,icomp+icomp_to_fill_calc));
                        Real grad_lo_ipjm1 = (calc_arr(i+1,dom_lo.y+mf_index_type[1]-1,k,icomp+icomp_to_fill_calc) - calc_arr(i  ,dom_lo.y+mf_index_type[1]-1,k,icomp+icomp_to_fill_calc));
                        if (cell_centered) {
                            grad_lo       *= msku(i  ,dom_lo.y+mf_index_type[1]  ,0);
                            grad_lo_jm1   *= msku(i  ,dom_lo.y+mf_index_type[1]-1,0);
                            grad_lo_ip1   *= msku(i+1,dom_lo.y+mf_index_type[1]  ,0);
                            grad_lo_ipjm1 *= msku(i+1,dom_lo.y+mf_index_type[1]-1,0);
                        }
                        Real dTdt = calc_arr(i,dom_lo.y+mf_index_type[1],k,icomp+icomp_to_fill_calc) - dest_arr(i,dom_lo.y  +mf_index_type[1],k,icomp+icomp_to_fill);
                        Real dTde = dest_arr(i,dom_lo.y+mf_index_type[1],k,icomp+icomp_to_fill) - dest_arr(i,dom_lo.y+1+mf_index_type[1],k,icomp+icomp_to_fill);
                        Real tau;
                        Real nudg_coeff_out_local = (nudg_coeff_out(i-mf_index_type[0],j-mf_index_type[1],k) +
                                                     nudg_coeff_out(i,j,k)) * Real(0.5);
                        if (dTdt*dTde < zero) {
                            tau = nudg_coeff_out_local * obcfac * dt_calc;
                            dTdt = zero;
                        } else {
                            tau = nudg_coeff_out_local * dt_calc;
                        }
                        if (dTdt * dTde < zero) dTdt = zero;
                        Real dTdx = (dTdt * (grad_lo + grad_lo_ip1) > zero) ? grad_lo : grad_lo_ip1;
                        Real cff = std::max(dTdx*dTdx + dTde*dTde, eps);
                        Real Ce = dTdt*dTde;
                        dest_arr(i,j,k,icomp+icomp_to_fill) = (cff * calc_arr(i,dom_lo.y-1+mf_index_type[1],k,icomp+icomp_to_fill_calc) + Ce * dest_arr(i,dom_lo.y+mf_index_type[1],k,icomp+icomp_to_fill)) / (cff+Ce);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = mask_arr(i,j,0) * (dest_arr(i,dom_lo.y-1+mf_index_type[1],k,icomp+icomp_to_fill) + tau * (bry_val - calc_arr(i,dom_lo.y-1+mf_index_type[1],k,icomp+icomp_to_fill_calc)));
                    }
                    if (merged.value != 0) {
                        ends_y.finish<1,1>(dest_arr, icomp+icomp_to_fill, i,j,k);
                    }
                    // A single thread owns the edge and its outward strip.
                    for (int g = ylo.smallEnd(1); g < j; ++g) {
                        dest_arr(i,g,k,icomp+icomp_to_fill) = dest_arr(i,j,k,icomp+icomp_to_fill);
                    }
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k, auto merged)
                {
                    const int type = merged.value ? merged.value : bcr.hi(1);
                    Real bry_val = bdatyhi(i,lbound(yhi).y,k,0);
                    if (type == REMORABCType::clamped) {
                        // Land in the first interior cell leaves the boundary value as it is
                        const Real w = (mask_arr(i,j-1,0) == Real(0.0)) ? Real(0.0) : wy;
                        const Real val = (w == Real(0.0)) ? bry_val
                            : (Real(1.0) - w) * bry_val + w * dest_arr(i,j-1,k,icomp+icomp_to_fill);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = val * mask_arr(i,j,0);
                    } else if (type == REMORABCType::flather) {
                        Real bry_val_zeta = bdatyhi_zeta(i,lbound(yhi).y,k,0);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = flather_value<-1>(bry_val, bry_val_zeta, l_g,
                            h_arr(i,dom_hi.y-1,0), zeta_arr(i,dom_hi.y-1,0,icomp_calc),
                            h_arr(i,dom_hi.y,0), zeta_arr(i,dom_hi.y,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::chapman) {
                        dest_arr(i,j,k,icomp+icomp_to_fill) = chapman_value(
                            dest_arr(i,dom_hi.y+1,k,icomp_calc), dest_arr(i,dom_hi.y,k,icomp+icomp_to_fill),
                            dt_calc, l_g, pn(i-mf_index_type[0],dom_hi.y,0), pn(i,dom_hi.y,0),
                            h_arr(i-mf_index_type[0],dom_hi.y,0), zeta_arr(i-mf_index_type[0],dom_hi.y,0,icomp_calc),
                            h_arr(i,dom_hi.y,0), zeta_arr(i,dom_hi.y,0,icomp_calc), mask_arr(i,j,0));
                    } else if (type == REMORABCType::orlanski_rad_nudge) {
                        Real grad_hi      = calc_arr(i  ,dom_hi.y-mf_index_type[1]  ,k,icomp+icomp_to_fill_calc) - calc_arr(i-1,dom_hi.y-mf_index_type[1]  ,k,icomp+icomp_to_fill_calc);
                        Real grad_hi_jp1  = calc_arr(i  ,dom_hi.y-mf_index_type[1]+1,k,icomp+icomp_to_fill_calc) - calc_arr(i-1,dom_hi.y-mf_index_type[1]+1,k,icomp+icomp_to_fill_calc);
                        Real grad_hi_ip1  = calc_arr(i+1,dom_hi.y-mf_index_type[1]  ,k,icomp+icomp_to_fill_calc) - calc_arr(i  ,dom_hi.y-mf_index_type[1]  ,k,icomp+icomp_to_fill_calc);
                        Real grad_hi_ijp1 = calc_arr(i+1,dom_hi.y-mf_index_type[1]+1,k,icomp+icomp_to_fill_calc) - calc_arr(i  ,dom_hi.y-mf_index_type[1]+1,k,icomp+icomp_to_fill_calc);
                        if (cell_centered) {
                            grad_hi      *= msku(i  ,dom_hi.y-mf_index_type[1]  ,0);
                            grad_hi_jp1  *= msku(i  ,dom_hi.y-mf_index_type[1]+1,0);
                            grad_hi_ip1  *= msku(i+1,dom_hi.y-mf_index_type[1]  ,0);
                            grad_hi_ijp1 *= msku(i+1,dom_hi.y-mf_index_type[1]+1,0);
                        }
                        Real dTdt = calc_arr(i,dom_hi.y-mf_index_type[1],k,icomp+icomp_to_fill_calc) - dest_arr(i,dom_hi.y  -mf_index_type[1],k,icomp+icomp_to_fill);
                        Real dTde = dest_arr(i,dom_hi.y-mf_index_type[1],k,icomp+icomp_to_fill) - dest_arr(i,dom_hi.y-1-mf_index_type[1],k,icomp+icomp_to_fill);
                        Real tau;
                        Real nudg_coeff_out_local = (nudg_coeff_out(i-mf_index_type[0],j-mf_index_type[1],k) +
                                                     nudg_coeff_out(i,j,k)) * Real(0.5);
                        if (dTdt*dTde < zero) {
                            tau = nudg_coeff_out_local * obcfac * dt_calc;
                            dTdt = zero;
                        } else {
                            tau = nudg_coeff_out_local * dt_calc;
                        }
                        if (dTdt * dTde < zero) dTdt = zero;
                        Real dTdx = (dTdt * (grad_hi + grad_hi_ip1) > zero) ? grad_hi : grad_hi_ip1;
                        Real cff = std::max(dTdx*dTdx + dTde*dTde, eps);
                        Real Ce = dTdt*dTde;
                        dest_arr(i,j,k,icomp+icomp_to_fill) = (cff*calc_arr(i,dom_hi.y+1-mf_index_type[1],k,icomp+icomp_to_fill_calc) + Ce*dest_arr(i,dom_hi.y-mf_index_type[1],k,icomp+icomp_to_fill)) * mask_arr(i,j,0) / (cff+Ce);
                        dest_arr(i,j,k,icomp+icomp_to_fill) = mask_arr(i,j,0) * (dest_arr(i,dom_hi.y+1-mf_index_type[1],k,icomp+icomp_to_fill) + tau * (bry_val - calc_arr(i,dom_hi.y+1-mf_index_type[1],k,icomp+icomp_to_fill_calc)));
                    }
                    if (merged.value != 0) {
                        ends_y.finish<1,-1>(dest_arr, icomp+icomp_to_fill, i,j,k);
                    }
                    // A single thread owns the edge and its outward strip.
                    for (int g = j+1; g <= yhi.bigEnd(1); ++g) {
                        dest_arr(i,g,k,icomp+icomp_to_fill) = dest_arr(i,j,k,icomp+icomp_to_fill);
                    }
                });
            if (finish_edges) { continue; }
            // Finish the corners after both adjacent sides and all their ghosts.
            remora_boundary::fill_corners(mf_to_fill.array(mfi,icomp+icomp_to_fill),
                {(apply_west || apply_south) ? xlo_ylo : Box(),
                 (apply_west || apply_north) ? xlo_yhi : Box(),
                 (apply_east || apply_south) ? xhi_ylo : Box(),
                 (apply_east || apply_north) ? xhi_yhi : Box()},
                dom_lo.x+mf_index_type[0], dom_hi.x-mf_index_type[0],
                dom_lo.y+mf_index_type[1], dom_hi.y-mf_index_type[1]);
        } // mfi
    } // icomp
}
#endif
