#include "AMReX_PhysBCFunct.H"
#include "REMORA_IndexDefines.H"
#include <REMORA_PhysBCFunct.H>

using namespace amrex;

/**
 * @param[inout] mf          multifab to be filled
 * @param[in   ] msk         land/sea mask for the variable
 * @param[in   ] icomp       index into the MultiFab -- if cell-centered this can be any value from 0 to nComp()-1, if face-centered can be any value from 0 to 2 (inclusive)
 * @param[in   ] ncomp       number of components -- if cell-centered this can be any value from 1 to nComp(). If face-centered this must be 1
 * @param[in   ] nghost      how many ghost cells to be filled
 * @param[in   ] time        time at which the data should be filled
 * @param[in   ] bccomp      index into both domain_bcs_type_bcr and bc_extdir_vals for icomp = 0 so this follows the BCVars enum
 * @param[in   ] n_not_fill  halo size to not fill
 * @param[in   ] mf_calc     data to use in calculation of RHS
 * @param[in   ] mf_msku     land-sea mask at u-points
 * @param[in   ] mf_mskv     land-sea mask at v-points
*/
void REMORAPhysBCFunct::operator() (MultiFab& mf, const MultiFab& msk, int icomp, int ncomp, IntVect const& nghost,
                                   Real time, int bccomp,int n_not_fill, const MultiFab& mf_calc,
                                   const MultiFab& mf_msku, const MultiFab& mf_mskv)
{
    if (m_geom.isAllPeriodic()) return;

    BL_PROFILE("REMORAPhysBCFunct::operator()");

    const auto& domain = m_geom.Domain();
    const auto dxInv   = m_geom.InvCellSizeArray();

    // Create a grown domain box containing valid + periodic cells
    Box gdomain = amrex::convert(domain, mf.boxArray().ixType());
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        if (m_geom.isPeriodic(i) and bccomp != BCVars::foextrap_bc(m_ncons)) {
            gdomain.grow(i, nghost[i]);
        }
    }
    // An absent MultiFab is passed as a default-constructed one; one that is passed must
    // also be allocated.
    const bool null_mf_calc = !mf_calc.isDefined();
    const bool null_mf_msku = !mf_msku.isDefined();
    const bool null_mf_mskv = !mf_mskv.isDefined();
    AMREX_ASSERT(null_mf_calc || mf_calc.ok());
    AMREX_ASSERT(null_mf_msku || mf_msku.ok());
    AMREX_ASSERT(null_mf_mskv || mf_mskv.ok());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        {
            if (mf.boxArray()[0].ixType() == IndexType(IntVect(0,0,0))) {

                // Cell-centered arrays only
                for (MFIter mfi(mf); mfi.isValid(); ++mfi)
                {
                    const Array4<Real>& dest_arr = mf.array(mfi);
                    const Array4<const Real>& msk_arr = msk.array(mfi);
                    //const Array4<const Real>& calc_arr = mf_calc.array(mfi);
                    const Array4<const Real>& calc_arr = (!null_mf_calc) ? mf_calc.const_array(mfi) : Array4<const Real>();
                    const Array4<const Real>& msku_arr = (!null_mf_msku) ? mf_msku.const_array(mfi) : Array4<const Real>();
                    const Array4<const Real>& mskv_arr = (!null_mf_mskv) ? mf_mskv.const_array(mfi) : Array4<const Real>();
                    Box bx = mfi.validbox(); bx.grow(nghost);
                    Box valid_bx = mfi.validbox();

                    if (!gdomain.contains(bx)) {
                        impose_cons_bcs(dest_arr,bx,valid_bx,domain,dxInv,msk_arr,
                                msku_arr,mskv_arr,calc_arr,icomp,ncomp,time,bccomp,n_not_fill);
                    }
                } // mfi

            } else {

                // Face-based arrays only
                for (MFIter mfi(mf); mfi.isValid(); ++mfi)
                {
                    Box bx = mfi.validbox(); bx.grow(nghost);
                    const Array4<const Real>& msk_arr = msk.array(mfi);
                    Array4<const Real> calc_arr = Array4<const Real>();
                    if (!null_mf_calc) {
                         calc_arr = mf_calc.const_array(mfi);
                    }
                    if (!gdomain.contains(bx)) {
                        if(bx.ixType() == IndexType(IntVect(1,0,0))) {
                            const Array4<Real>& dest_arr = mf.array(mfi,icomp);
                            impose_xvel_bcs(dest_arr,bx,domain,dxInv,msk_arr,calc_arr,time,bccomp);
                        } else if (bx.ixType() == IndexType(IntVect(0,1,0))) {
                            const Array4<Real>& dest_arr = mf.array(mfi,icomp);
                            impose_yvel_bcs(dest_arr,bx,domain,dxInv,msk_arr,calc_arr,time,bccomp);
                        } else if (bx.ixType() == IndexType(IntVect(0,0,1))) {
                            const Array4<Real>& dest_arr = mf.array(mfi,icomp);
                            impose_zvel_bcs(dest_arr,bx,domain,dxInv,msk_arr,time,bccomp);
                        }
                    }
                } // mfi
            } // box type
        } // OpenMP
} // operator()

#ifdef AMREX_USE_CUDA
namespace {
// On one open axis the physical velocity pass leaves the Flather and
// Chapman strips untouched. It copies the tangential component at the
// two walls and prescribes the normal one. The staggered end faces
// belong to the exterior, as in impose_xvel_bcs and impose_yvel_bcs.
struct BarotropicWall
{
    Array4<Real> a;
    Array4<Real const> mask;
    Real low, high;

    template <bool XFace>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void fill (int i, int j, Dim3 lo, Dim3 hi, bool wall_x) const noexcept
    {
        if (!a.contains(i,j,0)) { return; }
        const int ix = amrex::min(hi.x, amrex::max(lo.x + int(XFace), i));
        const int jy = amrex::min(hi.y, amrex::max(lo.y + int(!XFace), j));
        if (wall_x ? i == ix : j == jy) { return; }

        // The adjacent wall value used by a corner was a separate store.
        // Recreate it from interior data and round before adding the other
        // strip. No thread reads another thread's result in this pass.
        const int iw = wall_x ? i : ix;
        const int jw = wall_x ? jy : j;
        const Real prescribed = (wall_x ? i < ix : j < jy) ? low : high;
        const Real value = (XFace == wall_x) ? prescribed : a(ix,jy,0);
        const Real m = mask(iw,jw,0);
        Real wall;
#ifdef __CUDA_ARCH__
        if constexpr (sizeof(Real) == sizeof(double)) { wall = __dmul_rn(value,m); }
        else { wall = __fmul_rn(value,m); }
#else
        wall = value*m;
#endif
        if (ix != i && jy != j) {
            wall = Real(0.5) * (wall_x ? wall + a(ix,j,0) : a(i,jy,0) + wall);
        }
        a(i,j,0) = wall;
    }
};
}

bool REMORAPhysBCFunct::fill_barotropic_walls (MultiFab& u, MultiFab& v, MultiFab& z,
                                               const MultiFab& mu, const MultiFab& mv,
                                               const MultiFab& mr, int icomp) const
{
    const int xu = BCVars::ubar_bc(m_ncons), yv = BCVars::vbar_bc(m_ncons);
    const auto& ubc = m_domain_bcs_type[xu];
    const auto& vbc = m_domain_bcs_type[yv];
    const auto& zbc = m_domain_bcs_type[BCVars::zeta_bc(m_ncons)];
    const auto pair_is = [] (BCRec const& b, int d, int t) {
        return b.lo(d) == t && b.hi(d) == t;
    };
    const int wall = pair_is(zbc,0,REMORABCType::foextrap) ? 0 : 1;
    const int open = 1-wall;
    if (!pair_is(zbc,wall,REMORABCType::foextrap) || !pair_is(zbc,open,REMORABCType::chapman)
        || !pair_is(wall == 0 ? ubc : vbc,wall,REMORABCType::ext_dir)
        || !pair_is(wall == 0 ? vbc : ubc,wall,REMORABCType::foextrap)
        || !pair_is(open == 0 ? ubc : vbc,open,REMORABCType::flather)
        || !pair_is(open == 0 ? vbc : ubc,open,REMORABCType::chapman)
        || zbc.lo(2) == REMORABCType::reflect_even || zbc.hi(2) == REMORABCType::reflect_even
        || zbc.lo(2) == REMORABCType::reflect_odd || zbc.hi(2) == REMORABCType::reflect_odd) {
        return false;
    }

    // The same complete patch and distribution are required for all six
    // arrays. Include the first layer of valid cells for the low nodal faces.
    const Box base = makeSlab(m_geom.Domain(),2,0);
    const IntVect ng = z.nGrowVect();
    const auto aligned = [&] (MultiFab const& a, MultiFab const& m, IntVect type) {
        return a.boxArray().size() == 1 && a.boxArray()[0] == convert(base,type)
            && a.boxArray() == m.boxArray() && a.DistributionMap() == z.DistributionMap()
            && m.DistributionMap() == z.DistributionMap() && a.nGrowVect()[2] == 0
            && a.nGrowVect().allGE(IntVect(1,1,0)) && ng.allGE(a.nGrowVect()+type)
            && m.nGrowVect().allGE(a.nGrowVect());
    };
    if (m_lev != 0 || m_geom.isAnyPeriodic() || m_geom.Domain().smallEnd(2) != 0
        || base.length(0) < 3 || base.length(1) < 3
        || !aligned(z,mr,IntVect(0,0,0)) || !aligned(u,mu,IntVect(1,0,0))
        || !aligned(v,mv,IntVect(0,1,0))) { return false; }

    const auto lo = lbound(base), hi = ubound(base);
    const Box whole = grow(base,ng);
    const int width = whole.length(0), height = whole.length(1);
    const int rows = ng[1]+1, cols = ng[0]+1;
    const Long horizontal = Long(width)*rows;
    const Long vertical = Long(height-2*rows)*cols;
    const bool wall_x = wall == 0;
    for (MFIter mfi(z,false); mfi.isValid(); ++mfi) {
        const BarotropicWall x{u.array(mfi,icomp), mu.const_array(mfi),
                               m_bc_extdir_vals[xu][0], m_bc_extdir_vals[xu][3]};
        const BarotropicWall y{v.array(mfi,icomp), mv.const_array(mfi),
                               m_bc_extdir_vals[yv][1], m_bc_extdir_vals[yv][4]};
        const auto eta = z.array(mfi,icomp);
        const auto mask = mr.const_array(mfi);
        ParallelFor<32>(2*(horizontal+vertical), [=] AMREX_GPU_DEVICE (Long p)
        {
            int i,j;
            if (p < 2*horizontal) {
                const int r = static_cast<int>(p/width);
                i = lo.x-cols+1 + static_cast<int>(p%width);
                j = r < rows ? lo.y-rows+1+r : hi.y+r-rows;
            } else {
                p -= 2*horizontal;
                const int c = static_cast<int>(p%(2*cols));
                i = c < cols ? lo.x-cols+1+c : hi.x+c-cols;
                j = lo.y+1 + static_cast<int>(p/(2*cols));
            }
            x.fill<true>(i,j,lo,hi,wall_x);
            y.fill<false>(i,j,lo,hi,wall_x);
            const int ix = amrex::min(hi.x, amrex::max(lo.x, i));
            const int jy = amrex::min(hi.y, amrex::max(lo.y, j));
            if (ix != i || jy != j) {
                // At a corner y copies the already masked x strip. The
                // subsequent file pass finishes the innermost corner.
                const bool land = mask(i,j,0) == Real(0.0)
                    || (ix != i && jy != j && mask(i,jy,0) == Real(0.0));
                eta(i,j,0) = land ? Real(0.0) : eta(ix,jy,0);
            }
        });
    }
    return true;
}
#endif
