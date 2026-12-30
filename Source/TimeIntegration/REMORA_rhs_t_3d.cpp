#include <REMORA.H>
#include "REMORA_TracerFluxes.H"

using namespace amrex;

/**
 * @param[in   ] lev           level to operate on
 * @param[in   ] bx            tilebox
 * @param[inout] t             tracer data
 * @param[in   ] sstore        scratch space for tracer calculations
 * @param[in   ] Huon          u-volume flux
 * @param[in   ] Hvom          v-volume flux
 * @param[in   ] Hz            vertical cell height
 * @param[in   ] pn            1/dx
 * @param[in   ] pm            1/dy
 * @param[in   ] W             vertical velocity
 * @param        FC            temporary
 * @param[in   ] mskr          land-sea mask on rho-points
 * @param[in   ] msku          land-sea mask on u-points
 * @param[in   ] mskv          land-sea mask on v-points
 * @param[in   ] river_pos     river positions
 * @param[in   ] river_source  river source data to add, if using
 * @param[in   ] nrhs          index of RHS component
 * @param[in   ] nnew          index of current time step
 * @param[in   ] N             number of vertical levels
 * @param[in   ] dt_lev        time step at this level
 */
void
REMORA::rhs_t_3d (int lev, const Box& bx,
                 const Array4<Real      >& t,
                 const Array4<Real const>& sstore,
                 const Array4<Real const>& Huon,
                 const Array4<Real const>& Hvom,
                 const Array4<Real const>& Hz,
                 const Array4<Real const>& pn,
                 const Array4<Real const>& pm,
                 const Array4<Real const>& W ,
                 const Array4<Real      >& FC,
                 const Array4<Real const>& mskr,
                 const Array4<Real const>& msku,
                 const Array4<Real const>& mskv,
                 const Array4<int  const>& river_pos,
                 const Array4<Real const>& river_source,
                 int nrhs, int nnew, int N, Real dt_lev,
                 const Array4<Real>& fx_reg,
                 const Array4<Real>& fy_reg)
{
    BL_PROFILE("REMORA::rhs_t_3d()");
    // Both face fluxes need the full scratch width for the following river pass.
    FArrayBox fab(grow(bx,IntVect(NGROW,NGROW,0)),2,The_Async_Arena());
    auto FX = fab.array(0);
    auto FE = fab.array(1);
    BL_PROFILE_VAR("REMORA::rhs_t_3d()::hadv",phadv);
    remora_tracer::RefluxFaces reg;
    if (fx_reg && !solverChoice.do_rivers) {
        reg = {fx_reg, fy_reg, geom[lev].CellSize(0), geom[lev].CellSize(1)};
    }
    remora_tracer::horizontal(bx, geom[lev].Domain(), geom[0].data(),
                              solverChoice.tracer_Hadv_scheme, nrhs, sstore,
                              Huon, Hvom, msku, mskv, FX, FE, reg);

    bool do_rivers_cons = (river_source.size() > 0);
    if (solverChoice.do_rivers) {
        int* river_direction_d = river_direction.data();
        ParallelFor(grow(bx,IntVect(NGROW-1,NGROW-1,0)), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            int iriver = river_pos(i,j,0);
            if (iriver >= 0) {
                if (river_direction_d[iriver] == 0) {
                    if (do_rivers_cons) {
                        FX(i,j,k) = Huon(i,j,k) * river_source(iriver,0,k);
                    } else if ((mskr(i,j,0)==0) && (mskr(i-1,j,0)==1)) {
                        FX(i,j,k) = Huon(i,j,k) * sstore(i-1,j,k);
                    } else if ((mskr(i,j,0)==1) && (mskr(i-1,j,0)==0)) {
                        FX(i,j,k) = Huon(i,j,k) * sstore(i,j,k);
                    }
                } else if (river_direction_d[iriver] == 1) {
                    if (do_rivers_cons) {
                        FE(i,j,k) = Hvom(i,j,k) * river_source(iriver,0,k);
                    } else if ((mskr(i,j,0)==0) && (mskr(i,j-1,0)==1)) {
                        FE(i,j,k) = Hvom(i,j,k) * sstore(i,j-1,k);
                    } else if ((mskr(i,j,0)==1) && (mskr(i,j-1,0)==0)) {
                        FE(i,j,k) = Hvom(i,j,k) * sstore(i,j,k);
                    }
                }
            }
        });
    }

    // Hand the same fluxes to the flux register, scaled so its internal dt/dx gives dt*FX: the
    // tracer that crosses the face in the step, with no metric. The update below divides by
    // the receiving cell's own area (pm*pn), and which cell receives the correction is only
    // known once it is applied, so reflux_to applies pm*pn there. A face average of pm*pn here
    // would be exact only where pm and pn are uniform.
    if (fx_reg && solverChoice.do_rivers) {
        const Real dx0 = geom[lev].CellSize(0);
        const Real dx1 = geom[lev].CellSize(1);
        ParallelFor(surroundingNodes(bx,0), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            fx_reg(i,j,k) = FX(i,j,k) * dx0;
        });
        ParallelFor(surroundingNodes(bx,1), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            fy_reg(i,j,k) = FE(i,j,k) * dx1;
        });
    }

    BL_PROFILE_VAR_STOP(phadv);
    //-----------------------------------------------------------------------
    //  Time-step vertical advection term.
    //-----------------------------------------------------------------------
    //Check which type of differences:
    //
    //  Fourth-order, central differences vertical advective flux
    //  (Tunits m3/s).
    //

    BL_PROFILE_VAR("REMORA::rhs_t_3d()::vadv",pvadv);
    const bool direct_flux = remora_tracer::inline_vertical(N);
    const remora_tracer::VerticalFlux vertical{sstore, W, N, 0};
    if (!direct_flux) {
        ParallelFor(surroundingNodes(bx,2), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            //-----------------------------------------------------------------------
            //  Add in vertical advection.
            //-----------------------------------------------------------------------

            Real cff1=Real(0.5);
            Real cff2=Real(7.0)/Real(12.0);
            Real cff3=one/Real(12.0);

            if (k>=2 && k<=N-1)
            {
                FC(i,j,k)=( cff2*(sstore(i  ,j,k-1)+ sstore(i,j,k))
                            -cff3*(sstore(i  ,j,k-2)+ sstore(i,j,k+1)) ) * ( W(i,j,k));
            } else if (k==N+1) {
                FC(i,j,N+1)=Real(0.0);
            } else if (k==N) {
                FC(i,j,N)=( cff2*sstore(i  ,j,N-1)+ cff1*sstore(i,j,N  )
                             -cff3*sstore(i  ,j,N-2) ) * ( W(i  ,j,N));
            } else if (k==1) {
                FC(i,j,1)=( cff2*sstore(i  ,j,1)+ cff1*sstore(i,j,0)
                           -cff3*sstore(i  ,j,2) ) * ( W(i  ,j,1));
            } else if (k==0) {
                FC(i,j,0) = Real(0.0);
            }
        });
    }

    // Horizontal and then vertical advection of the tracer, in one pass
    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        //
        //  Add in horizontal advection.
        //
        Real cff = dt_lev*pm(i,j,0)*pn(i,j,0);
        Real cff1=cff*(FX(i+1,j,k)-FX(i,j,k));
        Real cff2=cff*(FE(i,j+1,k)-FE(i,j,k));
        Real cff3=cff1+cff2;

        const Real t_h = t(i,j,k,nnew) - cff3;

        const Real cff4 = direct_flux ? vertical(i,j,k+1)-vertical(i,j,k) : FC(i,j,k+1)-FC(i,j,k);

        t(i,j,k,nnew) = (t_h-cff*cff4) / Hz(i,j,k);
    });
    BL_PROFILE_VAR_STOP(pvadv);
}
