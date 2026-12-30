#include <REMORA.H>
#include "REMORA_TracerFluxes.H"

using namespace amrex;

/**
 * @param[in   ] lev             level to operate on
 * @param[in   ] tbx             tile box
 * @param[in   ] tempold         scalar at last time
 * @param[in   ] tempcache       current time step's scalar value, read on tbx only
 * @param[in   ] Hz              vertical cell height
 * @param[in   ] Huon            u-volume flux
 * @param[in   ] Hvom            v-volume flux
 * @param[in   ] W               vertical velocity, on the columns of tbx (its explicit part
 *                               with remora.vert_adv_implicit)
 * @param[in   ] Wi              implicit part of the vertical velocity, or an empty Array4
 * @param        FC              temporary
 * @param[  out] tempstore       scratch space for calculations on scalars
 * @param[in   ] pm              1/dx
 * @param[in   ] pn              1/dy
 * @param[in   ] msku            land-sea mask on u-points
 * @param[in   ] mskv            land-sea mask on v-points
 * @param[in   ] river_pos       river positions
 * @param[in   ] river_source    river source data to add, if using
 * @param[in   ] iic             which time step we're on
 * @param[in   ] ntfirst         what is the first time step?
 * @param[in   ] nrhs            index of RHS component
 * @param[in   ] N               number of vertical levels
 * @param[in   ] dtau            the predictor's time step (prestep: dt/2 on the first step,
 *                               (1 - 1/6) dt after)
 */

void
REMORA::prestep_t_advection (int lev, const Box& tbx,
                            const Array4<Real      >& tempold,
                            const Array4<Real      >& tempcache,
                            const Array4<Real      >& Hz,
                            const Array4<Real      >& Huon,
                            const Array4<Real      >& Hvom,
                            const Array4<Real const>& W  ,
                            const Array4<Real const>& Wi ,
                            const Array4<Real      >& FC ,
                            const Array4<Real      >& tempstore,
                            const Array4<Real const>& pm,
                            const Array4<Real const>& pn,
                            const Array4<Real const>& msku,
                            const Array4<Real const>& mskv,
                            const Array4<int  const>& river_pos,
                            const Array4<Real const>& river_source,
                            int iic, int ntfirst, int nrhs, int N,
                            Real dtau)
{
    BL_PROFILE("REMORA::prestep_t_advection()");
    // Both face fluxes need the full scratch width for the following river pass.
    FArrayBox fab(grow(tbx,IntVect(NGROW,NGROW,0)),2,The_Async_Arena());
    auto FX = fab.array(0);
    auto FE = fab.array(1);
    remora_tracer::horizontal(tbx, geom[lev].Domain(), geom[0].data(),
                              solverChoice.tracer_Hadv_scheme, nrhs, tempold,
                              Huon, Hvom, msku, mskv, FX, FE);

    bool do_rivers_cons = (river_source.size() > 0);
    if (solverChoice.do_rivers) {
        int* river_direction_d = river_direction.data();
        ParallelFor(grow(tbx,IntVect(NGROW-1,NGROW-1,0)), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            int iriver = river_pos(i,j,0);
            if (iriver >= 0) {
                if (river_direction_d[iriver] == 0) {
                    FX(i,j,k) = (!do_rivers_cons) ? Real(0.0) : Huon(i,j,k) * river_source(iriver,0,k);
                } else {
                    FE(i,j,k) = (!do_rivers_cons) ? Real(0.0) : Hvom(i,j,k) * river_source(iriver,0,k);
                }
            }
        });
    }

    const bool direct_flux = remora_tracer::inline_vertical(N);
    const remora_tracer::VerticalFlux vertical{tempold, W, N, nrhs};
    if (!direct_flux) {
        Real c1=Real(0.5);
        Real c2=Real(7.0)/Real(12.0);
        Real c3=one/Real(12.0);

        //
        // Vertical advective flux at the w-levels of the tile's columns: fourth-order in the
        // interior, one-sided next to the bottom and the surface, and zero through them.
        //
        ParallelFor(surroundingNodes(tbx,2), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (k == 0 || k == N+1) {
                FC(i,j,k) = Real(0.0);
            } else if (k >= 2 && k <= N-1) {
                FC(i,j,k)=( c2*(tempold(i  ,j,k-1,nrhs)+ tempold(i,j,k  ,nrhs))
                                 -c3*(tempold(i  ,j,k-2 ,nrhs)+ tempold(i,j,k+1,nrhs)) )*
                                    ( W(i,j,k));
            } else if (k == 1) {
                FC(i,j,  1) = ( c2*tempold(i,j,  1,nrhs)+ c1*tempold(i,j,0,nrhs)-c3*tempold(i,j,2,nrhs) )
                            * W(i,j,1);
            } else {
                FC(i,j,N) = ( c2*tempold(i,j,N-1,nrhs)+ c1*tempold(i,j,N,nrhs)-c3*tempold(i,j,N-2,nrhs) )
                          * W(i,j,N);
            }
        });
    }

    //Intermediate tracer at 3
    //
    //  Time-step horizontal advection (m Tunits), then vertical advection of tracers
    //  (Tunits), imposing the artificial continuity equation through DC.
    //
    // The step, dtau, comes from prestep; the weights of the old and current values go with it.
    Real cff1 = zero, cff2 = zero;
    const Real cff = dtau;

    Real GammaT = one/Real(6.0);

    if (iic==ntfirst)
    {
        cff1=one;
        cff2=zero;
    } else {
        cff1=Real(0.5)+GammaT;
        cff2=Real(0.5)-GammaT;
    }

    // With remora.vert_adv_implicit, W is the explicit part of the vertical flux and Wi the
    // implicit part. The thickness the update divides by takes both, and the implicit solve
    // then uses the same thickness, so a uniform tracer stays uniform.
    const bool implicit_w = (Wi.size() > 0);
    FArrayBox fab_Hzp;
    Array4<Real> Hzp;
    if (implicit_w) {
        fab_Hzp.resize(tbx, 1, The_Async_Arena());
        Hzp = fab_Hzp.array();
    }

    ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        const Real ts = Hz(i,j,k)*( cff1 * tempold(i,j,k)+
                                    cff2 * tempcache(i,j,k) )-
                                    cff  * pm(i,j,0)*pn(i,j,0) * (FX(i+1,j,k)-FX(i,j,k)+
                                                                  FE(i,j+1,k)-FE(i,j,k));

        Real dW = W(i,j,k+1)-W(i,j,k);
        if (implicit_w) {
            dW += Wi(i,j,k+1)-Wi(i,j,k);
        }
        const Real Hpred = Hz(i,j,k)-
                        cff*pm(i,j,0)*pn(i,j,0)*
                        (Huon(i+1,j,k)-Huon(i,j,k)+
                         Hvom(i,j+1,k)-Hvom(i,j,k)+
                         dW);
        const Real DC=one/Hpred;
        if (implicit_w) {
            Hzp(i,j,k) = Hpred;
        }

        Real c_p = cff*pm(i,j,0)*pn(i,j,0);

        const Real c4 = direct_flux ? vertical(i,j,k+1)-vertical(i,j,k) : FC(i,j,k+1)-FC(i,j,k);

        tempstore(i,j,k) = DC*(ts-c_p*c4);
    });

    if (implicit_w) {
        implicit_vert_adv(tbx, 0, 0, tempstore, fab_Hzp.const_array(), Wi, pm, pn, 0, N, cff);
    }
}
