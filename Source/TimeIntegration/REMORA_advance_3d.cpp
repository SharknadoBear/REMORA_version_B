#include <REMORA.H>
#include <REMORA_BoxLocalLoops.H>
#include "REMORA_TracerFluxes.H"
#include "REMORA_VerticalColumn.H"
#include <AMReX_OpenMP.H>

using namespace amrex;

#ifdef AMREX_USE_CUDA
namespace {
constexpr int velocity_column_layers = 12;

// A single thread follows the existing velocity column calculation from
// the explicit RHS through the implicit solve and the mean correction.
// Keep both directional sweeps and the bottom-up transport sum in order.
template<int IO, int JO>
void velocity_column (Box const& box, const Array4<Real>& phi, const Array4<Real>& rhs,
                      const Array4<const Real>& Hz, const Array4<const Real>& Akv,
                      const Array4<const Real>& pm, const Array4<const Real>& pn,
                      const Array4<const Real>& length, const Array4<const Real>& transport,
                      const Array4<const Real>& mask, Real cff, Real dt_lev, int N)
{
    constexpr int threads = 128;
    ParallelFor<threads>(makeSlab(box,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        constexpr int width = velocity_column_layers;
        const int column = threadIdx.x;
        // Each thread writes and reads only its own column. Keep the
        // unscaled thickness sum for the original two / (left + right)
        // division. Volatile keeps these reusable values in shared memory.
        __shared__ volatile Real thick[width][threads];
        __shared__ volatile Real visc[width+1][threads];
        const int im = i-IO, jm = j-JO;
        const Real force = cff * (pm(i,j,0)+pm(im,jm,0)) * (pn(i,j,0)+pn(im,jm,0));
        GpuArray<Real,width> q, cf, dc;
        AMREX_UNROLL_LOOP(13)
        for (int k = 0; k <= width; ++k) {
            if (k <= N+1) {
                visc[k][column] = Real(0.5)*(Akv(im,jm,k)+Akv(i,j,k));
            }
            if (k < width && k <= N) {
                thick[k][column] = Hz(im,jm,k)+Hz(i,j,k);
            }
        }
        const auto H = [=] (int k) { return Real(0.5)*thick[k][column]; };
        const auto A = [=] (int k) -> Real { return visc[k][column]; };
        Real prev_cf = zero, prev_dc = zero;
        AMREX_UNROLL_LOOP(12)
        for (int k = 0; k < width; ++k) {
            if (k <= N) {
                const Real v = phi(i,j,k) + force*rhs(i,j,k);
                q[k] = v * (two / thick[k][column]);
                if (k > 0) {
                    remora_column::eliminate(dt_lev, one, H(k-1), H(k), A(k-1), A(k), A(k+1),
                                             q[k-1], q[k], prev_cf, prev_dc, cf[k], dc[k]);
                    prev_cf = cf[k];
                    prev_dc = dc[k];
                }
            }
        }
        Real next_dc = zero;
        AMREX_UNROLL_LOOP(12)
        for (int k = width-1; k>=0; --k) {
            if (k <= N) {
                const Real here = k>0 ? dc[k] - cf[k]*next_dc : zero;
                const Real top = next_dc*A(k+1);
                const Real divergence = remora_column::divergence(top, here, A(k));
                q[k] += dt_lev * (one/H(k)) * divergence;
                next_dc=here;
            }
        }
        Real depth = H(0);
        Real total = q[0]*depth;
        AMREX_UNROLL_LOOP(11)
        for (int k=1; k<width; ++k) {
            if (k <= N) {
                const Real dz = H(k);
                depth += dz;
                total += q[k]*dz;
            }
        }
        const Real ds = length(i,j,0);
        const Real correction = (total*ds - transport(i,j,0)) * (one/(depth*ds));
        AMREX_UNROLL_LOOP(12)
        for (int k=0; k<width; ++k) {
            if (k <= N) { phi(i,j,k) = (q[k]-correction)*mask(i,j,0); }
        }
    });
}

// The active tracers can have different mixing profiles in each column.
// Compare every interface in FP64, including the sign of zero. Both sweeps
// run in the same vertical order as vert_visc_3d.
constexpr int tracer_column_layers = 12;

void tracer_columns (Box const& box, Array4<Real> const& tracer, Array4<Real const> const& Hz,
                     Array4<Real const> const& Akt, Real dt, int N)
{
    ParallelFor(makeSlab(box,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int) {
        constexpr int width = tracer_column_layers;
        bool same = true;
        AMREX_UNROLL_LOOP(13)
        for (int k=0; k<=width; ++k) {
            if (k <= N+1) {
                same &= __double_as_longlong(Akt(i,j,k,Temp_comp)) ==
                        __double_as_longlong(Akt(i,j,k,Salt_comp));
            }
        }

        const auto sweep = [&] (auto count, int first) {
            constexpr int nc = decltype(count)::value;
            GpuArray<Real,width> cf;
            GpuArray<Real,width*nc> dc;
            Real prev_cf = zero;
            GpuArray<Real,nc> prev_dc{};
            AMREX_UNROLL_LOOP(11)
            for (int k=1; k<width; ++k) {
                if (k <= N) {
                    const auto row = remora_column::factor(dt, one, Hz(i,j,k-1), Hz(i,j,k),
                        Akt(i,j,k-1,first), Akt(i,j,k,first), Akt(i,j,k+1,first), prev_cf);
                    prev_cf = cf[k] = row.cf;
                    AMREX_UNROLL_LOOP(2)
                    for (int n=0; n<nc; ++n) {
                        const Real d = row.apply(one, tracer(i,j,k-1,n+first),
                                                 tracer(i,j,k,n+first), prev_dc[n]);
                        prev_dc[n] = dc[k*nc+n] = d;
                    }
                }
            }
            GpuArray<Real,nc> next_dc{};
            AMREX_UNROLL_LOOP(12)
            for (int k=width-1; k>=0; --k) {
                if (k <= N) {
                    const Real fac = dt * (one/Hz(i,j,k));
                    AMREX_UNROLL_LOOP(2)
                    for (int n=0; n<nc; ++n) {
                        const Real d = k > 0 ? dc[k*nc+n] - cf[k]*next_dc[n] : zero;
                        const Real top = next_dc[n]*Akt(i,j,k+1,first);
                        const Real div = remora_column::divergence(top, d, Akt(i,j,k,first));
                        tracer(i,j,k,n+first) += fac*div;
                        next_dc[n] = d;
                    }
                }
            }
        };
        if (same) {
            sweep(std::integral_constant<int,2>{},Temp_comp);
        } else {
            sweep(std::integral_constant<int,1>{},Temp_comp);
            sweep(std::integral_constant<int,1>{},Salt_comp);
        }
    });
}

} // namespace
#endif

/** Corresponds to step3d_uv.F and step3d_t.F in ROMS
 *
 * @param[in   ] lev        level of refinement (coarsest level is 0)
 * @param[inout] mf_cons    scalar variables (temp, salt, scalar, etc)
 * @param[inout] mf_u       u-velocity
 * @param[inout] mf_v       v-velocity
 * @param[inout] mf_sstore  intermediate-step scalar variables
 * @param[inout] mf_ru      RHS of total u-velocity
 * @param[inout] mf_rv      RHS of total v-velocity
 * @param[in   ] mf_DU_avg1 time-averaged u-flux for 2D equations
 * @param[in   ] mf_DU_avg2 time-averaged u-flux for 3D equation coupling
 * @param[in   ] mf_DV_avg1 time-averaged v-flux for 2D equations
 * @param[in   ] mf_DV_avg2 time-averaged v-flux for 3D equation coupling
 * @param[inout] mf_ubar    vertically integrated u-momentum
 * @param[inout] mf_vbar    vertically integrated v-momentum
 * @param[inout] mf_Akv     vertical viscosity coefficient
 * @param[inout] mf_Akt     vertical diffusivity coefficient
 * @param[inout] mf_Hz      vertical height of cells
 * @param[inout] mf_Huon    u-volume flux
 * @param[inout] mf_Huon    v-volume flux
 * @param[inout] mf_z_w     vertical coordinates on w points
 * @param[in   ] mf_h       bathymetry
 * @param[in   ] mf_pm      1 / dx
 * @param[in   ] mf_pn      1 / dy
 * @param[in   ] mf_msku    land-sea mask at u-points
 * @param[in   ] mf_mskv    land-sea mask at v-points
 * @param[in   ] N          number of vertical levels
 * @param[in   ] dt_lev     time step at this refinement level
 */
void
REMORA::advance_3d (int lev, MultiFab& mf_cons,
                   MultiFab& mf_u        , MultiFab& mf_v ,
                   MultiFab* mf_sstore,
                   MultiFab* mf_ru       , MultiFab* mf_rv,
                   std::unique_ptr<MultiFab>& mf_DU_avg1,
                   std::unique_ptr<MultiFab>& mf_DU_avg2,
                   std::unique_ptr<MultiFab>& mf_DV_avg1,
                   std::unique_ptr<MultiFab>& mf_DV_avg2,
                   std::unique_ptr<MultiFab>& mf_ubar,
                   std::unique_ptr<MultiFab>& mf_vbar,
                   std::unique_ptr<MultiFab>& mf_Akv,
                   std::unique_ptr<MultiFab>& mf_Akt,
                   std::unique_ptr<MultiFab>& mf_Hz,
                   std::unique_ptr<MultiFab>& mf_Huon,
                   std::unique_ptr<MultiFab>& mf_Hvom,
                   std::unique_ptr<MultiFab>& mf_z_w,
                   MultiFab const* mf_h,
                   MultiFab const* mf_pm,
                   MultiFab const* mf_pn,
                   MultiFab const* mf_mskr,
                   MultiFab const* mf_msku,
                   MultiFab const* mf_mskv,
                   const int N, Real dt_lev)
{
    BL_PROFILE("REMORA::advance_3d()");
    const int nrhs  = 0;
    int nnew  = 0;

    int iic = istep[lev];
    int ntfirst = 0;

    // ROMS accumulates the finer level's perimeter tracer flux over its substeps and
    // subtracts the mismatch against the coarse flux from the coarse ring (correct_tracer,
    // nesting.F). YAFluxRegister is the same construction.
    const bool refluxing = do_reflux && finest_level > 0 &&
                           (solverChoice.coupling_type == CouplingType::two_way);

    const BoxArray&            ba = mf_cons.boxArray();
    const DistributionMapping& dm = mf_cons.DistributionMap();

    //Only used locally, probably should be rearranged into FArrayBox declaration
    MultiFab mf_DC (ba,dm,1,IntVect(NGROW,NGROW,NGROW-1)); //2d missing j coordinate

    // The vertical transport workspace must outlive any ordered fills.
    MultiFab mf_W(convert(ba,IntVect(0,0,1)),dm,1,IntVect(NGROW+1,NGROW+1,0));
#ifdef AMREX_USE_GPU
    // Keep the velocity and tracer fills ordered on an isolated fine
    // patch. End the group before any host-side boundary or river update.
    bool batch_velocity = can_order_fine_fills(lev);
    bool batch_tracers = batch_velocity;
#if defined(AMREX_USE_CUDA) && defined(REMORA_USE_NETCDF)
    batch_velocity = batch_velocity && !solverChoice.do_rivers;
    if (batch_tracers && solverChoice.boundary_from_netcdf) {
        const Real t = t_old[lev];
        batch_velocity = batch_velocity &&
            can_defer_boundary_fill(lev, mf_u, t, xvel_bc(), BdyVars::u, 1) &&
            can_defer_boundary_fill(lev, mf_v, t, yvel_bc(), BdyVars::v, 1);
        batch_tracers = can_defer_boundary_fill(lev, mf_cons, t, BCVars::cons_bc, BdyVars::t, ncons);
    }
#endif
    OrderedPatchLoops local(ba.size(), geom[lev].periodicity());
    local.start();
#endif
    // Because zeta may have changed
    stretch_transform(lev);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real      > const& u = mf_u.array(mfi);
        Array4<Real      > const& v = mf_v.array(mfi);

        Array4<Real      > const& ru = mf_ru->array(mfi);
        Array4<Real      > const& rv = mf_rv->array(mfi);

        Array4<Real      > const& DC = mf_DC.array(mfi);

        Array4<Real const> const& Akv = mf_Akv->const_array(mfi);

        Array4<Real const> const& Hz  = mf_Hz->const_array(mfi);

        Array4<Real const> const& DU_avg1  = mf_DU_avg1->const_array(mfi);
        Array4<Real const> const& DV_avg1  = mf_DV_avg1->const_array(mfi);

        Array4<Real const> const& pm  = mf_pm->const_array(mfi);
        Array4<Real const> const& pn  = mf_pn->const_array(mfi);
        Array4<Real const> const& on_u = vec_metric_u[lev]->const_array(mfi,MetricU::on_u);
        Array4<Real const> const& om_v = vec_metric_v[lev]->const_array(mfi,MetricV::om_v);

        Array4<Real const> const& msku  = mf_msku->const_array(mfi);
        Array4<Real const> const& mskv  = mf_mskv->const_array(mfi);

        Box gbx21 = mfi.growntilebox(IntVect(NGROW,NGROW,NGROW-1));

        Box xbx = mfi.nodaltilebox(0);
        Box ybx = mfi.nodaltilebox(1);

        FArrayBox fab_CF(gbx21,1,amrex::The_Async_Arena());
        auto CF = fab_CF.array();

        Real cff;
        if (iic==ntfirst) {
            cff=Real(0.25)*dt_lev;
        } else if (iic==ntfirst+1) {
            cff=Real(0.25)*dt_lev*Real(3.0)/Real(2.0);
        } else {
            cff=Real(0.25)*dt_lev*Real(23.0)/Real(12.0);
        }

#ifdef AMREX_USE_CUDA
        // Restrict fusion to the explicit velocity RHS and drag path.
        // The implicit vertical advection and bottom drag use their
        // original ordering. Larger columns use the existing sweeps.
        if (Gpu::inLaunchRegion() && std::is_same_v<Real,double> &&
            N >= 0 && N < velocity_column_layers && nnew == 0 && nrhs == 0 &&
            xbx.smallEnd(2)==0 && xbx.bigEnd(2)==N && ybx.smallEnd(2)==0 && ybx.bigEnd(2)==N &&
            !solverChoice.vert_adv_implicit && !solverChoice.implicit_bdrag) {
            velocity_column<1,0>(xbx,u,ru,Hz,Akv,pm,pn,on_u,DU_avg1,msku,cff,dt_lev,N);
            velocity_column<0,1>(ybx,v,rv,Hz,Akv,pm,pn,om_v,DV_avg1,mskv,cff,dt_lev,N);
            continue;
        }
#endif
        ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            u(i,j,k) += cff * (pm(i,j,0)+pm(i-1,j,0)) * (pn(i,j,0)+pn(i-1,j,0)) * ru(i,j,k,nrhs);
            u(i,j,k) *= two / (Hz(i-1,j,k) + Hz(i,j,k));
        });

        ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            v(i,j,k) += cff * (pm(i,j,0)+pm(i,j-1,0)) * (pn(i,j,0)+pn(i,j-1,0)) * rv(i,j,k,nrhs);
            v(i,j,k) *= two / (Hz(i,j-1,k) + Hz(i,j,k));
        });

        // remora.vert_adv_implicit: the implicit part of prestep's W, the W whose explicit
        // part rhs_uv_3d advected u and v with
        if (solverChoice.vert_adv_implicit) {
            Array4<Real const> const& Wi = vec_Wi[lev]->const_array(mfi);
            implicit_vert_adv(xbx,1,0,u,Hz,Wi,pm,pn,nnew,N,dt_lev);
            implicit_vert_adv(ybx,0,1,v,Hz,Wi,pm,pn,nnew,N,dt_lev);
        }

        // remora.implicit_bdrag: the drag rate is bstr/u_old at the bottom
        const bool drag_impl = solverChoice.implicit_bdrag;
        vert_visc_3d(xbx,1,0,u,Hz,Akv,nnew,N,dt_lev,
                     vec_bustr[lev]->const_array(mfi), xvel_old[lev]->const_array(mfi), drag_impl);

        vert_visc_3d(ybx,0,1,v,Hz,Akv,nnew,N,dt_lev,
                     vec_bvstr[lev]->const_array(mfi), yvel_old[lev]->const_array(mfi), drag_impl);

        // DC and CF are scratch here: vert_mean_3d writes the k = -1 level it reads, so
        // neither needs clearing first.

        vert_mean_3d(xbx,1,0,u,Hz,DU_avg1,DC,CF,on_u,msku,nnew,N);

        vert_mean_3d(ybx,0,1,v,Hz,DV_avg1,DC,CF,om_v,mskv,nnew,N);
    }

    // Apply physical boundary conditions to u and v
    (*physbcs[lev])(mf_u,*mf_msku,0,1,mf_u.nGrowVect(),t_old[lev],xvel_bc(),0,*xvel_old[lev]);
    (*physbcs[lev])(mf_v,*mf_mskv,0,1,mf_v.nGrowVect(),t_old[lev],yvel_bc(),0,*yvel_old[lev]);
#ifdef AMREX_USE_GPU
    if (!batch_velocity) { local.finish(); }
#endif

#ifdef REMORA_USE_NETCDF
        // Fill the data which is stored in the boundary data read from netcdf files
        if (solverChoice.boundary_from_netcdf)
        {
            fill_from_bdyfiles(lev, mf_u,*mf_msku,t_old[lev],xvel_bc(),BdyVars::u,0,0,*xvel_old[lev],dt_lev);
            fill_from_bdyfiles(lev, mf_v,*mf_mskv,t_old[lev],yvel_bc(),BdyVars::v,0,0,*yvel_old[lev],dt_lev);
        }

    if (solverChoice.do_rivers) {
        river_source_transport->update_interpolated_to_time(model_time(t_old[lev]));
    }
#endif
#ifdef AMREX_USE_GPU
    local.start();
#endif
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real      > const& u = mf_u.array(mfi);
        Array4<Real      > const& v = mf_v.array(mfi);

        Array4<Real      > const& DC = mf_DC.array(mfi);

        Array4<Real const> const& Hz  = mf_Hz->const_array(mfi);

        Array4<Real const> const& DU_avg1  = mf_DU_avg1->const_array(mfi);
        Array4<Real const> const& DV_avg1  = mf_DV_avg1->const_array(mfi);

        Array4<Real const> const& DU_avg2  = mf_DU_avg2->const_array(mfi);
        Array4<Real const> const& DV_avg2  = mf_DV_avg2->const_array(mfi);

        Array4<Real> const& ubar = mf_ubar->array(mfi);
        Array4<Real> const& vbar = mf_vbar->array(mfi);

        Array4<Real> const& Huon = mf_Huon->array(mfi);
        Array4<Real> const& Hvom = mf_Hvom->array(mfi);

        Array4<Real const> const& on_u = vec_metric_u[lev]->const_array(mfi,MetricU::on_u);
        Array4<Real const> const& om_v = vec_metric_v[lev]->const_array(mfi,MetricV::om_v);
        Array4<Real const> const& msku = mf_msku->const_array(mfi);
        Array4<Real const> const& mskv = mf_mskv->const_array(mfi);

        Box gbx2 = mfi.growntilebox(IntVect(NGROW,NGROW,0));

#ifdef REMORA_USE_NETCDF
        if (solverChoice.do_rivers) {
            Box gbx1 = mfi.growntilebox(IntVect(NGROW-1,NGROW-1,0));
            Array4<Real const> const& z_w = mf_z_w->const_array(mfi);
            Array4<int  const> const& river_pos = vec_river_position[lev]->const_array(mfi);
            Array4<Real const> const& river_transport = river_source_transport->fab_interp->array();
            int* river_direction_d = river_direction.data();
            ParallelFor(gbx1, [=] AMREX_GPU_DEVICE(int i, int j, int k)
            {
                int iriver = river_pos(i,j,0);
                if (iriver >= 0) {
                    if (river_direction_d[iriver] == 0) {
                        Real cff = one / (on_u(i,j,0) * Real(0.5) * (z_w(i-1,j,k+1) - z_w(i-1,j,k) + z_w(i,j,k+1) - z_w(i,j,k)));
                        u(i,j,k) = cff * river_transport(iriver,0,k);
                    } else {
                        Real cff = one / (om_v(i,j,0) * Real(0.5) * (z_w(i,j-1,k+1) - z_w(i,j-1,k) + z_w(i,j,k+1) - z_w(i,j,k)));
                        v(i,j,k) = cff * river_transport(iriver,0,k);
                    }
                }
            });
        }
#endif


        // update_massflux_3d writes the face thicknesses in DC before reading them and keeps
        // its column sums in scratch of its own, so nothing needs clearing first
        update_massflux_3d(lev,gbx2,1,0,u,ubar,Huon,Hz,on_u,DU_avg1,DU_avg2,DC,msku,nnew);
        update_massflux_3d(lev,gbx2,0,1,v,vbar,Hvom,Hz,om_v,DV_avg1,DV_avg2,DC,mskv,nnew);

    }

    // WE BELIEVE THESE VALUES SHOULD ALREADY BE FILLED
    // mf_Huon->FillBoundary(geom[lev].periodicity());
    // mf_Hvom->FillBoundary(geom[lev].periodicity());

    // ************************************************************************
    // This should fill both temp and salt with temp/salt currently in cons_old
    // ************************************************************************

    // compute_W fills whole columns of the valid region and the first ghost ring; keep the
    // rest of the ghost cells defined.
#ifdef AMREX_USE_CUDA
    if (Gpu::inStreamOrderedRegion() && ba.size() == 1 && ParallelDescriptor::NProcs() == 1 &&
        ba[0].smallEnd(2) == 0 && ba[0].bigEnd(2) == N) {
        // Clear the horizontal halo without copying a list of boxes from
        // the host. Each thread owns a complete column of interfaces.
        const auto w = mf_W.array(0);
        const auto valid = makeSlab(ba[0],2,0);
        ParallelFor(grow(valid,mf_W.nGrowVect()), [=] AMREX_GPU_DEVICE (int i,int j,int) {
            if (!valid.contains(i,j,0)) {
                for (int k = 0; k <= N+1; ++k) { w(i,j,k) = zero; }
            }
        });
    } else
#endif
    {
        mf_W.setBndry(zero);
    }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real> const& Huon = mf_Huon->array(mfi);
        Array4<Real> const& Hvom = mf_Hvom->array(mfi);

        Array4<Real const> const& z_w = mf_z_w->const_array(mfi);
        Array4<Real const> const& h   = mf_h->const_array(mfi);

        Box gbx1 = mfi.growntilebox(IntVect(NGROW-1,NGROW-1,0));

        auto W   = mf_W.array(mfi);

        //
        //------------------------------------------------------------------------
        //  Vertically integrate horizontal mass flux divergence.
        //------------------------------------------------------------------------
        //
        //Should really use gbx3uneven
        //TODO: go over these boxes and compare to other spots where we do the same thing
        Box gbx1D = gbx1;
        gbx1D.makeSlab(2,0);

        compute_W(gbx1D, W, Huon, Hvom, z_w, h, N);
    }

#ifdef AMREX_USE_GPU
#ifdef REMORA_USE_PARTICLES
    local.finish();
#else
    if (solverChoice.vert_mixing_type == VertMixingType::GLS || nbio != 0) { local.finish(); }
#endif
#endif
#ifdef REMORA_USE_PARTICLES
    // The particles advect with this W at the end of the step (evolveTracers); nothing
    // between here and there changes it, the fluxes or z_w
    store_particle_omega(lev, mf_W);
#endif

    // remora.vert_adv_implicit: from here on mf_W is the explicit part of W (GLS, rhs_t_3d)
    // and vec_Wi the implicit part, for the tracers. The momentum update above is done with
    // prestep's.
    if (solverChoice.vert_adv_implicit) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            Box gbx1D = mfi.growntilebox(IntVect(NGROW-1,NGROW-1,0));
            gbx1D.makeSlab(2,0);
            auto W = mf_W.array(mfi);
            split_W(gbx1D, W, W, vec_Wi[lev]->array(mfi),
                    mf_Huon->const_array(mfi), mf_Hvom->const_array(mfi), mf_Hz->const_array(mfi),
                    mf_pm->const_array(mfi), mf_pn->const_array(mfi), mf_mskr->const_array(mfi),
                    N, dt_lev, solverChoice.vert_adv_cu_max);
        }
    }

    const int nstp = (iic) % 2;
    nnew = 1-nstp;
    if (solverChoice.vert_mixing_type == VertMixingType::GLS) {
        gls_corrector(lev, vec_gls[lev].get(), vec_tke[lev].get(), mf_W, vec_Akv[lev].get(),
                  vec_Akt[lev].get(),vec_Akk[lev].get(), vec_Akp[lev].get(), vec_mskr[lev].get(),
                  vec_msku[lev].get(), vec_mskv[lev].get(),
                  nstp, nnew, N, dt_lev);
    }
    advance_biology(lev, *cons_old[lev], mf_cons, N, dt_lev);
    nnew = 0;

    // FineAdd adds a tile's boundary fluxes, with atomic adds, into the coarse cells next
    // to its box. Two tiles of a box whose common edge is not a multiple of the
    // refinement ratio can add into the same coarse cell, so with several threads the
    // order of those adds, and the rounding, would follow thread timing. In that case the fluxes are kept on
    // this level's faces and added after the loop, tile by tile in the fixed order a single
    // thread uses. Tiles whose edges all fall on coarse cell edges share no coarse cell,
    // and add directly. Each rank decides for itself: either path writes only the rank's
    // own register patches and makes no MPI calls.
    bool defer_fine_add = refluxing && lev > 0 && OpenMP::get_max_threads() > 1;

    // FineAdd divides each fine flux by the product of the refinement ratios, which makes a
    // flux per unit area of fine face one per unit area of coarse face. The register here holds
    // the tracer that crosses each face (rhs_t_3d), which adds up over the fine faces without
    // that factor, so multiply the step by the same product to cancel it.
    Real fine_add_dt = dt_lev;
    if (refluxing && lev > 0) {
        const IntVect& rr = ref_ratio[lev-1];
        fine_add_dt = dt_lev * Real(AMREX_D_TERM(rr[0],*rr[1],*rr[2]));
    }
    if (defer_fine_add) {
        const IntVect rr = ref_ratio[lev-1];
        bool aligned = true;
        for (MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid() && aligned; ++mfi) {
            const Box& tbx = mfi.tilebox();
            for (int d = 0; d < 2; ++d) {
                if (tbx.smallEnd(d) % rr[d] != 0 || (tbx.bigEnd(d) + 1) % rr[d] != 0) {
                    aligned = false;
                }
            }
        }
        defer_fine_add = !aligned;
    }
    if (defer_fine_add) {
        if (int(vec_reflux_flux.size()) <= lev) { vec_reflux_flux.resize(lev+1); }
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            MultiFab& f = vec_reflux_flux[lev][d];
            const BoxArray fba = convert(mf_cons.boxArray(), IntVect::TheDimensionVector(d));
            if (!f.isDefined() || f.boxArray() != fba || f.DistributionMap() != mf_cons.DistributionMap()
                || f.nComp() != ncons) {
                f.define(fba, mf_cons.DistributionMap(), ncons, 0);
            }
        }
    }

#ifdef AMREX_USE_CUDA
    const bool pair_tracers = ncons >= 2 && !solverChoice.do_rivers && nrhs == 0 && nnew == 0 &&
        remora_tracer::inline_vertical(N) && std::is_same_v<Real,double>;

    // The level-wide AMReX register accepts a flux callback and reads
    // only the faces on a level interface. Use it on one aligned patch
    // per level where no other box can add to the same coarse cell.
    const bool direct_register = refluxing && pair_tracers && !defer_fine_add
        && ParallelDescriptor::NProcs() == 1 && finest_level == 1
        && grids[0].size() == 1 && grids[1].size() == 1 && ba.size() == 1
        && !geom[0].isAnyPeriodic() && ref_ratio[0][2] == 1
        && amrex::refine(amrex::coarsen(grids[1][0],ref_ratio[0]),ref_ratio[0]) == grids[1][0];
    remora_tracer::HorizontalFaces interface_faces;
#else
    constexpr bool direct_register = false;
#endif
    const bool store_faces = refluxing && !direct_register;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real> const& Hz  = mf_Hz->array(mfi);

        Array4<Real> const& Huon = mf_Huon->array(mfi);
        Array4<Real> const& Hvom = mf_Hvom->array(mfi);

        Array4<Real const> const& pm  = mf_pm->const_array(mfi);
        Array4<Real const> const& pn  = mf_pn->const_array(mfi);
        Array4<Real const> const& mskr  = mf_mskr->const_array(mfi);
        Array4<Real const> const& msku  = mf_msku->const_array(mfi);
        Array4<Real const> const& mskv  = mf_mskv->const_array(mfi);

        Box bx = mfi.tilebox();
        Box gbx2 = mfi.growntilebox(IntVect(NGROW,NGROW,0));

        FArrayBox fab_FC(surroundingNodes(gbx2,2),1,amrex::The_Async_Arena());

        auto FC  = fab_FC.array();
        auto W   = mf_W.array(mfi);

        // Advective tracer fluxes for the coarse-fine correction, all components at once.
        FArrayBox fab_fx_reg, fab_fy_reg, fab_fz_reg;
        if (store_faces) {
            fab_fx_reg.resize(surroundingNodes(bx,0), ncons, The_Async_Arena());
            fab_fy_reg.resize(surroundingNodes(bx,1), ncons, The_Async_Arena());
            fab_fz_reg.resize(surroundingNodes(bx,2), ncons, The_Async_Arena());
            // rhs_t_3d writes every x and y face of each component below.
            // No refinement in the vertical, so nothing crosses a z interface.
            fab_fz_reg.template setVal<RunOn::Device>(zero);
        }
        //
        //-----------------------------------------------------------------------
        // rhs_t_3d
        //-----------------------------------------------------------------------
        //
        // Both tracers use the same face transports and W.
        // Rivers still need separate face updates.
        int paired = 0;
#ifdef AMREX_USE_CUDA
        if (pair_tracers) {
            paired = 2;
            const auto old = mf_sstore->const_array(mfi);
            const auto current = mf_cons.array(mfi);
            remora_tracer::RefluxFaces reg;
            if (store_faces) {
                reg = {fab_fx_reg.array(), fab_fy_reg.array(),
                       geom[lev].CellSize(0), geom[lev].CellSize(1)};
            }
            FArrayBox scratch;
            const auto faces = remora_tracer::horizontal(
                bx, geom[lev].Domain(), geom[0].data(), solverChoice.tracer_Hadv_scheme,
                0, old, Huon, Hvom, msku, mskv, scratch, false, reg);
            // This path holds views of sstore, masks and transports only.
            // All of them stay unchanged through the register update.
            if (direct_register) { interface_faces = faces; }
            remora_tracer::advect_tile<2>(bx, faces,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n,
                                  Real xlo, Real xhi, Real ylo, Real yhi)
            {
                const remora_tracer::VerticalFlux vertical{old, W, N, n};
                const Real c = dt_lev*pm(i,j,0)*pn(i,j,0);
                const Real dxy = c*(xhi-xlo)+c*(yhi-ylo);
                const Real t_h = current(i,j,k,n)-dxy;
                const Real dz = vertical(i,j,k+1)-vertical(i,j,k);
                current(i,j,k,n) = (t_h-c*dz) / Hz(i,j,k);
            });
        }
#endif
        for (int i_comp=paired; i_comp < ncons; i_comp++)
        {
#ifdef REMORA_USE_NETCDF
            FArrayBox* fab_river_source;
            if (solverChoice.do_rivers_cons[i_comp]) {
                fab_river_source = river_source_cons[i_comp]->fab_interp;
            }
            const Array4<const int>& river_pos = (solverChoice.do_rivers) ? vec_river_position[lev]->const_array(mfi) : Array4<const int>();
            const Array4<const Real>& river_source = (solverChoice.do_rivers_cons[i_comp]) ? fab_river_source->const_array() : Array4<const Real>();
#else
            const Array4<const int >& river_pos = Array4<const int>();
            const Array4<const Real>& river_source = Array4<const Real>();
#endif
            Array4<Real> const& sstore = mf_sstore->array(mfi, i_comp);
            rhs_t_3d(lev,bx, mf_cons.array(mfi,i_comp), sstore, Huon, Hvom,
                     Hz, pn, pm, W, FC, mskr, msku, mskv, river_pos, river_source, nrhs, nnew, N,dt_lev,
                     store_faces ? fab_fx_reg.array(i_comp) : Array4<Real>(),
                     store_faces ? fab_fy_reg.array(i_comp) : Array4<Real>());
        }

        if (store_faces) {
            std::array<FArrayBox const*, AMREX_SPACEDIM> flux
                { &fab_fx_reg, &fab_fy_reg, &fab_fz_reg };
            const Real* dx = geom[lev].CellSize();
            if (lev < finest_level) {
                getAdvFluxReg(lev+1)->CrseAdd(mfi, flux, dx, dt_lev, RunOn::Device);
            }
            if (lev > 0 && !defer_fine_add) {
                getAdvFluxReg(lev)->FineAdd(mfi, flux, dx, fine_add_dt, RunOn::Device);
            } else if (lev > 0) {
                // nodaltilebox gives each face to exactly one tile
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    const Box& fbx = mfi.nodaltilebox(d);
                    Array4<Real      > const& dst = vec_reflux_flux[lev][d].array(mfi);
                    Array4<Real const> const& src = flux[d]->const_array();
                    ParallelFor(fbx, ncons, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
                    {
                        dst(i,j,k,n) = src(i,j,k,n);
                    });
                }
            }
            // In an ordered region the flux FABs use The_Async_Arena on this same
            // stream. The register finishes reading them before their storage is reused.
            if (!Gpu::inStreamOrderedRegion()) { Gpu::streamSynchronize(); }
        }
    } // mfi

#ifdef AMREX_USE_CUDA
    if (direct_register) {
        const auto f = interface_faces;
        const Real* dx = geom[lev].CellSize();
        const Real xscale = dx[0], yscale = dx[1];
        const auto flux = [=] AMREX_GPU_DEVICE (int, int d, int i, int j, int k, int n) noexcept -> Real {
            if (d == 2) { return zero; }
            const Array4<Real const> q(f.gx.q,n);
            const auto value = [=] (auto up3) {
                if (d == 0) {
                    auto g = f.gx;
                    g.q = q;
                    return remora_tracer::face_flux<0>(i,j,k,up3,q,f.u,g);
                } else {
                    auto g = f.gy;
                    g.q = q;
                    return remora_tracer::face_flux<1>(i,j,k,up3,q,f.v,g);
                }
            };
            const Real x = f.upstream3 ? value(std::integral_constant<int,1>{})
                                       : value(std::integral_constant<int,0>{});
            // Match the product rounded into the stored flux FAB.
            return remora_tracer::rounded_product(x,d == 0 ? xscale : yscale);
        };
        if (lev < finest_level) { getAdvFluxReg(lev+1)->CrseAdd(flux, dx, dt_lev, 0, ncons); }
        if (lev > 0) { getAdvFluxReg(lev)->FineAdd(flux, dx, fine_add_dt, 0, ncons); }
    }
#endif

    if (defer_fine_add) {
        const Real* dx = geom[lev].CellSize();
        for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            // FineAdd takes every face the flux FAB holds inside the coarsened tile, so a
            // tile that is not a multiple of the refinement ratio would also add its
            // neighbour's faces from the level-wide FAB. Hand it the tile's own faces, as
            // the loop above did.
            std::array<FArrayBox, AMREX_SPACEDIM> ftile;
            std::array<FArrayBox const*, AMREX_SPACEDIM> flux;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                ftile[d].resize(surroundingNodes(mfi.tilebox(), d), ncons, The_Async_Arena());
                ftile[d].template copy<RunOn::Device>(vec_reflux_flux[lev][d][mfi], 0, 0, ncons);
                flux[d] = &ftile[d];
            }
            getAdvFluxReg(lev)->FineAdd(mfi, flux, dx, fine_add_dt, RunOn::Device);
            Gpu::streamSynchronize();
        }
    }

    // The vertical diffusion reads and writes only the valid cells of each column, so the
    // tracers' ghost cells are filled once, after it.
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Array4<Real const> const& Hz  = mf_Hz->const_array(mfi);

        Box bx = mfi.tilebox();

        // remora.vert_adv_implicit: rhs_t_3d divided by the new Hz, which the whole of W
        // made, so the implicit solve uses the same thickness
        if (solverChoice.vert_adv_implicit) {
            Array4<Real const> const& Wi = vec_Wi[lev]->const_array(mfi);
            Array4<Real const> const& pm = mf_pm->const_array(mfi);
            Array4<Real const> const& pn = mf_pn->const_array(mfi);
            for (int i_comp=0; i_comp < ncons; i_comp++) {
                implicit_vert_adv(bx,0,0,mf_cons.array(mfi,i_comp),Hz,Wi,pm,pn,nnew,N,dt_lev);
            }
        }

        int solved = 0;
#ifdef AMREX_USE_CUDA
        if (Gpu::inLaunchRegion() && std::is_same_v<Real,double> &&
            ncons >= NAT && nnew == 0 && N >= 0 && N < tracer_column_layers &&
            bx.smallEnd(2) == 0 && bx.bigEnd(2) == N) {
            static_assert(Temp_comp == 0 && Salt_comp == 1 && NAT == 2);
            tracer_columns(bx, mf_cons.array(mfi), Hz, mf_Akt->const_array(mfi), dt_lev, N);
            solved = NAT;
        }
#endif
        for (int i_comp=solved; i_comp < ncons; i_comp++) {
            vert_visc_3d(bx,0,0,mf_cons.array(mfi,i_comp),Hz,
                         mf_Akt->const_array(mfi,akt_comp(i_comp)),nnew,N,dt_lev);
        }
    } // MFiter
#ifdef AMREX_USE_GPU
    if (!batch_tracers) { local.finish(); }
#endif
    FillPatch(lev, t_old[lev], *cons_new[lev], cons_new, BCVars::cons_bc, BdyVars::t,0,true,false,0,0,dt_lev,*cons_old[lev]);
#ifdef AMREX_USE_GPU
    local.finish();
#endif

#ifdef REMORA_USE_NETCDF
    // Nudge every tracer that was given a climatology toward it. temp and salt are just
    // components 0 and 1 of this loop, so their behavior is unchanged.
    for (int icomp = 0; icomp < ncons; ++icomp) {
        if (!solverChoice.do_cons_clim_nudg[icomp]) { continue; }

        cons_clim_data_from_file[icomp]->update_interpolated_to_time(model_time(t_old[lev]), lev, cons_new[lev], geom, ref_ratio);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            Box bx = mfi.growntilebox(IntVect(1,1,0));
            Array4<const Real> const& cons_nudg_coeff = vec_nudg_coeff[BdyVars::cons(icomp)][lev]->const_array(mfi);
            Array4<const Real> const& cons_clim = cons_clim_data_from_file[icomp]->get_interpolated_mf(lev)->const_array(mfi);
            Array4<      Real> const& cons = cons_new[lev]->array(mfi, icomp);
            Array4<const Real> const& Hz   = vec_Hz[lev]->const_array(mfi);

            // Tracers are nudged at rho points: no face metrics
            apply_clim_nudg(bx, 0, 0, cons, cons, cons_clim, cons_nudg_coeff, Hz,
                            Array4<const Real>(), Array4<const Real>(), dt_lev);
        }
    }
#endif
}
