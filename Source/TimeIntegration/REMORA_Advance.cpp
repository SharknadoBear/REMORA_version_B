#include <REMORA.H>
#include <REMORA_BoxLocalLoops.H>

#include <optional>

using namespace amrex;

#ifdef REMORA_USE_FUNWAVE_FORT
#include <REMORA_funwave_Fortran_Interface.H>
#endif

/**
 * @param[in] lev            level of refinement
 * @param[in] time           simulation time at start of step
 * @param[in] dt_lev         baroclinic time step at level
 * @param[in] iteration      iteration in subcycling, if using
 * @param[in] ncycle         total number of subcycles, if using
 */
 void
REMORA::Advance (int lev, Real time, Real dt_lev, int iteration, int ncycle)
{
    BL_PROFILE("REMORA::Advance()");

    // Start the correction lev+1 will contribute to, before any flux is added to it.
    if (do_reflux && lev < finest_level &&
        solverChoice.coupling_type == CouplingType::two_way) {
        getAdvFluxReg(lev+1)->reset();
    }

    setup_step(lev, time, dt_lev);

    int nfast_counter=nfast + 1;

    //***************************************************
    //Compute fast timestep from dt_lev and ratio
    //***************************************************
    Real dtfast_lev=dt_lev/Real(ndtfast);

    //***************************************************
    //Advance nfast_counter steps of the 2d integrator
    //***************************************************
    // How ubar and vbar were last filled before the fast steps is not tracked, so no time
    // level counts as exchanged after its boundary conditions (see advance_2d)
    reset_uvbar_exchanged(lev);
    int first_replay = -1;
#ifdef AMREX_USE_GPU
    // The first predictor reads the boundary data at t_old and builds the interface
    // flux and ghost bands. A batched fill can populate all three time slots
    // immediately. Scalar fills may need the next pair. Layout, fill time and parent
    // registration stay fixed for the rest of this level's fast steps. On one
    // nonperiodic box no same-level exchange can copy a point. Keep the remaining
    // loops in program order on one stream until the 3D advance needs their results.
    std::optional<Gpu::SingleStreamRegion> single;
    std::optional<Gpu::StreamOrderedRegion> ordered;
    const auto local_steps = [&] {
        if (!Gpu::inLaunchRegion() || Gpu::inNoSyncRegion() || ParallelDescriptor::NProcs() != 1
            || grids[lev].size() != 1 || geom[lev].isAnyPeriodic() || cf_set_2d_bcs != 1) {
            return false;
        }
#ifdef REMORA_USE_NETCDF
        if (solverChoice.do_rivers || solverChoice.do_m2_clim_nudg) { return false; }
#endif
        if (lev == 0) { return true; }
        const bool replay = cf_2d_fill_cache == 1 && cf_width >= 0 && cf_set_width >= 0
            && !cf_impose_flux && !cf_flux_trend && cf_2d_interior(lev)
            && int(cf_crse_gen.size()) >= lev
            && FPr_ubar[lev-1].CanReplaySet(*vec_ubar[lev], t_old[lev])
            && FPr_vbar[lev-1].CanReplaySet(*vec_vbar[lev], t_old[lev]);
        if (!replay || int(cf_2d_cache.size()) <= lev || int(cf_iface_flux.size()) <= lev) {
            return false;
        }
        if (cf_fill_all_kcomp && (int(cf_band.size()) <= lev
            || !cf_band[lev][0].matches(*vec_ubar[lev]) || !cf_band[lev][1].matches(*vec_vbar[lev])
            || !cf_band[lev][2].matches(*vec_zeta[lev]))) { return false; }
        const auto& flux = cf_iface_flux[lev];
        const long gen = cf_crse_gen[lev-1];
        if (!flux.u || !flux.v || gen < 0 || flux.gen != gen || flux.time != t_old[lev]
            || flux.reg_u != FPr_Dubar[lev-1].RegCount()
            || flux.reg_v != FPr_Dvbar[lev-1].RegCount()) { return false; }
        const MultiFab* src[] = {vec_ubar[lev-1].get(), vec_vbar[lev-1].get(),
            zeta_fill_from_snapshots(lev) ? vec_zeta_crse_old[lev-1].get() : vec_zeta[lev-1].get()};
        for (int n = 0; n < 3; ++n) {
            const auto& cache = cf_2d_cache[lev][n];
            if (!cache.vals || cache.gen.size() != 3) { return false; }
            for (int k = 0; k < 3; ++k) {
                if (cache.gen[k] != gen || cache.time[k] != t_old[lev] || cache.src[k] != src[n]) {
                    return false;
                }
            }
        }
        return true;
    };
    const auto start_ordered = [&] (int next_pair) {
        if (!ordered && next_pair < nfast && local_steps()) {
            Gpu::streamSynchronizeAll();
            single.emplace();
            ordered.emplace();
#ifdef AMREX_USE_CUDA
            // local_steps checked all three cached slots, the parent's
            // registered flux and the absence of any intervening exchange,
            // nudging, river or physical boundary writes on this patch.
            // Width zero sets exactly the exterior normal faces.
            if (lev > 0 && cf_set_width == 0 && cf_fill_all_kcomp && cf_print_iface < 0
                && vec_ubar[lev]->nGrowVect() == IntVect(NGROW,NGROW,0)
                && vec_vbar[lev]->nGrowVect() == IntVect(NGROW,NGROW,0)
                && vec_zeta[lev]->nGrowVect() == IntVect(NGROW+1,NGROW+1,0)) {
                first_replay = next_pair;
            }
#endif
        }
    };
#endif
    for (int my_iif = 0; my_iif < nfast_counter; my_iif++) {
#ifdef AMREX_USE_GPU
        if (my_iif == 0 && nfast > 1) {
            // The first corrector reads the completed predictor, including
            // its boundary data. Keep its own fill in this pair. Passing
            // first_replay by value starts deferred fills only at pair 1.
            advance_2d_onestep(lev, dt_lev, dtfast_lev, my_iif, nfast_counter, first_replay,
                               [&] { start_ordered(1); });
            continue;
        }
        if (my_iif == 1 || my_iif == 2) { start_ordered(my_iif); }
#endif
        advance_2d_onestep(lev, dt_lev, dtfast_lev, my_iif, nfast_counter, first_replay);
    }
#ifdef AMREX_USE_GPU
    if (ordered) {
        Gpu::streamSynchronize();
        ordered.reset();
        single.reset();
    }
#endif

#ifdef REMORA_USE_FUNWAVE_FORT
    MultiFab* mf_rhoS = vec_rhoS[lev].get();
    for ( MFIter mfi(*mf_rhoS, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Box bx = mfi.validbox();
        int ims = bx.smallEnd(0);
        int jms = bx.smallEnd(1);
        int kms = bx.smallEnd(2);
        int ime = bx.bigEnd(0);
        int jme = bx.bigEnd(1);
        int kme = bx.bigEnd(2);

        Array4<Real> const& rho_salt = mf_rhoS->array(mfi);

        funwave_advance_c(rho_salt.dataPtr(), ims, ime, jms, jme, kms, kme);
    }
#endif

    //***************************************************
    //Advance one step of the 3d integrator
    //***************************************************
    advance_3d_ml(lev, dt_lev, wvel_skip_substep(lev, iteration, ncycle));

    // vert_mean_3d has just replaced the depth mean of the fine 3D velocity with the
    // barotropic transport the parent imposed, while its shear is still the profile the
    // parent handed over at the start of the step. Nothing reconciles the two, so the
    // interface carries a depth-uniform offset that AverageDownTo then pushes onto the
    // parent. They stay unreconciled unless this knob is set.
    if (cf_fill_vel_after && lev > 0) {
        FillPatch(lev, time + dt_lev, *xvel_new[lev], xvel_new, xvel_bc(),
                  BdyVars::u, 0, true, true);
        FillPatch(lev, time + dt_lev, *yvel_new[lev], yvel_new, yvel_bc(),
                  BdyVars::v, 0, true, true);
    }

    //***************************************************
    //Hand the completed step to a finer level.
    //***************************************************
    register_coarse_data(lev, time, dt_lev);
}

/**
 * Store this level's old and new state in the coarse/fine fill patchers so the next finer
 * level can interpolate its contact points to its own sub-times.
 *
 * @param[in] lev            level of refinement
 * @param[in] time           simulation time at start of the step just taken
 * @param[in] dt_lev         baroclinic time step at level
 */
void
REMORA::register_coarse_data (int lev, Real time, Real dt_lev)
{
    BL_PROFILE("REMORA::register_coarse_data()");
    // At the end of Advance, once the new state is valid. The parent completes its whole
    // step before any child substep, so {t_old, t_new} brackets every time the child asks for.
    if (lev >= finest_level) { return; }

    // The finer level's cached coarse-fine fills were made from the state replaced here
    if (int(cf_crse_gen.size()) <= lev) { cf_crse_gen.resize(lev+1, 0); }
    ++cf_crse_gen[lev];

    const Periodicity& per = geom[lev].periodicity();

    // The parallel copies inside RegisterCoarseData need filled ghost cells. Each copy
    // reads only its own fields, so all the exchanges are posted together, in flight at
    // once, before the first copy.
    //
    // Most fields already have them, since an exchange followed the last change to their
    // valid cells and only boundary conditions outside the domain have run since:
    // - old u and v, filled in setup_step;
    // - new u and v, ubar and vbar, filled at the end of advance_3d_ml;
    // - w, filled wherever it was formed (wvel_old_current, wvel_current).
    // Only these are exchanged here: the tracers, which advance_3d_ml masks after their
    // fill; w that was not formed; and new u and v when cf_fill_vel_after refills them with
    // their boundary conditions.
    Vector<MultiFab*> to_fill;
    if (cf_width > 0) {
        to_fill.push_back(cons_old[lev]);
        to_fill.push_back(cons_new[lev]);
    }
    if (cf_width >= 0) {
        if (!wvel_old_current[lev]) { to_fill.push_back(zvel_old[lev]); }
        if (!wvel_current[lev])     { to_fill.push_back(zvel_new[lev]); }
        if (cf_fill_vel_after && lev > 0) {
            to_fill.push_back(xvel_new[lev]);
            to_fill.push_back(yvel_new[lev]);
        }
    }
    if (!to_fill.empty()) { amrex::FillBoundary(to_fill, per); }

#ifdef AMREX_USE_GPU
    // All receivers and donors are persistent. With one nonperiodic
    // parent patch the flux and snapshot exchanges have no neighbours.
    // Finish the handoff before the child reads its first time level.
    OrderedPatchLoops handoff(grids[lev].size(), per);
    handoff.start(cf_width >= 0 && !cf_flux_trend && ParallelDescriptor::NProcs() == 1
                  && grids[lev+1].size() == 1 && !geom[lev+1].isAnyPeriodic());
#endif

    if (cf_width > 0) {
        FPr_c[lev].RegisterCoarseData({cons_old[lev], cons_new[lev]}, {time, time + dt_lev});
    }

    if (cf_width >= 0) {
        FPr_u[lev].RegisterCoarseData({xvel_old[lev], xvel_new[lev]}, {time, time + dt_lev});
        FPr_v[lev].RegisterCoarseData({yvel_old[lev], yvel_new[lev]}, {time, time + dt_lev});
        FPr_w[lev].RegisterCoarseData({zvel_old[lev], zvel_new[lev]}, {time, time + dt_lev});

        // ubar and vbar carry their time levels as components of one MultiFab, so there is
        // no old/new pair. These serve the tangential and interior contact points; the
        // normal ones on the interface come from the mass flux below.
        FPr_ubar[lev].RegisterCoarseData({vec_ubar[lev].get(), vec_ubar[lev].get()},
                                         {time, time + dt_lev});
        FPr_vbar[lev].RegisterCoarseData({vec_vbar[lev].get(), vec_vbar[lev].get()},
                                         {time, time + dt_lev});

        // ROMS uses only the newest flux record unless TIME_INTERP_FLUX is defined
        // (nesting.F): holding the step average constant over the child's substeps conserves
        // mass across the parent interval, interpolating between two averages does not.
        store_2d_flux(lev, dt_lev);

        const bool use_old_flux = time_interp_flux || cf_flux_trend;
        MultiFab* Du_old = use_old_flux ? vec_Dubar_old[lev].get() : vec_Dubar_new[lev].get();
        MultiFab* Dv_old = use_old_flux ? vec_Dvbar_old[lev].get() : vec_Dvbar_new[lev].get();

        // Without the old flux Du_old is Dubar_new itself and needs no second exchange
        Vector<MultiFab*> flux = {vec_Dubar_new[lev].get(), vec_Dvbar_new[lev].get()};
        if (use_old_flux) {
            flux.push_back(Du_old);
            flux.push_back(Dv_old);
        }
        amrex::FillBoundary(flux, per);
        if (cf_flux_trend) {
            register_flux_trend(lev, time, dt_lev, FPr_Dubar[lev], *Du_old, *vec_Dubar_new[lev]);
            register_flux_trend(lev, time, dt_lev, FPr_Dvbar[lev], *Dv_old, *vec_Dvbar_new[lev]);
        } else {
            FPr_Dubar[lev].RegisterCoarseData({Du_old, vec_Dubar_new[lev].get()},
                                              {time, time + dt_lev});
            FPr_Dvbar[lev].RegisterCoarseData({Dv_old, vec_Dvbar_new[lev].get()},
                                              {time, time + dt_lev});
        }

        // The free surface has no old/new pair above, so the generic FillPatch hands a
        // subcycled child this level's state frozen at the end of the step, for every substep.
        // ROMS's put_refine2d interpolates the donor between two stored snapshots onto the
        // child's own time, so keep the pair it needs. Zt_avg1 is the end-of-step surface and
        // set_zeta_to_Ztavg puts it in every leapfrog component, so broadcasting it to all
        // three matches both what ROMS stores and what the child reads, whichever component
        // its own knew names.
        if (cf_time_interp_zeta) {
            roll_2d_snapshot(vec_zeta_crse_old, vec_zeta_crse_new, lev,
                             *vec_Zt_avg1[lev], *vec_zeta[lev]);
        }
    }
}

/**
 * Roll a two-snapshot history of one level's end-of-step 2D state: the previous "new" becomes
 * "old" and src becomes the new one, so the pair brackets [t_old, t_new] of the step just
 * taken. src has one component and is broadcast to all of them. On the first call, and
 * whenever the level's layout changes, both snapshots are set to src, making the child's time
 * interpolation a no-op for that step rather than reading uninitialised data -- the same
 * special case ROMS takes when RollingIndex is still zero.
 *
 * @param[inout] old_v   the older snapshot, one entry per level
 * @param[inout] new_v   the newer snapshot, one entry per level
 * @param[in]    lev     level of refinement
 * @param[in]    src     end-of-step value to store, single component
 * @param[in]    like    MultiFab whose layout, component count and ghost width to match
 */
void
REMORA::roll_2d_snapshot (Vector<std::unique_ptr<MultiFab>>& old_v,
                          Vector<std::unique_ptr<MultiFab>>& new_v,
                          int lev, const MultiFab& src, const MultiFab& like)
{
    BL_PROFILE("REMORA::roll_2d_snapshot()");
    if (int(old_v.size()) <= lev) { old_v.resize(lev+1); }
    if (int(new_v.size()) <= lev) { new_v.resize(lev+1); }

    const int ncomp = like.nComp();
    const IntVect ng = like.nGrowVect();
    const bool fresh = !new_v[lev] || new_v[lev]->boxArray() != like.boxArray()
                       || new_v[lev]->DistributionMap() != like.DistributionMap();

    if (fresh) {
        old_v[lev].reset(new MultiFab(like.boxArray(), like.DistributionMap(), ncomp, ng));
        new_v[lev].reset(new MultiFab(like.boxArray(), like.DistributionMap(), ncomp, ng));
    }

#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion() && Gpu::inStreamOrderedRegion() && ParallelDescriptor::NProcs() == 1
        && like.boxArray().size() == 1 && !geom[lev].isAnyPeriodic()
        && src.boxArray() == like.boxArray() && ng.allLE(src.nGrowVect())) {
        // Each cell owns both snapshots, including the entire halo.
        const auto old = old_v[lev]->array(0);
        const auto next = new_v[lev]->array(0);
        const auto value = src.const_array(0);
        ParallelFor(amrex::grow(like.boxArray()[0], ng),
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            const Real x = value(i,j,k);
            for (int n = 0; n < ncomp; ++n) {
                old(i,j,k,n) = fresh ? x : next(i,j,k,n);
                next(i,j,k,n) = x;
            }
        });
        return;
    }
#endif

    if (!fresh) {
        MultiFab::Copy(*old_v[lev], *new_v[lev], 0, 0, ncomp, ng);
    }

    // src carries one component; every component of the snapshot gets it
    for (int n = 0; n < ncomp; ++n) {
        MultiFab::Copy(*new_v[lev], src, 0, n, 1, amrex::min(ng, src.nGrowVect()));
    }
    new_v[lev]->FillBoundary(geom[lev].periodicity());

    if (fresh) {
        MultiFab::Copy(*old_v[lev], *new_v[lev], 0, 0, ncomp, ng);
    }
}
