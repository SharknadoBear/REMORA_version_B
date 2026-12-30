#ifndef REMORA_BOUNDARY_CORNERS_H_
#define REMORA_BOUNDARY_CORNERS_H_

#include <AMReX_GpuLaunch.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <REMORA_IndexDefines.H>

namespace remora_boundary {

// Narrow horizontal strips expose few thread blocks at the volume launch
// size. Use one warp on CUDA. The host overload ignores the block size.
#if defined(AMREX_USE_GPU) && !defined(AMREX_USE_CUDA)
inline constexpr int strip_threads = AMREX_GPU_MAX_THREADS;
#else
inline constexpr int strip_threads = 32;
#endif

/** \brief Conditions that assign the normal velocity on a domain face before the file fill. */
inline bool sets_face (int type)
{
    return type == REMORABCType::ext_dir || type == REMORABCType::foextrap
        || type == REMORABCType::orlanski_rad;
}

/** \brief Conditions that also copy or reflect the normal velocity into ghost cells. */
inline bool sets_ghost (int type)
{
    return sets_face(type) || type == REMORABCType::clamped
        || type == REMORABCType::reflect_even || type == REMORABCType::reflect_odd;
}

#ifdef AMREX_USE_GPU
// For prescribed normal velocity both the face and its exterior rows
// read only the imposed value and the mask. Keep the two distinct box
// extents (the face may extend past the ghost strip at a box boundary).
template <int Dir>
inline void prescribed_normal (amrex::Box const& lo, amrex::Box const& lo_ghost,
                               amrex::Box const& hi, amrex::Box const& hi_ghost,
                               amrex::Array4<amrex::Real> const& dest,
                               amrex::Array4<amrex::Real const> const& mask,
                               amrex::GpuArray<amrex::Real,6> const* vals)
{
    using namespace amrex;
    const GpuArray<Box,4> boxes{lo,lo_ghost,hi,hi_ghost};
    GpuArray<Long,4> ends{};
    Long count = 0;
    for (int b = 0; b < 4; ++b) {
        if (boxes[b].ok()) { count += boxes[b].numPts(); }
        ends[b] = count;
    }
    if (!count) { return; }
    ParallelFor<strip_threads>(count, [=] AMREX_GPU_DEVICE (Long p)
    {
        int b = 0;
        while (p >= ends[b]) { ++b; }
        const auto iv = boxes[b].atOffset(p - (b == 0 ? 0 : ends[b-1]));
        dest(iv[0],iv[1],iv[2]) = (*vals)[Dir + (b < 2 ? 0 : 3)] * mask(iv[0],iv[1],0);
    });
}
#endif

/** \brief Average the two adjacent sides at each enabled corner, after both sides are set.
 *
 * @param[inout] a      component to fill
 * @param[in   ] boxes  southwest, northwest, southeast and northeast, empty where disabled
 * @param[in   ] ilo    first interior column
 * @param[in   ] ihi    last interior column
 * @param[in   ] jlo    first interior row
 * @param[in   ] jhi    last interior row
 */
inline void fill_corners (amrex::Array4<amrex::Real> const& a,
                          amrex::GpuArray<amrex::Box,4> const& boxes,
                          int ilo, int ihi, int jlo, int jhi)
{
    using namespace amrex;
#ifdef AMREX_USE_GPU
    // Each corner reads only the adjacent strips. If a very narrow domain puts
    // a source in another corner, retain the original sequential order below.
    if (Gpu::inLaunchRegion() && ilo <= ihi && jlo <= jhi) {
        GpuArray<Long,4> ends{};
        Long count = 0;
        for (int b = 0; b < 4; ++b) {
            if (boxes[b].ok()) { count += boxes[b].numPts(); }
            ends[b] = count;
        }
        if (count == 0) { return; }
        ParallelFor<strip_threads>(count, [=] AMREX_GPU_DEVICE (Long p)
        {
            int b = 0;
            while (p >= ends[b]) { ++b; }
            const auto iv = boxes[b].atOffset(p - (b == 0 ? 0 : ends[b-1]));
            const int i = iv[0], j = iv[1], k = iv[2];
            a(i,j,k) = Real(0.5) * (a(i, (b%2 == 0) ? jlo : jhi, k)
                                    + a((b < 2) ? ilo : ihi, j, k));
        });
        return;
    }
#endif
    for (int b = 0; b < 4; ++b) {
        if (!boxes[b].ok()) { continue; }
        const int ix = b < 2 ? ilo : ihi;
        const int jy = b%2 == 0 ? jlo : jhi;
        ParallelFor(boxes[b], [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            a(i,j,k) = Real(0.5) * (a(i,jy,k) + a(ix,j,k));
        });
    }
}

}
#endif
