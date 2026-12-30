#ifndef REMORA_VERTICAL_COLUMN_H_
#define REMORA_VERTICAL_COLUMN_H_

#include <REMORA_Constants.H>
#include <AMReX_GpuQualifiers.H>
#include <cmath>

namespace remora_column {

using amrex::Real;

// One row of the implicit parabolic-spline viscosity solve. The arguments
// below are the two adjacent cell thicknesses, the viscosities at the
// three surrounding interfaces and the two input values. Both sweep
// implementations use the same order of multiplication and division.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void eliminate (Real dt, Real gam, Real h0, Real h1, Real a0, Real a1, Real a2,
                Real lower, Real upper, Real prev_cf, Real prev_dc, Real& cf, Real& dc) noexcept
{
    const Real sixth = one / Real(6.0);
    const Real fc = sixth * h0 - dt * a0 / h0;
    const Real cc = sixth * h1 - dt * a2 / h1;
    const Real bc = third * (h0 + h1) + dt * a1 * (gam * (one / h0) + (one / h1));
    const Real inv = one / (bc - fc * prev_cf);
    cf = cc * inv;
    dc = inv * (upper - gam * lower - fc * prev_dc);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real divergence (Real flux_top, Real dc, Real ak_bot) noexcept
{
#if defined(__CUDA_ARCH__)
    // The separate CUDA sweep rounds the top flux, then contracts
    // the bottom product with the subtraction. Keep that order even
    // when the next level reuses this interface as its top flux.
    return std::fma(-dc, ak_bot, flux_top);
#else
    return flux_top - dc * ak_bot;
#endif
}

} // namespace remora_column

#endif
