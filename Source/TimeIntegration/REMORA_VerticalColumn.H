#ifndef REMORA_VERTICAL_COLUMN_H_
#define REMORA_VERTICAL_COLUMN_H_

#include <REMORA_Constants.H>
#include <AMReX_GpuQualifiers.H>
#include <cmath>

namespace remora_column {

using amrex::Real;

// One row of the implicit parabolic-spline viscosity solve. Only the
// final RHS operation depends on the transported field. This lets two
// tracers with exactly equal coefficients share one factorization.
struct Factors
{
    Real fc, inv, cf;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    Real apply (Real gam, Real lower, Real upper, Real prev_dc) const noexcept
    {
        return inv * (upper - gam * lower - fc * prev_dc);
    }
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Factors factor (Real dt, Real gam, Real h0, Real h1, Real a0, Real a1, Real a2,
                Real prev_cf) noexcept
{
    const Real sixth = one / Real(6.0);
    const Real fc = sixth * h0 - dt * a0 / h0;
    const Real cc = sixth * h1 - dt * a2 / h1;
    const Real bc = third * (h0 + h1) + dt * a1 * (gam * (one / h0) + (one / h1));
    const Real inv = one / (bc - fc * prev_cf);
    return {fc, inv, cc*inv};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void eliminate (Real dt, Real gam, Real h0, Real h1, Real a0, Real a1, Real a2,
                Real lower, Real upper, Real prev_cf, Real prev_dc, Real& cf, Real& dc) noexcept
{
    const Factors row = factor(dt, gam, h0, h1, a0, a1, a2, prev_cf);
    cf = row.cf;
    dc = row.apply(gam, lower, upper, prev_dc);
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
