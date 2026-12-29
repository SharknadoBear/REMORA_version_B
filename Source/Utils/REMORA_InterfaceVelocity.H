#ifndef REMORA_INTERFACEVELOCITY_H_
#define REMORA_INTERFACEVELOCITY_H_

#include <AMReX_Array4.H>
#include <AMReX_Math.H>
#include <limits>

namespace remora_boundary {
/** \brief Apply the parent's flux to one fine face using the two adjacent surface values.
 * A nonpositive depth leaves the interpolated velocity in place.
 */
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void apply_transport (amrex::Real& velocity, amrex::Array4<amrex::Real const> const& flux,
                      amrex::Array4<amrex::Real const> const& mask, int i, int j,
                      amrex::Real h0, amrex::Real z0, amrex::Real h1, amrex::Real z1) noexcept
{
    using amrex::Real;
    const Real D = Real(0.5) * (h0 + z0 + h1 + z1);
    if (D <= Real(0.0)) { return; }

    // A vectorized CPU loop can evaluate this expression on inactive faces.
    // Floor |D| to keep the division valid there as well.
    velocity = flux(i,j,0) / amrex::max(amrex::Math::abs(D), std::numeric_limits<Real>::min())
             * mask(i,j,0);
}
}
#endif
