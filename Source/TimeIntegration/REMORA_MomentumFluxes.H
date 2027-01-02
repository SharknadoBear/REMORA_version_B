#ifndef REMORA_MOMENTUM_FLUXES_H_
#define REMORA_MOMENTUM_FLUXES_H_

#include <REMORA.H>
#include "REMORA_TracerFluxes.H"

namespace remora_momentum {

/** Horizontal momentum advection at rho points and C-grid corners. */
struct UpstreamFlux
{
    amrex::Array4<amrex::Real const> uold, vold, Huon, Hvom;
    amrex::Dim3 dlo, dhi;
    bool is_periodic_in_x, is_periodic_in_y;
    int nrhs;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real UFx (int i, int j, int k) const noexcept
    {
        using amrex::Real;
        constexpr Real Gadv = Real(-0.25);
        Real cff1 = uold(i,j,k,nrhs)+uold(i+1,j,k,nrhs);

        Real uxx_i   = uold(i-1,j,k,nrhs)-two*uold(i  ,j,k,nrhs)+uold(i+1,j,k,nrhs);
        Real uxx_ip1 = uold(i  ,j,k,nrhs)-two*uold(i+1,j,k,nrhs)+uold(i+2,j,k,nrhs);
        // Upwinding

        Real Huxx_i   = Huon(i-1,j,k)-two*Huon(i  ,j,k)+Huon(i+1,j,k);
        Real Huxx_ip1 = Huon(i  ,j,k)-two*Huon(i+1,j,k)+Huon(i+2,j,k);

        if (i == dlo.x && !is_periodic_in_x) {
            uxx_i = uxx_ip1;
            Huxx_i = Huxx_ip1;
        }
        else if (i == dhi.x && !is_periodic_in_x) {
            uxx_ip1 = uxx_i;
            Huxx_ip1 = Huxx_i;
        }

        Real cff = (cff1 > zero) ? uxx_i : uxx_ip1;

        Real Huon_avg = (Huon(i,j,k) + Huon(i+1,j,k));

        return Real(0.25)*(cff1+Gadv*cff) * ( Huon_avg + Real(0.5)*Gadv*(Huxx_i + Huxx_ip1) );
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real UFe (int i, int j, int k) const noexcept
    {
        using amrex::Real;
        constexpr Real Gadv = Real(-0.25);
        Real cff1 = uold(i,j,k,nrhs) + uold(i  ,j-1,k,nrhs);
        Real cff2 = Hvom(i,j,k)      + Hvom(i-1,j  ,k);

        Real uee_jm1 = uold(i,j-2,k,nrhs) - two*uold(i,j-1,k,nrhs) + uold(i  ,j,k,nrhs);
        Real uee_j   = uold(i,j-1,k,nrhs) - two*uold(i,j  ,k,nrhs) + uold(i,j+1,k,nrhs);

        if (j == dlo.y and !is_periodic_in_y) {
            uee_jm1 = uee_j;
        } else if (j == dhi.y+1 and !is_periodic_in_y) {
            uee_j = uee_jm1;
        }

        // Upwinding
        Real cff = (cff2 > zero) ?  uee_jm1 : uee_j;

        Real Hvxx_i   = Hvom(i-1,j,k)-Real(2.0)*Hvom(i  ,j,k)+Hvom(i+1,j,k);
        Real Hvxx_im1 = Hvom(i-2,j,k)-Real(2.0)*Hvom(i-1,j,k)+Hvom(i  ,j,k);

        return Real(0.25) * (cff1+Gadv*cff)* (cff2+Gadv*Real(0.5)*(Hvxx_i + Hvxx_im1));
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real VFx (int i, int j, int k) const noexcept
    {
        using amrex::Real;
        constexpr Real Gadv = Real(-0.25);
        Real cff1 = vold(i,j,k,nrhs) + vold(i-1,j  ,k,nrhs);
        Real cff2 = Huon(i,j,k)      + Huon(i  ,j-1,k);

        Real vxx_im1 = vold(i-2,j,k,nrhs)-Real(2.0)*vold(i-1,j,k,nrhs)+vold(i  ,j,k,nrhs);
        Real vxx_i   = vold(i-1,j,k,nrhs)-Real(2.0)*vold(i  ,j,k,nrhs)+vold(i+1,j,k,nrhs);

        if (i == dlo.x and !is_periodic_in_x) {
            vxx_im1 = vxx_i;
        } else if (i == dhi.x+1 and !is_periodic_in_x) {
            vxx_i = vxx_im1;
        }

        // Upwinding
        Real cff = (cff2 > zero) ? vxx_im1 : vxx_i;


        Real Huee_j   = Huon(i,j-1,k)-Real(2.0)*Huon(i,j  ,k)+Huon(i,j+1,k);
        Real Huee_jm1 = Huon(i,j-2,k)-Real(2.0)*Huon(i,j-1,k)+Huon(i,j  ,k);

        return Real(0.25)*(cff1+Gadv*cff)* (cff2+Gadv*Real(0.5)*(Huee_j + Huee_jm1));
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real VFe (int i, int j, int k) const noexcept
    {
        using amrex::Real;
        constexpr Real Gadv = Real(-0.25);
        Real cff1=vold(i,j,k,nrhs)+vold(i,j+1,k,nrhs);

        // Upwinding
        Real vee_j    = vold(i,j-1,k,nrhs)-Real(2.0)*vold(i,j  ,k,nrhs)+ vold(i,j+1,k,nrhs);
        Real vee_jp1  = vold(i,j  ,k,nrhs)-Real(2.0)*vold(i,j+1,k,nrhs)+ vold(i,j+2,k,nrhs);

        Real Hvee_j   = Hvom(i,j-1,k)-Real(2.0)*Hvom(i,j  ,k)+Hvom(i,j+1,k);
        Real Hvee_jp1 = Hvom(i,j  ,k)-Real(2.0)*Hvom(i,j+1,k)+Hvom(i,j+2,k);

        if (j == dlo.y and !is_periodic_in_y) {
            vee_j = vee_jp1;
            Hvee_j = Hvee_jp1;
        }
        else if (j == dhi.y and !is_periodic_in_y) {
            vee_jp1 = vee_j;
            Hvee_jp1 = Hvee_j;
        }
        Real cff = (cff1 > zero) ? vee_j : vee_jp1;

        return Real(0.25) * (cff1+Gadv*cff) * ( Hvom(i,j  ,k)+ Hvom(i,j+1,k) + Real(0.5) * Gadv * (Hvee_j + Hvee_jp1) );
    }
};

#ifdef AMREX_USE_CUDA
/** Subtract the advective divergence and integrate in the original bottom-up order. */
template <int Dir, bool Horizontal>
inline void
integrate_momentum (amrex::Box const& box, amrex::Array4<amrex::Real const> const& q,
                    amrex::Array4<amrex::Real> const& rhs, amrex::Array4<amrex::Real> const& force,
                    amrex::Array4<amrex::Real const> const& fx, amrex::Array4<amrex::Real const> const& fy,
                    amrex::Array4<amrex::Real const> const& W, amrex::Array4<amrex::Real const> const& area,
                    amrex::Array4<amrex::Real const> const& top, amrex::Array4<amrex::Real const> const& bottom,
                    int nrhs, int N)
{
    using namespace amrex;
    ParallelFor(makeSlab(box,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        constexpr int x = Dir == 0, y = Dir == 1;
        constexpr Real a = Real(9.0)/Real(16.0), b = Real(1.0)/Real(16.0);
        Real total = force(i,j,0);
        Real low = zero;
        const Real weight = area(i,j,0);
        // Traverse the column with a four-point window. The caller guarantees
        // N >= 2. Repeat the end sample at the bed and at the surface.
        Real center = q(i,j,0,nrhs);
        Real below = center;
        Real next = q(i,j,1,nrhs);
        for (int k = 0; k <= N; ++k) {
            const int z = k+1;
            Real high = zero;
            if (z <= N) {
                const Real above = z == N ? next : q(i,j,z+1,nrhs);
                const Real speed = a*(center+next) - b*(below+above);
                below = center;
                center = next;
                next = above;
                const Real flow = a*(W(i,j,z)+W(i-x,j-y,z))
                                - b*(W(i+x,j+y,z)+W(i-2*x,j-2*y,z));
                high = remora_tracer::rounded_product(speed, flow);
            }
            Real r = rhs(i,j,k,nrhs);
            // Horizontal is a template parameter. An ordinary if also lets
            // NVCC capture the two face views in this device lambda.
            if (Horizontal) {
                const Real dx = fx(i+y,j,k)-fx(i-x,j,k);
                const Real dy = fy(i,j+x,k)-fy(i,j-y,k);
                r -= dx+dy;
            }
            r -= high-low;
            rhs(i,j,k,nrhs) = r;
            total += r;
            const Real wind = (k == N) ? top(i,j,0)*weight : zero;
            const Real drag = (k == 0) ? -bottom(i,j,0)*weight : zero;
            total += wind+drag;
            low = high;
        }
        force(i,j,0) = total;
    });
}
#endif

} // namespace remora_momentum
#endif
