#include "LaxFr_cpu.h"

namespace gasdyn1d
{
    void SolveLaxFrCpu(CPUGrid<REAL>& grid, REAL T_end, REAL CFL)
    {
        REAL t = ZERO;
        while (t < T_end) {
            REAL dt = grid.ComputeCourantDt(CFL);
            if (t + dt > T_end)
                dt = T_end - t;
            grid.SetDt(dt);
            grid.LaxFrStep();
            t += dt;
        }
    }
}
