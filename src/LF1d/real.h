#ifndef GASDYN1D_REAL_H
#define GASDYN1D_REAL_H

namespace gasdyn1d
{
    typedef float REAL;

    inline constexpr REAL ZERO = static_cast<REAL>(0.0);
    inline constexpr REAL ONE  = static_cast<REAL>(1.0);
    inline constexpr REAL TWO  = static_cast<REAL>(2.0);
    inline constexpr REAL HALF = static_cast<REAL>(0.5);
}

#endif // GASDYN1D_REAL_H
