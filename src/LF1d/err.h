#ifndef GASDYN1D_ERR_H
#define GASDYN1D_ERR_H
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef GASDYN1D_USE_CUDA
#include <source_location>
#include <cuda_runtime.h>
#endif

namespace gasdyn1d
{
    inline void ComplainAndExit(const std::string& msg)
    {
        throw std::runtime_error(msg.c_str());
    }

    inline void Message(const std::string& msg)
    {
        std::cout << msg;
        std::cout.flush();
    }

#ifdef GASDYN1D_USE_CUDA
    inline void CheckCUDA(cudaError_t err,
        std::source_location loc = std::source_location::current())
    {
        if (err != cudaSuccess)
        {
            std::ostringstream ss;
            ss << "CUDA Runtime Error at: "
               << loc.file_name() << ":" << loc.line() << "\n"
               << "Message: '" << cudaGetErrorString(err)
               << "', caller: '" << loc.function_name() << "'";
            ComplainAndExit(ss.str());
        }
    }
#define CUDA_CHECK(call) ::gasdyn1d::CheckCUDA(call)
#endif
}

#endif // GASDYN1D_ERR_H
