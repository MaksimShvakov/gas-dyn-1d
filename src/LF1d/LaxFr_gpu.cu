#include "LaxFr_gpu.h"

namespace gasdyn1d
{
    template <class T>  static constexpr T GPU_ZERO = static_cast<T>(0.0);
    template <class T>  static constexpr T GPU_HALF = static_cast<T>(0.5);
    template <class T>  static constexpr T GPU_ONE  = static_cast<T>(1.0);
    template <class T>  static constexpr T GPU_TWO  = static_cast<T>(2.0);

    // =========================================================================
    // __device__ функции — вызываются на гпу и выполняются на гпу
    // =========================================================================

    __device__ REAL GetPressureFromConserved(REAL U_mass, REAL U_imp, REAL U_en, REAL gamma_val)
    {
        return (gamma_val - GPU_ONE<REAL>) * (U_en - GPU_HALF<REAL> * U_imp * U_imp / U_mass);
    }

    __device__ REAL GetSoundSpeed(REAL U_mass, REAL U_imp, REAL U_en, REAL gamma_val)
    {
        const REAL p = GetPressureFromConserved(U_mass, U_imp, U_en, gamma_val);
        return sqrt(gamma_val * p / U_mass);
    }

    __device__ void GetConservativeFlux(REAL U_mass, REAL U_imp, REAL U_en, REAL gamma_val,
                                        REAL& F_mass, REAL& F_imp, REAL& F_en)
    {
        const REAL p = GetPressureFromConserved(U_mass, U_imp, U_en, gamma_val);
        const REAL u = U_imp / U_mass;
        F_mass = U_imp;
        F_imp  = U_imp * u + p;
        F_en   = u * (U_en + p);
    }

    // =========================================================================
    // __global__ - функции вызываются на цпу и выполняются на гпу.
    // =========================================================================

    // Шаг Лакса-Фридрихса: один поток = одна физическая ячейка (i = 1..nx)
    __global__ void kernel_LaxFrStep(const GPUGrid<REAL> gpu_grid, REAL coeff)
    {
        int nx = gpu_grid.nx;
        const REAL * __restrict__ U_mass  = gpu_grid.U_mass;
        const REAL * __restrict__ U_imp   = gpu_grid.U_imp;
        const REAL * __restrict__ U_en    = gpu_grid.U_en;
        REAL * __restrict__       new_mass = gpu_grid.new_mass;
        REAL * __restrict__       new_imp  = gpu_grid.new_imp;
        REAL * __restrict__       new_en   = gpu_grid.new_en;
        const REAL * __restrict__ gamma   = gpu_grid.gamma;
        const int tid = blockIdx.x * blockDim.x + threadIdx.x + 1;
        if (tid > nx) return;

        REAL Fm_L, Fi_L, Fe_L, Fm_R, Fi_R, Fe_R;
        GetConservativeFlux(U_mass[tid-1], U_imp[tid-1], U_en[tid-1], gamma[tid-1], Fm_L, Fi_L, Fe_L);
        GetConservativeFlux(U_mass[tid+1], U_imp[tid+1], U_en[tid+1], gamma[tid+1], Fm_R, Fi_R, Fe_R);

        new_mass[tid] = GPU_HALF<REAL>*(U_mass[tid-1] + U_mass[tid+1]) - coeff*(Fm_R - Fm_L);
        new_imp[tid]  = GPU_HALF<REAL>*(U_imp[tid-1]  + U_imp[tid+1])  - coeff*(Fi_R - Fi_L);
        new_en[tid]   = GPU_HALF<REAL>*(U_en[tid-1]   + U_en[tid+1])   - coeff*(Fe_R - Fe_L);
    }

    // гу для одного массива: только 1 поток
    template <class T>
    __global__ void kernel_ApplyBC(T* arr, int nx)
    {
        arr[0]    = arr[1];
        arr[nx+1] = arr[nx];
    }

    // Заполнить массив суммой скоростей speeds[i] = |u_i| + c_i (нужен для определения шага по Куранту)
    // один поток = одна ячейка 0..nx-1
    template <class T>
    __global__ void GetSpeedsForCFL(const GPUGrid<T> gpu_grid, T* __restrict__ speeds)
    {
        int nx = gpu_grid.nx;
        const T * __restrict__ U_mass = gpu_grid.U_mass;
        const T * __restrict__ U_imp  = gpu_grid.U_imp;
        const T * __restrict__ U_en   = gpu_grid.U_en;
        const T * __restrict__ gamma  = gpu_grid.gamma;
        const int tid= blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= nx) return;
        const int j = tid + 1;
        speeds[tid] = abs(U_imp[j] / U_mass[j])
                  + GetSoundSpeed(U_mass[j], U_imp[j], U_en[j], gamma[j]);
    }

    // =========================================================================
    // __host__ функции — вызываются на цпу и выполняются на цпу
    // Настраивают размеры cuda сетки/блоков и вызывают ядра
    // =========================================================================

    void RunApplyBC(GPUGrid<REAL>& grid)
    {
        kernel_ApplyBC<<<1, 1>>>(grid.U_mass, grid.nx);
        kernel_ApplyBC<<<1, 1>>>(grid.U_imp,  grid.nx);
        kernel_ApplyBC<<<1, 1>>>(grid.U_en,   grid.nx);
        kernel_ApplyBC<<<1, 1>>>(grid.gamma,  grid.nx);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __host__ REAL RunComputeCourantDt(const GPUGrid<REAL>& gpu_grid, int BLOCK_SIZE, REAL CFL)
    {
        if (BLOCK_SIZE > gpu_grid.nx)
            ComplainAndExit("BLOCK_SIZE is greater than xcells of problem. Reduce the BLOCK_SIZE\n");

        REAL* d_speeds = nullptr;
        CUDA_CHECK(cudaMalloc(&d_speeds, gpu_grid.nx * sizeof(REAL)));

        int num_blocks = (gpu_grid.nx + BLOCK_SIZE - 1) / BLOCK_SIZE;
        dim3 grid_sz(num_blocks, 1, 1);
        dim3 block_sz(BLOCK_SIZE, 1, 1);

        GetSpeedsForCFL<<<grid_sz, block_sz>>>(gpu_grid, d_speeds);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<REAL> h_speeds(gpu_grid.nx);
        CUDA_CHECK(cudaMemcpy(h_speeds.data(), d_speeds, gpu_grid.nx * sizeof(REAL), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_speeds));

        const REAL max_speed = *std::max_element(h_speeds.begin(), h_speeds.end());
        return CFL * gpu_grid.dx / max_speed;
    }

    void RunLaxFrStep(GPUGrid<REAL>& gpu_grid, int BLOCK_SIZE)
    {
        const REAL coeff = gpu_grid.dt / (static_cast<REAL>(2.0) * gpu_grid.dx);
        int num_blocks = (gpu_grid.nx + BLOCK_SIZE - 1) / BLOCK_SIZE;
        dim3 grid_sz(num_blocks, 1, 1);
        dim3 block_sz(BLOCK_SIZE, 1, 1);

        kernel_LaxFrStep<<<grid_sz, block_sz>>>(gpu_grid, coeff);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::swap(gpu_grid.U_mass, gpu_grid.new_mass);
        std::swap(gpu_grid.U_imp,  gpu_grid.new_imp);
        std::swap(gpu_grid.U_en,   gpu_grid.new_en);

        RunApplyBC(gpu_grid);
    }

    // =========================================================================
    // Временной цикл c решением 1D задачи газовой динамики схемой Лакса-Фридрихса
    // =========================================================================

    void SolveLaxFrGpu(GPUGrid<REAL>& gpu_grid, REAL T_end, REAL CFL, int BLOCK_SIZE)
    {
        REAL t = GPU_ZERO<REAL>;
        while (t < T_end) {
            REAL dt = RunComputeCourantDt(gpu_grid, BLOCK_SIZE, CFL);
            if (t + dt > T_end)
                dt = T_end - t;
            gpu_grid.dt = dt;
            RunLaxFrStep(gpu_grid, BLOCK_SIZE);
            t += dt;
        }
    }
}
