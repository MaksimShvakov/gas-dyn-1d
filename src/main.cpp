#include <iostream>
#include <chrono>
#include <fmt/format.h>
#include "LF1d/LaxFr_cpu.h"
#ifdef GASDYN1D_USE_CUDA
#include "LF1d/LaxFr_gpu.h"
#endif
#ifndef GASDYN1D_OUTPUT_DIR
#define GASDYN1D_OUTPUT_DIR "output"
#endif

using namespace gasdyn1d;

int main()
{
    // -------------------------------------------------------------------------
    // Классическая задача Сода
    // -------------------------------------------------------------------------
    // Параметры сетки
    constexpr int  nx      = 8192; //больше чем достаточно, чтобы чуть нагрузить процессоры
    constexpr REAL xmin    = ZERO;
    constexpr REAL xmax    = ONE;
    constexpr int  split_i = nx / 2;

    // Параметры расчёта
    constexpr REAL T_end      = REAL(0.2);
    constexpr REAL CFL        = REAL(0.5);
    constexpr int  BLOCK_SIZE = 256;

    // Начальные условия задачи Сода
    constexpr REAL rho_L = ONE,        rho_R = REAL(0.125);
    constexpr REAL vx_L  = ZERO,       vx_R  = ZERO;
    constexpr REAL p_L   = ONE,        p_R   = REAL(0.1);
    constexpr REAL gamma = REAL(1.4);

    // -------------------------------------------------------------------------
    // стресс-тест
    // -------------------------------------------------------------------------
    // constexpr int  nx      = 262144;
    // constexpr REAL xmin    = REAL(-10.0);
    // constexpr REAL xmax    = REAL(10.0);
    // constexpr int  split_i = nx / 2;

    // constexpr REAL T_end   = REAL(2.0);
    // constexpr REAL CFL     = REAL(0.5);
    // constexpr int  BLOCK_SIZE = 256;

    // constexpr REAL rho_L = ONE,        rho_R = REAL(0.125);
    // constexpr REAL vx_L  = ZERO,       vx_R  = ZERO;
    // constexpr REAL p_L   = ONE,        p_R   = REAL(0.1);
    // constexpr REAL gamma  = REAL(1.4);

    // constexpr int  nx      = 524288;
    // constexpr REAL xmin    = REAL(-10.0);
    // constexpr REAL xmax    = REAL(10.0);
    // constexpr int  split_i = nx / 2;

    // constexpr REAL T_end   = REAL(2.0);
    // constexpr REAL CFL     = REAL(0.45);
    // constexpr int  BLOCK_SIZE = 256;

    // constexpr REAL rho_L = REAL(1.0);
    // constexpr REAL vx_L  = REAL(2.0);
    // constexpr REAL p_L   = REAL(1.0);

    // constexpr REAL rho_R = REAL(1.0);
    // constexpr REAL vx_R  = REAL(-2.0);
    // constexpr REAL p_R   = REAL(1.0);

    // constexpr REAL gamma  = REAL(1.4);

    CPUGrid<REAL> init_grid(nx, xmin, xmax);
    init_grid.PutConstant(Component::GAMMA, gamma);
    init_grid.Put2layers(Component::RHO, split_i, rho_L, rho_R);
    init_grid.Put2layers(Component::VX,  split_i, vx_L,  vx_R);
    init_grid.Put2layers(Component::P,   split_i, p_L,   p_R);
    init_grid.InitConserved();

    // -------------------------------------------------------------------------
    // CPU расчёт
    // -------------------------------------------------------------------------
    {
        CPUGrid<REAL> grid_cpu = init_grid;

        Message("=== CPU: начало расчёта ===\n");
        auto t0 = std::chrono::high_resolution_clock::now();
        SolveLaxFrCpu(grid_cpu, T_end, CFL);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt_cpu = t1 - t0;
        Message(fmt::format("=== CPU: конец расчёта, время: {:.5g} с ===\n", dt_cpu.count()));

        grid_cpu.ConservativeToPrimitive();
        grid_cpu.SavePrimitiveBinary(std::string(GASDYN1D_OUTPUT_DIR) + "/sod_cpu");
    }

#ifdef GASDYN1D_USE_CUDA
    // -------------------------------------------------------------------------
    // GPU расчёт
    // -------------------------------------------------------------------------
    {
        GPUGrid<REAL> gpu_grid;
        Allocate(gpu_grid, nx, xmin, xmax);
        CopyToDevice(init_grid, gpu_grid);

        Message("=== GPU: начало расчёта ===\n");
        auto t0 = std::chrono::high_resolution_clock::now();
        SolveLaxFrGpu(gpu_grid, T_end, CFL, BLOCK_SIZE);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt_gpu = t1 - t0;
        Message(fmt::format("=== GPU: конец расчёта, время: {:.5g} с ===\n", dt_gpu.count()));

        CPUGrid<REAL> grid_gpu_result(nx, xmin, xmax);
        grid_gpu_result.PutConstant(Component::GAMMA, gamma);
        CopyToHost(gpu_grid, grid_gpu_result);
        Clear(gpu_grid);
        auto t2 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt_gpu_all = t2 - t0;
        Message(fmt::format("=== GPU: конец копирования с гпу на цпу, время: {:.5g} с ===\n", dt_gpu_all.count()));

        grid_gpu_result.ConservativeToPrimitive();
        grid_gpu_result.SavePrimitiveBinary(std::string(GASDYN1D_OUTPUT_DIR) + "/sod_gpu");
    }
#endif

    return 0;
}
