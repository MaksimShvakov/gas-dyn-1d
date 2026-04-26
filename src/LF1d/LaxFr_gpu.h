#ifndef GASDYN1D_LAXFR_GPU_H
#define GASDYN1D_LAXFR_GPU_H
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "err.h"
#include "real.h"
#include "LaxFr_cpu.h"

namespace gasdyn1d
{
    // Простая C-стайл структура: сырые указатели на память устройства.
    // Управление памятью — через Allocate / Clear.
    template <class T>
    struct GPUGrid
    {
        int nx   = 0;
        T xmin   = T(0);
        T xmax   = T(0);
        T dx     = T(0);
        T dt     = T(0);

        T* gamma    = nullptr;
        T* U_mass   = nullptr;
        T* U_imp    = nullptr;
        T* U_en     = nullptr;
        // Временные буферы для шага ЛФ
        T* new_mass = nullptr;
        T* new_imp  = nullptr;
        T* new_en   = nullptr;
    };

    // Выделение памяти на гпу
    template <class T>
    void AllocAndInit(T** ptr, int len)
    {
        CUDA_CHECK(cudaMalloc(ptr, len * sizeof(T)));
    }

    // Очистка памяти на гпу
    template <class T>
    inline void DeallocAndZero(T** ptr)
    {
        if (*ptr) {
            CUDA_CHECK(cudaFree(*ptr));
            *ptr = nullptr;
        }
    }

    // Выделить память на гпу для всех массивов
    template <class T>
    inline void Allocate(GPUGrid<T>& gpu_grid, int nx, T xmin, T xmax)
    {
        gpu_grid.nx   = nx;
        gpu_grid.xmin = xmin;
        gpu_grid.xmax = xmax;
        gpu_grid.dx   = (xmax - xmin) / static_cast<T>(nx);
        gpu_grid.dt   = T(0);

        AllocAndInit(&gpu_grid.gamma,    nx + 2);
        AllocAndInit(&gpu_grid.U_mass,   nx + 2);
        AllocAndInit(&gpu_grid.U_imp,    nx + 2);
        AllocAndInit(&gpu_grid.U_en,     nx + 2);
        AllocAndInit(&gpu_grid.new_mass, nx + 2);
        AllocAndInit(&gpu_grid.new_imp,  nx + 2);
        AllocAndInit(&gpu_grid.new_en,   nx + 2);
    }

    // Освободить всю память гпу и обнулить указатели
    template <class T>
    inline void Clear(GPUGrid<T>& gpu_grid)
    {
        DeallocAndZero(&gpu_grid.gamma);
        DeallocAndZero(&gpu_grid.U_mass);
        DeallocAndZero(&gpu_grid.U_imp);
        DeallocAndZero(&gpu_grid.U_en);
        DeallocAndZero(&gpu_grid.new_mass);
        DeallocAndZero(&gpu_grid.new_imp);
        DeallocAndZero(&gpu_grid.new_en);
        gpu_grid = GPUGrid<T>();
    }

    // Скопировать gamma и консервативные переменные с цпу на гпу
    template <class T>
    void CopyToDevice(const CPUGrid<T>& cpu_grid, GPUGrid<T>& gpu_grid)
    {
        Message("Copying data to GPU...\n");
        const int len = gpu_grid.nx + 2;
        CUDA_CHECK(cudaMemcpy(gpu_grid.gamma,  cpu_grid.GetGamma().data.data(), len * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gpu_grid.U_mass, cpu_grid.GetUmass().data.data(), len * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gpu_grid.U_imp,  cpu_grid.GetUimp().data.data(),  len * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gpu_grid.U_en,   cpu_grid.GetUen().data.data(),   len * sizeof(T), cudaMemcpyHostToDevice));
    }

    // Скопировать U_mass, U_imp, U_en c гпу обратно на цпу
    template <class T>
    void CopyToHost(const GPUGrid<T>& gpu_grid, CPUGrid<T>& cpu_grid)
    {
        Message("Copying data to CPU...\n");
        const int len = gpu_grid.nx + 2;
        CUDA_CHECK(cudaMemcpy(cpu_grid.GetUmass().data.data(), gpu_grid.U_mass, len * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cpu_grid.GetUimp().data.data(),  gpu_grid.U_imp,  len * sizeof(T), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cpu_grid.GetUen().data.data(),   gpu_grid.U_en,   len * sizeof(T), cudaMemcpyDeviceToHost));
    }

    // Применить граничные условия на гпу
    void RunApplyBC(GPUGrid<REAL>& gpu_grid);

    // Вычислить dt из условия Куранта (подсчет скоростей на на гпу, финал на цпу). Возможно узкое горлышко
    REAL RunComputeCourantDt(const GPUGrid<REAL>& gpu_grid, int BLOCK_SIZE, REAL CFL);

    // Один шаг схемы Лакса-Фридрихса на гпу (обновляет U_*, затем вызывает RunApplyBC)
    void RunLaxFrStep(GPUGrid<REAL>& gpu_grid, int BLOCK_SIZE);

    // Полный временной цикл
    void SolveLaxFrGpu(GPUGrid<REAL>& gpu_grid, REAL T_end, REAL CFL, int BLOCK_SIZE = 256);
}

#endif // GASDYN1D_LAXFR_GPU_H
