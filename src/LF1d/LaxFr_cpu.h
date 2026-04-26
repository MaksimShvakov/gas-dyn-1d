#ifndef GASDYN1D_LAXFR_CPU_H
#define GASDYN1D_LAXFR_CPU_H
#include <vector>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include "err.h"
#include "real.h"

namespace gasdyn1d
{
    enum struct Component { RHO, VX, P, GAMMA };

    template <class T>
    struct Array1D
    {
        std::vector<T> data;
        int size;

        Array1D(int sz)
            : data(sz, static_cast<T>(0.0))
            , size(sz)
        {}

        bool Validate() const { return static_cast<int>(data.size()) == size; }

        void Print() const {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(3);
            for (const T& el : data)
                oss << el << ' ';
            Message(oss.str() + "\n");
        }
    };

    // --- Free functions -------------------------------------------------------

    template <class T>
    T SoundSpeed(T rho, T p, T gamma_val)
    {
        return std::sqrt(gamma_val * p / rho);
    }

    template <class T>
    T DensityFromConserved(T U_mass, T U_imp, T U_en, T gamma_val)
    {
        return U_mass;
    }

    template <class T>
    T VelocityXFromConserved(T U_mass, T U_imp, T U_en, T gamma_val)
    {
        return U_imp / U_mass;
    }

    template <class T>
    T PressureFromConserved(T U_mass, T U_imp, T U_en, T gamma_val)
    {
        return (gamma_val - ONE) * (U_en - HALF * U_imp * U_imp / U_mass);
    }

    // Физический поток (F_mass, F_imp, F_en) из консервативных переменных
    template <class T>
    void ConservativeFlux(T U_mass, T U_imp, T U_en, T gamma_val,
                          T& F_mass, T& F_imp, T& F_en)
    {
        const T p = PressureFromConserved(U_mass, U_imp, U_en, gamma_val);
        const T u = U_imp / U_mass;
        F_mass = U_imp;
        F_imp  = U_imp * u + p;
        F_en   = u * (U_en + p);
    }

    // --- CPUGrid --------------------------------------------------------------

    template <class T>
    class CPUGrid
    {
    public:
        CPUGrid(int nx, T xmin, T xmax)
            : xcells(nx)
            , dx((xmax - xmin) / static_cast<T>(nx))
            , dt(static_cast<T>(0.0))
            , rho(nx)
            , vx(nx)
            , p(nx)
            , gamma(nx + 2)
            , U_mass(nx + 2)
            , U_imp(nx + 2)
            , U_en(nx + 2)
        {}

        // Примитивные переменные
        Array1D<T>&       GetRho()         { Validate(); return rho; }
        Array1D<T>&       GetVx()          { Validate(); return vx; }
        Array1D<T>&       GetP()           { Validate(); return p; }
        Array1D<T>&       GetGamma()       { return gamma; }
        const Array1D<T>& GetRho()   const { Validate(); return rho; }
        const Array1D<T>& GetVx()    const { Validate(); return vx; }
        const Array1D<T>& GetP()     const { Validate(); return p; }
        const Array1D<T>& GetGamma() const { return gamma; }

        // Консервативные переменные (индексы 0..nx+1, 0 и nx+1 — фиктивные)
        Array1D<T>&       GetUmass()       { return U_mass; }
        Array1D<T>&       GetUimp()        { return U_imp; }
        Array1D<T>&       GetUen()         { return U_en; }
        const Array1D<T>& GetUmass() const { return U_mass; }
        const Array1D<T>& GetUimp()  const { return U_imp; }
        const Array1D<T>& GetUen()   const { return U_en; }

        int  GetGridSize() const { return xcells; }
        T    GetDx()       const { return dx; }
        T    GetDt()       const { return dt; }
        void SetDt(T val)        { dt = val; }

        void PutConstant(Component component, T val)
        {
            auto& arr = SelectArray(component);
            std::fill(arr.data.begin(), arr.data.end(), val);
        }

        // split_ind — индекс границы областей
        void Put2layers(Component component, int split_ind, T val_left, T val_right)
        {
            auto& arr = SelectArray(component);
            std::fill(arr.data.begin(), arr.data.begin() + split_ind, val_left);
            std::fill(arr.data.begin() + split_ind, arr.data.end(), val_right);
        }

        // Инициализация консервативных переменных из примитивных
        void InitConserved()
        {
            for (int i = 0; i < xcells; ++i) {
                const T g  = gamma.data[i + 1];
                const T r  = rho.data[i];
                const T v  = vx.data[i];
                const T pr = p.data[i];
                U_mass.data[i + 1] = r;
                U_imp.data[i + 1]  = r * v;
                U_en.data[i + 1]   = pr / (g - ONE) + HALF * r * v * v;
            }
            ApplyBC();
        }

        T ComputeCourantDt(T CFL) const
        {
            T max_speed = ZERO;
            for (int i = 0; i < xcells; ++i) {
                const T r  = U_mass.data[i + 1];
                const T ru = U_imp.data[i + 1];
                const T E  = U_en.data[i + 1];
                const T g  = gamma.data[i + 1];
                const T pr = PressureFromConserved(r, ru, E, g);
                const T c  = SoundSpeed(r, pr, g);
                max_speed  = std::max(max_speed, std::abs(ru / r) + c);
            }
            return CFL * dx / max_speed;
        }

        // Один шаг схемы Лакса-Фридрихса
        void LaxFrStep()
        {
            const T coeff = dt / (TWO * dx);

            std::vector<T> new_mass(xcells + 2);
            std::vector<T> new_imp (xcells + 2);
            std::vector<T> new_en  (xcells + 2);

            for (int i = 1; i <= xcells; ++i) {
                T Fm_L, Fi_L, Fe_L;
                T Fm_R, Fi_R, Fe_R;
                ConservativeFlux(U_mass.data[i-1], U_imp.data[i-1], U_en.data[i-1], GammaAt(i-1),
                                 Fm_L, Fi_L, Fe_L);
                ConservativeFlux(U_mass.data[i+1], U_imp.data[i+1], U_en.data[i+1], GammaAt(i+1),
                                 Fm_R, Fi_R, Fe_R);

                new_mass[i] = HALF*(U_mass.data[i-1] + U_mass.data[i+1]) - coeff*(Fm_R - Fm_L);
                new_imp[i]  = HALF*(U_imp.data[i-1]  + U_imp.data[i+1])  - coeff*(Fi_R - Fi_L);
                new_en[i]   = HALF*(U_en.data[i-1]   + U_en.data[i+1])   - coeff*(Fe_R - Fe_L);
            }

            U_mass.data = std::move(new_mass);
            U_imp.data  = std::move(new_imp);
            U_en.data   = std::move(new_en);

            ApplyBC();
        }

        // Перевод консервативных переменных в примитивные
        void ConservativeToPrimitive()
        {
            for (int i = 0; i < xcells; ++i) {
                const T r  = U_mass.data[i + 1];
                const T ru = U_imp.data[i + 1];
                const T re = U_en.data[i + 1];
                const T g  = gamma.data[i + 1];
                rho.data[i] = DensityFromConserved(r, ru, re, g);
                vx.data[i]  = VelocityXFromConserved(r, ru, re, g);
                p.data[i]   = PressureFromConserved(r, ru, re, g);
            }
        }

        // Запись примитивных переменных в бинарные файлы
        // Формат: raw binary, тип T, только физические ячейки
        // prefix — путь вида "/abs/path/to/output/sod" или "output/sod"
        void SavePrimitiveBinary(const std::string& prefix) const
        {
            namespace fs = std::filesystem;
            fs::create_directories(fs::path(prefix).parent_path());
            SaveArray(prefix + "_rho.bin", rho.data);
            SaveArray(prefix + "_vx.bin",  vx.data);
            SaveArray(prefix + "_p.bin",   p.data);
        }

        void PrintPrimitive() const
        {
            Message("rho:   "); rho.Print();
            Message("vx:    "); vx.Print();
            Message("p:     "); p.Print();
        }

        void PrintConserved() const
        {
            Message("U_mass: "); U_mass.Print();
            Message("U_imp:  "); U_imp.Print();
            Message("U_en:   "); U_en.Print();
        }

    private:
        T GammaAt(int j) const { return gamma.data[j]; }

        void ApplyBC()
        {
            U_mass.data[0]        = U_mass.data[1];
            U_mass.data[xcells+1] = U_mass.data[xcells];
            U_imp.data[0]         = U_imp.data[1];
            U_imp.data[xcells+1]  = U_imp.data[xcells];
            U_en.data[0]          = U_en.data[1];
            U_en.data[xcells+1]   = U_en.data[xcells];
            gamma.data[0]         = gamma.data[1];
            gamma.data[xcells+1]  = gamma.data[xcells];
        }

        Array1D<T>& SelectArray(Component component)
        {
            switch (component) {
                case Component::RHO:   return rho;
                case Component::VX:    return vx;
                case Component::P:     return p;
                case Component::GAMMA: return gamma;
                default: ComplainAndExit("SelectArray: unknown component"); return rho;
            }
        }

        void Validate() const
        {
            if (!(rho.Validate() && vx.Validate() && p.Validate()))
                ComplainAndExit("CPUGrid: internal array size mismatch");
        }

        static void SaveArray(const std::string& path, const std::vector<T>& v)
        {
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
        }

        int xcells;
        T   dx;
        T   dt;

        Array1D<T> rho;
        Array1D<T> vx;
        Array1D<T> p;
        Array1D<T> gamma;
        Array1D<T> U_mass;
        Array1D<T> U_imp;
        Array1D<T> U_en;
    };
    void SolveLaxFrCpu(CPUGrid<REAL>& grid, REAL T_end, REAL CFL);
}

#endif // GASDYN1D_LAXFR_CPU_H
