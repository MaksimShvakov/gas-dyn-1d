cmake_minimum_required(VERSION 3.20)
project(GAS_DYN_1D VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Optional CUDA (включить: cmake -DENABLE_CUDA=ON ..) ---
option(ENABLE_CUDA "Enable CUDA support" OFF)
if(ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
endif()

# --- fmt: сначала ищем в системе, при отсутствии скачиваем ---
find_package(fmt QUIET)
if(NOT fmt_FOUND)
    message(STATUS "fmt not found, fetching from GitHub")
    include(FetchContent)
    FetchContent_Declare(
        fmt
        GIT_REPOSITORY https://github.com/fmtlib/fmt.git
        GIT_TAG        11.0.2
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(fmt)
endif()

# --- Output directory ---
file(MAKE_DIRECTORY ${CMAKE_SOURCE_DIR}/output)

# --- Sources ---
set(SOURCES
    src/main.cpp
    src/LF1d/LaxFr_cpu.cpp
)
if(ENABLE_CUDA)
    list(APPEND SOURCES src/LF1d/LaxFr_gpu.cu)
endif()

# --- Executable ---
add_executable(gas_dyn ${SOURCES})
target_include_directories(gas_dyn PRIVATE src)
target_compile_definitions(gas_dyn PRIVATE
    GASDYN1D_OUTPUT_DIR="${CMAKE_SOURCE_DIR}/output")
target_link_libraries(gas_dyn PRIVATE fmt::fmt)

# --- Флаги оптимизации ---
target_compile_options(gas_dyn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--ptxas-options=-O3,-v>
)

if(ENABLE_CUDA)
    target_link_libraries(gas_dyn PRIVATE CUDA::cudart)
    target_compile_definitions(gas_dyn PRIVATE GASDYN1D_USE_CUDA)
endif()
