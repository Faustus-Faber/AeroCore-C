cmake_minimum_required(VERSION 3.24)
project(AeroCoreC VERSION 1.0.0 LANGUAGES C CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

find_package(CUDAToolkit REQUIRED)

set(AC_CORE_SOURCES
    src/core/arena.c
    src/core/rng.c
    src/core/config.c
    src/core/nvml_profiler.c
)

add_library(aerocore_core STATIC ${AC_CORE_SOURCES})
target_include_directories(aerocore_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(aerocore_core PUBLIC CUDA::nvml CUDA::cudart)

if(WIN32)
    target_compile_definitions(aerocore_core PUBLIC
        _CRT_SECURE_NO_WARNINGS
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        AC_PLATFORM_WINDOWS=1
    )
    target_compile_options(aerocore_core PRIVATE
        $<$<COMPILE_LANGUAGE:C>:/W4 /O2 /fp:fast /wd4100 /wd4201>
    )
else()
    target_compile_definitions(aerocore_core PUBLIC AC_PLATFORM_POSIX=1)
    target_compile_options(aerocore_core PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -O3 -ffast-math>
    )
    target_link_libraries(aerocore_core PUBLIC m)
endif()

set(AC_DATA_SOURCES
    src/data/csv_json.c
    src/data/winhttp_fetch.c
    src/data/f1surf.c
    src/data/vtp_stream.c
    src/data/synth_aero.c
)

add_library(aerocore_data STATIC ${AC_DATA_SOURCES})
target_link_libraries(aerocore_data PUBLIC aerocore_core)
if(WIN32)
    target_link_libraries(aerocore_data PUBLIC winhttp)
    target_compile_options(aerocore_data PRIVATE
        $<$<COMPILE_LANGUAGE:C>:/W4 /O2 /fp:fast /wd4100 /wd4201>
    )
else()
    target_compile_options(aerocore_data PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -O3 -ffast-math>
    )
endif()

set(AC_NN_SOURCES
    src/cuda/kernels.cu
    src/nn/geotransolver.cu
    src/uq/gp_ood.cu
    src/adjoint/adjoint_morph.c
    src/report/vtp_writer.c
    src/report/html_svg_report.c
)

add_library(aerocore_nn STATIC ${AC_NN_SOURCES})
target_link_libraries(aerocore_nn PUBLIC aerocore_data CUDA::cublas CUDA::cusolver)
target_compile_options(aerocore_nn PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:MSVC>>:/W4 /O2 /fp:fast /wd4100 /wd4201>
)

add_executable(aerocore src/main.c)
target_link_libraries(aerocore PRIVATE aerocore_nn)
if(WIN32)
    target_compile_options(aerocore PRIVATE /W4 /O2 /fp:fast /wd4100 /wd4201)
else()
    target_compile_options(aerocore PRIVATE -Wall -Wextra -O3 -ffast-math)
endif()

enable_testing()

add_executable(test_core tests/test_core.c)
target_link_libraries(test_core PRIVATE aerocore_core)
add_test(NAME core_unit_tests COMMAND test_core)

add_executable(test_data tests/test_data.c)
target_link_libraries(test_data PRIVATE aerocore_data)
add_test(NAME data_engine_tests COMMAND test_data)

add_executable(test_geotransolver tests/test_geotransolver.c)
target_link_libraries(test_geotransolver PRIVATE aerocore_nn)
add_test(NAME geotransolver_cuda_gradcheck COMMAND test_geotransolver)

add_executable(test_gp_ood tests/test_gp_ood.c)
target_link_libraries(test_gp_ood PRIVATE aerocore_nn)
add_test(NAME gp_ood_cusolver_tests COMMAND test_gp_ood)

add_executable(test_adjoint tests/test_adjoint.c)
target_link_libraries(test_adjoint PRIVATE aerocore_nn)
add_test(NAME fia_f475av_adjoint_tests COMMAND test_adjoint)
