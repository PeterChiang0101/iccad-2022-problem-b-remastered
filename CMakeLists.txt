cmake_minimum_required(VERSION 3.16)
project(placer3d VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED)

option(ENABLE_NATIVE_ARCH "Enable -march=native optimization" OFF)
option(ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

add_library(placer3d_core STATIC
    src/parser.cpp
    src/evaluator.cpp
    src/fft2d.cpp
    src/fft3d.cpp
    src/strategy.cpp
    src/global/stage1_true3d.cpp
    src/global/stage1_shrunk2d.cpp
    src/global/stage2_bidie.cpp
    src/partitioner.cpp
    src/legalizer.cpp
    src/terminal_placer.cpp
    src/detailed/row_optimizer.cpp
    src/detailed/cell_moves.cpp
    src/detailed/matching.cpp
    src/detailed/cross_die.cpp
    src/small_solver.cpp
)

target_include_directories(placer3d_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(placer3d_core PUBLIC
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3>
    $<$<AND:$<CONFIG:Release>,$<BOOL:${ENABLE_NATIVE_ARCH}>>:-march=native>
    $<$<BOOL:${ENABLE_SANITIZERS}>:-fsanitize=address,undefined -fno-omit-frame-pointer>
)

if(ENABLE_SANITIZERS)
    target_link_options(placer3d_core PUBLIC -fsanitize=address,undefined)
endif()

target_link_libraries(placer3d_core PUBLIC
    OpenMP::OpenMP_CXX
)

add_executable(placer3d src/main.cpp)
target_link_libraries(placer3d PRIVATE placer3d_core)

enable_testing()
add_executable(unit_tests tests/unit_tests.cpp)
target_link_libraries(unit_tests PRIVATE placer3d_core)
target_compile_definitions(unit_tests PRIVATE
    PLACER3D_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    PLACER3D_BINARY_PATH="$<TARGET_FILE:placer3d>"
)
add_test(NAME placer3d_unit_tests COMMAND unit_tests)
