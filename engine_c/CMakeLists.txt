# Build of the Italian draughts C++ engine.
#
# Without LibTorch (no external dependencies, everything compiles and the tests run):
#   cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# With LibTorch (needed to use a real neural network / the GPU):
#   cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DWITH_LIBTORCH=ON \
#         -DCMAKE_PREFIX_PATH=/path/to/libtorch
#   cmake --build build -j
#
# If the GPU is not detected, or the build runs on a machine without one, the
# architecture can be declared by hand:
#         -DTORCH_CUDA_ARCH_LIST=8.9
#
# ON WINDOWS, two differences:
#   1. the default generator (Visual Studio) is MULTI-CONFIGURATION, so
#      CMAKE_BUILD_TYPE is IGNORED and the configuration must be given at build
#      time, not at configure time (otherwise it builds in Debug):
#         cmake --build build --config Release
#   2. the executable ends up in build\Release\, not in build\.
#   LibTorch for Windows is needed (the "release" variant, consistent with MSVC)
#   and a Visual Studio with the C++ tools (the LibTorch libraries are built
#   with MSVC).
#
# The g++ scripts (build.sh, and build.ps1 without LibTorch) need no CMake and
# build and run every test, for everything except the LibTorch backend.
cmake_minimum_required(VERSION 3.20)
project(dama_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(WITH_LIBTORCH "Build the LibTorch backend (needed for a neural network/GPU)" OFF)

find_package(Threads REQUIRED)

add_library(dama_core INTERFACE)
target_include_directories(dama_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dama_core INTERFACE Threads::Threads)

if(WITH_LIBTORCH)
    # CUDA architectures: declared, not left to LibTorch to detect. Its detection
    # compiles a small CUDA program that inherits CMAKE_CXX_STANDARD=20 (the
    # "CUDA20" dialect, unknown to older CMake versions); the project has no CUDA
    # file of its own. nvidia-smi is asked, with a fallback list if it does not
    # answer (for example when building on a machine without a GPU).
    if(NOT DEFINED TORCH_CUDA_ARCH_LIST)
        execute_process(
            COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE _nvsmi_out OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET RESULT_VARIABLE _nvsmi_rc)
        set(_cc "")
        if(_nvsmi_rc EQUAL 0)
            string(REGEX MATCH "[0-9]+\\.[0-9]+" _cc "${_nvsmi_out}")
        endif()
        if(_cc)
            set(TORCH_CUDA_ARCH_LIST "${_cc}")
            message(STATUS "CUDA architecture detected by nvidia-smi: ${_cc}")
        else()
            set(TORCH_CUDA_ARCH_LIST "7.5;8.0;8.6;8.9;9.0")
            message(STATUS "nvidia-smi not available: fallback CUDA "
                           "architectures ${TORCH_CUDA_ARCH_LIST}")
        endif()
    endif()
    find_package(Torch REQUIRED)
    # TORCH_CXX_FLAGS carries -D_GLIBCXX_USE_CXX11_ABI=<0|1>, the ABI LibTorch
    # was built with: it goes into the global flags.
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
    target_compile_definitions(dama_core INTERFACE WITH_LIBTORCH)
    target_link_libraries(dama_core INTERFACE "${TORCH_LIBRARIES}")
    message(STATUS "LibTorch enabled: ${TORCH_LIBRARIES}")
    message(STATUS "TORCH_CXX_FLAGS: ${TORCH_CXX_FLAGS}")
else()
    message(STATUS "LibTorch NOT enabled: the engine will use the fake backend only")
endif()

# --- main executable ---
add_executable(dama_engine main.cpp)
target_link_libraries(dama_engine PRIVATE dama_core)

# --- validation tools ---
foreach(tool perft encoder_parity mcts_selfplay_test threading_test selfplay_mt_test arena_test)
    add_executable(${tool} ${tool}.cpp)
    target_link_libraries(${tool} PRIVATE dama_core)
endforeach()

if(WITH_LIBTORCH)
    add_executable(parity_check parity_check.cpp)
    target_link_libraries(parity_check PRIVATE dama_core)

    # WINDOWS: the LibTorch DLLs must be copied NEXT TO the executable.
    #
    # On Windows there is no rpath: the loader looks for DLLs in the
    # executable's folder and on the PATH, and without them the .exe stops
    # before main with code 0xc0000135. copy_if_different: these are a few
    # gigabytes of DLLs.
    if(WIN32)
        file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
        foreach(exe dama_engine parity_check)
            add_custom_command(TARGET ${exe} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        ${TORCH_DLLS} $<TARGET_FILE_DIR:${exe}>
                COMMENT "copying the LibTorch DLLs next to ${exe}")
        endforeach()
    endif()
endif()

# --- tests (ctest) ---
enable_testing()
add_test(NAME perft COMMAND perft)
add_test(NAME encoder_parity COMMAND encoder_parity)
add_test(NAME mcts_selfplay COMMAND mcts_selfplay_test 42 10 40 4)
add_test(NAME threading COMMAND threading_test 8 100 256)
add_test(NAME selfplay_mt COMMAND selfplay_mt_test 4 4 40)
add_test(NAME arena COMMAND arena_test 12 4 30)
