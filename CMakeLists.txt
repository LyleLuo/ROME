cmake_minimum_required(VERSION 3.10)
#set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_CUDA_COMPILER "nvcc")

project(ROME LANGUAGES CXX CUDA)

find_package(CUDA REQUIRED)
include_directories("${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA version: ${CUDA_VERSION}")


# Set source code root directory
set(SRC_ROOT ${CMAKE_SOURCE_DIR}/src)

# Include header file directory
include_directories(${CMAKE_SOURCE_DIR}/include)

# # Link library directory
# link_directories(${CMAKE_SOURCE_DIR}/modules/metis/build)

# Detect OpenMP support
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    #set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 -Xcompiler -O2")
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

set(CMAKE_CUDA_FLAGS_DEBUG "-G -g")

# Set library file output directory
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/libs)

# Set static library file output directory (if there are static libraries)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/libs)

# Set executable file output directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# If thread support is enabled, add preprocessor macro
if(USE_THREAD STREQUAL "Y")
    add_compile_definitions(USE_THREAD)
endif()

# Add common libraries
add_library(StringFunc ${SRC_ROOT}/Common/StringFunc.cpp)
add_library(DebugAssert ${SRC_ROOT}/Common/DebugAssert.cpp)


add_library(SortCSRRow ${SRC_ROOT}/Graph/SortCSRRow.cpp)
add_library(CSRGraph ${SRC_ROOT}/Graph/CSRGraph.cpp)
add_library(Graph ${SRC_ROOT}/Graph/Graph.cpp)
add_library(Converter ${SRC_ROOT}/Graph/Converter.cpp)
target_link_libraries(Converter PRIVATE DebugAssert SortCSRRow Graph)

# Add matrix processing library
add_library(MtxReader ${SRC_ROOT}/Matrix/MtxReader.cpp)
target_link_libraries(MtxReader PRIVATE StringFunc DebugAssert Graph)


# Add Etree-related libraries
add_library(ETreeScotch ${SRC_ROOT}/ETree/ETreeOptimized.cpp)
target_include_directories(ETreeScotch PRIVATE ${CMAKE_SOURCE_DIR}/modules/scotch/build/src/include)
# target_link_libraries(ETreeScotch PRIVATE ${CMAKE_SOURCE_DIR}/modules/scotch/build/lib/libscotchmetisv5.a)
target_link_libraries(ETreeScotch PRIVATE ${CMAKE_SOURCE_DIR}/modules/scotch/build/lib/libscotch.a)
target_link_libraries(ETreeScotch PRIVATE ${CMAKE_SOURCE_DIR}/modules/scotch/build/lib/libscotcherr.a)


add_library(ETree ${SRC_ROOT}/ETree/ETree.cpp)
target_include_directories(ETree PRIVATE ${CMAKE_SOURCE_DIR}/modules/metis/build/src/include)
target_link_libraries(ETree PRIVATE ${CMAKE_SOURCE_DIR}/modules/metis/build/libmetis.a)


add_library(Kernel ${SRC_ROOT}/Kernel/kernel.cu)



add_library(ROME ${SRC_ROOT}/APSP/rome.cu)
target_link_libraries(ROME PRIVATE DebugAssert ETreeScotch Kernel)
set_target_properties(ROME PROPERTIES LINKER_LANGUAGE CUDA)

add_library(RefAPSP ${SRC_ROOT}/APSP/RefAPSP.cpp)
target_link_libraries(RefAPSP PRIVATE ETree CSRGraph)


add_executable(rome ${SRC_ROOT}/App/APSP.cu)
target_link_libraries(rome PRIVATE CSRGraph Graph Converter MtxReader RefAPSP ROME StringFunc Kernel)

