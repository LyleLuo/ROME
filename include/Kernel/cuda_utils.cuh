#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "Common/Type.hpp"


#define CHK_CUDA_ERR(call) { \
    auto err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(-1); \
    } \
}

template<typename KernelFunc>
float calculateOccupancy(KernelFunc kernel_func, int blockSize, size_t dynamicSMemSize = 0) {
    int minGridSize, maxBlockSize;
    int device;
    cudaDeviceProp deviceProp;
    
    cudaGetDevice(&device);
    cudaGetDeviceProperties(&deviceProp, device);
    
    const void* func_ptr = reinterpret_cast<const void*>(kernel_func);
    
    cudaError_t err1 = cudaOccupancyMaxPotentialBlockSize(
        &minGridSize, 
        &maxBlockSize, 
        func_ptr, 
        dynamicSMemSize, 
        0
    );
    
    if (err1 != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err1));
        return 0.0f;
    }
    
    int maxActiveBlocks;
    cudaError_t err2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxActiveBlocks, 
        func_ptr, 
        blockSize, 
        dynamicSMemSize
    );
    
    if (err2 != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(err2));
        return 0.0f;
    }
    
    int maxThreadsPerSM = deviceProp.maxThreadsPerMultiProcessor;
    int activeThreadsPerSM = maxActiveBlocks * blockSize;
    float occupancy = (float)activeThreadsPerSM / maxThreadsPerSM;
    
    printf("\n=== Occupancy Analysis ===\n");
    printf("Device: %s\n", deviceProp.name);
    printf("Block size: %d\n", blockSize);
    printf("Max active blocks per SM: %d\n", maxActiveBlocks);
    printf("Theoretical occupancy: %.2f%%\n", occupancy * 100);
    printf("Optimal block size: %d\n", maxBlockSize);
    printf("=== End of Analysis ===\n\n");
    return occupancy;
}

void warm_up_cuda();

struct blockGEMM_metadata {
    dataSize_t fromI, toI, fromJ, toJ, fromK, toK;

    // Default constructor initializes to zero
    blockGEMM_metadata()
        : fromI(0), toI(0), fromJ(0), toJ(0), fromK(0), toK(0) {}

    blockGEMM_metadata(dataSize_t fromI, dataSize_t toI, dataSize_t fromJ, dataSize_t toJ, dataSize_t fromK, dataSize_t toK)
        : fromI(fromI), toI(toI), fromJ(fromJ), toJ(toJ), fromK(fromK), toK(toK) {}

    void assign(dataSize_t fromI, dataSize_t toI, dataSize_t fromJ, dataSize_t toJ, dataSize_t fromK, dataSize_t toK) {
        this->fromI = fromI;
        this->toI = toI;
        this->fromJ = fromJ;
        this->toJ = toJ;
        this->fromK = fromK;
        this->toK = toK;
    }

    bool operator<(const blockGEMM_metadata& other) const {
        if (fromI != other.fromI) return fromI < other.fromI;
        if (fromJ != other.fromJ) return fromJ < other.fromJ;
        return fromK < other.fromK;
    }
};

struct conflictGEMM_offset
{
    size_t offset;
    bool need_atomic = false;
};

