#pragma once

#include "Common/Type.hpp"
#include <cstdio>
#include "Kernel/cuda_utils.cuh"


const int TILE_SIZE_I = 128; 
const int TILE_SIZE_J = 128;
const int TILE_SIZE_K = 24;
const int REG_TILE_I = 16;
const int REG_TILE_J = 4;

const int SMALL_TILE_SIZE_I = 64;
const int SMALL_TILE_SIZE_J = 64;
const int SMALL_TILE_SIZE_K = 16;
const int SMALL_REG_TILE_I = 4;
const int SMALL_REG_TILE_J = 4;

__global__ void SemiRingGEMM(weight_t* distance, dataSize_t size, dataSize_t fromI , dataSize_t toI, dataSize_t fromJ , dataSize_t toJ, dataSize_t fromK , dataSize_t toK);

__global__ void inverse_permute(dataSize_t* iperm, weight_t* distance, dataSize_t size);

__global__ void SemiRingGEMM_Grouped_1D(weight_t* distance, dataSize_t size, blockGEMM_metadata * metadata);

__global__ void SemiRingGEMM_Simple_KOuter(weight_t* distance, dataSize_t size, blockGEMM_metadata * metadata);

__global__ void SemiRingGEMM_Simple(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata);

__global__ void SemiRingGEMM_Simple_conflict(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata, int* offsets);

__global__ void SemiRingGEMM_Simple_Optimized(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata);

__global__ void init_permDistance_combined(weight_t* d_permDistance, dataSize_t size, size_t pitch, weight_t inf_value);

__global__ void fill_edges_optimized(weight_t* d_permDistance, dataSize_t* d_rowPtrPerm, dataSize_t* d_colIdxPerm, weight_t* d_valuePerm, dataSize_t total_edges, dataSize_t size, size_t pitch);

__global__ void SemiRingGEMM_1DShared(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata);

__global__ void SemiRingGEMM_1DShared_conflict(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata, conflictGEMM_offset* offsets);

__global__ void SemiRingGEMM_TiledShared(weight_t* __restrict__ distance, dataSize_t size, blockGEMM_metadata* __restrict__ metadata);

__global__ void SemiRingGEMM_TiledSharedSmall(weight_t* __restrict__ distance, dataSize_t size, blockGEMM_metadata* __restrict__ metadata);

__global__ void SemiRingGEMM_TiledSharedSmall_conflict(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata, conflictGEMM_offset* offsets);

__global__ void SemiRingGEMM_TiledShared_conflict(weight_t* __restrict__ distance, dataSize_t size, blockGEMM_metadata* __restrict__ all_metadata, conflictGEMM_offset* __restrict__ offsets);

__global__ void SemiRingGEMM_TiledShared_for_whole(weight_t* __restrict__ distance, dataSize_t global_matrix_dim, blockGEMM_metadata metadata);

__global__ void SemiRingGEMM_TiledShared_for_whole_conflict(weight_t* __restrict__ distance, dataSize_t global_matrix_dim, blockGEMM_metadata metadata);