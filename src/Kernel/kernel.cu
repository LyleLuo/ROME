#include "Kernel/kernel.cuh"
#include "Kernel/cuda_utils.cuh"
#include <cassert>

__host__ void warm_up_cuda()
{
    cudaDeviceProp prop;
    CHK_CUDA_ERR(cudaGetDeviceProperties(&prop, 0));
    printf("CUDA Device: %s\n", prop.name);
    CHK_CUDA_ERR(cudaFree(0));
}

__device__ __forceinline__ weight_t get_semiring_add_identity()
{
    // Return additive identity according to semi-ring type
    return kWeightInf; // min-plus semi-ring
}

__device__ __forceinline__ weight_t semiring_multiply(weight_t a, weight_t b)
{
    return a + b; // Multiplication in min-plus semi-ring
}

__device__ __forceinline__ weight_t semiring_add(weight_t a, weight_t b)
{
    return fminf(a, b); // Addition in min-plus semi-ring
}

__device__ float atomicMinFloat(float *address, float val)
{
    int *address_as_int = (int *)address;
    int old = *address_as_int, assumed;

    do
    {
        assumed = old;
        old = atomicCAS(address_as_int, assumed,
                        __float_as_int(fminf(val, __int_as_float(assumed))));
    } while (assumed != old);

    return __int_as_float(old);
}

__global__ void init_permDistance_combined(weight_t *d_permDistance, dataSize_t size, size_t pitch, weight_t inf_value)
{
    dataSize_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    dataSize_t total_elements = size * pitch;

    while (idx < total_elements)
    {
        dataSize_t i = idx / pitch; // Row index
        dataSize_t j = idx % pitch; // Column index

        // Set diagonal to 0, others to infinity
        d_permDistance[idx] = (i == j) ? 0 : inf_value;
        idx += blockDim.x * gridDim.x;
    }
}

__device__ dataSize_t find_row_for_edge(dataSize_t *d_rowPtrPerm, dataSize_t size, dataSize_t edge_idx)
{
    dataSize_t left = 0, right = size - 1;

    while (left < right)
    {
        dataSize_t mid = (left + right + 1) / 2;
        if (d_rowPtrPerm[mid] <= edge_idx)
        {
            left = mid;
        }
        else
        {
            right = mid - 1;
        }
    }
    return left;
}

__global__ void fill_edges_optimized(weight_t *d_permDistance,
                                     dataSize_t *d_rowPtrPerm,
                                     dataSize_t *d_colIdxPerm,
                                     weight_t *d_valuePerm,
                                     dataSize_t total_edges,
                                     dataSize_t size,
                                     size_t pitch)
{
    dataSize_t edge_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (edge_idx < total_edges)
    {
        // Pre-calculated row index (if possible)
        dataSize_t row = find_row_for_edge(d_rowPtrPerm, size, edge_idx);
        dataSize_t col = d_colIdxPerm[edge_idx];
        weight_t val = d_valuePerm[edge_idx];

        d_permDistance[row * pitch + col] = val;
    }
}

__global__ void SemiRingGEMM(weight_t *distance, dataSize_t size, dataSize_t fromI, dataSize_t toI, dataSize_t fromJ, dataSize_t toJ, dataSize_t fromK, dataSize_t toK)
{
    // Calculate the row and column indices for the current thread
    dataSize_t row = blockIdx.y * blockDim.y + threadIdx.y + fromI;
    dataSize_t col = blockIdx.x * blockDim.x + threadIdx.x + fromJ;
    // Check if the indices are within bounds
    if (row < toI && col < toJ)
    {
        weight_t minValue = distance[row * size + col];
        for (dataSize_t k = fromK; k < toK; ++k)
        {
            weight_t newValue = distance[row * size + k] + distance[k * size + col];
            if (newValue < minValue)
            {
                minValue = newValue;
            }
        }
        // if (minValue < distance[row * size + col]) {
        //     // Update the distance matrix with the new minimum value
        //     distance[row * size + col] = minValue;
        //     printf("Updated distance[%d][%d] = %f\n", row, col, minValue);
        // }

        distance[row * size + col] = minValue;
    }
}

// __global__ void SemiRingGEMM_Simple_KOuter(weight_t* distance, dataSize_t size, blockGEMM_metadata * metadata) {

//     int block_id = blockIdx.x;
//     int tid = threadIdx.x;
//     int total_threads = blockDim.x;

//     blockGEMM_metadata meta = metadata[block_id];

//     int block_size = meta.toI - meta.fromI;
//     int block_start = meta.fromI;
//     // Fall back to direct version
//     int total_elements = block_size * block_size;

//     for (int k = 0; k < block_size; k++) {
//         int global_k = block_start + k;

//         for (int elem_id = tid; elem_id < total_elements; elem_id += total_threads) {
//             int i = elem_id / block_size;
//             int j = elem_id % block_size;

//             int global_i = block_start + i;
//             int global_j = block_start + j;

//             weight_t a_val = distance[global_i * size + global_k];
//             weight_t b_val = distance[global_k * size + global_j];
//             weight_t product = semiring_multiply(a_val, b_val);

//             auto c_addr = global_i * size + global_j;
//             distance[c_addr] = semiring_add(distance[c_addr], product);
//         }
//         __syncthreads();
//     }
// }

#define MAX_BLOCK_SIZE 64

__global__ void SemiRingGEMM_Simple_KOuter(weight_t *distance, dataSize_t size, blockGEMM_metadata *metadata)
{

    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    blockGEMM_metadata meta = metadata[block_id];

    int block_size = meta.toI - meta.fromI;
    int block_start = meta.fromI;

    // Declare shared memory only once
    __shared__ weight_t shared_block[MAX_BLOCK_SIZE][MAX_BLOCK_SIZE + 1];


    // Case 1: Entire matrix block can fit into shared memory
    int total_elements = block_size * block_size;

    // Load entire sub-matrix
    for (int elem_id = tid; elem_id < total_elements; elem_id += total_threads)
    {
        int i = elem_id / block_size;
        int j = elem_id % block_size;

        int global_i = block_start + i;
        int global_j = block_start + j;
        shared_block[i][j] = distance[global_i * size + global_j];
    }

    __syncthreads();

    // Compute in shared memory
    for (int k = 0; k < block_size; k++)
    {
        for (int elem_id = tid; elem_id < total_elements; elem_id += total_threads)
        {
            int i = elem_id / block_size;
            int j = elem_id % block_size;

            weight_t product = semiring_multiply(shared_block[i][k], shared_block[k][j]);
            shared_block[i][j] = semiring_add(shared_block[i][j], product);
        }
        __syncthreads();
    }

    // Write back results
    for (int elem_id = tid; elem_id < total_elements; elem_id += total_threads)
    {
        int i = elem_id / block_size;
        int j = elem_id % block_size;

        int global_i = block_start + i;
        int global_j = block_start + j;
        distance[global_i * size + global_j] = shared_block[i][j];
    }
}

__global__ void SemiRingGEMM_Simple(weight_t *distance, dataSize_t size, blockGEMM_metadata *metadata)
{

    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    blockGEMM_metadata meta = metadata[block_id];

    int M = meta.toI - meta.fromI;
    int N = meta.toJ - meta.fromJ;
    int K = meta.toK - meta.fromK;

    // Each thread processes multiple C matrix elements
    int total_elements = M * N;
    for (int elem_id = tid; elem_id < total_elements; elem_id += total_threads)
    {
        int i = elem_id / N; // Row index of C matrix
        int j = elem_id % N; // Column index of C matrix

        if (i < M && j < N)
        {
            int c_row = meta.fromI + i;
            int c_col = meta.fromJ + j;

            if (c_row < size && c_col < size)
            {
                // Read current C value
                weight_t current_c = distance[c_row * size + c_col];

                // Calculate semi-ring multiplication of A[i,:] * B[:,j]
                weight_t gemm_result = get_semiring_add_identity();

                for (int k = 0; k < K; k++)
                {
                    int a_row = meta.fromI + i;
                    int a_col = meta.fromK + k;
                    int b_row = meta.fromK + k;
                    int b_col = meta.fromJ + j;

                    if (a_row < size && a_col < size && b_row < size && b_col < size)
                    {
                        weight_t a_val = distance[a_row * size + a_col];
                        weight_t b_val = distance[b_row * size + b_col];
                        weight_t product = semiring_multiply(a_val, b_val);
                        gemm_result = semiring_add(gemm_result, product);
                    }
                }

                // Update C value: C = C ⊕ (A ⊗ B)
                distance[c_row * size + c_col] = semiring_add(current_c, gemm_result);
            }
        }
    }
}

__global__ void SemiRingGEMM_Simple_conflict(weight_t *distance, dataSize_t size, blockGEMM_metadata *metadata, int *offsets)
{

    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    int start_idx = offsets[block_id];
    int end_idx = offsets[block_id + 1];

    if (start_idx >= end_idx)
        return;

    int meta_idx = start_idx;

    while (meta_idx < end_idx)
    {
        blockGEMM_metadata current_meta = metadata[meta_idx];
        int M = current_meta.toI - current_meta.fromI;
        int N = current_meta.toJ - current_meta.fromJ;
        int total_elements = M * N;

        // Each thread processes multiple C matrix elements in current I,J range
        for (int elem_id = tid; elem_id < total_elements; elem_id += total_threads)
        {
            int i = elem_id / N;
            int j = elem_id % N;

            if (i < M && j < N)
            {
                int c_row = current_meta.fromI + i;
                int c_col = current_meta.fromJ + j;

                if (c_row < size && c_col < size)
                {
                    // Read C value to register
                    weight_t current_c = distance[c_row * size + c_col];

                    // Starting from current meta, process all metadata with same I,J range
                    int inner_meta_idx = meta_idx;
                    while (inner_meta_idx < end_idx)
                    {
                        blockGEMM_metadata meta = metadata[inner_meta_idx];

                        // Check if I and J ranges are the same
                        if (meta.fromI != current_meta.fromI || meta.toI != current_meta.toI ||
                            meta.fromJ != current_meta.fromJ || meta.toJ != current_meta.toJ)
                        {
                            break; // I,J ranges differ, exit inner loop
                        }

                        // Calculate contribution of current metadata
                        int K = meta.toK - meta.fromK;
                        weight_t gemm_result = get_semiring_add_identity();

                        for (int k = 0; k < K; k++)
                        {
                            int a_row = meta.fromI + i;
                            int a_col = meta.fromK + k;
                            int b_row = meta.fromK + k;
                            int b_col = meta.fromJ + j;

                            if (a_row < size && a_col < size && b_row < size && b_col < size)
                            {
                                weight_t a_val = distance[a_row * size + a_col];
                                weight_t b_val = distance[b_row * size + b_col];
                                weight_t product = semiring_multiply(a_val, b_val);
                                gemm_result = semiring_add(gemm_result, product);
                            }
                        }

                        // Accumulate to C value in register
                        current_c = semiring_add(current_c, gemm_result);
                        inner_meta_idx++;
                    }

                    // Write back to Global memory
                    distance[c_row * size + c_col] = current_c;
                }
            }
        }

        // Find next metadata with different I,J range
        while (meta_idx < end_idx)
        {
            blockGEMM_metadata meta = metadata[meta_idx];
            if (meta.fromI != current_meta.fromI || meta.toI != current_meta.toI ||
                meta.fromJ != current_meta.fromJ || meta.toJ != current_meta.toJ)
            {
                break;
            }
            meta_idx++;
        }
    }
}

#define MAX_SHARED_SIZE 12288

__global__ void SemiRingGEMM_1DShared(weight_t *distance, dataSize_t size, blockGEMM_metadata *metadata)
{
    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    blockGEMM_metadata meta = metadata[block_id];

    int M = meta.toI - meta.fromI;
    int N = meta.toJ - meta.fromJ;
    int K = meta.toK - meta.fromK;

    __shared__ weight_t shared_pool[MAX_SHARED_SIZE];

    dataSize_t total_elements = (dataSize_t)M * N;

    int shared_A_size = M * K;
    int shared_B_size = K * N;

    if (shared_A_size + shared_B_size <= MAX_SHARED_SIZE)
    {
        // Strategy 1: Both A and B in shared memory
        weight_t *shared_A = shared_pool;
        weight_t *shared_B = shared_pool + shared_A_size;

        // Cooperatively load A matrix
        for (int elem = tid; elem < shared_A_size; elem += total_threads)
        {
            int a_i = elem / K;
            int a_k = elem % K;
            dataSize_t global_a_row = meta.fromI + a_i;
            dataSize_t global_a_col = meta.fromK + a_k;
            shared_A[elem] = distance[global_a_row * size + global_a_col];
        }

        // Cooperatively load B matrix
        for (int elem = tid; elem < shared_B_size; elem += total_threads)
        {
            int b_k = elem / N;
            int b_j = elem % N;
            dataSize_t global_b_row = meta.fromK + b_k;
            dataSize_t global_b_col = meta.fromJ + b_j;
            shared_B[elem] = distance[global_b_row * size + global_b_col];
        }
        __syncthreads();

        // Each thread processes multiple elements without explicitly declaring large arrays
        for (dataSize_t elem_id = tid; elem_id < total_elements; elem_id += total_threads)
        {
            int c_i = elem_id / N;
            int c_j = elem_id % N;

            dataSize_t global_c_row = meta.fromI + c_i;
            dataSize_t global_c_col = meta.fromJ + c_j;
            weight_t result = distance[global_c_row * size + global_c_col];

// Optimization 1: Unroll small K loop
#pragma unroll 8
            for (int k = 0; k < K; k++)
            {
                weight_t a_val = shared_A[c_i * K + k];
                weight_t b_val = shared_B[k * N + c_j];
                weight_t product = semiring_multiply(a_val, b_val);
                result = semiring_add(result, product);
            }

            distance[global_c_row * size + global_c_col] = result;
        }
    }

    else
    {
        // Strategy 2: General case, simple strided access
        for (dataSize_t elem_id = tid; elem_id < total_elements; elem_id += total_threads)
        {
            int c_i = elem_id / N;
            int c_j = elem_id % N;

            dataSize_t global_c_row = meta.fromI + c_i;
            dataSize_t global_c_col = meta.fromJ + c_j;
            weight_t result = distance[global_c_row * size + global_c_col];

            // Optimization 5: Address pre-calculation
            dataSize_t global_a_row = meta.fromI + c_i;
            dataSize_t global_b_col = meta.fromJ + c_j;

            for (int k = 0; k < K; k++)
            {
                dataSize_t global_k_idx = meta.fromK + k;
                weight_t a_val = distance[global_a_row * size + global_k_idx];
                weight_t b_val = distance[global_k_idx * size + global_b_col];
                weight_t product = semiring_multiply(a_val, b_val);
                result = semiring_add(result, product);
            }

            distance[global_c_row * size + global_c_col] = result;
        }
    }
}

#define MAX_CACHED_ELEMENTS 192

__global__ void SemiRingGEMM_1DShared_conflict(weight_t *distance, dataSize_t size, blockGEMM_metadata *metadata, conflictGEMM_offset *offsets)
{

    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    int start_idx = offsets[block_id].offset;
    int end_idx = offsets[block_id + 1].offset;

    if (start_idx >= end_idx)
        return;

    __shared__ weight_t shared_pool[MAX_SHARED_SIZE];

    // All metadata have the same fromI, fromJ, toI, toJ, directly use the first one
    blockGEMM_metadata first_meta = metadata[start_idx];
    int M = first_meta.toI - first_meta.fromI;
    int N = first_meta.toJ - first_meta.fromJ;
    dataSize_t total_elements = (dataSize_t)M * N;

    // Determine if entire C matrix can be cached in registers
    int max_elements_per_thread = (total_elements + total_threads - 1) / total_threads;
    bool can_cache_c = (max_elements_per_thread <= MAX_CACHED_ELEMENTS);

    if (can_cache_c)
    {
        // Strategy 1: Cache C matrix in registers
        register weight_t cached_c[MAX_CACHED_ELEMENTS];
        int cached_count = 0;

        // Initialize cached C matrix - interleaved allocation
        for (dataSize_t elem_id = tid; elem_id < total_elements && cached_count < MAX_CACHED_ELEMENTS; elem_id += total_threads)
        {
            int i = elem_id / N;
            int j = elem_id % N;
            int c_row = first_meta.fromI + i;
            int c_col = first_meta.fromJ + j;
            cached_c[cached_count] = distance[c_row * size + c_col];
            cached_count++;
        }

        // Process each metadata (K dimension differs)
        for (int meta_idx = start_idx; meta_idx < end_idx; meta_idx++)
        {
            blockGEMM_metadata meta = metadata[meta_idx];
            int K = meta.toK - meta.fromK;
            int shared_A_size = M * K;
            int shared_B_size = K * N;

            if (shared_A_size + shared_B_size <= MAX_SHARED_SIZE)
            {
                // Use shared memory
                weight_t *shared_A = shared_pool;
                weight_t *shared_B = shared_pool + shared_A_size;

                // Cooperatively load A matrix
                for (int elem = tid; elem < shared_A_size; elem += total_threads)
                {
                    int a_i = elem / K;
                    int a_k = elem % K;
                    dataSize_t global_a_row = meta.fromI + a_i;
                    dataSize_t global_a_col = meta.fromK + a_k;
                    shared_A[elem] = distance[global_a_row * size + global_a_col];
                }

                // Cooperatively load B matrix
                for (int elem = tid; elem < shared_B_size; elem += total_threads)
                {
                    int b_k = elem / N;
                    int b_j = elem % N;
                    dataSize_t global_b_row = meta.fromK + b_k;
                    dataSize_t global_b_col = meta.fromJ + b_j;
                    shared_B[elem] = distance[global_b_row * size + global_b_col];
                }
                __syncthreads();

                // Calculate contribution of current metadata
                int local_idx = 0;
                for (dataSize_t elem_id = tid; elem_id < total_elements && local_idx < cached_count; elem_id += total_threads)
                {
                    int i = elem_id / N;
                    int j = elem_id % N;

                    for (int k = 0; k < K; k++)
                    {
                        weight_t a_val = shared_A[i * K + k];
                        weight_t b_val = shared_B[k * N + j];
                        weight_t product = semiring_multiply(a_val, b_val);
                        cached_c[local_idx] = semiring_add(cached_c[local_idx], product);
                    }

                    local_idx++;
                }
                __syncthreads();
            }
            else
            {
                // Use global memory
                int local_idx = 0;
                for (dataSize_t elem_id = tid; elem_id < total_elements && local_idx < cached_count; elem_id += total_threads)
                {
                    int i = elem_id / N;
                    int j = elem_id % N;

                    dataSize_t global_a_row = meta.fromI + i;
                    dataSize_t global_b_col = meta.fromJ + j;

                    for (int k = 0; k < K; k++)
                    {
                        dataSize_t global_k_idx = meta.fromK + k;
                        weight_t a_val = distance[global_a_row * size + global_k_idx];
                        weight_t b_val = distance[global_k_idx * size + global_b_col];
                        weight_t product = semiring_multiply(a_val, b_val);
                        cached_c[local_idx] = semiring_add(cached_c[local_idx], product);
                    }

                    local_idx++;
                }
            }
        }

        // Write back to Global memory
        int local_idx = 0;
        for (dataSize_t elem_id = tid; elem_id < total_elements && local_idx < cached_count; elem_id += total_threads)
        {
            int i = elem_id / N;
            int j = elem_id % N;

            int c_row = first_meta.fromI + i;
            int c_col = first_meta.fromJ + j;

            if (offsets[block_id].need_atomic)
            {
                // Use atomic operation for write back
                atomicMinFloat(&distance[c_row * size + c_col], cached_c[local_idx]);
            }
            else
            {
                // Direct write back
                distance[c_row * size + c_col] = cached_c[local_idx];
            }
            local_idx++;
        }
    }
    else
    {
        // Strategy 2: Direct computation without caching C
        for (int meta_idx = start_idx; meta_idx < end_idx; meta_idx++)
        {
            blockGEMM_metadata meta = metadata[meta_idx];
            int K = meta.toK - meta.fromK;
            int shared_A_size = M * K;
            int shared_B_size = K * N;

            if (shared_A_size + shared_B_size <= MAX_SHARED_SIZE)
            {
                // Use shared memory
                weight_t *shared_A = shared_pool;
                weight_t *shared_B = shared_pool + shared_A_size;

                // Cooperatively load A matrix
                for (int elem = tid; elem < shared_A_size; elem += total_threads)
                {
                    int a_i = elem / K;
                    int a_k = elem % K;
                    dataSize_t global_a_row = meta.fromI + a_i;
                    dataSize_t global_a_col = meta.fromK + a_k;
                    shared_A[elem] = distance[global_a_row * size + global_a_col];
                }

                // Cooperatively load B matrix
                for (int elem = tid; elem < shared_B_size; elem += total_threads)
                {
                    int b_k = elem / N;
                    int b_j = elem % N;
                    dataSize_t global_b_row = meta.fromK + b_k;
                    dataSize_t global_b_col = meta.fromJ + b_j;
                    shared_B[elem] = distance[global_b_row * size + global_b_col];
                }
                __syncthreads();

                // Process C matrix elements in interleaved manner
                for (dataSize_t elem_id = tid; elem_id < total_elements; elem_id += total_threads)
                {
                    int i = elem_id / N;
                    int j = elem_id % N;
                    int c_row = first_meta.fromI + i;
                    int c_col = first_meta.fromJ + j;

                    weight_t gemm_result = distance[c_row * size + c_col];
                    for (int k = 0; k < K; k++)
                    {
                        weight_t a_val = shared_A[i * K + k];
                        weight_t b_val = shared_B[k * N + j];
                        weight_t product = semiring_multiply(a_val, b_val);
                        gemm_result = semiring_add(gemm_result, product);
                    }

                    if (offsets[block_id].need_atomic)
                    {
                        // Use atomic operation for write back
                        atomicMinFloat(&distance[c_row * size + c_col], gemm_result);
                    }
                    else
                    {
                        // Direct write back
                        distance[c_row * size + c_col] = gemm_result;
                    }
                }
                __syncthreads();
            }
            else
            {
                // Use global memory
                for (dataSize_t elem_id = tid; elem_id < total_elements; elem_id += total_threads)
                {
                    int i = elem_id / N;
                    int j = elem_id % N;
                    int c_row = first_meta.fromI + i;
                    int c_col = first_meta.fromJ + j;

                    weight_t gemm_result = distance[c_row * size + c_col];
                    dataSize_t global_a_row = meta.fromI + i;
                    dataSize_t global_b_col = meta.fromJ + j;

                    for (int k = 0; k < K; k++)
                    {
                        dataSize_t global_k_idx = meta.fromK + k;
                        weight_t a_val = distance[global_a_row * size + global_k_idx];
                        weight_t b_val = distance[global_k_idx * size + global_b_col];
                        weight_t product = semiring_multiply(a_val, b_val);
                        gemm_result = semiring_add(gemm_result, product);
                    }

                    if (offsets[block_id].need_atomic)
                    {
                        // Use atomic operation for write back
                        atomicMinFloat(&distance[c_row * size + c_col], gemm_result);
                    }
                    else
                    {
                        // Direct write back
                        distance[c_row * size + c_col] = gemm_result;
                    }
                }
            }
        }
    }
}


#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])
#define FETCH_FLOAT2(pointer) (reinterpret_cast<float2*>(&(pointer))[0])

__global__ void SemiRingGEMM_TiledShared(weight_t* __restrict__ distance, dataSize_t size, blockGEMM_metadata * __restrict__ metadata)
{
    const int block_id = blockIdx.x;
    const int tid = threadIdx.x; // Keep original 1D thread ID
    const int total_threads = blockDim.x; // Keep original total thread count

    // Get current block's task
    blockGEMM_metadata meta = metadata[block_id];
    const int M = meta.toI - meta.fromI;
    const int N = meta.toJ - meta.fromJ;
    const int K = meta.toK - meta.fromK;

    // Boundary check
    if (M <= 0 || N <= 0 || K <= 0)
        return;

    // Shared memory for Double Buffering
    // shared_A now has [TILE_SIZE_I][TILE_SIZE_K] layout (row-major)
    __shared__ __align__(16) weight_t shared_A[2][TILE_SIZE_I][TILE_SIZE_K];
    __shared__ __align__(16) weight_t shared_B[2][TILE_SIZE_K][TILE_SIZE_J];

    // Calculate actual number of register blocks needed (based on actual matrix size)
    const int reg_blocks_i = (M + REG_TILE_I - 1) / REG_TILE_I;
    const int reg_blocks_j = (N + REG_TILE_J - 1) / REG_TILE_J;
    const int total_reg_blocks = reg_blocks_i * reg_blocks_j;

    // Determine current thread's role
    bool is_compute_thread = (tid < total_reg_blocks);
    int reg_block_i = -1, reg_block_j = -1;
    int thread_start_i = -1, thread_start_j = -1;

    if (is_compute_thread)
    {
        reg_block_i = tid / reg_blocks_j;
        reg_block_j = tid % reg_blocks_j;
        thread_start_i = reg_block_i * REG_TILE_I;
        thread_start_j = reg_block_j * REG_TILE_J;

        // Secondary check: ensure thread doesn't go out of bounds
        if (thread_start_i >= M || thread_start_j >= N)
        {
            is_compute_thread = false;
        }
    }

    // Register array (only compute threads need this)
    weight_t reg_C[REG_TILE_I][REG_TILE_J];

    // Initialize registers (read current values)
    if (is_compute_thread)
    {
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            register int global_i = thread_start_i + ri;

            if (global_i < M)
            {
                dataSize_t global_row = meta.fromI + global_i;
                dataSize_t global_col_base = meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;
                
                // C matrix initialization can still use vectorized loading
                if (REG_TILE_J == 8 && addr % 4 == 0 && thread_start_j + 7 < N) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                    FETCH_FLOAT4(reg_C[ri][4]) = FETCH_FLOAT4(distance[addr + 4]);
                } 
                else if (REG_TILE_J == 4 && addr % 4 == 0 && thread_start_j + 3 < N) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                } 
                else {
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        register int global_j = thread_start_j + rj;
                        if (global_j < N)
                        {
                            reg_C[ri][rj] = distance[addr + rj];
                        }
                        else
                        {
                            reg_C[ri][rj] = get_semiring_add_identity();
                        }
                    }
                }
            }
            else
            {
                for (int rj = 0; rj < REG_TILE_J; rj++)
                {
                    reg_C[ri][rj] = get_semiring_add_identity();
                }
            }
        }
    }

    // Calculate number of blocks in K dimension
    int num_k_tiles = (K + TILE_SIZE_K - 1) / TILE_SIZE_K;
    int current_buffer = 0; // Current buffer index being computed (0 or 1)

    // --- Initial load of first K dimension block data into buffer 0 ---
    int k_start_0 = 0;
    int k_end_0 = min(k_start_0 + TILE_SIZE_K, K);
    int k_size_0 = k_end_0 - k_start_0;

    // Load A matrix into shared_A[0] (now TILE_SIZE_I x TILE_SIZE_K)
    // *** No longer using vectorized loading here, all changed to scalar loading ***
    int total_A_elements = M * k_size_0;
    for (int elem = tid; elem < total_A_elements; elem += total_threads) {
        int local_i = elem / k_size_0;
        int local_k = elem % k_size_0;

        dataSize_t global_row = meta.fromI + local_i;
        dataSize_t global_col = meta.fromK + k_start_0 + local_k;
        shared_A[0][local_i][local_k] = distance[global_row * size + global_col];
    }

    // Load B matrix into shared_B[0] (K x J)
    // This part remains unchanged as it's already efficient row-major loading and can be vectorized
    int total_B_elements_0 = k_size_0 * TILE_SIZE_J;
    for (int elem = tid; elem < total_B_elements_0; elem += total_threads)
    {
        int local_k = elem / TILE_SIZE_J; // Row index within shared_B
        int local_j = elem % TILE_SIZE_J; // Column index within shared_B

        // Map to global memory coordinates
        dataSize_t global_row = meta.fromK + k_start_0 + local_k;
        dataSize_t global_col = meta.fromJ + local_j;

        if (global_row < meta.toK && global_col < meta.toJ) { // Ensure within bounds
            shared_B[0][local_k][local_j] = distance[global_row * size + global_col];
        } 
    }

    __syncthreads(); // Ensure first block is loaded

    // K-dimension block processing (double buffering loop)
    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx)
    {
        int current_k_start = tile_idx * TILE_SIZE_K;
        int current_k_end = min(current_k_start + TILE_SIZE_K, K);
        int current_k_size = current_k_end - current_k_start;

        int next_k_start = (tile_idx + 1) * TILE_SIZE_K;
        int next_k_end = min(next_k_start + TILE_SIZE_K, K);
        int next_k_size = next_k_end - next_k_start;

        int current_buf_idx = current_buffer;
        int next_buf_idx = 1 - current_buffer; // Next buffer to load into

        // Stage 2: Only compute threads perform matrix multiplication (using current_buf_idx)
        if (is_compute_thread)
        {
            for (int k = 0; k < current_k_size; k++)
            {
                weight_t reg_A[REG_TILE_I];
                weight_t reg_B[REG_TILE_J];

                // Load A matrix values from shared memory to registers
                // Access pattern: shared_A[current_buf_idx][shared_i][k]
                // This access pattern (shared_A[shared_i][k] where shared_i varies within warp, k is fixed)
                // may cause shared memory bank conflicts because k is the innermost dimension.
                #pragma unroll
                for (int ri = 0; ri < REG_TILE_I; ri++)
                {
                    int shared_i = thread_start_i + ri;
                    if (shared_i < M) // Check shared memory block boundary
                    {
                        reg_A[ri] = shared_A[current_buf_idx][shared_i][k];
                    }
                    else
                    {
                        reg_A[ri] = get_semiring_add_identity();
                    }
                }

                FETCH_FLOAT4(reg_B[0]) = FETCH_FLOAT4(shared_B[current_buf_idx][k][thread_start_j]);
                if (REG_TILE_J == 8) {
                    FETCH_FLOAT4(reg_B[4]) = FETCH_FLOAT4(shared_B[current_buf_idx][k][thread_start_j+4]);
                }

                #pragma unroll
                for (int rj = 0; rj < REG_TILE_J; rj++)
                {
                    int shared_j = thread_start_j + rj;
                    if (shared_j >= N)
                    {
                        reg_B[rj] = get_semiring_add_identity();
                    }
                }

                // Perform semi-ring multiply-add operation
                #pragma unroll
                for (int ri = 0; ri < REG_TILE_I; ri++)
                {
                #pragma unroll
                for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        weight_t product = semiring_multiply(reg_A[ri], reg_B[rj]);
                        reg_C[ri][rj] = semiring_add(reg_C[ri][rj], product);
                    }
                }
            }
        }

        // --- Load next K dimension block data into buffer next_buf_idx ---
        // Only load if next block exists
        if (next_k_start < K)
        {
            // Load A matrix [M x k_size] -> shared_A[SMALL_TILE_SIZE_I][SMALL_TILE_SIZE_K]
            int total_A_elements = M * next_k_size;
            for (int elem = tid; elem < total_A_elements; elem += total_threads) {
                int local_i = elem / next_k_size;
                int local_k = elem % next_k_size;
                
                dataSize_t global_row = meta.fromI + local_i;
                dataSize_t global_col = meta.fromK + next_k_start + local_k;
                shared_A[next_buf_idx][local_i][local_k] = distance[global_row * size + global_col];
            }

            // Load B matrix into shared_B[next_buf_idx]
            int total_B_elements_next = next_k_size * TILE_SIZE_J;
            for (int elem = tid; elem < total_B_elements_next; elem += total_threads)
            {
                int local_k = elem / TILE_SIZE_J;
                int local_j = elem % TILE_SIZE_J;

                dataSize_t global_row = meta.fromK + next_k_start + local_k;
                dataSize_t global_col = meta.fromJ + local_j;

                if (global_row < meta.toK && global_col < meta.toJ) {
                    shared_B[next_buf_idx][local_k][local_j] = distance[global_row * size + global_col];
                } 
            }
        }

        __syncthreads(); // Ensure current computation is done and next block (if exists) is loaded

        current_buffer = next_buf_idx; // Switch to next buffer for next iteration
    } // end of double buffering loop

    // Stage 3: Compute threads write back results
    if (is_compute_thread)
    {
        #pragma unroll
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            int global_i = thread_start_i + ri;

            if (global_i < M)
            {
                dataSize_t global_row = meta.fromI + global_i;
                dataSize_t global_col_base = meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;

                // C matrix write back can still use vectorized writes
                if (REG_TILE_J == 8 &&  addr % 4 == 0 && thread_start_j + 7 < N)
                {
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                    FETCH_FLOAT4(distance[addr+4]) = FETCH_FLOAT4(reg_C[ri][4]);
                }
                else if (REG_TILE_J == 4 && addr % 4 == 0 && thread_start_j + 3 < N)
                {
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                }
                else
                {
                    #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        int global_j = thread_start_j + rj;
                        if (global_j < N)
                        {
                            distance[addr + rj] = reg_C[ri][rj];
                        }
                    }
                }
            }
        }
    }
}


__global__ void SemiRingGEMM_TiledSharedSmall(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata) {
    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;
    
    // Get current block's task
    blockGEMM_metadata meta = metadata[block_id];
    int M = meta.toI - meta.fromI;
    int N = meta.toJ - meta.fromJ;
    int K = meta.toK - meta.fromK;
    
    // Boundary check
    if (M <= 0 || N <= 0 || K <= 0) return;
    
    // Shared memory
    __shared__ __align__(16)  weight_t shared_A[SMALL_TILE_SIZE_I][SMALL_TILE_SIZE_K];
    __shared__ __align__(16)  weight_t shared_B[SMALL_TILE_SIZE_K][SMALL_TILE_SIZE_J];
    
    // Calculate actual number of register blocks needed (based on actual matrix size)
    int reg_blocks_i = (M + SMALL_REG_TILE_I - 1) / SMALL_REG_TILE_I;
    int reg_blocks_j = (N + SMALL_REG_TILE_J - 1) / SMALL_REG_TILE_J;
    int total_reg_blocks = reg_blocks_i * reg_blocks_j;
    
    // Determine current thread's role
    bool is_compute_thread = (tid < total_reg_blocks);
    int reg_block_i = -1, reg_block_j = -1;
    int thread_start_i = -1, thread_start_j = -1;
    
    if (is_compute_thread) {
        reg_block_i = tid / reg_blocks_j;
        reg_block_j = tid % reg_blocks_j;
        thread_start_i = reg_block_i * SMALL_REG_TILE_I;
        thread_start_j = reg_block_j * SMALL_REG_TILE_J;
        
        // Secondary check: ensure thread doesn't go out of bounds
        if (thread_start_i >= M || thread_start_j >= N) {
            is_compute_thread = false;
        }
    }
    
    // Register array (only compute threads need this)
    weight_t reg_C[SMALL_REG_TILE_I][SMALL_REG_TILE_J];
    
    // Initialize registers (read current values)
    if (is_compute_thread) {
        // Vectorized loading for each row
        for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
            register int global_i = thread_start_i + ri;
            
            if (global_i < M) {
                dataSize_t global_row = meta.fromI + global_i;
                dataSize_t global_col_base = meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;
                
                // Check if vectorized loading is possible (16-byte aligned + 4 elements within range)
                if (SMALL_REG_TILE_J == 4 && addr % 4 == 0 && thread_start_j + 3 < N) {
                    // Load 4 floats at once
                    float4 vec_data = *reinterpret_cast<const float4*>(&distance[addr]);
                    
                    reg_C[ri][0] = vec_data.x;
                    reg_C[ri][1] = vec_data.y;
                    reg_C[ri][2] = vec_data.z;
                    reg_C[ri][3] = vec_data.w;
                } else {
                    // Fall back to scalar loading + boundary handling
                    for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                        register int global_j = thread_start_j + rj;
                        if (global_j < N) {
                            reg_C[ri][rj] = distance[addr + rj];
                        } else {
                            reg_C[ri][rj] = get_semiring_add_identity();
                        }
                    }
                }
            } else {
                // Entire row is out of bounds
                for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                    reg_C[ri][rj] = get_semiring_add_identity();
                }
            }
        }
    } 
    
    // K-dimension block processing
    for (int k_start = 0; k_start < K; k_start += SMALL_TILE_SIZE_K) {
        int k_end = min(k_start + SMALL_TILE_SIZE_K, K);
        int k_size = k_end - k_start;
        
        // Stage 1: All threads cooperatively load data to shared memory
        
        // Load A matrix [M x k_size] -> shared_A[SMALL_TILE_SIZE_I][SMALL_TILE_SIZE_K]
        int total_A_elements = M * k_size;
        for (int elem = tid; elem < total_A_elements; elem += total_threads) {
            int local_i = elem / k_size;
            int local_k = elem % k_size;
            
            dataSize_t global_row = meta.fromI + local_i;
            dataSize_t global_col = meta.fromK + k_start + local_k;
            shared_A[local_i][local_k] = distance[global_row * size + global_col];
        }
        
        // Load B matrix [k_size x N] -> shared_B[SMALL_TILE_SIZE_K][SMALL_TILE_SIZE_J]
        int total_B_elements = k_size * SMALL_TILE_SIZE_J;
        for (int elem = tid; elem < total_B_elements; elem += total_threads) {
            int local_k = elem / SMALL_TILE_SIZE_J;
            int local_j = elem % SMALL_TILE_SIZE_J;
            
            dataSize_t global_row = meta.fromK + k_start + local_k;
            dataSize_t global_col = meta.fromJ + local_j;
            if (global_row < meta.toK && global_col < meta.toJ) {
                shared_B[local_k][local_j] = distance[global_row * size + global_col];
            }
        }
        
        __syncthreads();  // Wait for data loading to complete
        
        // Stage 2: Only compute threads perform matrix multiplication
        if (is_compute_thread) {
            // Compute for each k
            for (int k = 0; k < k_size; k++) {
                // Preload A and B row/column needed by current thread
                weight_t reg_A[SMALL_REG_TILE_I];
                weight_t reg_B[SMALL_REG_TILE_J];
                
                // Load A column
                #pragma unroll
                for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
                    int shared_i = thread_start_i + ri;
                    if (shared_i < M) {
                        reg_A[ri] = shared_A[shared_i][k];
                    } else {
                        reg_A[ri] = get_semiring_add_identity();
                    }
                }
                
                // Load B row
                FETCH_FLOAT4(reg_B[0]) = FETCH_FLOAT4(shared_B[k][thread_start_j]);
                
                // Handle boundaries: set out-of-range to identity
                #pragma unroll
                for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                    int shared_j = thread_start_j + rj;
                    if (shared_j >= N) {
                        reg_B[rj] = get_semiring_add_identity();
                    }
                }
                
                // Outer product computation: accumulate reg_A[i] * reg_B[j] to reg_C[i][j]
                #pragma unroll
                for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
                    #pragma unroll
                    for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                        weight_t product = semiring_multiply(reg_A[ri], reg_B[rj]);
                        reg_C[ri][rj] = semiring_add(reg_C[ri][rj], product);
                    }
                }
            }
        }
        
        __syncthreads();  // Wait for computation to complete, prepare for next round
    }
    
    // Stage 3: Compute threads write back results
    if (is_compute_thread) {
        // Vectorized write back: process 4 consecutive elements per row
        #pragma unroll
        for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
            int global_i = thread_start_i + ri;
            
            if (global_i < M) {
                dataSize_t global_row = meta.fromI + global_i;
                dataSize_t global_col_base = meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;
                
                // Check if vectorized write back is possible (4-byte aligned + 4 elements within range)
                if (SMALL_REG_TILE_J == 4 && addr % 4 == 0 && thread_start_j + 3 < N) {
                    // Write back 4 floats at once
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                } else {
                    // Fall back to scalar write back + boundary handling
                    #pragma unroll
                    for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                        int global_j = thread_start_j + rj;
                        if (global_j < N) {
                            distance[addr + rj] = reg_C[ri][rj];
                        }
                        // Don't write back out-of-bounds elements
                    }
                }
            }
            // Don't write back rows out of bounds
        }
    } 
}

__global__ void SemiRingGEMM_TiledSharedSmall_conflict(weight_t* distance, dataSize_t size, blockGEMM_metadata* metadata, conflictGEMM_offset* offsets) {
    int block_id = blockIdx.x;
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    // Get the range of metadata entries this block is responsible for
    int start_idx = offsets[block_id].offset;
    int end_idx = offsets[block_id + 1].offset;

    if (start_idx >= end_idx) return;

    // The C matrix (output) block is consistent across all GEMMs for this block_id.
    // So, we use the first metadata entry to define its dimensions (M x N).
    blockGEMM_metadata first_meta = metadata[start_idx];
    int M = first_meta.toI - first_meta.fromI;
    int N = first_meta.toJ - first_meta.fromJ;

    // Boundary check for M, N (should be > 0 for valid blocks)
    if (M <= 0 || N <= 0) return;

    // Shared memory for A and B tiles
    // Based on the guarantee "MNK will definitely be smaller than TILE", these static sizes are sufficient.
    __shared__ __align__(16) weight_t shared_A[SMALL_TILE_SIZE_K][SMALL_TILE_SIZE_I]; // K x M (transposed)
    __shared__ __align__(16) weight_t shared_B[SMALL_TILE_SIZE_K][SMALL_TILE_SIZE_J]; // K x N

    // Calculate the number of register blocks and determine thread's role
    // This defines which (SMALL_REG_TILE_I x SMALL_REG_TILE_J) sub-block of the M x N matrix
    // this thread will contribute to.
    int reg_blocks_i = (M + SMALL_REG_TILE_I - 1) / SMALL_REG_TILE_I;
    int reg_blocks_j = (N + SMALL_REG_TILE_J - 1) / SMALL_REG_TILE_J;
    int total_reg_blocks = reg_blocks_i * reg_blocks_j;

    bool is_compute_thread = (tid < total_reg_blocks);
    int reg_block_i = -1, reg_block_j = -1;
    int thread_start_i = -1, thread_start_j = -1; // Start row/col for this thread's REG_TILE in M x N block

    if (is_compute_thread) {
        reg_block_i = tid / reg_blocks_j;
        reg_block_j = tid % reg_blocks_j;
        thread_start_i = reg_block_i * SMALL_REG_TILE_I;
        thread_start_j = reg_block_j * SMALL_REG_TILE_J;

        // Secondary check: ensure thread doesn't go out of bounds of M x N
        if (thread_start_i >= M || thread_start_j >= N) {
            is_compute_thread = false;
        }
    }

    // Register array for C matrix (only compute threads need this)
    weight_t reg_C[SMALL_REG_TILE_I][SMALL_REG_TILE_J];

    // Phase 1: Initialize reg_C by reading from global memory (read C once)
    if (is_compute_thread) {
        #pragma unroll
        for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
            int global_i = thread_start_i + ri; // Index within M (0 to M-1)

            if (global_i < M) {
                // Map to global matrix coordinates using first_meta (for C matrix)
                dataSize_t global_row = first_meta.fromI + global_i;
                dataSize_t global_col_base = first_meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;

                // Check for vectorized load (16-byte alignment + 4 elements within N)
                if (SMALL_REG_TILE_J == 4 && addr % 4 == 0 && thread_start_j + 3 < N) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                } else {
                    // Fallback to scalar load + boundary handling
                    #pragma unroll
                    for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                        int global_j = thread_start_j + rj;
                        if (global_j < N) {
                            reg_C[ri][rj] = distance[addr + rj];
                        } else {
                            reg_C[ri][rj] = get_semiring_add_identity(); // Fill with identity if out of bounds
                        }
                    }
                }
            } else {
                // Entire row is out of bounds for M, fill with identity
                #pragma unroll
                for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                    reg_C[ri][rj] = get_semiring_add_identity();
                }
            }
        }
    }

    // Phase 2: Iterate through all GEMM contributions (compute all GEMMs)
    // This loop accumulates results into the reg_C initialized above.
    for (int meta_idx = start_idx; meta_idx < end_idx; meta_idx++) {
        blockGEMM_metadata current_meta = metadata[meta_idx];
        int K_current_meta = current_meta.toK - current_meta.fromK; // K for this specific metadata entry

        // Boundary check for K (should be > 0 for valid GEMM)
        if (K_current_meta <= 0) continue;

        // Loop over K dimension for tiling (within this current_meta's K range)
        for (int k_start = 0; k_start < K_current_meta; k_start += SMALL_TILE_SIZE_K) {
            int k_end = min(k_start + SMALL_TILE_SIZE_K, K_current_meta);
            int k_size = k_end - k_start; // Actual size of current K-tile

            // Stage 1: All threads collaborate to load A and B data into shared memory
            // Load A matrix [M x k_size] -> shared_A[SMALL_TILE_SIZE_K][SMALL_TILE_SIZE_I] (transposed)
            // M is the size of the current block, not necessarily SMALL_TILE_SIZE_I
            int total_A_elements = M * k_size;
            for (int elem = tid; elem < total_A_elements; elem += total_threads) {
                int local_i = elem / k_size; // Index within M (0 to M-1)
                int local_k = elem % k_size; // Index within k_size (0 to k_size-1)
                
                dataSize_t global_row = current_meta.fromI + local_i;
                dataSize_t global_col = current_meta.fromK + k_start + local_k; // Use current_meta's fromK and k_start
                shared_A[local_k][local_i] = distance[global_row * size + global_col];
            }
            
            // Load B matrix [k_size x N] -> shared_B[SMALL_TILE_SIZE_K][SMALL_TILE_SIZE_J]
            // N is the size of the current block, not necessarily SMALL_TILE_SIZE_J
            int total_B_elements = k_size * SMALL_TILE_SIZE_J;
            for (int elem = tid; elem < total_B_elements; elem += total_threads) {
                int local_k = elem / SMALL_TILE_SIZE_J; // Index within k_size (0 to k_size-1)
                int local_j = elem % SMALL_TILE_SIZE_J; // Index within N (0 to N-1)
                
                dataSize_t global_row = current_meta.fromK + k_start + local_k; // Use current_meta's fromK and k_start
                dataSize_t global_col = current_meta.fromJ + local_j;

                if (global_row < current_meta.toK && global_col < current_meta.toJ) { // Ensure within bounds
                    shared_B[local_k][local_j] = distance[global_row * size + global_col];
                }
            }
            
            __syncthreads(); // Wait for data to be loaded into shared memory

            // Stage 2: Only compute threads perform matrix multiplication
            if (is_compute_thread) {
                // For each k within the current k-tile
                for (int k_local_in_tile = 0; k_local_in_tile < k_size; k_local_in_tile++) {
                    weight_t reg_A_vals[SMALL_REG_TILE_I];
                    weight_t reg_B_vals[SMALL_REG_TILE_J];

                    // Load A values for current k_local_in_tile to registers
                    #pragma unroll
                    for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
                        int shared_i = thread_start_i + ri; // Index within M (0 to M-1)
                        if (shared_i < M) { // Check against actual M for this block
                            reg_A_vals[ri] = shared_A[k_local_in_tile][shared_i];
                        } else {
                            reg_A_vals[ri] = get_semiring_add_identity();
                        }
                    }

                    // Load B values for current k_local_in_tile to registers (using float4)
                    // thread_start_j is aligned as it's a multiple of SMALL_REG_TILE_J (4)
                    if (SMALL_REG_TILE_J == 4) {
                        FETCH_FLOAT4(reg_B_vals[0]) = FETCH_FLOAT4(shared_B[k_local_in_tile][thread_start_j]);
                    } 
                    else if (SMALL_REG_TILE_J == 2) {
                        FETCH_FLOAT2(reg_B_vals[0]) = FETCH_FLOAT2(shared_B[k_local_in_tile][thread_start_j]);
                    }
                    else {
                        reg_B_vals[0] = shared_B[k_local_in_tile][thread_start_j];
                    }

                    // Handle boundary for B values (if thread_start_j + rj goes beyond N)
                    #pragma unroll
                    for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                        int shared_j = thread_start_j + rj; // Index within N (0 to N-1)
                        if (shared_j >= N) { // Check against actual N for this block
                            reg_B_vals[rj] = get_semiring_add_identity();
                        }
                    }

                    // Outer product accumulation: reg_A_vals[i] * reg_B_vals[j] to reg_C[i][j]
                    #pragma unroll
                    for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
                        #pragma unroll
                        for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                            weight_t product = semiring_multiply(reg_A_vals[ri], reg_B_vals[rj]);
                            reg_C[ri][rj] = semiring_add(reg_C[ri][rj], product);
                        }
                    }
                } // End of k_local_in_tile loop
            } // End of is_compute_thread block
            __syncthreads(); // Wait for compute phase to complete before next K-tile or writing back
        } // End of k_start loop (for current_meta's K-dimension)
    } // End of meta_idx loop (all GEMMs computed for this block)

    // Phase 3: Write back final reg_C to global memory (write C once)
    if (is_compute_thread) {
        bool need_atomic_write = offsets[block_id].need_atomic;

        #pragma unroll
        for (int ri = 0; ri < SMALL_REG_TILE_I; ri++) {
            int global_i = thread_start_i + ri; // Index within M (0 to M-1)

            if (global_i < M) {
                // Map to global matrix coordinates using first_meta (for C matrix)
                dataSize_t global_row = first_meta.fromI + global_i;
                dataSize_t global_col_base = first_meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;

                // Check for vectorized write (16-byte alignment + 4 elements within N)
                if (SMALL_REG_TILE_J == 4 && addr % 4 == 0 && thread_start_j + 3 < N) {
                    if (need_atomic_write) {
                        // Atomic operations for float4 are not direct.
                        // Need to do it element by element.
                        atomicMinFloat(&distance[addr], reg_C[ri][0]);
                        atomicMinFloat(&distance[addr + 1], reg_C[ri][1]);
                        atomicMinFloat(&distance[addr + 2], reg_C[ri][2]);
                        atomicMinFloat(&distance[addr + 3], reg_C[ri][3]);
                    } else {
                        FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                    }
                } else {
                    // Fallback to scalar write + boundary handling
                    #pragma unroll
                    for (int rj = 0; rj < SMALL_REG_TILE_J; rj++) {
                        int global_j = thread_start_j + rj;
                        if (global_j < N) {
                            if (need_atomic_write) {
                                atomicMinFloat(&distance[addr + rj], reg_C[ri][rj]);
                            } else {
                                distance[addr + rj] = reg_C[ri][rj];
                            }
                        }
                        // Elements out of N bounds are not written back
                    }
                }
            }
            // Rows out of M bounds are not written back
        }
    }
}

__global__ void SemiRingGEMM_TiledShared_conflict(weight_t* __restrict__ distance, dataSize_t size, blockGEMM_metadata* __restrict__ all_metadata, conflictGEMM_offset* __restrict__ offsets)



{
    const int block_id = blockIdx.x;
    const int tid = threadIdx.x;
    const int total_threads = blockDim.x;

    // Get the range of metadata entries this block is responsible for
    const int start_idx = offsets[block_id].offset;
    const int end_idx = offsets[block_id + 1].offset;

    if (start_idx >= end_idx) return;

    // The C matrix (output) block is consistent across all GEMMs for this block_id.
    // So, we use the first metadata entry to define its dimensions (M x N).
    blockGEMM_metadata first_meta = all_metadata[start_idx];
    const int M = first_meta.toI - first_meta.fromI;
    const int N = first_meta.toJ - first_meta.fromJ;

    // Boundary check for M, N (should be > 0 for valid blocks)
    if (M <= 0 || N <= 0) return;

    // Shared memory for Double Buffering
    __shared__ __align__(16) weight_t shared_A[2][TILE_SIZE_K][TILE_SIZE_I]; // K x M (transposed)
    __shared__ __align__(16) weight_t shared_B[2][TILE_SIZE_K][TILE_SIZE_J]; // K x N

    // Calculate the number of register blocks and determine thread's role
    const int reg_blocks_i = (M + REG_TILE_I - 1) / REG_TILE_I;
    const int reg_blocks_j = (N + REG_TILE_J - 1) / REG_TILE_J;
    const int total_reg_blocks = reg_blocks_i * reg_blocks_j;

    bool is_compute_thread = (tid < total_reg_blocks);
    int reg_block_i = -1, reg_block_j = -1;
    int thread_start_i = -1, thread_start_j = -1;

    if (is_compute_thread)
    {
        reg_block_i = tid / reg_blocks_j;
        reg_block_j = tid % reg_blocks_j;
        thread_start_i = reg_block_i * REG_TILE_I;
        thread_start_j = reg_block_j * REG_TILE_J;

        // Secondary check: ensure thread doesn't go out of bounds of M x N
        if (thread_start_i >= M || thread_start_j >= N)
        {
            is_compute_thread = false;
        }
    }

    // Register array (only compute threads need this)
    weight_t reg_C[REG_TILE_I][REG_TILE_J];

    // Phase 1: Initialize reg_C by reading from global memory (read C once)
    if (is_compute_thread)
    {
        #pragma unroll
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            register int global_i = thread_start_i + ri;

            if (global_i < M)
            {
                dataSize_t global_row = first_meta.fromI + global_i;
                dataSize_t global_col_base = first_meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;

                // Check for vectorized load (16-byte alignment + enough elements within N)
                if (REG_TILE_J == 8 && reinterpret_cast<size_t>(&distance[addr]) % 16 == 0 && thread_start_j + 7 < N) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                    FETCH_FLOAT4(reg_C[ri][4]) = FETCH_FLOAT4(distance[addr + 4]);
                }
                else if (REG_TILE_J == 4 && reinterpret_cast<size_t>(&distance[addr]) % 16 == 0 && thread_start_j + 3 < N) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                }
                else {
                    // Fallback to scalar load + boundary handling
                    #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        register int global_j = thread_start_j + rj;
                        if (global_j < N) {
                            reg_C[ri][rj] = distance[addr + rj];
                        } else {
                            reg_C[ri][rj] = get_semiring_add_identity();
                        }
                    }
                }
            }
            else {
                // Entire row is out of bounds, fill with identity
                #pragma unroll
                for (int rj = 0; rj < REG_TILE_J; rj++) {
                    reg_C[ri][rj] = get_semiring_add_identity();
                }
            }
        }
    }
    __syncthreads(); // Ensure C is loaded before any computation starts

    // Phase 2: Iterate through all GEMM contributions (compute all GEMMs)
    // This loop accumulates results into the reg_C initialized above.
    for (int meta_idx = start_idx; meta_idx < end_idx; meta_idx++) {
        blockGEMM_metadata current_meta = all_metadata[meta_idx];
        const int K_current_meta = current_meta.toK - current_meta.fromK; // K for this specific metadata entry

        // Boundary check for K (should be > 0 for valid GEMM)
        if (K_current_meta <= 0) continue;

        // Calculate K-dimension tiles for this specific GEMM
        int num_k_tiles = (K_current_meta + TILE_SIZE_K - 1) / TILE_SIZE_K;
        int current_buffer = 0; // Current buffer index for double buffering (0 or 1)

        // --- Initial load of the first K-tile data into buffer 0 ---
        int k_start_0 = 0;
        int k_end_0 = min(k_start_0 + TILE_SIZE_K, K_current_meta);
        int k_size_0 = k_end_0 - k_start_0;

        // Load A matrix into shared_A[0]
        for (int i_idx = tid; i_idx < M; i_idx += total_threads)
        {
            dataSize_t global_row = current_meta.fromI + i_idx;
            dataSize_t global_k_start_idx = current_meta.fromK + k_start_0;
            weight_t* global_ptr_base = &distance[global_row * size + global_k_start_idx];

            size_t current_global_ptr_byte_addr = reinterpret_cast<size_t>(global_ptr_base);
            size_t bytes_to_align = (16 - (current_global_ptr_byte_addr % 16)) % 16;
            int misalignment_elements = bytes_to_align / sizeof(weight_t);
            misalignment_elements = min(misalignment_elements, k_size_0);

            for (int k_offset = 0; k_offset < misalignment_elements; ++k_offset) {
                shared_A[0][k_offset][i_idx] = global_ptr_base[k_offset];
            }
            int aligned_start_k = misalignment_elements;
            int num_elements_remaining = k_size_0 - aligned_start_k;
            int num_float4_blocks = num_elements_remaining / 4;
            for (int block = 0; block < num_float4_blocks; ++block) {
                int current_k_offset = aligned_start_k + block * 4;

                float4 temp_vec = FETCH_FLOAT4(global_ptr_base[current_k_offset]);
                shared_A[0][current_k_offset][i_idx] = temp_vec.x;
                shared_A[0][current_k_offset + 1][i_idx] = temp_vec.y;
                shared_A[0][current_k_offset + 2][i_idx] = temp_vec.z;
                shared_A[0][current_k_offset + 3][i_idx] = temp_vec.w;
            }
            int scalar_tail_start_k = aligned_start_k + num_float4_blocks * 4;
            for (int k_offset = scalar_tail_start_k; k_offset < k_size_0; ++k_offset) {
                shared_A[0][k_offset][i_idx] = global_ptr_base[k_offset];
            }
        }

        // Load B matrix into shared_B[0] (using current_meta's fromK/fromJ)
        // Note: N is the block's N, not TILE_SIZE_J. Shared memory is TILE_SIZE_J.
        int total_B_elements_0 = k_size_0 * TILE_SIZE_J;
        for (int elem = tid; elem < total_B_elements_0; elem += total_threads)
        {
            int local_k = elem / TILE_SIZE_J; // Index within k_size_0
            int local_j = elem % TILE_SIZE_J; // Index within N

            dataSize_t global_row = current_meta.fromK + k_start_0 + local_k;
            dataSize_t global_col = current_meta.fromJ + local_j;

            if (global_row < current_meta.toK && global_col < current_meta.toJ) {
                shared_B[0][local_k][local_j] = distance[global_row * size + global_col];
            }
        }
        __syncthreads(); // Ensure first tile is loaded

        // K-dimension tiling loop (double buffering)
        for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx)
        {
            int current_k_start = tile_idx * TILE_SIZE_K;
            int current_k_end = min(current_k_start + TILE_SIZE_K, K_current_meta);
            int current_k_size = current_k_end - current_k_start;

            int next_k_start = (tile_idx + 1) * TILE_SIZE_K;
            int next_k_end = min(next_k_start + TILE_SIZE_K, K_current_meta);
            int next_k_size = next_k_end - next_k_start;

            int current_buf_idx = current_buffer;
            int next_buf_idx = 1 - current_buffer; // Next buffer to load into

            // Stage 2: Only compute threads perform matrix multiplication (using current_buf_idx)
            if (is_compute_thread)
            {
                for (int k_local_in_tile = 0; k_local_in_tile < current_k_size; k_local_in_tile++)
                {
                    weight_t reg_A_vals[REG_TILE_I];
                    weight_t reg_B_vals[REG_TILE_J];

                    // Load A values for current k_local_in_tile to registers
                    #pragma unroll
                    for (int ri = 0; ri < REG_TILE_I; ri++)
                    {
                        int shared_i = thread_start_i + ri;
                        if (shared_i < M) {
                            reg_A_vals[ri] = shared_A[current_buf_idx][k_local_in_tile][shared_i];
                        } else {
                            reg_A_vals[ri] = get_semiring_add_identity();
                        }
                    }

                    // Load B values for current k_local_in_tile to registers (using float4)
                    // thread_start_j is aligned as it's a multiple of REG_TILE_J (4 or 8)
                    FETCH_FLOAT4(reg_B_vals[0]) = FETCH_FLOAT4(shared_B[current_buf_idx][k_local_in_tile][thread_start_j]);

                    if (REG_TILE_J == 8) {
                        FETCH_FLOAT4(reg_B_vals[4]) = FETCH_FLOAT4(shared_B[current_buf_idx][k_local_in_tile][thread_start_j + 4]);
                    }

                    // Handle boundary for B values (if thread_start_j + rj goes beyond N)
                    #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        int shared_j = thread_start_j + rj;
                        if (shared_j >= N) {
                            reg_B_vals[rj] = get_semiring_add_identity();
                        }
                    }

                    // Outer product accumulation: reg_A_vals[i] * reg_B_vals[j] to reg_C[i][j]
                    #pragma unroll
                    for (int ri = 0; ri < REG_TILE_I; ri++) {
                        #pragma unroll
                        for (int rj = 0; rj < REG_TILE_J; rj++) {
                            weight_t product = semiring_multiply(reg_A_vals[ri], reg_B_vals[rj]);
                            reg_C[ri][rj] = semiring_add(reg_C[ri][rj], product);
                        }
                    }
                } // End of k_local_in_tile loop
            } // End of is_compute_thread block

            // --- Load next K-tile data into buffer next_buf_idx ---
            // Only load if there's a next tile
            if (next_k_start < K_current_meta)
            {
                // Load A matrix into shared_A[next_buf_idx]
                for (int i_idx = tid; i_idx < M; i_idx += total_threads)
                {
                    dataSize_t global_row = current_meta.fromI + i_idx;
                    dataSize_t global_k_start_idx = current_meta.fromK + next_k_start;
                    weight_t* global_ptr_base = &distance[global_row * size + global_k_start_idx];

                    size_t current_global_ptr_byte_addr = reinterpret_cast<size_t>(global_ptr_base);
                    size_t bytes_to_align = (16 - (current_global_ptr_byte_addr % 16)) % 16;
                    int misalignment_elements = bytes_to_align / sizeof(weight_t);
                    misalignment_elements = min(misalignment_elements, next_k_size);

                    for (int k_offset = 0; k_offset < misalignment_elements; ++k_offset) {
                        shared_A[next_buf_idx][k_offset][i_idx] = global_ptr_base[k_offset];
                    }
                    int aligned_start_k = misalignment_elements;
                    int num_elements_remaining = next_k_size - aligned_start_k;
                    int num_float4_blocks = num_elements_remaining / 4;
                    for (int block = 0; block < num_float4_blocks; ++block) {
                        int current_k_offset = aligned_start_k + block * 4;
                        float4 temp_vec = FETCH_FLOAT4(global_ptr_base[current_k_offset]);
                        shared_A[next_buf_idx][current_k_offset][i_idx] = temp_vec.x;
                        shared_A[next_buf_idx][current_k_offset + 1][i_idx] = temp_vec.y;
                        shared_A[next_buf_idx][current_k_offset + 2][i_idx] = temp_vec.z;
                        shared_A[next_buf_idx][current_k_offset + 3][i_idx] = temp_vec.w;
                    }
                    int scalar_tail_start_k = aligned_start_k + num_float4_blocks * 4;
                    for (int k_offset = scalar_tail_start_k; k_offset < next_k_size; ++k_offset) {
                        shared_A[next_buf_idx][k_offset][i_idx] = global_ptr_base[k_offset];
                    }
                }

                // Load B matrix into shared_B[next_buf_idx]
                int total_B_elements_next = next_k_size * TILE_SIZE_J;
                for (int elem = tid; elem < total_B_elements_next; elem += total_threads)
                {
                    int local_k = elem / TILE_SIZE_J;
                    int local_j = elem % TILE_SIZE_J;

                    dataSize_t global_row = current_meta.fromK + next_k_start + local_k;
                    dataSize_t global_col = current_meta.fromJ + local_j;

                    if (global_row < current_meta.toK && global_col < current_meta.toJ) {
                        shared_B[next_buf_idx][local_k][local_j] = distance[global_row * size + global_col];
                    } 

                }
            }

            __syncthreads(); // Ensure current compute is done, and next tile (if any) is loaded

            current_buffer = next_buf_idx; // Switch to the next buffer for the next iteration
        } // end of double buffering loop for current_meta
    } // End of meta_idx loop (all GEMMs computed for this block)

    // Phase 3: Write back final reg_C to global memory (write C once)
    if (is_compute_thread) {
        bool need_atomic_write = offsets[block_id].need_atomic;

        #pragma unroll
        for (int ri = 0; ri < REG_TILE_I; ri++) {
            int global_i = thread_start_i + ri;

            if (global_i < M) {
                dataSize_t global_row = first_meta.fromI + global_i;
                dataSize_t global_col_base = first_meta.fromJ + thread_start_j;
                dataSize_t addr = global_row * size + global_col_base;

                // Check for vectorized write (16-byte alignment + enough elements within N)
                if (REG_TILE_J == 8 && reinterpret_cast<size_t>(&distance[addr]) % 16 == 0 && thread_start_j + 7 < N) {
                    if (need_atomic_write) {
                        atomicMinFloat(&distance[addr], reg_C[ri][0]);
                        atomicMinFloat(&distance[addr + 1], reg_C[ri][1]);
                        atomicMinFloat(&distance[addr + 2], reg_C[ri][2]);
                        atomicMinFloat(&distance[addr + 3], reg_C[ri][3]);
                        atomicMinFloat(&distance[addr + 4], reg_C[ri][4]);
                        atomicMinFloat(&distance[addr + 5], reg_C[ri][5]);
                        atomicMinFloat(&distance[addr + 6], reg_C[ri][6]);
                        atomicMinFloat(&distance[addr + 7], reg_C[ri][7]);
                    } else {
                        FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                        FETCH_FLOAT4(distance[addr + 4]) = FETCH_FLOAT4(reg_C[ri][4]);
                    }
                }
                else if (REG_TILE_J == 4 && reinterpret_cast<size_t>(&distance[addr]) % 16 == 0 && thread_start_j + 3 < N) {
                    if (need_atomic_write) {
                        atomicMinFloat(&distance[addr], reg_C[ri][0]);
                        atomicMinFloat(&distance[addr + 1], reg_C[ri][1]);
                        atomicMinFloat(&distance[addr + 2], reg_C[ri][2]);
                        atomicMinFloat(&distance[addr + 3], reg_C[ri][3]);
                    } else {
                        FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                    }
                }
                else {
                    // Fallback to scalar write + boundary handling
                    #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; rj++) {
                        int global_j = thread_start_j + rj;
                        if (global_j < N) {
                            if (need_atomic_write) {
                                atomicMinFloat(&distance[addr + rj], reg_C[ri][rj]);
                            } else {
                                distance[addr + rj] = reg_C[ri][rj];
                            }
                        }
                        // Elements out of N bounds are not written back
                    }
                }
            }
            // Rows out of M bounds are not written back
        }
    }
}


__global__ void SemiRingGEMM_TiledShared_for_whole(
    weight_t* __restrict__ distance,
    dataSize_t global_matrix_dim, // Dimension of entire large matrix (e.g., N in N x N matrix)
    blockGEMM_metadata metadata   // Directly pass single problem's metadata
) {
    // blockIdx.y is used for blocking in the I dimension of the overall problem
    // blockIdx.x is used for blocking in the J dimension of the overall problem
    const int i_tile_idx = blockIdx.y;
    const int j_tile_idx = blockIdx.x;

    // Calculate actual I, J dimension range for current CUDA thread block to process
    // These are absolute indices relative to global_matrix_dim
    const dataSize_t block_global_fromI = metadata.fromI + i_tile_idx * TILE_SIZE_I;
    const dataSize_t block_global_toI   = min(block_global_fromI + TILE_SIZE_I, metadata.toI);

    const dataSize_t block_global_fromJ = metadata.fromJ + j_tile_idx * TILE_SIZE_J;
    const dataSize_t block_global_toJ   = min(block_global_fromJ + TILE_SIZE_J, metadata.toJ);

    // K dimension is the same overall K dimension for each block
    const dataSize_t block_global_fromK = metadata.fromK;
    const dataSize_t block_global_toK   = metadata.toK;

    // Calculate actual size of sub-matrix processed by current thread block
    // These M, N, K are local sizes relative to current thread block
    const int M = block_global_toI - block_global_fromI; // Number of rows in current block (<= TILE_SIZE_I)
    const int N = block_global_toJ - block_global_fromJ; // Number of columns in current block (<= TILE_SIZE_J)
    const int K = block_global_toK - block_global_fromK; // Total K dimension length of current block

    // Boundary check: return directly if computation region of current block is empty
    if (M <= 0 || N <= 0 || K <= 0)
        return;

    const int tid = threadIdx.x;
    const int total_threads = blockDim.x;

    // Shared memory for Double Buffering
    // Note: Shared memory size is fixed to TILE_SIZE_I and TILE_SIZE_J, as each block only processes a block of this size
    __shared__ __align__(16) weight_t shared_A[2][TILE_SIZE_K][TILE_SIZE_I];
    __shared__ __align__(16) weight_t shared_B[2][TILE_SIZE_K][TILE_SIZE_J];

    // Calculate actual number of register blocks needed (based on current block's actual M, N sizes)
    const int reg_blocks_i = (M + REG_TILE_I - 1) / REG_TILE_I;
    const int reg_blocks_j = (N + REG_TILE_J - 1) / REG_TILE_J;
    const int total_reg_blocks = reg_blocks_i * reg_blocks_j;

    // Determine current thread's role
    bool is_compute_thread = (tid < total_reg_blocks);
    int reg_block_i = -1, reg_block_j = -1;
    int thread_start_i_local = -1, thread_start_j_local = -1; // Thread's local starting index within current block

    if (is_compute_thread)
    {
        reg_block_i = tid / reg_blocks_j;
        reg_block_j = tid % reg_blocks_j;
        thread_start_i_local = reg_block_i * REG_TILE_I;
        thread_start_j_local = reg_block_j * REG_TILE_J;

        // Secondary check: ensure thread doesn't go out of bounds
        if (thread_start_i_local >= M || thread_start_j_local >= N)
        {
            is_compute_thread = false;
        }
    }

    // Register array (only compute threads need this)
    weight_t reg_C[REG_TILE_I][REG_TILE_J];

    // Initialize registers (read current values)
    if (is_compute_thread)
    {
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            register int local_i_in_block = thread_start_i_local + ri; // Thread's local row index within current block

            if (local_i_in_block < M) // Ensure within M range of current block
            {
                dataSize_t global_row = block_global_fromI + local_i_in_block; // Global row index
                dataSize_t global_col_base = block_global_fromJ + thread_start_j_local; // Global column base
                dataSize_t addr = global_row * global_matrix_dim + global_col_base;
                
                // Use vectorized loading optimization
                if (REG_TILE_J == 8 && addr % 4 == 0 && (thread_start_j_local + 7 < N)) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                    FETCH_FLOAT4(reg_C[ri][4]) = FETCH_FLOAT4(distance[addr + 4]);
                } 
                else if (REG_TILE_J == 4 && addr % 4 == 0 && (thread_start_j_local + 3 < N)) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                } 
                else { // Fall back to scalar loading
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        register int local_j_in_block = thread_start_j_local + rj; // Thread's local column index within current block
                        if (local_j_in_block < N) // Ensure within N range of current block
                        {
                            reg_C[ri][rj] = distance[addr + rj];
                        }
                        else
                        {
                            reg_C[ri][rj] = get_semiring_add_identity();
                        }
                    }
                }
            }
            else // Out of M range of current block, fill with additive identity
            {
                for (int rj = 0; rj < REG_TILE_J; rj++)
                {
                    reg_C[ri][rj] = get_semiring_add_identity();
                }
            }
        }
    }

    // Calculate number of blocks in K dimension (based on total K dimension length of current block)
    int num_k_tiles = (K + TILE_SIZE_K - 1) / TILE_SIZE_K;
    int current_buffer = 0; // Current buffer index being computed (0 or 1)

    // --- Initial load of first K dimension block data into buffer 0 ---
    int k_start_0_local = 0; // K dimension local starting index
    int k_end_0_local = min(k_start_0_local + TILE_SIZE_K, K);
    int k_size_0_local = k_end_0_local - k_start_0_local;

    // Load A matrix into shared_A[0]
    // Here i_idx is the local row index within current block (0 to M-1)
    for (int i_idx = tid; i_idx < M; i_idx += total_threads)
    {
        dataSize_t global_row = block_global_fromI + i_idx; // Global row index
        dataSize_t global_k_start_idx = block_global_fromK + k_start_0_local; // Global K dimension starting index
        weight_t* global_ptr_base = &distance[global_row * global_matrix_dim + global_k_start_idx];

        // Optimization: handle memory alignment and vectorized loading
        size_t current_global_ptr_byte_addr = reinterpret_cast<size_t>(global_ptr_base);
        size_t bytes_to_align = (16 - (current_global_ptr_byte_addr % 16)) % 16;
        int misalignment_elements = bytes_to_align / sizeof(weight_t);
        misalignment_elements = min(misalignment_elements, k_size_0_local);

        for (int k_offset = 0; k_offset < misalignment_elements; ++k_offset)
        {
            shared_A[0][k_offset][i_idx] = global_ptr_base[k_offset];
        }

        int aligned_start_k = misalignment_elements;
        int num_elements_remaining = k_size_0_local - aligned_start_k;
        int num_float4_blocks = num_elements_remaining / 4;

        for (int block = 0; block < num_float4_blocks; ++block)
        {
            int current_k_offset = aligned_start_k + block * 4;
            float4 temp_vec = FETCH_FLOAT4(global_ptr_base[current_k_offset]);
            shared_A[0][current_k_offset][i_idx] = temp_vec.x;
            shared_A[0][current_k_offset + 1][i_idx] = temp_vec.y;
            shared_A[0][current_k_offset + 2][i_idx] = temp_vec.z;
            shared_A[0][current_k_offset + 3][i_idx] = temp_vec.w;
        }

        int scalar_tail_start_k = aligned_start_k + num_float4_blocks * 4;
        for (int k_offset = scalar_tail_start_k; k_offset < k_size_0_local; ++k_offset)
        {
            shared_A[0][k_offset][i_idx] = global_ptr_base[k_offset];
        }
    }

    // Load B matrix into shared_B[0] (fall back to previous scalar, scattered loading)
    // Here local_j is the local column index within current block (0 to N-1)
    int total_B_elements_0 = k_size_0_local * TILE_SIZE_J; // Note this is TILE_SIZE_J, not N
    for (int elem = tid; elem < total_B_elements_0; elem += total_threads)
    {
        int local_k_in_tile = elem / TILE_SIZE_J; // Row index within shared_B (0 to k_size_0_local-1)
        int local_j_in_tile = elem % TILE_SIZE_J; // Column index within shared_B (0 to TILE_SIZE_J-1)

        // Map to global memory coordinates
        dataSize_t global_row = block_global_fromK + local_k_in_tile; // Global row index (K dimension)
        dataSize_t global_col = block_global_fromJ + local_j_in_tile; // Global column index (J dimension)

        // Ensure not exceeding N range of current block
        if (local_j_in_tile < N) {
            shared_B[0][local_k_in_tile][local_j_in_tile] = distance[global_row * global_matrix_dim + global_col];
        } else {
            shared_B[0][local_k_in_tile][local_j_in_tile] = get_semiring_add_identity();
        }
    }

    __syncthreads(); // Ensure first K dimension block is loaded

    // K dimension block processing (double buffering loop)
    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx)
    {
        int current_k_start_local = tile_idx * TILE_SIZE_K;
        int current_k_end_local = min(current_k_start_local + TILE_SIZE_K, K);
        int current_k_size_local = current_k_end_local - current_k_start_local;

        int next_k_start_local = (tile_idx + 1) * TILE_SIZE_K;
        int next_k_end_local = min(next_k_start_local + TILE_SIZE_K, K);
        int next_k_size_local = next_k_end_local - next_k_start_local;

        int current_buf_idx = current_buffer;
        int next_buf_idx = 1 - current_buffer; // Next buffer to load into

        // Stage 2: Only compute threads perform matrix multiplication (using current_buf_idx)
        if (is_compute_thread)
        {
            for (int k = 0; k < current_k_size_local; k++)
            {
                weight_t reg_A[REG_TILE_I];
                weight_t reg_B[REG_TILE_J];

                #pragma unroll
                for (int ri = 0; ri < REG_TILE_I; ri++)
                {
                    int shared_i_local = thread_start_i_local + ri;
                    if (shared_i_local < M) // Ensure within M range of current block
                    {
                        reg_A[ri] = shared_A[current_buf_idx][k][shared_i_local];
                    }
                    else
                    {
                        reg_A[ri] = get_semiring_add_identity();
                    }
                }


                FETCH_FLOAT4(reg_B[0]) = FETCH_FLOAT4(shared_B[current_buf_idx][k][thread_start_j_local]);
                if (REG_TILE_J == 8) {
                    FETCH_FLOAT4(reg_B[4]) = FETCH_FLOAT4(shared_B[current_buf_idx][k][thread_start_j_local+4]);
                }

                #pragma unroll
                for (int rj = 0; rj < REG_TILE_J; rj++)
                {
                    int shared_j = thread_start_j_local + rj;
                    if (shared_j >= N)
                    {
                        reg_B[rj] = get_semiring_add_identity();
                    }
                }

                #pragma unroll
                for (int ri = 0; ri < REG_TILE_I; ++ri)
                {
                #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; ++rj)
                    {
                        weight_t product = semiring_multiply(reg_A[ri], reg_B[rj]);
                        reg_C[ri][rj] = semiring_add(reg_C[ri][rj], product);
                    }
                }
            }
        }

        // --- Load next K dimension block data into buffer next_buf_idx ---
        // Only load if next block exists
        if (next_k_start_local < K)
        {
            // Load A matrix into shared_A[next_buf_idx]
            for (int i_idx = tid; i_idx < M; i_idx += total_threads)
            {
                dataSize_t global_row = block_global_fromI + i_idx;
                dataSize_t global_k_start_idx = block_global_fromK + next_k_start_local;
                weight_t* global_ptr_base = &distance[global_row * global_matrix_dim + global_k_start_idx];

                // Optimization: handle memory alignment and vectorized loading
                size_t current_global_ptr_byte_addr = reinterpret_cast<size_t>(global_ptr_base);
                size_t bytes_to_align = (16 - (current_global_ptr_byte_addr % 16)) % 16;
                int misalignment_elements = bytes_to_align / sizeof(weight_t);
                misalignment_elements = min(misalignment_elements, next_k_size_local);

                for (int k_offset = 0; k_offset < misalignment_elements; ++k_offset)
                {
                    shared_A[next_buf_idx][k_offset][i_idx] = global_ptr_base[k_offset];
                }

                int aligned_start_k = misalignment_elements;
                int num_elements_remaining = next_k_size_local - aligned_start_k;
                int num_float4_blocks = num_elements_remaining / 4;

                for (int block = 0; block < num_float4_blocks; ++block)
                {
                    int current_k_offset = aligned_start_k + block * 4;
                    float4 temp_vec = FETCH_FLOAT4(global_ptr_base[current_k_offset]);
                    shared_A[next_buf_idx][current_k_offset][i_idx] = temp_vec.x;
                    shared_A[next_buf_idx][current_k_offset + 1][i_idx] = temp_vec.y;
                    shared_A[next_buf_idx][current_k_offset + 2][i_idx] = temp_vec.z;
                    shared_A[next_buf_idx][current_k_offset + 3][i_idx] = temp_vec.w;
                }

                int scalar_tail_start_k = aligned_start_k + num_float4_blocks * 4;
                for (int k_offset = scalar_tail_start_k; k_offset < next_k_size_local; ++k_offset)
                {
                    shared_A[next_buf_idx][k_offset][i_idx] = global_ptr_base[k_offset];
                }
            }

            // Load B matrix into shared_B[next_buf_idx]
            int total_B_elements_next = next_k_size_local * TILE_SIZE_J;
            for (int elem = tid; elem < total_B_elements_next; elem += total_threads)
            {
                int local_k_in_tile = elem / TILE_SIZE_J;
                int local_j_in_tile = elem % TILE_SIZE_J;

                dataSize_t global_row = block_global_fromK + next_k_start_local + local_k_in_tile;
                dataSize_t global_col = block_global_fromJ + local_j_in_tile;

                if (local_j_in_tile < N) { // Ensure not exceeding N range of current block
                    shared_B[next_buf_idx][local_k_in_tile][local_j_in_tile] = distance[global_row * global_matrix_dim + global_col];
                } else {
                    shared_B[next_buf_idx][local_k_in_tile][local_j_in_tile] = get_semiring_add_identity();
                }
            }
        }

        __syncthreads(); // Ensure current computation is done and next block (if exists) is loaded

        current_buffer = next_buf_idx; // Switch to next buffer for next iteration
    } // end of double buffering loop

    // Stage 3: Compute threads write back results
    if (is_compute_thread)
    {
        #pragma unroll
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            int local_i_in_block = thread_start_i_local + ri;

            if (local_i_in_block < M) // Ensure within M range of current block
            {
                dataSize_t global_row = block_global_fromI + local_i_in_block;
                dataSize_t global_col_base = block_global_fromJ + thread_start_j_local;
                dataSize_t addr = global_row * global_matrix_dim + global_col_base;

                // Vectorized store optimization
                if (REG_TILE_J == 8 && addr % 4 == 0 && (thread_start_j_local + 7 < N))
                {
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                    FETCH_FLOAT4(distance[addr+4]) = FETCH_FLOAT4(reg_C[ri][4]);
                }
                else if (REG_TILE_J == 4 && addr % 4 == 0 && (thread_start_j_local + 3 < N))
                {
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                }
                else // Fall back to scalar store
                {
                    #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        int local_j_in_block = thread_start_j_local + rj;
                        if (local_j_in_block < N) // Ensure within N range of current block
                        {
                            distance[addr + rj] = reg_C[ri][rj];
                        }
                    }
                }
            }
        }
    }
}

__global__ void SemiRingGEMM_TiledShared_for_whole_conflict(weight_t* __restrict__ distance, dataSize_t global_matrix_dim, blockGEMM_metadata metadata) {
    // blockIdx.y is used for blocking in the I dimension of the overall problem
    // blockIdx.x is used for blocking in the J dimension of the overall problem
    const int i_tile_idx = blockIdx.y;
    const int j_tile_idx = blockIdx.x;

    // Calculate actual I, J dimension range for current CUDA thread block to process
    // These are absolute indices relative to global_matrix_dim
    const dataSize_t block_global_fromI = metadata.fromI + i_tile_idx * TILE_SIZE_I;
    const dataSize_t block_global_toI   = min(block_global_fromI + TILE_SIZE_I, metadata.toI);

    const dataSize_t block_global_fromJ = metadata.fromJ + j_tile_idx * TILE_SIZE_J;
    const dataSize_t block_global_toJ   = min(block_global_fromJ + TILE_SIZE_J, metadata.toJ);

    // K dimension is the same overall K dimension for each block
    const dataSize_t block_global_fromK = metadata.fromK;
    const dataSize_t block_global_toK   = metadata.toK;

    // Calculate actual size of sub-matrix processed by current thread block
    // These M, N, K are local sizes relative to current thread block
    const int M = block_global_toI - block_global_fromI; // Number of rows in current block (<= TILE_SIZE_I)
    const int N = block_global_toJ - block_global_fromJ; // Number of columns in current block (<= TILE_SIZE_J)
    const int K = block_global_toK - block_global_fromK; // Total K dimension length of current block

    // Boundary check: return directly if computation region of current block is empty
    if (M <= 0 || N <= 0 || K <= 0)
        return;

    const int tid = threadIdx.x;
    const int total_threads = blockDim.x;

    // Shared memory for Double Buffering
    // Note: Shared memory size is fixed to TILE_SIZE_I and TILE_SIZE_J, as each block only processes a block of this size
    __shared__ __align__(16) weight_t shared_A[2][TILE_SIZE_K][TILE_SIZE_I];
    __shared__ __align__(16) weight_t shared_B[2][TILE_SIZE_K][TILE_SIZE_J];

    // Calculate actual number of register blocks needed (based on current block's actual M, N sizes)
    const int reg_blocks_i = (M + REG_TILE_I - 1) / REG_TILE_I;
    const int reg_blocks_j = (N + REG_TILE_J - 1) / REG_TILE_J;
    const int total_reg_blocks = reg_blocks_i * reg_blocks_j;

    // Determine current thread's role
    bool is_compute_thread = (tid < total_reg_blocks);
    int reg_block_i = -1, reg_block_j = -1;
    int thread_start_i_local = -1, thread_start_j_local = -1; // Thread's local starting index within current block

    if (is_compute_thread)
    {
        reg_block_i = tid / reg_blocks_j;
        reg_block_j = tid % reg_blocks_j;
        thread_start_i_local = reg_block_i * REG_TILE_I;
        thread_start_j_local = reg_block_j * REG_TILE_J;

        // Secondary check: ensure thread doesn't go out of bounds
        if (thread_start_i_local >= M || thread_start_j_local >= N)
        {
            is_compute_thread = false;
        }
    }

    // Register array (only compute threads need this)
    weight_t reg_C[REG_TILE_I][REG_TILE_J];

    // Initialize registers (read current values)
    if (is_compute_thread)
    {
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            register int local_i_in_block = thread_start_i_local + ri; // Thread's local row index within current block

            if (local_i_in_block < M) // Ensure within M range of current block
            {
                dataSize_t global_row = block_global_fromI + local_i_in_block; // Global row index
                dataSize_t global_col_base = block_global_fromJ + thread_start_j_local; // Global column base
                dataSize_t addr = global_row * global_matrix_dim + global_col_base;
                
                // Use vectorized loading optimization
                if (REG_TILE_J == 8 && addr % 4 == 0 && (thread_start_j_local + 7 < N)) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                    FETCH_FLOAT4(reg_C[ri][4]) = FETCH_FLOAT4(distance[addr + 4]);
                } 
                else if (REG_TILE_J == 4 && addr % 4 == 0 && (thread_start_j_local + 3 < N)) {
                    FETCH_FLOAT4(reg_C[ri][0]) = FETCH_FLOAT4(distance[addr]);
                } 
                else { // Fall back to scalar loading
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        register int local_j_in_block = thread_start_j_local + rj; // Thread's local column index within current block
                        if (local_j_in_block < N) // Ensure within N range of current block
                        {
                            reg_C[ri][rj] = distance[addr + rj];
                        }
                        else
                        {
                            reg_C[ri][rj] = get_semiring_add_identity();
                        }
                    }
                }
            }
            else // Out of M range of current block, fill with additive identity
            {
                for (int rj = 0; rj < REG_TILE_J; rj++)
                {
                    reg_C[ri][rj] = get_semiring_add_identity();
                }
            }
        }
    }

    // Calculate number of blocks in K dimension (based on total K dimension length of current block)
    int num_k_tiles = (K + TILE_SIZE_K - 1) / TILE_SIZE_K;
    int current_buffer = 0; // Current buffer index being computed (0 or 1)

    // --- Initial load of first K dimension block data into buffer 0 ---
    int k_start_0_local = 0; // K dimension local starting index
    int k_end_0_local = min(k_start_0_local + TILE_SIZE_K, K);
    int k_size_0_local = k_end_0_local - k_start_0_local;

    // Load A matrix into shared_A[0]
    // Here i_idx is the local row index within current block (0 to M-1)
    for (int i_idx = tid; i_idx < M; i_idx += total_threads)
    {
        dataSize_t global_row = block_global_fromI + i_idx; // Global row index
        dataSize_t global_k_start_idx = block_global_fromK + k_start_0_local; // Global K dimension starting index
        weight_t* global_ptr_base = &distance[global_row * global_matrix_dim + global_k_start_idx];

        // Optimization: handle memory alignment and vectorized loading
        size_t current_global_ptr_byte_addr = reinterpret_cast<size_t>(global_ptr_base);
        size_t bytes_to_align = (16 - (current_global_ptr_byte_addr % 16)) % 16;
        int misalignment_elements = bytes_to_align / sizeof(weight_t);
        misalignment_elements = min(misalignment_elements, k_size_0_local);

        for (int k_offset = 0; k_offset < misalignment_elements; ++k_offset)
        {
            shared_A[0][k_offset][i_idx] = global_ptr_base[k_offset];
        }

        int aligned_start_k = misalignment_elements;
        int num_elements_remaining = k_size_0_local - aligned_start_k;
        int num_float4_blocks = num_elements_remaining / 4;

        for (int block = 0; block < num_float4_blocks; ++block)
        {
            int current_k_offset = aligned_start_k + block * 4;
            float4 temp_vec = FETCH_FLOAT4(global_ptr_base[current_k_offset]);
            shared_A[0][current_k_offset][i_idx] = temp_vec.x;
            shared_A[0][current_k_offset + 1][i_idx] = temp_vec.y;
            shared_A[0][current_k_offset + 2][i_idx] = temp_vec.z;
            shared_A[0][current_k_offset + 3][i_idx] = temp_vec.w;
        }

        int scalar_tail_start_k = aligned_start_k + num_float4_blocks * 4;
        for (int k_offset = scalar_tail_start_k; k_offset < k_size_0_local; ++k_offset)
        {
            shared_A[0][k_offset][i_idx] = global_ptr_base[k_offset];
        }
    }

    // Load B matrix into shared_B[0] (fall back to previous scalar, scattered loading)
    // Here local_j is the local column index within current block (0 to N-1)
    int total_B_elements_0 = k_size_0_local * TILE_SIZE_J; // Note this is TILE_SIZE_J, not N
    for (int elem = tid; elem < total_B_elements_0; elem += total_threads)
    {
        int local_k_in_tile = elem / TILE_SIZE_J; // Row index within shared_B (0 to k_size_0_local-1)
        int local_j_in_tile = elem % TILE_SIZE_J; // Column index within shared_B (0 to TILE_SIZE_J-1)

        // Map to global memory coordinates
        dataSize_t global_row = block_global_fromK + local_k_in_tile; // Global row index (K dimension)
        dataSize_t global_col = block_global_fromJ + local_j_in_tile; // Global column index (J dimension)

        // Ensure not exceeding N range of current block
        if (local_j_in_tile < N) {
            shared_B[0][local_k_in_tile][local_j_in_tile] = distance[global_row * global_matrix_dim + global_col];
        } else {
            shared_B[0][local_k_in_tile][local_j_in_tile] = get_semiring_add_identity();
        }
    }

    __syncthreads(); // Ensure first K dimension block is loaded

    // K dimension block processing (double buffering loop)
    for (int tile_idx = 0; tile_idx < num_k_tiles; ++tile_idx)
    {
        int current_k_start_local = tile_idx * TILE_SIZE_K;
        int current_k_end_local = min(current_k_start_local + TILE_SIZE_K, K);
        int current_k_size_local = current_k_end_local - current_k_start_local;

        int next_k_start_local = (tile_idx + 1) * TILE_SIZE_K;
        int next_k_end_local = min(next_k_start_local + TILE_SIZE_K, K);
        int next_k_size_local = next_k_end_local - next_k_start_local;

        int current_buf_idx = current_buffer;
        int next_buf_idx = 1 - current_buffer; // Next buffer to load into

        // Stage 2: Only compute threads perform matrix multiplication (using current_buf_idx)
        if (is_compute_thread)
        {
            for (int k = 0; k < current_k_size_local; k++)
            {
                weight_t reg_A[REG_TILE_I];
                weight_t reg_B[REG_TILE_J];

                #pragma unroll
                for (int ri = 0; ri < REG_TILE_I; ri++)
                {
                    int shared_i_local = thread_start_i_local + ri;
                    if (shared_i_local < M) // Ensure within M range of current block
                    {
                        reg_A[ri] = shared_A[current_buf_idx][k][shared_i_local];
                    }
                    else
                    {
                        reg_A[ri] = get_semiring_add_identity();
                    }
                }


                FETCH_FLOAT4(reg_B[0]) = FETCH_FLOAT4(shared_B[current_buf_idx][k][thread_start_j_local]);
                if (REG_TILE_J == 8) {
                    FETCH_FLOAT4(reg_B[4]) = FETCH_FLOAT4(shared_B[current_buf_idx][k][thread_start_j_local+4]);
                }

                #pragma unroll
                for (int rj = 0; rj < REG_TILE_J; rj++)
                {
                    int shared_j = thread_start_j_local + rj;
                    if (shared_j >= N)
                    {
                        reg_B[rj] = get_semiring_add_identity();
                    }
                }

                #pragma unroll
                for (int ri = 0; ri < REG_TILE_I; ++ri)
                {
                #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; ++rj)
                    {
                        weight_t product = semiring_multiply(reg_A[ri], reg_B[rj]);
                        reg_C[ri][rj] = semiring_add(reg_C[ri][rj], product);
                    }
                }
            }
        }

        // --- Load next K dimension block data into buffer next_buf_idx ---
        // Only load if next block exists
        if (next_k_start_local < K)
        {
            // Load A matrix into shared_A[next_buf_idx]
            for (int i_idx = tid; i_idx < M; i_idx += total_threads)
            {
                dataSize_t global_row = block_global_fromI + i_idx;
                dataSize_t global_k_start_idx = block_global_fromK + next_k_start_local;
                weight_t* global_ptr_base = &distance[global_row * global_matrix_dim + global_k_start_idx];

                // Optimization: handle memory alignment and vectorized loading
                size_t current_global_ptr_byte_addr = reinterpret_cast<size_t>(global_ptr_base);
                size_t bytes_to_align = (16 - (current_global_ptr_byte_addr % 16)) % 16;
                int misalignment_elements = bytes_to_align / sizeof(weight_t);
                misalignment_elements = min(misalignment_elements, next_k_size_local);

                for (int k_offset = 0; k_offset < misalignment_elements; ++k_offset)
                {
                    shared_A[next_buf_idx][k_offset][i_idx] = global_ptr_base[k_offset];
                }

                int aligned_start_k = misalignment_elements;
                int num_elements_remaining = next_k_size_local - aligned_start_k;
                int num_float4_blocks = num_elements_remaining / 4;

                for (int block = 0; block < num_float4_blocks; ++block)
                {
                    int current_k_offset = aligned_start_k + block * 4;
                    float4 temp_vec = FETCH_FLOAT4(global_ptr_base[current_k_offset]);
                    shared_A[next_buf_idx][current_k_offset][i_idx] = temp_vec.x;
                    shared_A[next_buf_idx][current_k_offset + 1][i_idx] = temp_vec.y;
                    shared_A[next_buf_idx][current_k_offset + 2][i_idx] = temp_vec.z;
                    shared_A[next_buf_idx][current_k_offset + 3][i_idx] = temp_vec.w;
                }

                int scalar_tail_start_k = aligned_start_k + num_float4_blocks * 4;
                for (int k_offset = scalar_tail_start_k; k_offset < next_k_size_local; ++k_offset)
                {
                    shared_A[next_buf_idx][k_offset][i_idx] = global_ptr_base[k_offset];
                }
            }

            // Load B matrix into shared_B[next_buf_idx]
            int total_B_elements_next = next_k_size_local * TILE_SIZE_J;
            for (int elem = tid; elem < total_B_elements_next; elem += total_threads)
            {
                int local_k_in_tile = elem / TILE_SIZE_J;
                int local_j_in_tile = elem % TILE_SIZE_J;

                dataSize_t global_row = block_global_fromK + next_k_start_local + local_k_in_tile;
                dataSize_t global_col = block_global_fromJ + local_j_in_tile;

                if (local_j_in_tile < N) { // Ensure not exceeding N range of current block
                    shared_B[next_buf_idx][local_k_in_tile][local_j_in_tile] = distance[global_row * global_matrix_dim + global_col];
                } else {
                    shared_B[next_buf_idx][local_k_in_tile][local_j_in_tile] = get_semiring_add_identity();
                }
            }
        }

        __syncthreads(); // Ensure current computation is done and next block (if exists) is loaded

        current_buffer = next_buf_idx; // Switch to next buffer for next iteration
    } // end of double buffering loop

    // Stage 3: Compute threads write back results
    if (is_compute_thread)
    {
        #pragma unroll
        for (int ri = 0; ri < REG_TILE_I; ri++)
        {
            int local_i_in_block = thread_start_i_local + ri;

            if (local_i_in_block < M) // Ensure within M range of current block
            {
                dataSize_t global_row = block_global_fromI + local_i_in_block;
                dataSize_t global_col_base = block_global_fromJ + thread_start_j_local;
                dataSize_t addr = global_row * global_matrix_dim + global_col_base;


                // Vectorized store optimization
                if (REG_TILE_J == 8 && addr % 4 == 0 && (thread_start_j_local + 7 < N))
                {
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                    FETCH_FLOAT4(distance[addr+4]) = FETCH_FLOAT4(reg_C[ri][4]);
                }
                else if (REG_TILE_J == 4 && addr % 4 == 0 && (thread_start_j_local + 3 < N))
                {
                    FETCH_FLOAT4(distance[addr]) = FETCH_FLOAT4(reg_C[ri][0]);
                }
                else // Fall back to scalar store
                {
                    #pragma unroll
                    for (int rj = 0; rj < REG_TILE_J; rj++)
                    {
                        int local_j_in_block = thread_start_j_local + rj;
                        if (local_j_in_block < N) // Ensure within N range of current block
                        {
                            distance[addr + rj] = reg_C[ri][rj];
                        }
                    }
                }
                
            }
        }
    }
    
}