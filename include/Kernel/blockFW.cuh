#include "Kernel/cuda_utils.cuh"

__device__ __forceinline__ weight_t get_semiring_add_identity()
{
    return kWeightInf; // min-plus semi-ring add identity
}

__device__ __forceinline__ weight_t semiring_multiply(weight_t a, weight_t b)
{
    return a + b; // min-plus semi-ring multiply
}

__device__ __forceinline__ weight_t semiring_add(weight_t a, weight_t b)
{
    return fminf(a, b); // min-plus semi-ring add
}

// Common constants for all kernels
const int FW_BLOCK_DIM = 64; // Size of a block (e.g., 64x64)
const int FW_REG_TILE_I = 4; // Register tile size for rows (now same as FW_REG_TILE_J)
const int FW_REG_TILE_J = 4; // Register tile size for columns (now same as FW_REG_TILE_I, for vectorization)
const int FW_K_TILE_SIZE = 8;

// Unified helper for float2 and float4 access
#define FETCH_FLOAT2(pointer) (reinterpret_cast<float2*>(&(pointer))[0])
#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])

__global__ void FW_Phase1_Kernel(
    weight_t* __restrict__ distance,
    dataSize_t global_matrix_dim,
    int k_block_idx, // The current pivot block index (from host loop)
    const dataSize_t* __restrict__ problem_from_node_offsets, // Array of from_node_offset for each problem
    const dataSize_t* __restrict__ problem_to_node_offsets,   // Array of to_node_offset for each problem
    int num_total_problems                                    // Total number of from-to problems
) {
    const int problem_idx = blockIdx.z;
    if (problem_idx >= num_total_problems) return; // Guard against excess blocks

    const dataSize_t from_node_offset = problem_from_node_offsets[problem_idx];
    const dataSize_t to_node_offset = problem_to_node_offsets[problem_idx]; // Problem's exclusive upper bound

    const dataSize_t N_problem_nodes = to_node_offset - from_node_offset;
    const int num_problem_blocks = (N_problem_nodes + FW_BLOCK_DIM - 1) / FW_BLOCK_DIM;

    // Check if this problem has a k_block_idx that falls within its bounds
    if (k_block_idx >= num_problem_blocks) return;

    // Thread's linear ID within the block
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int total_threads_in_block = blockDim.x * blockDim.y;

    __shared__ __align__(16) weight_t s_block[FW_BLOCK_DIM][FW_BLOCK_DIM];

    // Load the FW_BLOCK_DIM x FW_BLOCK_DIM block into shared memory
    // Each thread loads multiple elements using a strided loop
    // total_elements_in_block is FW_BLOCK_DIM * FW_BLOCK_DIM
    const int total_elements_in_block = FW_BLOCK_DIM * FW_BLOCK_DIM;
    for (int elem_id = tid; elem_id < total_elements_in_block; elem_id += total_threads_in_block)
    {
        int row_in_block = elem_id / FW_BLOCK_DIM;
        int col_in_block = elem_id % FW_BLOCK_DIM;

        const int global_row = from_node_offset + k_block_idx * FW_BLOCK_DIM + row_in_block;
        const int global_col = from_node_offset + k_block_idx * FW_BLOCK_DIM + col_in_block;
        
        // Check against problem's to_node_offset for boundary blocks
        if (global_row < to_node_offset && global_col < to_node_offset) {
            s_block[row_in_block][col_in_block] = distance[global_row * global_matrix_dim + global_col];
        } else {
            s_block[row_in_block][col_in_block] = get_semiring_add_identity();
        }
    }
    __syncthreads();

    // Perform Floyd-Warshall within the shared memory block (K-outer loop)
    for (int k_internal = 0; k_internal < FW_BLOCK_DIM; ++k_internal) {
        // Each thread now processes its share of the entire FW_BLOCK_DIM x FW_BLOCK_DIM block
        // by iterating over elem_id
        for (int elem_id = tid; elem_id < total_elements_in_block; elem_id += total_threads_in_block) {
            int i = elem_id / FW_BLOCK_DIM; // Row index within the block
            int j = elem_id % FW_BLOCK_DIM; // Column index within the block

            // Perform semiring multiplication and addition
            weight_t product = semiring_multiply(s_block[i][k_internal], s_block[k_internal][j]);
            s_block[i][j] = semiring_add(s_block[i][j], product);
        }
        __syncthreads(); // Synchronize after each k_internal iteration to ensure all threads see updated s_block values
    }

    // Write back the updated block to global memory
    for (int elem_id = tid; elem_id < total_elements_in_block; elem_id += total_threads_in_block)
    {
        int row_in_block = elem_id / FW_BLOCK_DIM;
        int col_in_block = elem_id % FW_BLOCK_DIM;

        const int global_row = from_node_offset + k_block_idx * FW_BLOCK_DIM + row_in_block;
        const int global_col = from_node_offset + k_block_idx * FW_BLOCK_DIM + col_in_block;
        
        // Check against problem's to_node_offset for boundary blocks
        if (global_row < to_node_offset && global_col < to_node_offset) {
            distance[global_row * global_matrix_dim + global_col] = s_block[row_in_block][col_in_block];
        }
    }
}

// --- Kernel 2 (Merged): Update Row and Column Blocks ---
// Each blockIdx.z handles one problem.
__global__ void FW_Phase2_Merged_Kernel(
    weight_t* __restrict__ distance,
    dataSize_t global_matrix_dim,
    int k_block_idx,                 // The current pivot block index (from host loop)
    const dataSize_t* __restrict__ problem_from_node_offsets, // Array of from_node_offset for each problem
    const dataSize_t* __restrict__ problem_to_node_offsets,   // Array of to_node_offset for each problem
    int num_total_problems                                    // Total number of from-to problems
) {
    const int problem_idx = blockIdx.z;
    if (problem_idx >= num_total_problems) return; // Guard against excess blocks

    const dataSize_t from_node_offset = problem_from_node_offsets[problem_idx];
    const dataSize_t to_node_offset = problem_to_node_offsets[problem_idx]; // Problem's exclusive upper bound

    const dataSize_t N_problem_nodes = to_node_offset - from_node_offset;
    const int num_problem_blocks = (N_problem_nodes + FW_BLOCK_DIM - 1) / FW_BLOCK_DIM;

    const int i_block = blockIdx.y;
    const int j_block = blockIdx.x;

    // Filter: Skip if this block is outside the current problem's bounds or is the pivot block
    if (i_block >= num_problem_blocks || j_block >= num_problem_blocks || k_block_idx >= num_problem_blocks) return;
    if (i_block == k_block_idx && j_block == k_block_idx) return; // Handled by Phase 1
    if (i_block != k_block_idx && j_block != k_block_idx) return; // Handled by Phase 3

    // Thread's linear ID within the block for shared memory loading
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int total_threads_in_block = blockDim.x * blockDim.y;

    // Thread's starting indices for its register tile within the block
    const int local_i_start_for_thread = threadIdx.y * FW_REG_TILE_I;
    const int local_j_start_for_thread = threadIdx.x * FW_REG_TILE_J;

    // Determine global start coordinates for the output block C (D[i_block][j_block])
    const int current_C_block_global_start_row = from_node_offset + i_block * FW_BLOCK_DIM;
    const int current_C_block_global_start_col = from_node_offset + j_block * FW_BLOCK_DIM;
    const int current_k_block_global_start = from_node_offset + k_block_idx * FW_BLOCK_DIM;

    // Shared memory for Double Buffering
    // s_A: FW_BLOCK_DIM x FW_K_TILE_SIZE
    // s_B: FW_K_TILE_SIZE x FW_BLOCK_DIM
    __shared__ __align__(16) weight_t s_A[2][FW_BLOCK_DIM][FW_K_TILE_SIZE];
    __shared__ __align__(16) weight_t s_B[2][FW_K_TILE_SIZE][FW_BLOCK_DIM];

    weight_t r_C[FW_REG_TILE_I][FW_REG_TILE_J];

    // --- Load r_C from global memory (output block D[i][j]) ---
    #pragma unroll
    for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
        #pragma unroll
        for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
            const int global_C_row = current_C_block_global_start_row + local_i_start_for_thread + ri;
            const int global_C_col = current_C_block_global_start_col + local_j_start_for_thread + rj;
            if (global_C_row < to_node_offset && global_C_col < to_node_offset) {
                r_C[ri][rj] = distance[global_C_row * global_matrix_dim + global_C_col];
            } else {
                r_C[ri][rj] = get_semiring_add_identity();
            }
        }
    }
    __syncthreads();

    // Determine global start coordinates for A and B tiles
    int global_A_tile_start_row, global_A_tile_start_col;
    int global_B_tile_start_row, global_B_tile_start_col;

    if (i_block == k_block_idx) { // This is a row update: C = D[k][j], A = D[k][k], B = D[k][j]
        global_A_tile_start_row = current_k_block_global_start; // D[k][k]
        global_A_tile_start_col = current_k_block_global_start;

        global_B_tile_start_row = current_k_block_global_start; // D[k][j]
        global_B_tile_start_col = current_C_block_global_start_col;
    } else { // This is a column update: C = D[i][k], A = D[i][k], B = D[k][k]
        global_A_tile_start_row = current_C_block_global_start_row; // D[i][k]
        global_A_tile_start_col = current_k_block_global_start;

        global_B_tile_start_row = current_k_block_global_start; // D[k][k]
        global_B_tile_start_col = current_k_block_global_start;
    }

    // Calculate K-dimension tiling parameters
    int num_k_tiles = (FW_BLOCK_DIM + FW_K_TILE_SIZE - 1) / FW_K_TILE_SIZE;
    int current_buffer_idx = 0; // Current buffer for computation (0 or 1)

    // --- Initial load of the first K-tile into buffer 0 ---
    int k_offset_in_block_0 = 0;
    int k_size_0 = min(FW_K_TILE_SIZE, FW_BLOCK_DIM - k_offset_in_block_0);

    // Load s_A[0]
    int total_elements_A_load = FW_BLOCK_DIM * k_size_0;
    for (int elem = tid; elem < total_elements_A_load; elem += total_threads_in_block) {
        int row_in_sA = elem / k_size_0;
        int col_in_sA = elem % k_size_0;

        const int global_A_row = global_A_tile_start_row + row_in_sA;
        const int global_A_col = global_A_tile_start_col + k_offset_in_block_0 + col_in_sA;

        if (global_A_row < to_node_offset && global_A_col < to_node_offset) {
            s_A[0][row_in_sA][col_in_sA] = distance[global_A_row * global_matrix_dim + global_A_col];
        } else {
            s_A[0][row_in_sA][col_in_sA] = get_semiring_add_identity();
        }
    }

    // Load s_B[0]
    int total_elements_B_load = k_size_0 * FW_BLOCK_DIM;
    for (int elem = tid; elem < total_elements_B_load; elem += total_threads_in_block) {
        int row_in_sB = elem / FW_BLOCK_DIM;
        int col_in_sB = elem % FW_BLOCK_DIM;

        const int global_B_row = global_B_tile_start_row + k_offset_in_block_0 + row_in_sB;
        const int global_B_col = global_B_tile_start_col + col_in_sB;

        if (global_B_row < to_node_offset && global_B_col < to_node_offset) {
            s_B[0][row_in_sB][col_in_sB] = distance[global_B_row * global_matrix_dim + global_B_col];
        } else {
            s_B[0][row_in_sB][col_in_sB] = get_semiring_add_identity();
        }
    }
    __syncthreads(); // Ensure first K-tile is loaded

    // --- Main loop for K-dimension tiling (Double Buffering) ---
    for (int tile_k_idx = 0; tile_k_idx < num_k_tiles; ++tile_k_idx) {
        int current_k_offset_in_block = tile_k_idx * FW_K_TILE_SIZE;
        int current_k_size = min(FW_K_TILE_SIZE, FW_BLOCK_DIM - current_k_offset_in_block);

        int next_k_offset_in_block = (tile_k_idx + 1) * FW_K_TILE_SIZE;
        int next_k_size = min(FW_K_TILE_SIZE, FW_BLOCK_DIM - next_k_offset_in_block);

        int next_buf_idx = 1 - current_buffer_idx; // Next buffer to load into

        // --- Core computation: GEMM using current K-tile ---
        for (int k_internal = 0; k_internal < current_k_size; ++k_internal) {
            weight_t reg_A_vals[FW_REG_TILE_I];
            weight_t reg_B_vals[FW_REG_TILE_J];

            #pragma unroll
            for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
                reg_A_vals[ri] = s_A[current_buffer_idx][local_i_start_for_thread + ri][k_internal];
            }

            if (FW_REG_TILE_J == 4 && (local_j_start_for_thread % 4 == 0)) {
                FETCH_FLOAT4(reg_B_vals[0]) = FETCH_FLOAT4(s_B[current_buffer_idx][k_internal][local_j_start_for_thread]);
            } else {
                #pragma unroll
                for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
                    reg_B_vals[rj] = s_B[current_buffer_idx][k_internal][local_j_start_for_thread + rj];
                }
            }

            #pragma unroll
            for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
                #pragma unroll
                for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
                    weight_t product = semiring_multiply(reg_A_vals[ri], reg_B_vals[rj]);
                    r_C[ri][rj] = semiring_add(r_C[ri][rj], product);
                }
            }
        }

        // --- Load next K-tile into next_buf_idx (if it exists) ---
        if (tile_k_idx + 1 < num_k_tiles) {
            // Load s_A[next_buf_idx]
            total_elements_A_load = FW_BLOCK_DIM * next_k_size;
            for (int elem = tid; elem < total_elements_A_load; elem += total_threads_in_block) {
                int row_in_sA = elem / next_k_size;
                int col_in_sA = elem % next_k_size;

                const int global_A_row = global_A_tile_start_row + row_in_sA;
                const int global_A_col = global_A_tile_start_col + next_k_offset_in_block + col_in_sA;

                if (global_A_row < to_node_offset && global_A_col < to_node_offset) {
                    s_A[next_buf_idx][row_in_sA][col_in_sA] = distance[global_A_row * global_matrix_dim + global_A_col];
                } else {
                    s_A[next_buf_idx][row_in_sA][col_in_sA] = get_semiring_add_identity();
                }
            }

            // Load s_B[next_buf_idx]
            total_elements_B_load = next_k_size * FW_BLOCK_DIM;
            for (int elem = tid; elem < total_elements_B_load; elem += total_threads_in_block) {
                int row_in_sB = elem / FW_BLOCK_DIM;
                int col_in_sB = elem % FW_BLOCK_DIM;

                const int global_B_row = global_B_tile_start_row + next_k_offset_in_block + row_in_sB;
                const int global_B_col = global_B_tile_start_col + col_in_sB;

                if (global_B_row < to_node_offset && global_B_col < to_node_offset) {
                    s_B[next_buf_idx][row_in_sB][col_in_sB] = distance[global_B_row * global_matrix_dim + global_B_col];
                } else {
                    s_B[next_buf_idx][row_in_sB][col_in_sB] = get_semiring_add_identity();
                }
            }
        }
        __syncthreads(); // Ensure current computation is done and next load (if any) is complete

        current_buffer_idx = next_buf_idx; // Switch to the next buffer for the next iteration
    } // end of K-tiling loop

    // --- Write back final r_C to global memory ---
    #pragma unroll
    for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
        #pragma unroll
        for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
            const int global_C_row = current_C_block_global_start_row + local_i_start_for_thread + ri;
            const int global_C_col = current_C_block_global_start_col + local_j_start_for_thread + rj;
            if (global_C_row < to_node_offset && global_C_col < to_node_offset) {
                distance[global_C_row * global_matrix_dim + global_C_col] = r_C[ri][rj];
            }
        }
    }
}


// --- Kernel 3: Cross-Updates D[i][j] = min(D[i][j], D[i][k] * D[k][j]) ---
// Each blockIdx.z handles one problem.
__global__ void FW_Phase3_Kernel(
    weight_t* __restrict__ distance,
    dataSize_t global_matrix_dim,
    int k_block_idx,                 // The current pivot block index (from host loop)
    const dataSize_t* __restrict__ problem_from_node_offsets, // Array of from_node_offset for each problem
    const dataSize_t* __restrict__ problem_to_node_offsets,   // Array of to_node_offset for each problem
    int num_total_problems                                    // Total number of from-to problems
) {
    const int problem_idx = blockIdx.z;
    if (problem_idx >= num_total_problems) return; // Guard against excess blocks

    const dataSize_t from_node_offset = problem_from_node_offsets[problem_idx];
    const dataSize_t to_node_offset = problem_to_node_offsets[problem_idx]; // Problem's exclusive upper bound

    const dataSize_t N_problem_nodes = to_node_offset - from_node_offset;
    const int num_problem_blocks = (N_problem_nodes + FW_BLOCK_DIM - 1) / FW_BLOCK_DIM;

    const int i_block = blockIdx.y;
    const int j_block = blockIdx.x;

    // Filter: Skip if this block is outside the current problem's bounds or is a row/col block
    if (i_block >= num_problem_blocks || j_block >= num_problem_blocks || k_block_idx >= num_problem_blocks) return;
    if (i_block == k_block_idx || j_block == k_block_idx) return; // Handled by Phase 2 (Merged)

    // Thread's linear ID within the block for shared memory loading
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int total_threads_in_block = blockDim.x * blockDim.y;

    // Thread's starting indices for its register tile within the block
    const int local_i_start_for_thread = threadIdx.y * FW_REG_TILE_I;
    const int local_j_start_for_thread = threadIdx.x * FW_REG_TILE_J;

    // Calculate global start coordinates for the current output block (C)
    const int current_i_block_global_start = from_node_offset + i_block * FW_BLOCK_DIM;
    const int current_j_block_global_start = from_node_offset + j_block * FW_BLOCK_DIM;
    const int current_k_block_global_start = from_node_offset + k_block_idx * FW_BLOCK_DIM;

    // Shared memory for Double Buffering
    // s_A: FW_BLOCK_DIM x FW_K_TILE_SIZE
    // s_B: FW_K_TILE_SIZE x FW_BLOCK_DIM
    __shared__ __align__(16) weight_t s_A[2][FW_BLOCK_DIM][FW_K_TILE_SIZE];
    __shared__ __align__(16) weight_t s_B[2][FW_K_TILE_SIZE][FW_BLOCK_DIM];

    weight_t r_C[FW_REG_TILE_I][FW_REG_TILE_J];

    // Initialize r_C by loading from global memory (D[i_block][j_block])
    #pragma unroll
    for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
        #pragma unroll
        for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
            const int global_C_row = current_i_block_global_start + local_i_start_for_thread + ri;
            const int global_C_col = current_j_block_global_start + local_j_start_for_thread + rj;
            if (global_C_row < to_node_offset && global_C_col < to_node_offset) {
                r_C[ri][rj] = distance[global_C_row * global_matrix_dim + global_C_col];
            } else {
                r_C[ri][rj] = get_semiring_add_identity();
            }
        }
    }
    __syncthreads();

    // Calculate K-dimension tiling parameters
    int num_k_tiles = (FW_BLOCK_DIM + FW_K_TILE_SIZE - 1) / FW_K_TILE_SIZE;
    int current_buffer_idx = 0; // Current buffer for computation (0 or 1)

    // --- Initial load of the first K-tile into buffer 0 ---
    int k_offset_in_block_0 = 0;
    int k_size_0 = min(FW_K_TILE_SIZE, FW_BLOCK_DIM - k_offset_in_block_0);

    // Load s_A[0]
    int total_elements_A_load = FW_BLOCK_DIM * k_size_0;
    for (int elem = tid; elem < total_elements_A_load; elem += total_threads_in_block) {
        int row_in_sA = elem / k_size_0;
        int col_in_sA = elem % k_size_0;

        const int global_A_row = current_i_block_global_start + row_in_sA;
        const int global_A_col = current_k_block_global_start + k_offset_in_block_0 + col_in_sA;

        if (global_A_row < to_node_offset && global_A_col < to_node_offset) {
            s_A[0][row_in_sA][col_in_sA] = distance[global_A_row * global_matrix_dim + global_A_col];
        } else {
            s_A[0][row_in_sA][col_in_sA] = get_semiring_add_identity();
        }
    }

    // Load s_B[0]
    int total_elements_B_load = k_size_0 * FW_BLOCK_DIM;
    for (int elem = tid; elem < total_elements_B_load; elem += total_threads_in_block) {
        int row_in_sB = elem / FW_BLOCK_DIM;
        int col_in_sB = elem % FW_BLOCK_DIM;

        const int global_B_row = current_k_block_global_start + k_offset_in_block_0 + row_in_sB;
        const int global_B_col = current_j_block_global_start + col_in_sB;

        if (global_B_row < to_node_offset && global_B_col < to_node_offset) {
            s_B[0][row_in_sB][col_in_sB] = distance[global_B_row * global_matrix_dim + global_B_col];
        } else {
            s_B[0][row_in_sB][col_in_sB] = get_semiring_add_identity();
        }
    }
    __syncthreads(); // Ensure first K-tile is loaded

    // --- Main loop for K-dimension tiling (Double Buffering) ---
    for (int tile_k_idx = 0; tile_k_idx < num_k_tiles; ++tile_k_idx) {
        int current_k_offset_in_block = tile_k_idx * FW_K_TILE_SIZE;
        int current_k_size = min(FW_K_TILE_SIZE, FW_BLOCK_DIM - current_k_offset_in_block);

        int next_k_offset_in_block = (tile_k_idx + 1) * FW_K_TILE_SIZE;
        int next_k_size = min(FW_K_TILE_SIZE, FW_BLOCK_DIM - next_k_offset_in_block);

        int next_buf_idx = 1 - current_buffer_idx; // Next buffer to load into

        // --- Core computation: GEMM using current K-tile ---
        for (int k_internal = 0; k_internal < current_k_size; ++k_internal) {
            weight_t reg_A_vals[FW_REG_TILE_I];
            weight_t reg_B_vals[FW_REG_TILE_J];

            #pragma unroll
            for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
                reg_A_vals[ri] = s_A[current_buffer_idx][local_i_start_for_thread + ri][k_internal];
            }

            if (FW_REG_TILE_J == 4 && (local_j_start_for_thread % 4 == 0)) {
                FETCH_FLOAT4(reg_B_vals[0]) = FETCH_FLOAT4(s_B[current_buffer_idx][k_internal][local_j_start_for_thread]);
            } else {
                #pragma unroll
                for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
                    reg_B_vals[rj] = s_B[current_buffer_idx][k_internal][local_j_start_for_thread + rj];
                }
            }

            #pragma unroll
            for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
                #pragma unroll
                for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
                    weight_t product = semiring_multiply(reg_A_vals[ri], reg_B_vals[rj]);
                    r_C[ri][rj] = semiring_add(r_C[ri][rj], product);
                }
            }
        }

        // --- Load next K-tile into next_buf_idx (if it exists) ---
        if (tile_k_idx + 1 < num_k_tiles) {
            // Load s_A[next_buf_idx]
            total_elements_A_load = FW_BLOCK_DIM * next_k_size;
            for (int elem = tid; elem < total_elements_A_load; elem += total_threads_in_block) {
                int row_in_sA = elem / next_k_size;
                int col_in_sA = elem % next_k_size;

                const int global_A_row = current_i_block_global_start + row_in_sA;
                const int global_A_col = current_k_block_global_start + next_k_offset_in_block + col_in_sA;

                if (global_A_row < to_node_offset && global_A_col < to_node_offset) {
                    s_A[next_buf_idx][row_in_sA][col_in_sA] = distance[global_A_row * global_matrix_dim + global_A_col];
                } else {
                    s_A[next_buf_idx][row_in_sA][col_in_sA] = get_semiring_add_identity();
                }
            }

            // Load s_B[next_buf_idx]
            total_elements_B_load = next_k_size * FW_BLOCK_DIM;
            for (int elem = tid; elem < total_elements_B_load; elem += total_threads_in_block) {
                int row_in_sB = elem / FW_BLOCK_DIM;
                int col_in_sB = elem % FW_BLOCK_DIM;

                const int global_B_row = current_k_block_global_start + next_k_offset_in_block + row_in_sB;
                const int global_B_col = current_j_block_global_start + col_in_sB;

                if (global_B_row < to_node_offset && global_B_col < to_node_offset) {
                    s_B[next_buf_idx][row_in_sB][col_in_sB] = distance[global_B_row * global_matrix_dim + global_B_col];
                } else {
                    s_B[next_buf_idx][row_in_sB][col_in_sB] = get_semiring_add_identity();
                }
            }
        }
        __syncthreads(); // Ensure current computation is done and next load (if any) is complete

        current_buffer_idx = next_buf_idx; // Switch to the next buffer for the next iteration
    } // end of K-tiling loop

    // --- Write back final r_C to global memory ---
    #pragma unroll
    for (int ri = 0; ri < FW_REG_TILE_I; ++ri) {
        #pragma unroll
        for (int rj = 0; rj < FW_REG_TILE_J; ++rj) {
            const int global_C_row = current_i_block_global_start + local_i_start_for_thread + ri;
            const int global_C_col = current_j_block_global_start + local_j_start_for_thread + rj;
            if (global_C_row < to_node_offset && global_C_col < to_node_offset) {
                distance[global_C_row * global_matrix_dim + global_C_col] = r_C[ri][rj];
            }
        }
    }
}

// ====================================================================
// Host-Side Function (Modified to launch multiple problems in parallel per phase)
// ====================================================================

// Function to check for CUDA errors
#define CHECK_CUDA_ERROR(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

// This function now takes arrays of offsets for multiple problems
void runBlockFloydWarshall_GPU_MultiProblem(
    weight_t* d_distance,
    dataSize_t global_matrix_dim,
    dataSize_t* h_problem_from_node_offsets, // Host array of from_node_offset
    dataSize_t* h_problem_to_node_offsets,   // Host array of to_node_offset
    dataSize_t* d_problem_from_node_offsets, // Host array of from_node_offset
    dataSize_t* d_problem_to_node_offsets,   // Host array of to_node_offset
    int num_total_problems,                         // Total number of problems
    cudaStream_t & stream // Optional stream for synchronization
) {


    // Copy problem offsets to device
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_problem_from_node_offsets, h_problem_from_node_offsets, num_total_problems * sizeof(dataSize_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(d_problem_to_node_offsets, h_problem_to_node_offsets, num_total_problems * sizeof(dataSize_t), cudaMemcpyHostToDevice, stream));

    // Determine max grid dimensions needed for any single problem
    int max_num_problem_blocks = 0; // Max along x and y
    int max_k_block_idx = 0; // Max k_block_idx value needed across all problems
    for (int i = 0; i < num_total_problems; ++i) {
        const dataSize_t N_problem_nodes = h_problem_to_node_offsets[i] - h_problem_from_node_offsets[i];
        const int current_num_problem_blocks = (N_problem_nodes + FW_BLOCK_DIM - 1) / FW_BLOCK_DIM;
        max_num_problem_blocks = std::max(max_num_problem_blocks, current_num_problem_blocks);
        max_k_block_idx = std::max(max_k_block_idx, current_num_problem_blocks - 1); // k_block_idx goes from 0 to num_problem_blocks-1
    }

    // Thread block dimensions for all kernels (unified for consistency and tiling logic)
    // FW_BLOCK_DIM = 64, FW_REG_TILE_I = 4, FW_REG_TILE_J = 4 => (64/4, 64/4) = (16, 16) = 256 threads
    dim3 blockDim_common(FW_BLOCK_DIM / FW_REG_TILE_J, FW_BLOCK_DIM / FW_REG_TILE_I);

    // Main loop for Block Floyd-Warshall (k_block_idx still on host due to inter-phase dependencies)
    // Loop up to max_k_block_idx + 1 because k_block_idx goes from 0 to max_k_block_idx.
    for (int k_block_idx = 0; k_block_idx <= max_k_block_idx; ++k_block_idx) {
        // --- Phase 1: Self-Update of Diagonal Block D[k][k] ---
        // gridDim.x, gridDim.y are 1 because Phase 1 only processes one block per problem
        // gridDim.z is num_total_problems to launch one block per problem
        dim3 gridDim_phase1(1, 1, num_total_problems);
        // Use blockDim_common for FW_Phase1_Kernel
        FW_Phase1_Kernel<<<gridDim_phase1, 1024, 0, stream>>>(
            d_distance,
            global_matrix_dim,
            k_block_idx,
            d_problem_from_node_offsets,
            d_problem_to_node_offsets,
            num_total_problems
        );

        // --- Phase 2 (Merged): Update Row and Column Blocks ---
        // gridDim.x, gridDim.y cover the largest possible problem subgrid
        // gridDim.z is num_total_problems to launch blocks for all problems
        dim3 gridDim_phases23(max_num_problem_blocks, max_num_problem_blocks, num_total_problems);
        // Use blockDim_common for FW_Phase2_Merged_Kernel
        FW_Phase2_Merged_Kernel<<<gridDim_phases23, blockDim_common, 0, stream>>>(
            d_distance,
            global_matrix_dim,
            k_block_idx,
            d_problem_from_node_offsets,
            d_problem_to_node_offsets,
            num_total_problems
        );

        // --- Phase 3: Update All Other Blocks D[i][j] ---
        // Use blockDim_common for FW_Phase3_Kernel
        FW_Phase3_Kernel<<<gridDim_phases23, blockDim_common, 0, stream>>>(
            d_distance,
            global_matrix_dim,
            k_block_idx,
            d_problem_from_node_offsets,
            d_problem_to_node_offsets,
            num_total_problems
        );
    }

}