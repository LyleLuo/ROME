// ROME for APSP //
// Author : Weile Luo //
// Contact: w.luo@connect.hkust-gz.edu.cn //


#include "Common/Type.hpp"
#include "Graph/CSRGraph.hpp"
#include "Algorithm/APSP.hpp"
#include "ETree/ETreeScotch.hpp"
#include "Kernel/kernel.cuh"
#include "Kernel/cuda_utils.cuh"
#include <cstdio>
#include <time.h>
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <functional> 
#include <algorithm>
#include "Kernel/blockFW.cuh"

//#define PRINT_SHAPE 

//#define NO_ASYNC

const bool BATCH_TILE_ENGINE = true;
const bool MERGE_ENGINE = true;

//#define THRUST_VECTOR

// const int BLOCK_DIM = 16;
// const int HASH_RANGE_TIMES = 4;
const int MAX_CONFLICT_PER_BUCKET = 4; 

static unsigned long long int total_work = 0;
// static unsigned kernel_count = 0;

namespace{

    void print_mnk(int phase, dataSize_t bI, dataSize_t bJ, dataSize_t bK, const std::vector<SupernodeScotch>& supernodes, bool isOuter = false) { 
        dataSize_t fromI = supernodes[bI].from;
        dataSize_t toI = supernodes[bI].to;
        dataSize_t fromJ = supernodes[bJ].from;
        dataSize_t toJ = supernodes[bJ].to;
        dataSize_t fromK = supernodes[bK].from;
        dataSize_t toK = supernodes[bK].to;
        total_work += (toI - fromI) * (toK - fromK) * (toJ - fromJ);
        // kernel_count = phase == 0 ? kernel_count + (toK - fromK) : kernel_count + 1;

        if (isOuter) {
            printf("%d %ld %ld %ld %ld\n",phase, toI - fromI, toJ - fromJ, toK - fromK, (toI - fromI) * (toK - fromK) * (toJ - fromJ));
            return;
        }
#ifdef PRINT_SHAPE
        printf("%d %ld %ld %ld\n",phase, toI - fromI, toJ - fromJ, toK - fromK);
#endif
    }

    // Core tiling function: decompose one GEMM into multiple tiles
    void addTiledGEMM(blockGEMM_metadata* meta_array, dataSize_t& index,
                    dataSize_t fromI, dataSize_t toI,
                    dataSize_t fromJ, dataSize_t toJ, 
                    dataSize_t fromK, dataSize_t toK, weight_t* distance, dataSize_t size, cudaStream_t & large_kernel_stream) {

        dataSize_t M = toI - fromI;
        dataSize_t N = toJ - fromJ;


        const int num_I_tiles = (M + TILE_SIZE_I - 1) / TILE_SIZE_I;
        const int num_J_tiles = (N + TILE_SIZE_J - 1) / TILE_SIZE_J;

        if (BATCH_TILE_ENGINE == false || num_I_tiles * num_J_tiles >=  128 * 8) {

            // printf("Large GEMM: %ld x %ld, %d x %d tiles\n", M, N, num_I_tiles, num_J_tiles);
            dim3 gridDim(num_J_tiles, num_I_tiles, 1); 
            blockGEMM_metadata large_GEMM_metadata(fromI, toI, fromJ, toJ, fromK, toK);
            SemiRingGEMM_TiledShared_for_whole<<<gridDim, (TILE_SIZE_I/REG_TILE_I) * (TILE_SIZE_J/REG_TILE_J), 0, large_kernel_stream>>>(distance, size, large_GEMM_metadata);
            return;
        }
        
        // If matrix is too small, don't tile
        if (M <= TILE_SIZE_I &&  N <= TILE_SIZE_J) {
            meta_array[index].assign(fromI, toI, fromJ, toJ, fromK, toK);
            index++;
            return;
        }
        
        // Tiling in I dimension
        for(dataSize_t tile_i = fromI; tile_i < toI; tile_i += TILE_SIZE_I) {
            dataSize_t tile_toI = std::min(tile_i + TILE_SIZE_I, toI);
            
            // Tiling in J dimension
            for(dataSize_t tile_j = fromJ; tile_j < toJ; tile_j += TILE_SIZE_J) {
                dataSize_t tile_toJ = std::min(tile_j + TILE_SIZE_J, toJ);
                
                // Each tile uses corresponding I and J ranges, K range remains unchanged
                meta_array[index].assign(tile_i, tile_toI, tile_j, tile_toJ, fromK, toK);
                index++;
            }
        }
    }

    // Overloaded version: directly pass in supernode indices
    void addTiledGEMM(blockGEMM_metadata* meta_array, dataSize_t& index,
                    dataSize_t i_node, dataSize_t j_node, dataSize_t k_node,
                    const std::vector<SupernodeScotch>& supernodes, weight_t* distance, dataSize_t size, cudaStream_t & large_kernel_stream) {
        addTiledGEMM(meta_array, index,
                    supernodes[i_node].from, supernodes[i_node].to,
                    supernodes[j_node].from, supernodes[j_node].to,
                    supernodes[k_node].from, supernodes[k_node].to, distance, size, large_kernel_stream);
    }

    // Core tiling function: decompose one GEMM into multiple tiles
    void addTiledGEMM_conflict(std::vector<blockGEMM_metadata> & conflictGEMM_metadata,
                    dataSize_t fromI, dataSize_t toI,
                    dataSize_t fromJ, dataSize_t toJ, 
                    dataSize_t fromK, dataSize_t toK, weight_t* distance, dataSize_t size, cudaStream_t & large_kernel_stream, bool is_large_root) {
        
        dataSize_t M = toI - fromI;
        dataSize_t N = toJ - fromJ;

        const int num_I_tiles = (M + TILE_SIZE_I - 1) / TILE_SIZE_I;
        const int num_J_tiles = (N + TILE_SIZE_J - 1) / TILE_SIZE_J;

        if (BATCH_TILE_ENGINE == false ||is_large_root && num_I_tiles * num_J_tiles >=  64) {
            // printf("Large GEMM: %ld x %ld, %d x %d tiles\n", M, N, num_I_tiles, num_J_tiles);
            dim3 gridDim(num_J_tiles, num_I_tiles, 1); 
            blockGEMM_metadata large_GEMM_metadata(fromI, toI, fromJ, toJ, fromK, toK);
            //cudaDeviceSynchronize();
            //CHK_CUDA_ERR(cudaStreamSynchronize(large_kernel_stream));
            SemiRingGEMM_TiledShared_for_whole_conflict<<<gridDim, (TILE_SIZE_I/REG_TILE_I) * (TILE_SIZE_J/REG_TILE_J), 0, large_kernel_stream>>>(distance, size, large_GEMM_metadata);
            return;
        }
        
        // If matrix is too small, don't tile
        if (M <= SMALL_TILE_SIZE_I &&  N <= SMALL_TILE_SIZE_J) {
            conflictGEMM_metadata.emplace_back(fromI, toI, fromJ, toJ, fromK, toK);
            return;
        }
        
        // Tiling in I dimension
        for(dataSize_t tile_i = fromI; tile_i < toI; tile_i += SMALL_TILE_SIZE_I) {
            dataSize_t tile_toI = std::min(tile_i + SMALL_TILE_SIZE_I, toI);

            // Tiling in J dimension
            for(dataSize_t tile_j = fromJ; tile_j < toJ; tile_j += SMALL_TILE_SIZE_J) {
                dataSize_t tile_toJ = std::min(tile_j + SMALL_TILE_SIZE_J, toJ);

                // Each tile uses corresponding I and J ranges, K range remains unchanged
                conflictGEMM_metadata.emplace_back(tile_i, tile_toI, tile_j, tile_toJ, fromK, toK);
            }
        }
    }

    void addTiledGEMM_conflict(std::vector<blockGEMM_metadata> & conflictGEMM_metadata,
                               dataSize_t i_node, dataSize_t j_node, dataSize_t k_node,
                               const std::vector<SupernodeScotch>& supernodes, weight_t* distance, dataSize_t size, cudaStream_t & large_kernel_stream, bool is_large_root) {
        addTiledGEMM_conflict(conflictGEMM_metadata,
                               supernodes[i_node].from, supernodes[i_node].to,
                               supernodes[j_node].from, supernodes[j_node].to,
                               supernodes[k_node].from, supernodes[k_node].to, distance, size, large_kernel_stream, is_large_root);
    }
    
}

void APSP(const CSRGraph& input_graph, weight_t* distance, weight_t* permDistance){

    setbuf(stdout, NULL);  
    struct timespec global_start, global_finish;
    double elapsed;
    clock_gettime(CLOCK_MONOTONIC, &global_start);
    
    dataSize_t size = input_graph.Size();
    printf("Input graph size: %ld\n", size);
    ETreeScotch eTree(input_graph, 0, 64, 100);


    // for(dataSize_t i = 0; i < size * size; ++i){
    //     permDistance[i] = kWeightInf;
    // }


    const CSRGraph& permGraph = eTree.PermGraph();
    dataSize_t* rowPtrPerm = permGraph.RowPtr();
    dataSize_t* colIdxPerm = permGraph.ColIdx();
    weight_t* valuePerm = permGraph.Value();
    dataSize_t numEdges = permGraph.NEdge();
    
    


    // for(dataSize_t i = 0; i < size; ++i){
    //     // Set the diagonal to 0    
    //     permDistance[i * size + i] = 0;
    //     // Set the values of the row to the corresponding values in the permuted graph
    //     for(dataSize_t j = rowPtrPerm[i]; j < rowPtrPerm[i + 1]; ++j){
    //         permDistance[i * size + colIdxPerm[j]] = valuePerm[j];
    //     }
    // }


    // // transfer data to device
    // weight_t* d_permDistance;
    // CHK_CUDA_ERR(cudaMalloc((void**)&d_permDistance, size * size * sizeof(weight_t)));
    // CHK_CUDA_ERR(cudaMemcpy(d_permDistance, permDistance, size * size * sizeof(weight_t), cudaMemcpyHostToDevice));


    const std::vector<SupernodeScotch>& supernodes = eTree.Supernodes();
    const std::vector<dataSize_t>& depthIndex = eTree.DepthIndex();

    dataSize_t numSupernodes = supernodes.size();

    printf("Number of supernodes: %ld\n", numSupernodes);

    // Print supernodes in the first three layers
    if (depthIndex.size() > 1) {
        // printf("Supernodes in the first three layers:\n");
        for (int i = 0; i < depthIndex[1]; ++i) {
            printf("SupernodeScotch %d: from %ld to %ld, size %ld, parent %ld\n", 
                   i, supernodes[i].from, supernodes[i].to, supernodes[i].to - supernodes[i].from, supernodes[i].parent);
        }
    }

    std::vector<std::vector<dataSize_t>> ancestors; // Ancestors
    std::vector<std::vector<dataSize_t>> descendants; // Descendants
    ancestors.resize(numSupernodes);
    descendants.resize(numSupernodes);
    // Find ancestors and descendants
    // #pragma omp parallel for
    for(dataSize_t i = 0; i < numSupernodes; ++i){
        // Search area to be searched
        // Find ancestors
        {
            dataSize_t parent = supernodes[i].parent;
            while(parent != -1){
                ancestors[i].emplace_back(parent);
                parent = supernodes[parent].parent;
            }
        }
        // Find descendants
        {
            dataSize_t search = 0;
            auto & children = supernodes[i].children;
            if(children.size() > 0){ // has children
                for (dataSize_t j = 0; j < children.size(); ++j){
                    descendants[i].emplace_back(children[j]);
                }
            }
            while(search < descendants[i].size()){
                auto & children = supernodes[descendants[i][search]].children;
                for (dataSize_t j = 0; j < children.size(); ++j){
                    descendants[i].emplace_back(children[j]);
                }
                ++search;
            }
        }
    }

    dataSize_t root_size = supernodes[0].to - supernodes[0].from;
    bool is_large_root = root_size > 384;

    clock_gettime(CLOCK_MONOTONIC, &global_finish);
    // Calculate elapsed time (seconds)
    elapsed = (global_finish.tv_sec - global_start.tv_sec) + 
              (global_finish.tv_nsec - global_start.tv_nsec) / 1e9;
    printf("Time elapsed of tree build: %.6f seconds\n", elapsed);

    clock_gettime(CLOCK_MONOTONIC, &global_start);

    // GPU PROCESSING CSR GRAPH
    // Allocate GPU memory
    weight_t* d_permDistance;
    dataSize_t* d_rowPtrPerm;
    dataSize_t* d_colIdxPerm;
    weight_t* d_valuePerm; 

    size_t pitch;

    CHK_CUDA_ERR(cudaMallocPitch(&d_permDistance, &pitch, size * sizeof(weight_t), size));
    printf("Allocated GPU memory for permDistance with pitch: %zu bytes\n", pitch);
    //CHK_CUDA_ERR(cudaMalloc((void**)&d_permDistance, size * size * sizeof(weight_t)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_rowPtrPerm, (size + 1) * sizeof(dataSize_t)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_colIdxPerm, numEdges * sizeof(dataSize_t)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_valuePerm, numEdges * sizeof(weight_t)));
    


    // Transfer CSR data to GPU
    CHK_CUDA_ERR(cudaMemcpy(d_rowPtrPerm, rowPtrPerm, (size + 1) * sizeof(dataSize_t), cudaMemcpyHostToDevice));
    CHK_CUDA_ERR(cudaMemcpy(d_colIdxPerm, colIdxPerm, numEdges * sizeof(dataSize_t), cudaMemcpyHostToDevice));
    CHK_CUDA_ERR(cudaMemcpy(d_valuePerm, valuePerm, numEdges * sizeof(weight_t), cudaMemcpyHostToDevice));

    dataSize_t pitch_width = pitch / sizeof(weight_t);

    dataSize_t total_elements = size * pitch_width;
    int blockSize = 1024;
    int gridSize = (total_elements + blockSize - 1) / blockSize / 2;
    init_permDistance_combined<<<gridSize, blockSize>>>(d_permDistance, size, pitch_width, kWeightInf);

    // Fill edges
    int gridSize_edges = (numEdges + blockSize - 1) / blockSize;
    fill_edges_optimized<<<gridSize_edges, blockSize>>>(d_permDistance, d_rowPtrPerm, d_colIdxPerm, d_valuePerm, numEdges, size, pitch_width);
    
    CHK_CUDA_ERR(cudaFree(d_rowPtrPerm));
    CHK_CUDA_ERR(cudaFree(d_colIdxPerm));
    CHK_CUDA_ERR(cudaFree(d_valuePerm));

    dataSize_t maxDepth = depthIndex.size() - 2;

    // tree width
    dataSize_t maxWidth = 0;
    
    for (dataSize_t i = 0; i < maxDepth; ++i) {
        dataSize_t width = depthIndex[i + 1] - depthIndex[i];
        if (width > maxWidth) {
            maxWidth = width;
        }
    }

    cudaStream_t normal_stream = nullptr, conflict_stream = nullptr, blockFW_stream = nullptr, large_stream = nullptr, large_conflict_stream = nullptr;
#ifndef NO_ASYNC
    CHK_CUDA_ERR(cudaStreamCreate(&normal_stream));
    CHK_CUDA_ERR(cudaStreamCreate(&conflict_stream));
    CHK_CUDA_ERR(cudaStreamCreate(&blockFW_stream));
    CHK_CUDA_ERR(cudaStreamCreate(&large_stream));
    CHK_CUDA_ERR(cudaStreamCreate(&large_conflict_stream));
#endif

    blockGEMM_metadata * h_meta_phase1;
    blockGEMM_metadata * h_meta_phase2;
    blockGEMM_metadata * h_meta_phase3;
    blockGEMM_metadata * d_meta_phase1;
    blockGEMM_metadata * d_meta_phase2;
    blockGEMM_metadata * d_meta_phase3;

    dataSize_t * large_supernodes_from;
    dataSize_t * large_supernodes_to;    
    dataSize_t * d_large_supernodes_from;
    dataSize_t * d_large_supernodes_to;
    
    CHK_CUDA_ERR(cudaMallocHost((void**)&h_meta_phase1, numSupernodes * sizeof(blockGEMM_metadata)));
    CHK_CUDA_ERR(cudaMallocHost((void**)&h_meta_phase2, (size / TILE_SIZE_I + 1) * (size / TILE_SIZE_J + 1) * sizeof(blockGEMM_metadata)));
    CHK_CUDA_ERR(cudaMallocHost((void**)&h_meta_phase3, 9*(size / TILE_SIZE_I + 1) * (size / TILE_SIZE_J + 1) * sizeof(blockGEMM_metadata)));
    CHK_CUDA_ERR(cudaMallocHost((void**)&large_supernodes_from, numSupernodes * sizeof(dataSize_t)));
    CHK_CUDA_ERR(cudaMallocHost((void**)&large_supernodes_to, numSupernodes * sizeof(dataSize_t)));

    CHK_CUDA_ERR(cudaMalloc((void**)&d_meta_phase1, sizeof(blockGEMM_metadata) * numSupernodes));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_meta_phase2, sizeof(blockGEMM_metadata) * (size / TILE_SIZE_I + 1) * (size / TILE_SIZE_J + 1)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_meta_phase3, 9*sizeof(blockGEMM_metadata) * (size / TILE_SIZE_I + 1) * (size / TILE_SIZE_J + 1)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_large_supernodes_from, numSupernodes * sizeof(dataSize_t)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_large_supernodes_to, numSupernodes * sizeof(dataSize_t)));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    // const int num_sm = prop.multiProcessorCount;
    // const int hash_range = num_sm * HASH_RANGE_TIMES;

    dataSize_t conflict_factor = is_large_root ? 0 : 3;
    conflictGEMM_offset * h_conflict_offset;
    conflictGEMM_offset * d_conflict_offset;
    CHK_CUDA_ERR(cudaMallocHost((void**)&h_conflict_offset, (2 << (maxDepth + conflict_factor)) * (root_size / SMALL_TILE_SIZE_I + 1) * (root_size / SMALL_TILE_SIZE_J + 1) * sizeof(conflictGEMM_offset)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_conflict_offset,  (2 << (maxDepth + conflict_factor)) *(root_size / SMALL_TILE_SIZE_I + 1) * (root_size / SMALL_TILE_SIZE_J + 1) * sizeof(conflictGEMM_offset)));

    blockGEMM_metadata * h_flattened, * d_flattened;

    CHK_CUDA_ERR(cudaMallocHost((void**)&h_flattened,  (2 << (maxDepth + conflict_factor)) *(root_size / SMALL_TILE_SIZE_I + 1) * (root_size / SMALL_TILE_SIZE_J + 1) * sizeof(blockGEMM_metadata)));
    CHK_CUDA_ERR(cudaMalloc((void**)&d_flattened,  (2 << (maxDepth + conflict_factor)) *(root_size / SMALL_TILE_SIZE_I + 1) * (root_size / SMALL_TILE_SIZE_J + 1) * sizeof(blockGEMM_metadata)));

#ifndef NO_ASYNC
    cudaEvent_t normal_stream_phase1_done;
    cudaEvent_t normal_stream_phase2_done;
    cudaEvent_t large_stream_phase2_done;
    cudaEvent_t blockFW_stream_done;
    CHK_CUDA_ERR(cudaEventCreate(&normal_stream_phase1_done));
    CHK_CUDA_ERR(cudaEventCreate(&normal_stream_phase2_done));
    CHK_CUDA_ERR(cudaEventCreate(&large_stream_phase2_done));
    CHK_CUDA_ERR(cudaEventCreate(&blockFW_stream_done));
#endif
    // //dynamic shared memory
    // int maxSharedMemPerBlock;
    // cudaDeviceGetAttribute(&maxSharedMemPerBlock, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    // printf("Max shared memory per block: %d Kbytes\n", maxSharedMemPerBlock / 1024);
    // CHK_CUDA_ERR(cudaFuncSetAttribute(SemiRingGEMM_Simple_KOuter, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSharedMemPerBlock));

    // calculateOccupancy(SemiRingGEMM_TiledShared, 256);

    clock_gettime(CLOCK_MONOTONIC, &global_finish);
    printf("Time elapsed for GPU memory allocation and initialization: %.6f seconds\n", 
           (global_finish.tv_sec - global_start.tv_sec) + 
           (global_finish.tv_nsec - global_start.tv_nsec) / 1e9);
    


    // GPU computation
    clock_gettime(CLOCK_MONOTONIC, &global_start);

    for(dataSize_t depth = maxDepth; depth >= 0; --depth){
        // Diagonal Update
        
        CHK_CUDA_ERR(cudaDeviceSynchronize());


        dataSize_t index1 = 0;
        dataSize_t large_index = 0;
        for(dataSize_t i = depthIndex[depth]; i < depthIndex[depth + 1]; ++i){
            // UpdateBlock(d_permDistance, size, i, i, i, supernodes, stream[i], 0);
            if (supernodes[i].to - supernodes[i].from > 64) {
                large_supernodes_from[large_index] = supernodes[i].from;
                large_supernodes_to[large_index] = supernodes[i].to;
                large_index++;
            }
            else {
                h_meta_phase1[index1].assign(supernodes[i].from, supernodes[i].to, supernodes[i].from, supernodes[i].to, supernodes[i].from, supernodes[i].to);
                index1++;
            }
            print_mnk(1, i, i, i, supernodes);
        }


        runBlockFloydWarshall_GPU_MultiProblem(d_permDistance, pitch_width, large_supernodes_from, large_supernodes_to, d_large_supernodes_from, d_large_supernodes_to, large_index, blockFW_stream);

        // Copy metadata to device
#ifdef NO_ASYNC
        CHK_CUDA_ERR(cudaMemcpy(d_meta_phase1, h_meta_phase1, index1 * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice));
#else
        CHK_CUDA_ERR(cudaMemcpyAsync(d_meta_phase1, h_meta_phase1, index1 * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice, normal_stream));
#endif
        // Launch the kernel for diagonal update
        SemiRingGEMM_Simple_KOuter<<<index1, 1024, 0, normal_stream>>>(d_permDistance, pitch_width, d_meta_phase1);

#ifndef NO_ASYNC
        cudaEventRecord(blockFW_stream_done, blockFW_stream);
        cudaEventRecord(normal_stream_phase1_done, normal_stream);


        CHK_CUDA_ERR(cudaStreamWaitEvent(large_stream, normal_stream_phase1_done, cudaEventWaitDefault));
        CHK_CUDA_ERR(cudaStreamWaitEvent(large_stream, blockFW_stream_done, cudaEventWaitDefault));
#endif

        dataSize_t index2 = 0;
        // Panel Update
        for(dataSize_t i = depthIndex[depth]; i < depthIndex[depth + 1]; ++i){
            std::vector<dataSize_t>& ances = ancestors[i];
            std::vector<dataSize_t>& desce = descendants[i];
            dataSize_t numDec = desce.size();
            dataSize_t numAns = ances.size();

            dataSize_t min_from_ij = supernodes[i].from;

            for(dataSize_t j = 0; j < numDec + numAns; ++j){
                if(j < numDec){    
                    // UpdateBlock(d_permDistance, size, desce[j], i, i, supernodes, stream[i]);
                    // UpdateBlock(d_permDistance, size, i, desce[j], i, supernodes, stream[i]);
                    // h_meta_phase2[index2].assign(supernodes[desce[j]].from, supernodes[desce[j]].to, supernodes[i].from, supernodes[i].to, supernodes[i].from, supernodes[i].to);
                    // index2++;
                    // h_meta_phase2[index2].assign(supernodes[i].from, supernodes[i].to, supernodes[desce[j]].from, supernodes[desce[j]].to, supernodes[i].from, supernodes[i].to);
                    // index2++;

                    if (MERGE_ENGINE == false) {
                        addTiledGEMM(h_meta_phase2, index2, desce[j], i, i, supernodes, d_permDistance, pitch_width, large_stream);
                        addTiledGEMM(h_meta_phase2, index2, i, desce[j], i, supernodes, d_permDistance, pitch_width, large_stream);
                    }

                    if (supernodes[desce[j]].from < min_from_ij) {
                        min_from_ij = supernodes[desce[j]].from;
                    }
                    // print_mnk(2, desce[j], i,
                    print_mnk(2, desce[j], i, i, supernodes);
                    print_mnk(2, i, desce[j], i, supernodes);

                }
                else{
                    // UpdateBlock(d_permDistance, size, ances[j - numDec], i, i, supernodes, stream[i]);
                    // UpdateBlock(d_permDistance, size, i, ances[j - numDec], i, supernodes, stream[i]);
                    // h_meta_phase2[index2].assign(supernodes[ances[j - numDec]].from, supernodes[ances[j - numDec]].to, supernodes[i].from, supernodes[i].to, supernodes[i].from, supernodes[i].to);
                    // index2++;
                    // h_meta_phase2[index2].assign(supernodes[i].from, supernodes[i].to, supernodes[ances[j - numDec]].from, supernodes[ances[j - numDec]].to, supernodes[i].from, supernodes[i].to);
                    // index2++;
                    addTiledGEMM(h_meta_phase2, index2, ances[j - numDec], i, i, supernodes, d_permDistance, pitch_width, large_stream);
                    addTiledGEMM(h_meta_phase2, index2, i, ances[j - numDec], i, supernodes, d_permDistance, pitch_width, large_stream);
                    // print_mnk(2, ances[j - num
                    print_mnk(2, ances[j - numDec], i, i, supernodes);
                    print_mnk(2, i, ances[j - numDec], i, supernodes);
                }
            }

            if (MERGE_ENGINE && min_from_ij < supernodes[i].from) {
                // Merge as a big GEMM
                addTiledGEMM(h_meta_phase2, index2, min_from_ij, supernodes[i].from, supernodes[i].from, supernodes[i].to, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream);
                addTiledGEMM(h_meta_phase2, index2, supernodes[i].from, supernodes[i].to, min_from_ij, supernodes[i].from, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream);
            }
        }

#ifdef NO_ASYNC
        CHK_CUDA_ERR(cudaMemcpy(d_meta_phase2, h_meta_phase2, index2 * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice));

#else
        CHK_CUDA_ERR(cudaMemcpyAsync(d_meta_phase2, h_meta_phase2, index2 * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice, normal_stream));
        CHK_CUDA_ERR(cudaStreamWaitEvent(normal_stream, blockFW_stream_done, cudaEventWaitDefault));
#endif



        SemiRingGEMM_TiledShared<<<index2, (TILE_SIZE_I/REG_TILE_I) * (TILE_SIZE_J/REG_TILE_J), 0, normal_stream>>>(d_permDistance, pitch_width, d_meta_phase2);
        
        #ifndef NO_ASYNC
        CHK_CUDA_ERR(cudaEventRecord(normal_stream_phase2_done, normal_stream));
        CHK_CUDA_ERR(cudaEventRecord(large_stream_phase2_done, large_stream));
        #endif
        
        // MinPlus Outer Product

        dataSize_t index3 = 0;
        std::vector<blockGEMM_metadata> conflictGEMM_metadata;

        #ifndef NO_ASYNC
        CHK_CUDA_ERR(cudaStreamWaitEvent(large_conflict_stream, normal_stream_phase2_done, cudaEventWaitDefault));
        CHK_CUDA_ERR(cudaStreamWaitEvent(large_conflict_stream, large_stream_phase2_done, cudaEventWaitDefault));
        CHK_CUDA_ERR(cudaStreamWaitEvent(large_stream, normal_stream_phase2_done, cudaEventWaitDefault));
        #endif
        

        for(dataSize_t i = depthIndex[depth]; i < depthIndex[depth + 1]; ++i){
            std::vector<dataSize_t>& ances = ancestors[i];
            std::vector<dataSize_t>& desce = descendants[i];
            dataSize_t numDec = desce.size();
            dataSize_t numAns = ances.size();

            dataSize_t min_from_ij = supernodes[i].from;
            for (dataSize_t j = 0; j < numDec; ++j) {
                if (supernodes[desce[j]].from < min_from_ij) {
                    min_from_ij = supernodes[desce[j]].from;
                }
            }



            for(dataSize_t j = 0; j < numAns + numDec ; ++j){
                if(j < numDec){    

                    for(dataSize_t k = 0; k < numDec + numAns; ++k){
                        if(k < numDec){    
                            if (MERGE_ENGINE == false) {
                                addTiledGEMM(h_meta_phase3, index3, desce[j], desce[k], i, supernodes, d_permDistance, pitch_width, large_stream);
                            }
                            // desce[j] × desce[k] × i
                            // addTiledGEMM(h_meta_phase3, index3, desce[j], desce[k], i, supernodes);
                            // h_meta_phase3[index3].assign(supernodes[desce[j]].from, supernodes[desce[j]].to, supernodes[desce[k]].from, supernodes[desce[k]].to, supernodes[i].from, supernodes[i].to);
                            // index3++;
                            
                            print_mnk(3, desce[j], desce[k], i, supernodes);
                        }
                        else{
                            // desce[j] × ances[k - numDec] × i
                            if (MERGE_ENGINE == false) {
                                addTiledGEMM(h_meta_phase3, index3, desce[j], ances[k - numDec], i, supernodes, d_permDistance, pitch_width, large_stream);

                            }
                            //addTiledGEMM(h_meta_phase3, index3, min_from_ij, supernodes[i].from, supernodes[ances[k - numDec]].from, supernodes[ances[k - numDec]].to, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream, have_sync_for_phase3, normal_stream);
                            // h_meta_phase3[index3].assign(supernodes[desce[j]].from, supernodes[desce[j]].to, supernodes[ances[k - numDec]].from, supernodes[ances[k - numDec]].to, supernodes[i].from, supernodes[i].to);
                            // index3++;
                            print_mnk(3, desce[j], ances[k - numDec], i, supernodes);
                        }
                    }
                }
                else{
                    for(dataSize_t k = 0; k < numDec + numAns; ++k){
                        if(k < numDec){    
                            // ances[j - numDec] × desce[k] × i
                            //addTiledGEMM(h_meta_phase3, index3, ances[j - numDec], desce[k], i, supernodes, d_permDistance, pitch_width, large_stream, have_sync_for_phase3, normal_stream);
                            if (MERGE_ENGINE == false) {
                                addTiledGEMM(h_meta_phase3, index3, supernodes[ances[j - numDec]].from, supernodes[ances[j - numDec]].to, min_from_ij, supernodes[i].from, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream);
                            }

                            // h_meta_phase3[index3].assign(supernodes[ances[j - numDec]].from, supernodes[ances[j - numDec]].to, supernodes[desce[k]].from, supernodes[desce[k]].to, supernodes[i].from, supernodes[i].to);
                            // index3++;
                            print_mnk(3, ances[j - numDec], desce[k], i, supernodes);
                        }
                        else{
                            // ances[j - numDec] × ances[k - numDec] × i (conflict handling)
                            addTiledGEMM_conflict(conflictGEMM_metadata, ances[j - numDec], ances[k - numDec], i, supernodes, d_permDistance, pitch_width, large_conflict_stream, is_large_root);
                            print_mnk(3, ances[j - numDec], ances[k - numDec], i, supernodes);
                        }
                    }
                }
            }


            if (MERGE_ENGINE == true && min_from_ij < supernodes[i].from) {

                for (dataSize_t j = 0; j < numAns; ++j) {
                    addTiledGEMM(h_meta_phase3, index3, min_from_ij, supernodes[i].from, supernodes[ances[j]].from, supernodes[ances[j]].to, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream);
                    addTiledGEMM(h_meta_phase3, index3, supernodes[ances[j]].from, supernodes[ances[j]].to, min_from_ij, supernodes[i].from, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream);

                }
                // struct timespec ops_start, ops_finish;
                // double elapsed;
                // if (depth == 0) {
                //     CHK_CUDA_ERR(cudaDeviceSynchronize());
                //     clock_gettime(CLOCK_MONOTONIC, &ops_start);

                // }
                // Merge as a big GEMM
                addTiledGEMM(h_meta_phase3, index3, min_from_ij, supernodes[i].from, min_from_ij, supernodes[i].from, supernodes[i].from, supernodes[i].to, d_permDistance, pitch_width, large_stream);

                // if (depth == 0) {
                //     CHK_CUDA_ERR(cudaDeviceSynchronize());
                //     clock_gettime(CLOCK_MONOTONIC, &ops_finish);
                //     elapsed = (ops_finish.tv_sec - ops_start.tv_sec) + (ops_finish.tv_nsec - ops_start.tv_nsec) / 1e9;
                //     printf("Performance: %.2f TFLOPS\n", supernodes[i].from * supernodes[i].from * (supernodes[i].to - supernodes[i].from) / elapsed / 1e12);
                // }
            }

        }

        if (index3 != 0) {
#ifdef NO_ASYNC
            CHK_CUDA_ERR(cudaMemcpy(d_meta_phase3, h_meta_phase3, index3 * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice));
#else
            CHK_CUDA_ERR(cudaMemcpyAsync(d_meta_phase3, h_meta_phase3, index3 * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice, normal_stream));
            CHK_CUDA_ERR(cudaStreamWaitEvent(normal_stream, large_stream_phase2_done, cudaEventWaitDefault));

#endif
            // // Timing
            // cudaDeviceSynchronize();
            // struct timespec start, finish;
            // clock_gettime(CLOCK_MONOTONIC, &start);

            SemiRingGEMM_TiledShared<<<index3, (TILE_SIZE_I/REG_TILE_I) * (TILE_SIZE_J/REG_TILE_J), 0, normal_stream>>>(d_permDistance, pitch_width, d_meta_phase3);
            
            // cudaDeviceSynchronize();
            // // Timing end
            // clock_gettime(CLOCK_MONOTONIC, &finish);
            // double elapsed = (finish.tv_sec - start.tv_sec) +
            //                  (finish.tv_nsec - start.tv_nsec) / 1e9;
            // if (depth == 0) printf("Time elapsed for SemiRingGEMM_MetadataDriven: %.6f seconds\n", elapsed);
        }


        std::sort(conflictGEMM_metadata.begin(), conflictGEMM_metadata.end());

        // Merge fromK[n+1] == toK[n] with the same fromI, toI, fromJ, toJ

        std::vector<blockGEMM_metadata> merged_metadata;
        merged_metadata.reserve(conflictGEMM_metadata.size());
        if (!conflictGEMM_metadata.empty()) {
            merged_metadata.push_back(conflictGEMM_metadata[0]);
            for (size_t i = 1; i < conflictGEMM_metadata.size(); ++i) {
                if (conflictGEMM_metadata[i].fromI == merged_metadata.back().fromI &&
                    conflictGEMM_metadata[i].toI == merged_metadata.back().toI &&
                    conflictGEMM_metadata[i].fromJ == merged_metadata.back().fromJ &&
                    conflictGEMM_metadata[i].toJ == merged_metadata.back().toJ &&
                    conflictGEMM_metadata[i].fromK == merged_metadata.back().toK) {
                    // Merge the two metadata
                    merged_metadata.back().toK = conflictGEMM_metadata[i].toK;
                } else {
                    merged_metadata.push_back(conflictGEMM_metadata[i]);
                }
            }
        }

        // Flatten the merged metadata
        dataSize_t flattend_offset_index = 1;
        h_conflict_offset[0].offset = 0;



        
        // Do not need to hash, push same fromI and fromJ into same bucket
        // If some bucket is too large, we can use atomic operation to avoid conflict
        if (!merged_metadata.empty()) {
            h_flattened[0] = merged_metadata[0];
            // for (size_t i = 1; i < merged_metadata.size(); ++i) {
            //     h_flattened[i] = merged_metadata[i];
            //     if (merged_metadata[i].fromI == merged_metadata[i - 1].fromI &&
            //         merged_metadata[i].toI == merged_metadata[i - 1].toI &&
            //         merged_metadata[i].fromJ == merged_metadata[i - 1].fromJ &&
            //         merged_metadata[i].toJ == merged_metadata[i - 1].toJ) {
            //         // Same bucket, just increase the count
            //     } else {
            //         // Different bucket, store the offset
            //         h_conflict_offset[flattend_offset_index].offset = i;
            //         flattend_offset_index++;
            //     }
            // }
            int first_in_bucket = 0;
            for (size_t i = 1; i < merged_metadata.size(); ++i)
            {
                h_flattened[i] = merged_metadata[i];
                if (merged_metadata[i].fromI == merged_metadata[first_in_bucket].fromI &&
                    merged_metadata[i].toI == merged_metadata[first_in_bucket].toI &&
                    merged_metadata[i].fromJ == merged_metadata[first_in_bucket].fromJ &&
                    merged_metadata[i].toJ == merged_metadata[first_in_bucket].toJ) {
                    // Same bucket, just increase the count
                    if (i - first_in_bucket >= MAX_CONFLICT_PER_BUCKET) {
                        // Too many conflicts in this bucket, use atomic operation
                        h_conflict_offset[flattend_offset_index].offset = i;
                        h_conflict_offset[flattend_offset_index-1].need_atomic = true;
                        flattend_offset_index++;
                        first_in_bucket = i;
                        h_conflict_offset[flattend_offset_index-1].need_atomic = true;
                    }
                } else {
                    // Different bucket, store the offset
                    h_conflict_offset[flattend_offset_index].offset = i;
                    flattend_offset_index++;
                    first_in_bucket = i;
                }
            }
        }
        dataSize_t flattend_size = merged_metadata.size();

        // printf("Depth %ld, flattend size: %ld, offset size: %d\n", depth, flattend_size, flattend_offset_index);

        if (flattend_size == 0) {
            continue; // No conflict, skip the conflict stream
        }

        h_conflict_offset[flattend_offset_index++].offset = flattend_size; // Last offset is the size of the flattened array
#ifdef NO_ASYNC
        CHK_CUDA_ERR(cudaMemcpy(d_flattened, h_flattened, flattend_size * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice));
        CHK_CUDA_ERR(cudaMemcpy(d_conflict_offset, h_conflict_offset, flattend_offset_index * sizeof(conflictGEMM_offset), cudaMemcpyHostToDevice));
#else
        CHK_CUDA_ERR(cudaMemcpyAsync(d_flattened, h_flattened, flattend_size * sizeof(blockGEMM_metadata), cudaMemcpyHostToDevice, conflict_stream));
        CHK_CUDA_ERR(cudaMemcpyAsync(d_conflict_offset, h_conflict_offset, flattend_offset_index * sizeof(conflictGEMM_offset), cudaMemcpyHostToDevice, conflict_stream));
#endif
        // Let conflict_stream wait for normal_stream to complete
        #ifndef NO_ASYNC
        CHK_CUDA_ERR(cudaStreamWaitEvent(conflict_stream, normal_stream_phase2_done, cudaEventWaitDefault));
        CHK_CUDA_ERR(cudaStreamWaitEvent(conflict_stream, large_stream_phase2_done, cudaEventWaitDefault));
        #endif

        // SemiRingGEMM_1DShared_conflict<<<flattend_offset_index - 1, 1024, 0, conflict_stream>>>(d_permDistance, size, d_flattened, d_conflict_offset);
        SemiRingGEMM_TiledSharedSmall_conflict<<<flattend_offset_index - 1, (SMALL_TILE_SIZE_I/SMALL_REG_TILE_I) * (SMALL_TILE_SIZE_J/SMALL_REG_TILE_J), 0, conflict_stream>>>(d_permDistance, pitch_width, d_flattened, d_conflict_offset);
        

    }


    CHK_CUDA_ERR(cudaDeviceSynchronize());
    

    clock_gettime(CLOCK_MONOTONIC, &global_finish);
    // Calculate elapsed time (seconds)
    auto comp_elapsed = (global_finish.tv_sec - global_start.tv_sec) + 
              (global_finish.tv_nsec - global_start.tv_nsec) / 1e9;
    printf("Time elapsed of computing: %.6f seconds\n", comp_elapsed);
    // CHK_CUDA_ERR(cudaGetLastError());


    clock_gettime(CLOCK_MONOTONIC, &global_start);

    const dataSize_t* iperm = eTree.IPerm();


    // Inverse permutation by GPU
    // dataSize_t* d_iperm;

    // CHK_CUDA_ERR(cudaMalloc(&d_iperm, size * sizeof(dataSize_t)));
    // CHK_CUDA_ERR(cudaMemcpy(d_iperm, iperm, size * sizeof(dataSize_t), cudaMemcpyHostToDevice));


    // dim3 block_shape(BLOCK_DIM, BLOCK_DIM);
    // dim3 grid_shape((size + BLOCK_DIM - 1) / BLOCK_DIM, (size + BLOCK_DIM - 1) / BLOCK_DIM);
    // inverse_permute<<<grid_shape, block_shape>>>(d_iperm, d_permDistance, size);
    // CHK_CUDA_ERR(cudaMemcpy(distance, d_permDistance, size * size * sizeof(weight_t), cudaMemcpyDeviceToHost));
    // CHK_CUDA_ERR(cudaFree(d_iperm));

    
    // Copy back to host
    CHK_CUDA_ERR(cudaMemcpy2D(
        permDistance,          // Target host memory pointer (assumed contiguous)
        size * sizeof(weight_t), // Target stride
        d_permDistance,              // Source device memory pointer
        pitch,                 // **Use pitch_width returned by cudaMallocPitch here**
        size * sizeof(weight_t), // Copy width
        size,    // Copy height
        cudaMemcpyDeviceToHost
    ));

    clock_gettime(CLOCK_MONOTONIC, &global_finish);
    // Calculate elapsed time (seconds)
    elapsed = (global_finish.tv_sec - global_start.tv_sec) + 
              (global_finish.tv_nsec - global_start.tv_nsec) / 1e9;
    printf("Time elapsed of data transfer to host: %.6f seconds\n", elapsed);


    // Prepare vertification
    for(dataSize_t i = 0; i < size; ++i){
        for(dataSize_t j = 0; j < size; ++j){
            distance[i * size + j] = permDistance[iperm[i] * size + iperm[j]];
        }
    }
    
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, 0);
    auto SM_num = deviceProp.multiProcessorCount;
    auto freq = deviceProp.clockRate * 1e-3;
    printf("GPU: %s, SM number: %d, frequency: %.2f MHz\n", deviceProp.name, SM_num, deviceProp.clockRate * 1e-3);
    printf("Performance: %.6f TFlops\n", (total_work * 1.0 / comp_elapsed) / 1e12);
    printf("Theoretical performance: %.6f TFlops, achieved %f%%\n", 64.0 * SM_num * freq / 1e6, ((total_work * 1.0 / comp_elapsed) / 1e12)/(64.0 * SM_num * freq / 1e6) * 100);
    printf("ROME work: %llu, FW work %llu, only %f %%\n", total_work, (unsigned long long)size * size * size, total_work * 100.0 / (1.0 * size * size * size));
    // printf("Kernel count: %u\n", kernel_count);
    CHK_CUDA_ERR(cudaFree(d_permDistance));


#ifndef NO_ASYNC
    CHK_CUDA_ERR(cudaEventDestroy(normal_stream_phase1_done));
    CHK_CUDA_ERR(cudaEventDestroy(normal_stream_phase2_done));
    CHK_CUDA_ERR(cudaEventDestroy(large_stream_phase2_done));
    CHK_CUDA_ERR(cudaEventDestroy(blockFW_stream_done));
    CHK_CUDA_ERR(cudaStreamDestroy(normal_stream));
    CHK_CUDA_ERR(cudaStreamDestroy(conflict_stream));
    CHK_CUDA_ERR(cudaStreamDestroy(blockFW_stream));
    CHK_CUDA_ERR(cudaStreamDestroy(large_stream));
    CHK_CUDA_ERR(cudaStreamDestroy(large_conflict_stream));
#endif
    CHK_CUDA_ERR(cudaFreeHost(h_meta_phase1));
    CHK_CUDA_ERR(cudaFreeHost(h_meta_phase2));
    CHK_CUDA_ERR(cudaFreeHost(h_meta_phase3));
    CHK_CUDA_ERR(cudaFreeHost(large_supernodes_from));
    CHK_CUDA_ERR(cudaFreeHost(large_supernodes_to));
    CHK_CUDA_ERR(cudaFree(d_meta_phase1));
    CHK_CUDA_ERR(cudaFree(d_meta_phase2));
    CHK_CUDA_ERR(cudaFree(d_meta_phase3));
    CHK_CUDA_ERR(cudaFreeHost(h_conflict_offset));
    CHK_CUDA_ERR(cudaFree(d_conflict_offset));
    CHK_CUDA_ERR(cudaFreeHost(h_flattened));
    CHK_CUDA_ERR(cudaFree(d_flattened));
    CHK_CUDA_ERR(cudaFree(d_large_supernodes_from));
    CHK_CUDA_ERR(cudaFree(d_large_supernodes_to));



}