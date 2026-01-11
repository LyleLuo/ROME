// Elimination tree by Scotch for ROME //
// Author : Weile Luo //
// Contact: w.luo@connect.hkust-gz.edu.cn //

#include "Common/Type.hpp"
#include "Graph/CSRGraph.hpp"
#include "ETree/ETreeScotch.hpp"
#include "Common/DebugAssert.hpp"
#include <cstdio>
#include "scotch.h"
#include <vector>
#include <ctime>
#include <cstdlib>
#include <vector>

//#define DEBUG

SupernodeScotch::SupernodeScotch(dataSize_t from, dataSize_t to, dataSize_t parent){
    this->from = from;
    this->to = to;
    this->parent = parent;
}

ETreeScotch::ETreeScotch(const CSRGraph& input_graph, dataSize_t clearAreaThreshold, dataSize_t blocksizeThreshold, dataSize_t eTreeDepthMax){

    dataSize_t size = input_graph.Size();
    dataSize_t nnz = input_graph.NEdge();

    dataSize_t* rowPtr = input_graph.RowPtr();
    dataSize_t* colIdx = input_graph.ColIdx();
    weight_t* value = input_graph.Value();

    // printf("CSR format, n=%d\n", size);
    // for (dataSize_t i = 0; i < size; ++i){
    //     printf("%d-%d ", i, rowPtr[i]);
    //     for (dataSize_t j = rowPtr[i]; j < rowPtr[i + 1]; ++j){
    //         printf("%d ", colIdx[j]);
    //     }
    //     printf("\n");
    // }
    // printf("%d-%d\n", size, rowPtr[size]);
    // exit(0);


    perm  = new dataSize_t[size];
    iperm = new dataSize_t[size];


    // struct timespec global_start, global_finish;
    // double elapsed;
    // clock_gettime(CLOCK_MONOTONIC, &global_start);

    // int resultND = METIS_NodeND(&size,rowPtr,colIdx,NULL,options,perm,iperm);

    SCOTCH_Graph        grafdat;                    /* Scotch graph object to interface with libScotch    */
    SCOTCH_Ordering     ordedat;                    /* Scotch ordering object to interface with libScotch */
    SCOTCH_Strat        stradat;
    int scotch_status;
    SCOTCH_Num base_val = 0;
    SCOTCH_Num block_num;
    SCOTCH_Num * rangtab = new SCOTCH_Num[size + 1];
    SCOTCH_Num * treetab = new SCOTCH_Num[size];

    SCOTCH_graphInit (&grafdat);

    if (SCOTCH_graphBuild (&grafdat,
                           base_val, size, rowPtr, rowPtr + 1, NULL, NULL,
                           rowPtr[size] - base_val, colIdx, NULL) == 0) {
    SCOTCH_stratInit (&stradat);
    SCOTCH_stratGraphOrder(&stradat, "n{sep=(/vert<150?z:m{asc=f{bal=0.3,move=500,pass=10},low=f{bal=0.3,move=50,pass=5},rat=0.7};)}");
    
    if (SCOTCH_graphOrderInit (&grafdat, &ordedat, iperm, perm, /* MeTiS and Scotch have opposite definitions for (inverse) permutations */
                                &block_num, rangtab, treetab) == 0) {
        scotch_status =  SCOTCH_graphOrderCompute (&grafdat, &ordedat, &stradat);
        SCOTCH_graphOrderExit (&grafdat, &ordedat);
    }
      SCOTCH_stratExit (&stradat);
    }
    SCOTCH_graphExit (&grafdat);
    DebugAssert(__FILE__, __LINE__, "Scotch nested dissection failed", scotch_status == 0);
    printf("Scotch nested dissection success\n");
    // printf("Scotch block number: %ld\n", block_num);

    #ifdef DEBUG
    for (int i = 0; i < block_num + 1; ++i){
        printf("%ld ", rangtab[i]);
    }
    printf("\n\n");
    for (int i = 0; i < block_num; ++i){
        printf("%ld ", treetab[i]);
    }
    printf("\n");
    #endif

    // clock_gettime(CLOCK_MONOTONIC, &global_finish);
    // elapsed = (global_finish.tv_sec - global_start.tv_sec) +
    // (global_finish.tv_nsec - global_start.tv_nsec) / 1e9;
    // printf("Time elapsed of ND: %.6f seconds\n", elapsed);


    //Permutate csr with iperm
    dataSize_t* rowPtrPerm = new dataSize_t[size + 1];
    dataSize_t* colIdxPerm = new dataSize_t[nnz];
    weight_t* valuePerm = new weight_t[nnz];
    {
        dataSize_t base = 0;
        for(dataSize_t i = 0; i < size; ++i){
            dataSize_t rowOrg = perm[i];
            dataSize_t colSizeOrg = (rowPtr[rowOrg + 1] - rowPtr[rowOrg]);
            dataSize_t baseOrg = rowPtr[rowOrg];
            rowPtrPerm[i] = base;
            rowPtrPerm[i + 1] = base + colSizeOrg;
            for(dataSize_t j = 0; j < colSizeOrg; ++j){
                colIdxPerm[base + j] = iperm[colIdx[baseOrg + j]];
                valuePerm[base + j] = value[baseOrg + j];
            }
            //Not essential
            //SortCSRRow(&colIdxPerm[base], &valuePerm[base], colSizeOrg);
            base = rowPtrPerm[i + 1];
        }
    }
    permGraph = new CSRGraph(size, rowPtrPerm, colIdxPerm, valuePerm);


    std::vector<std::vector<dataSize_t>> des_block_list_scotch;
    des_block_list_scotch.resize(block_num);

    dataSize_t root = block_num - 1;

    for (int i = 0; i < block_num; ++i){
        auto parent = treetab[i];
        if (parent == -1){
            root = i;
        }
        else{
            des_block_list_scotch[parent].emplace_back(i);
        }
    }

    dataSize_t depth = 0;
    std::vector<dataSize_t> supernodes_list_scotch[2]; // record the supernodes from scotch

    supernodes_list_scotch[0].emplace_back(root);
    depthIndex.emplace_back(0);

    int working_list = 0;

    while (supernodes_list_scotch[working_list].size() > 0){

        int this_depth_size = supernodes_list_scotch[working_list].size();
        supernodes_list_scotch[1 - working_list].clear();
        for (int i = 0; i < this_depth_size; ++i){
            int block_id = supernodes_list_scotch[working_list][i];
            auto des_size = des_block_list_scotch[block_id].size();

            if (depth == 0) {
                supernodes.emplace_back(rangtab[block_id], rangtab[block_id + 1], -1); // -1 means no child or no parent
            }
            else{
                supernodes.emplace_back(rangtab[block_id], rangtab[block_id + 1], treetab[treetab[block_id]]);
            }

            for (int j = 0; j < des_size; ++j) {
                supernodes_list_scotch[1 - working_list].push_back(des_block_list_scotch[block_id][j]);
                supernodes.back().children.emplace_back(depthIndex[depth] + this_depth_size + supernodes_list_scotch[1 - working_list].size() - 1);
            }
            treetab[block_id] = depthIndex[depth] + i;
            
        }
        depthIndex.emplace_back(depthIndex[depth] + this_depth_size);
        depth++;
        working_list = 1 - working_list;
    }


    printf("Depth:%ld\n", depth);

    delete[] rangtab;
    delete[] treetab;

    delete[] valuePerm;
    delete[] colIdxPerm;
    delete[] rowPtrPerm;
}


ETreeScotch::~ETreeScotch(){
    delete[] perm;
    delete[] iperm;
    delete permGraph;
}

const dataSize_t* ETreeScotch::IPerm() const{
    return iperm;
}

const dataSize_t* ETreeScotch::Perm() const{
    return perm;
}


const CSRGraph& ETreeScotch::PermGraph() const{
    return *permGraph;
}

const std::vector<SupernodeScotch>& ETreeScotch::Supernodes() const{
    return supernodes;
}

const std::vector<dataSize_t>& ETreeScotch::DepthIndex() const{
    return depthIndex;
}
