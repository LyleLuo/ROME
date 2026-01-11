// Elimination tree by Scotch for ROME //
// Author : Weile Luo //
// Contact: w.luo@connect.hkust-gz.edu.cn //

#ifndef INCLUDE_SUPERNODE_HPP
#define INCLUDE_SUPERNODE_HPP

#include "Common/Type.hpp"
#include "Graph/CSRGraph.hpp"
#include <vector>

class SupernodeScotch{
public:
    dataSize_t from;
    dataSize_t to;
    dataSize_t parent;
    std::vector<dataSize_t> children;
    SupernodeScotch(dataSize_t from, dataSize_t to, dataSize_t parent);
};

class ETreeScotch{
private:
    dataSize_t* perm;
    dataSize_t* iperm;
    CSRGraph* permGraph;
    std::vector<SupernodeScotch> supernodes;
    std::vector<dataSize_t> depthIndex; //index of each depth
public:
    const dataSize_t* Perm() const;
    const dataSize_t* IPerm() const;
    const std::vector<SupernodeScotch>& Supernodes() const;
    const std::vector<dataSize_t>& DepthIndex() const;
    const CSRGraph& PermGraph() const;
    ETreeScotch(const CSRGraph& input_graph, dataSize_t clearAreaThreshold, dataSize_t blocksizeThreshold, dataSize_t eTreeDepthMax);
    ~ETreeScotch();
};

#endif