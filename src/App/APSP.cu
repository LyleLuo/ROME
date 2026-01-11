#include <fstream>
#include <time.h>
#include <string>

#include "Graph/Graph.hpp"
#include "Graph/Converter.hpp"
#include "Graph/CSRGraph.hpp"
#include "Matrix/MtxReader.hpp"
#include "Algorithm/APSP.hpp"
#include "Common/StringFunc.hpp"
#include "Common/DebugAssert.hpp"
#include "Kernel/cuda_utils.cuh"

#define PINNED_MEMORY

int main(int argc, char* argv[]){
    if(argc != 3){
        printf("Usage : APSP MatrixFile Output\n");
        printf("Output will be ignored if the Output name is ignore\n");
        return 0;
    }

    // warm_up_cuda();

    Graph g = MtxReader::Instance().Read(argv[1]);

    CSRGraph csr = Converter::Instance().ToCSR(g);
    weight_t* buffer = nullptr;
    weight_t* result = nullptr;
    #ifdef PINNED_MEMORY
    cudaMallocHost((void**)&buffer, csr.Size() * csr.Size() * sizeof(weight_t));
    cudaMallocHost((void**)&result, csr.Size() * csr.Size() * sizeof(weight_t));
    #else
    result = new weight_t[csr.Size() * csr.Size()];
    buffer = new weight_t[csr.Size() * csr.Size()];
    #endif


    APSP(csr, result, buffer);

    // printf("Checking result...\n");
    // CheckResult(csr, result, buffer);

    if(!StringFunc::Instance().StrCmp(argv[2], "ignore")){
        std::ofstream reportFile;
        reportFile.open(argv[2]);
        DebugAssert(__FILE__, __LINE__,"File can not be opend", reportFile.is_open());
        for(int i = 0; i < 3; ++i){
            reportFile.write(argv[i], sizeof(argv[i])/sizeof(char));
            reportFile.write(" ", 1);
        }
        reportFile.write("\n", 1);
        dataSize_t N = g.Size();
        for(int i = 0; i < N ; ++i){
            for(int j = 0; j < N; ++j){
                std::string value = std::to_string(result[i * N + j]);
                reportFile.write(value.c_str(),value.size());
                reportFile.write(" ", 1);
            }reportFile.write("\n", 1);
        }
        reportFile.close();
    }
    #ifdef PINNED_MEMORY
    cudaFreeHost(buffer);
    cudaFreeHost(result);
    #else
    delete[] result;
    delete[] buffer;
    #endif
    return 0;
}