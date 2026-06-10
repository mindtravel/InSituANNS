#include "ivfpq_benchmark_common.cuh"

int main(int argc, char** argv) {
    return insituann::bench::ivfpq::run_benchmark(argc, argv);
}
