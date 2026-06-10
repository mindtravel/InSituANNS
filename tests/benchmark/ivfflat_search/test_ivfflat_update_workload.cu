#include "ivfflat_update_workload_benchmark.cuh"

int main(int argc, char** argv) {
    return insituann::bench::ivfflat::run_update_workload_benchmark(argc, argv);
}
