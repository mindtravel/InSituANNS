#include "ivfpq_update_workload_benchmark.cuh"

int main(int argc, char** argv) {
    return insituann::bench::ivfpq::run_update_workload_benchmark(argc, argv);
}
