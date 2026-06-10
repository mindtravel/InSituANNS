#include "ivfpq_query_time_static_benchmark.cuh"

int main(int argc, char** argv) {
    return insituann::bench::ivfpq::run_query_time_static_benchmark(argc, argv);
}
