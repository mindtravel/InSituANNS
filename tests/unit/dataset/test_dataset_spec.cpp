#include <string>

#include "common/test_context.cuh"
#include "cuda/dataset/common/dataset_spec.h"

namespace {

void test_dataset_names(insituann::test::TestContext& ctx) {
    using namespace insituann::dataset;

    const DatasetSpec sift = make_dataset_spec(DatasetFamily::SIFT, "100M", 128, L2_DISTANCE);
    ctx.check_eq(display_dataset_name(sift), std::string("SIFT100M"), "SIFT display name");
    ctx.check_eq(dataset_key_name(sift), std::string("SIFT100M-128-euclidean"), "SIFT dataset key name");
    ctx.check_eq(groundtruth_dataset_name(sift), std::string("sift100M"), "SIFT groundtruth name");
    ctx.check_eq(benchmark_dataset_name(sift), std::string("sift100M"), "SIFT benchmark name");

    const DatasetSpec deep = parse_dataset_spec("deep1000m", 96, COSINE_DISTANCE);
    ctx.check_eq(display_dataset_name(deep), std::string("DEEP1B"), "DEEP 1000M display normalizes to 1B");
    ctx.check_eq(dataset_key_name(deep), std::string("DEEP1B-96-cosine"), "DEEP cosine dataset key name");

    const DatasetSpec text = make_dataset_spec(DatasetFamily::TEXT, "100M", 200, L2_DISTANCE);
    ctx.check_eq(display_dataset_name(text), std::string("TEXT100M"), "TEXT display name");
    ctx.check_eq(dataset_key_name(text), std::string("TEXT100M-200-euclidean"), "TEXT dataset key name");
    ctx.check_eq(groundtruth_dataset_name(text), std::string("text100M"), "TEXT groundtruth name");
}

}  // namespace

int main() {
    insituann::test::TestContext ctx("dataset_spec", insituann::test::TestKind::Unit);
    ctx.run_case("dataset_names", [&] { test_dataset_names(ctx); });
    return ctx.exit_code();
}
