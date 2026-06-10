#ifndef INSITUANN_CUDA_DATASET_COMMON_DATASET_DEFAULTS_H
#define INSITUANN_CUDA_DATASET_COMMON_DATASET_DEFAULTS_H

#include "dataset_spec.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace insituann {
namespace dataset {

enum class VectorFileFormat {
    Fbin,
    Bvecs
};

enum class GroundTruthFileFormat {
    IbinFbin,
    IvecsFvecs
};

struct DatasetDefaults {
    DatasetFamily family;
    int dim;
    int default_n_query;
    DistanceType metric;
    VectorFileFormat vector_format;
    GroundTruthFileFormat groundtruth_format;
    std::string root_dir;
    std::string base_path;
    std::string query_path;
    std::string groundtruth_dir;
};

inline std::string getenv_or_default(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return (value && value[0] != '\0') ? std::string(value) : std::string(fallback);
}

inline std::string require_env_string(const char* name) {
    const char* value = std::getenv(name);
    if (!value || value[0] == '\0') {
        throw std::runtime_error(
            std::string("missing required dataset path env: ") + name +
            " (source scripts/env/local_paths.sh)");
    }
    return std::string(value);
}

inline DatasetDefaults dataset_defaults(DatasetFamily family) {
    switch (family) {
        case DatasetFamily::SIFT:
            return {
                family,
                128,
                10000,
                L2_DISTANCE,
                getenv_or_default("INSITUANN_SIFT_VECTOR_FORMAT", "bvecs") == "fbin"
                    ? VectorFileFormat::Fbin
                    : VectorFileFormat::Bvecs,
                getenv_or_default("INSITUANN_SIFT_GROUNDTRUTH_FORMAT", "ivecs") == "ibin"
                    ? GroundTruthFileFormat::IbinFbin
                    : GroundTruthFileFormat::IvecsFvecs,
                getenv_or_default("INSITUANN_SIFT_ROOT", "/data/raw_dataset/sift1b"),
                getenv_or_default("INSITUANN_SIFT_BASE_1B", "/data/raw_dataset/sift1b/bigann_base.bvecs"),
                getenv_or_default("INSITUANN_SIFT_QUERY", "/data/raw_dataset/sift1b/bigann_query.bvecs"),
                getenv_or_default("INSITUANN_SIFT_GND_DIR", "/data/raw_dataset/sift1b/gnd")
            };
        case DatasetFamily::DEEP:
            return {
                family,
                96,
                10000,
                L2_DISTANCE,
                VectorFileFormat::Fbin,
                GroundTruthFileFormat::IbinFbin,
                getenv_or_default("INSITUANN_DEEP_ROOT", "/workspace/data/deep1b"),
                getenv_or_default("INSITUANN_DEEP_BASE_1B", "/workspace/data/deep1b/base_1b.fbin"),
                getenv_or_default("INSITUANN_DEEP_QUERY", "/workspace/data/deep1b/query.fbin"),
                getenv_or_default("INSITUANN_DEEP_GND_DIR", "/workspace/data/deep1b")
            };
        case DatasetFamily::TEXT:
            return {
                family,
                200,
                10000,
                L2_DISTANCE,
                VectorFileFormat::Fbin,
                GroundTruthFileFormat::IbinFbin,
                require_env_string("INSITUANN_TEXT_ROOT"),
                require_env_string("INSITUANN_TEXT_BASE_1B"),
                require_env_string("INSITUANN_TEXT_QUERY"),
                require_env_string("INSITUANN_TEXT_ROOT")
            };
        case DatasetFamily::SPACEV:
            return {
                family,
                100,
                10000,
                L2_DISTANCE,
                VectorFileFormat::Bvecs,
                GroundTruthFileFormat::IbinFbin,
                require_env_string("INSITUANN_SPACEV_ROOT"),
                require_env_string("INSITUANN_SPACEV_BASE_1B"),
                require_env_string("INSITUANN_SPACEV_QUERY"),
                require_env_string("INSITUANN_SPACEV_ROOT")
            };
    }
    throw std::runtime_error("Unknown dataset family");
}

inline DatasetDefaults dataset_defaults(const std::string& dataset_name) {
    return dataset_defaults(parse_dataset_family(dataset_name));
}

inline DatasetSpec make_default_dataset_spec(DatasetFamily family, const std::string& size_label) {
    const DatasetDefaults defaults = dataset_defaults(family);
    return make_dataset_spec(family, size_label, defaults.dim, defaults.metric);
}

inline std::string groundtruth_index_path(
    const DatasetDefaults& defaults,
    const std::string& size_label) {
    const char* ext = (defaults.groundtruth_format == GroundTruthFileFormat::IvecsFvecs)
        ? ".ivecs"
        : ".ibin";
    return defaults.groundtruth_dir + "/idx_" + parse_dataset_size_label(size_label) + ext;
}

inline std::string groundtruth_distance_path(
    const DatasetDefaults& defaults,
    const std::string& size_label) {
    const char* ext = (defaults.groundtruth_format == GroundTruthFileFormat::IvecsFvecs)
        ? ".fvecs"
        : ".fbin";
    return defaults.groundtruth_dir + "/dis_" + parse_dataset_size_label(size_label) + ext;
}

} // namespace dataset
} // namespace insituann

#endif // INSITUANN_CUDA_DATASET_COMMON_DATASET_DEFAULTS_H
