#ifndef INSITUANN_DATASET_ASSIGNMENT_MATERIALIZER_CUH
#define INSITUANN_DATASET_ASSIGNMENT_MATERIALIZER_CUH

#include "common/binary_format.h"
#include "cpu/utils/cpu_affinity.h"
#include "cpu/utils/numa_cluster_owner.h"
#include "search/kernels/fine/cpu_fine/cpu_fine_layout.h"
#include "dataset/ownership_helper.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <malloc.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace insituann {
namespace dataset {

template <typename T>
struct ReorderedMaterializeResult {
    T* data = nullptr;
    insituann::ownership::BufferOwner owner = insituann::ownership::BufferOwner::None;
};

using ReorderedFp32MaterializeResult = ReorderedMaterializeResult<float>;
using ReorderedU8MaterializeResult = ReorderedMaterializeResult<uint8_t>;

struct ReorderedAosoaMaterializeResult {
    float* data = nullptr;
    long long* offsets = nullptr;
    int tile = 0;
    insituann::ownership::BufferOwner data_owner = insituann::ownership::BufferOwner::None;
    insituann::ownership::BufferOwner offsets_owner = insituann::ownership::BufferOwner::None;
};

namespace detail {

enum class MaterializeFileKind {
    Fbin,
    HeaderU8,
    Bvecs,
};

struct MaterializeFileLayout {
    MaterializeFileKind kind = MaterializeFileKind::Fbin;
    size_t n = 0;
    int dim = 0;
    size_t row_stride = 0;
    size_t payload_offset = 0;
};

inline MaterializeFileLayout resolve_materialize_layout(const std::string& path) {
    MaterializeFileLayout out;
    if (BinaryFormat::is_header_u8bin(path)) {
        const DatasetInfo info = BinaryFormat::read_header_ibin(path);
        out.kind = MaterializeFileKind::HeaderU8;
        out.n = info.n;
        out.dim = info.dim;
        out.row_stride = (size_t)info.dim;
        out.payload_offset = 8;
        return out;
    }

    const DatasetFormat fmt = BinaryFormat::detect_format(path);
    if (fmt == DatasetFormat::FBIN) {
        const DatasetInfo info = BinaryFormat::read_header_fbin(path);
        out.kind = MaterializeFileKind::Fbin;
        out.n = info.n;
        out.dim = info.dim;
        out.row_stride = (size_t)info.dim * sizeof(float);
        out.payload_offset = 8;
        return out;
    }
    if (fmt == DatasetFormat::BVECS) {
        const DatasetInfo info = BinaryFormat::get_file_info(path);
        out.kind = MaterializeFileKind::Bvecs;
        out.n = info.n;
        out.dim = info.dim;
        out.row_stride = 4 + (size_t)info.dim;
        out.payload_offset = 4;
        return out;
    }
    throw std::runtime_error("unsupported materialize source format: " + path);
}

inline void pread_exact(int fd, void* dst, size_t bytes, off_t offset) {
    char* p = static_cast<char*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t got = ::pread(fd, p + done, bytes - done, offset + (off_t)done);
        if (got < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (got == 0) throw std::runtime_error("short pread while materializing reordered data");
        done += (size_t)got;
    }
}

inline off_t vector_file_offset(const MaterializeFileLayout& layout, idx_t src_id) {
    if (src_id < 0 || (size_t)src_id >= layout.n) {
        throw std::runtime_error("reordered index out of file bounds");
    }
    return (off_t)(layout.payload_offset + (size_t)src_id * layout.row_stride);
}

inline void read_one_vector_as_float(
    int fd,
    const MaterializeFileLayout& layout,
    idx_t src_id,
    float* dst,
    std::vector<uint8_t>& scratch) {
    const off_t offset = vector_file_offset(layout, src_id);
    if (layout.kind == MaterializeFileKind::Fbin) {
        pread_exact(fd, dst, (size_t)layout.dim * sizeof(float), offset);
        return;
    }
    if (scratch.size() < (size_t)layout.dim) scratch.resize((size_t)layout.dim);
    pread_exact(fd, scratch.data(), (size_t)layout.dim, offset);
    for (int d = 0; d < layout.dim; ++d) {
        dst[(size_t)d] = static_cast<float>(scratch[(size_t)d]);
    }
}

inline void read_one_vector_as_u8(
    int fd,
    const MaterializeFileLayout& layout,
    idx_t src_id,
    uint8_t* dst,
    std::vector<float>& scratch) {
    const off_t offset = vector_file_offset(layout, src_id);
    if (layout.kind == MaterializeFileKind::HeaderU8 || layout.kind == MaterializeFileKind::Bvecs) {
        pread_exact(fd, dst, (size_t)layout.dim, offset);
        return;
    }
    if (scratch.size() < (size_t)layout.dim) scratch.resize((size_t)layout.dim);
    pread_exact(fd, scratch.data(), (size_t)layout.dim * sizeof(float), offset);
    for (int d = 0; d < layout.dim; ++d) {
        float v = scratch[(size_t)d];
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        dst[(size_t)d] = static_cast<uint8_t>(v + 0.5f);
    }
}

template <typename T, typename Scratch, typename Reader>
inline ReorderedMaterializeResult<T> materialize_reordered_from_file_impl(
    const std::string& raw_base_path,
    const idx_t* reordered_indices,
    const idx_t* cluster_offsets,
    const int* cluster_counts,
    int n_total_vectors,
    int vector_dim,
    int n_clusters,
    bool numa_first_touch,
    const char* storage_name,
    Reader reader)
{
    if (raw_base_path.empty()) {
        throw std::runtime_error(std::string(storage_name) + " materialization requires raw_base_path");
    }
    if (!reordered_indices || !cluster_offsets || !cluster_counts) {
        throw std::runtime_error(std::string(storage_name) + " materialization requires assignment metadata");
    }
    if (n_total_vectors <= 0 || vector_dim <= 0 || n_clusters <= 0) {
        throw std::runtime_error(std::string("invalid ") + storage_name + " materialization shape");
    }

    const MaterializeFileLayout layout = resolve_materialize_layout(raw_base_path);
    if (layout.dim != vector_dim) {
        throw std::runtime_error(std::string(storage_name) + " materialization dim mismatch");
    }
    if ((size_t)n_total_vectors > layout.n) {
        throw std::runtime_error(std::string(storage_name) + " materialization vector count exceeds source file");
    }

    const size_t bytes = (size_t)n_total_vectors * (size_t)vector_dim * sizeof(T);
    insituann::ownership::BufferHandle out_handle(
        memalign(64, bytes), bytes, insituann::ownership::BufferOwner::StdMalloc);
    if (!out_handle.data) throw std::bad_alloc();
    T* out = out_handle.as<T>();

    const int total_threads = std::max(1, std::min(insituann::default_worker_thread_count(), n_clusters));
    const int hw_nodes = std::max(1, insituann::get_numa_node_count());
    const int numa_nodes = numa_first_touch ? std::max(1, std::min(hw_nodes, total_threads)) : 1;
    const std::vector<int> owners =
        insituann::numa::build_cluster_owner_by_counts(cluster_counts, n_clusters, numa_nodes);
    std::vector<std::vector<int>> clusters_by_node((size_t)numa_nodes);
    for (int c = 0; c < n_clusters; ++c) {
        const int node = std::max(0, std::min(owners[(size_t)c], numa_nodes - 1));
        clusters_by_node[(size_t)node].push_back(c);
    }

    std::atomic<bool> failed{false};
    std::string error_message;
    std::mutex error_mutex;
    std::vector<std::thread> node_workers;
    node_workers.reserve((size_t)numa_nodes);
    int remaining_threads = total_threads;
    for (int node = 0; node < numa_nodes; ++node) {
        const int nodes_left = numa_nodes - node;
        const int node_threads = std::max(1, remaining_threads / std::max(1, nodes_left));
        remaining_threads -= node_threads;
        node_workers.emplace_back([&, node, node_threads]() {
            const auto& clusters = clusters_by_node[(size_t)node];
            if (clusters.empty()) return;
            std::atomic<int> next_cluster{0};
            std::vector<std::thread> workers;
            workers.reserve((size_t)node_threads);
            for (int t = 0; t < node_threads; ++t) {
                workers.emplace_back([&, t]() {
                    if (numa_first_touch) insituann::pin_thread_to_numa_core(node, t);
                    const int fd = ::open(raw_base_path.c_str(), O_RDONLY);
                    if (fd < 0) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        failed.store(true, std::memory_order_relaxed);
                        error_message = "open failed during materialization: " + raw_base_path;
                        return;
                    }
                    Scratch scratch;
                    try {
                        while (!failed.load(std::memory_order_relaxed)) {
                            const int pos = next_cluster.fetch_add(1, std::memory_order_relaxed);
                            if (pos >= (int)clusters.size()) break;
                            const int c = clusters[(size_t)pos];
                            const idx_t begin = cluster_offsets[c];
                            const idx_t end = begin + (idx_t)std::max(0, cluster_counts[c]);
                            for (idx_t row = begin; row < end; ++row) {
                                const idx_t src_id = reordered_indices[row];
                                T* dst = out + (size_t)row * (size_t)vector_dim;
                                reader(fd, layout, src_id, dst, scratch);
                            }
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        failed.store(true, std::memory_order_relaxed);
                        error_message = e.what();
                    }
                    ::close(fd);
                });
            }
            for (auto& worker : workers) worker.join();
        });
    }
    for (auto& worker : node_workers) worker.join();
    if (failed.load(std::memory_order_relaxed)) {
        throw std::runtime_error(error_message.empty() ? "reordered materialization failed" : error_message);
    }

    ReorderedMaterializeResult<T> result;
    result.owner = out_handle.owner;
    result.data = static_cast<T*>(out_handle.detach());
    return result;
}

} // namespace detail

inline ReorderedFp32MaterializeResult materialize_reordered_fp32_from_file(
    const std::string& raw_base_path,
    const idx_t* reordered_indices,
    const idx_t* cluster_offsets,
    const int* cluster_counts,
    int n_total_vectors,
    int vector_dim,
    int n_clusters,
    bool numa_first_touch)
{
    return detail::materialize_reordered_from_file_impl<float, std::vector<uint8_t>>(
        raw_base_path,
        reordered_indices,
        cluster_offsets,
        cluster_counts,
        n_total_vectors,
        vector_dim,
        n_clusters,
        numa_first_touch,
        "fp32",
        detail::read_one_vector_as_float);
}

inline ReorderedU8MaterializeResult materialize_reordered_u8_from_file(
    const std::string& raw_base_path,
    const idx_t* reordered_indices,
    const idx_t* cluster_offsets,
    const int* cluster_counts,
    int n_total_vectors,
    int vector_dim,
    int n_clusters,
    bool numa_first_touch)
{
    return detail::materialize_reordered_from_file_impl<uint8_t, std::vector<float>>(
        raw_base_path,
        reordered_indices,
        cluster_offsets,
        cluster_counts,
        n_total_vectors,
        vector_dim,
        n_clusters,
        numa_first_touch,
        "u8",
        detail::read_one_vector_as_u8);
}

inline ReorderedAosoaMaterializeResult materialize_reordered_aosoa_from_file(
    const std::string& raw_base_path,
    const idx_t* reordered_indices,
    const idx_t* cluster_offsets,
    const int* cluster_counts,
    int n_total_vectors,
    int vector_dim,
    int n_clusters,
    int tile,
    bool numa_first_touch)
{
    if (raw_base_path.empty()) throw std::runtime_error("aosoa materialization requires raw_base_path");
    if (!reordered_indices || !cluster_offsets || !cluster_counts) {
        throw std::runtime_error("aosoa materialization requires assignment metadata");
    }
    if (n_total_vectors <= 0 || vector_dim <= 0 || n_clusters <= 0 || tile <= 0) {
        throw std::runtime_error("invalid aosoa materialization shape");
    }
    const detail::MaterializeFileLayout layout = detail::resolve_materialize_layout(raw_base_path);
    if (layout.dim != vector_dim) throw std::runtime_error("aosoa materialization dim mismatch");
    if ((size_t)n_total_vectors > layout.n) {
        throw std::runtime_error("aosoa materialization vector count exceeds source file");
    }

    using Owner = insituann::ownership::BufferOwner;
    using Handle = insituann::ownership::BufferHandle;
    Handle offsets_buf(memalign(64, (size_t)(n_clusters + 1) * sizeof(long long)),
                       (size_t)(n_clusters + 1) * sizeof(long long), Owner::StdMalloc);
    if (!offsets_buf.data) throw std::bad_alloc();
    const long long total = insituann::cpu_fine::plan_aosoa_layout(
        cluster_counts, n_clusters, vector_dim, tile, static_cast<long long*>(offsets_buf.data));
    Handle data_buf(memalign(64, (size_t)total * sizeof(float)),
                    (size_t)total * sizeof(float), Owner::StdMalloc);
    if (!data_buf.data) throw std::bad_alloc();
    float* out = static_cast<float*>(data_buf.data);
    std::memset(out, 0, (size_t)total * sizeof(float));
    const long long* aosoa_offsets = static_cast<const long long*>(offsets_buf.data);

    const int total_threads = std::max(1, std::min(insituann::default_worker_thread_count(), n_clusters));
    const int hw_nodes = std::max(1, insituann::get_numa_node_count());
    const int numa_nodes = numa_first_touch ? std::max(1, std::min(hw_nodes, total_threads)) : 1;
    const std::vector<int> owners = insituann::numa::build_cluster_owner_by_counts(
        cluster_counts, n_clusters, numa_nodes);
    std::vector<std::vector<int>> clusters_by_node((size_t)numa_nodes);
    for (int c = 0; c < n_clusters; ++c) {
        const int node = std::max(0, std::min(owners[(size_t)c], numa_nodes - 1));
        clusters_by_node[(size_t)node].push_back(c);
    }

    std::atomic<bool> failed{false};
    std::string error_message;
    std::mutex error_mutex;
    std::vector<std::thread> node_workers;
    int remaining_threads = total_threads;
    for (int node = 0; node < numa_nodes; ++node) {
        const int nodes_left = numa_nodes - node;
        const int node_threads = std::max(1, remaining_threads / std::max(1, nodes_left));
        remaining_threads -= node_threads;
        node_workers.emplace_back([&, node, node_threads]() {
            const auto& clusters = clusters_by_node[(size_t)node];
            if (clusters.empty()) return;
            std::atomic<int> next_cluster{0};
            std::vector<std::thread> workers;
            for (int t = 0; t < node_threads; ++t) {
                workers.emplace_back([&, t]() {
                    if (numa_first_touch) insituann::pin_thread_to_numa_core(node, t);
                    const int fd = ::open(raw_base_path.c_str(), O_RDONLY);
                    if (fd < 0) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        failed.store(true, std::memory_order_relaxed);
                        error_message = "open failed during aosoa materialization: " + raw_base_path;
                        return;
                    }
                    std::vector<uint8_t> scratch;
                    std::vector<float> vec((size_t)vector_dim);
                    try {
                        while (!failed.load(std::memory_order_relaxed)) {
                            const int pos = next_cluster.fetch_add(1, std::memory_order_relaxed);
                            if (pos >= (int)clusters.size()) break;
                            const int c = clusters[(size_t)pos];
                            const int count = std::max(0, cluster_counts[c]);
                            const idx_t row_base = cluster_offsets[c];
                            float* dst_cluster = out + aosoa_offsets[c];
                            const int groups = (count + tile - 1) / tile;
                            for (int g = 0; g < groups; ++g) {
                                const int local_begin = g * tile;
                                const int local_end = std::min(local_begin + tile, count);
                                float* dst_group = dst_cluster + (long long)g * vector_dim * tile;
                                for (int lane_idx = local_begin; lane_idx < local_end; ++lane_idx) {
                                    const int lane = lane_idx - local_begin;
                                    const idx_t src_id = reordered_indices[row_base + lane_idx];
                                    detail::read_one_vector_as_float(fd, layout, src_id, vec.data(), scratch);
                                    for (int d = 0; d < vector_dim; ++d) {
                                        dst_group[(long long)d * tile + lane] = vec[(size_t)d];
                                    }
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        failed.store(true, std::memory_order_relaxed);
                        error_message = e.what();
                    }
                    ::close(fd);
                });
            }
            for (auto& worker : workers) worker.join();
        });
    }
    for (auto& worker : node_workers) worker.join();
    if (failed.load(std::memory_order_relaxed)) {
        throw std::runtime_error(error_message.empty() ? "aosoa materialization failed" : error_message);
    }

    ReorderedAosoaMaterializeResult result;
    result.data_owner = data_buf.owner;
    result.offsets_owner = offsets_buf.owner;
    result.data = static_cast<float*>(data_buf.detach());
    result.offsets = static_cast<long long*>(offsets_buf.detach());
    result.tile = tile;
    return result;
}

inline ReorderedFp32MaterializeResult materialize_reordered_from_file_numa(
    const std::string& raw_base_path,
    const idx_t* reordered_indices,
    const idx_t* cluster_offsets,
    const int* cluster_counts,
    int n_total_vectors,
    int vector_dim,
    int n_clusters)
{
    return materialize_reordered_fp32_from_file(
        raw_base_path,
        reordered_indices,
        cluster_offsets,
        cluster_counts,
        n_total_vectors,
        vector_dim,
        n_clusters,
        true);
}

} // namespace dataset
} // namespace insituann

#endif // INSITUANN_DATASET_ASSIGNMENT_MATERIALIZER_CUH
