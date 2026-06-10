#pragma once

#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

namespace insituann {

struct BenchmarkSampleTiming {
    int sample_id = 0;
    int start_item = 0;
    int n_items = 0;
    double time_ms = 0.0;
};

struct BenchmarkStageTiming {
    std::string name;
    double time_ms = 0.0;
};

// Generic in-memory benchmark record. Domain-specific code decides which
// stages, metrics, and tags matter for a given experiment.
class BenchmarkRecord {
public:
    void startTotal() {
        stopped_ = false;
        total_running_ = true;
        total_start_ = Clock::now();
    }

    double stopTotal() {
        if (stopped_) return total_time_ms_;
        stopped_ = true;
        if (!total_running_) return total_time_ms_;
        const auto end = Clock::now();
        total_time_ms_ = std::chrono::duration<double, std::milli>(end - total_start_).count();
        total_running_ = false;
        return total_time_ms_;
    }

    void startSample(int sample_id, int start_item, int n_items) {
        current_sample_id_ = sample_id;
        current_sample_start_ = start_item;
        current_sample_items_ = n_items;
        sample_start_ = Clock::now();
        sample_running_ = true;
    }

    double stopSample() {
        if (!sample_running_) return 0.0;
        const auto end = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - sample_start_).count();
        sample_timings_.push_back({
            current_sample_id_,
            current_sample_start_,
            current_sample_items_,
            ms
        });
        sample_running_ = false;
        return ms;
    }

    void addStageTime(const std::string& name, double time_ms) {
        stage_timings_.push_back({name, time_ms});
    }

    void addMetric(const std::string& key, double value) {
        numeric_fields_[key] = value;
    }

    void addField(const std::string& key, const std::string& value) {
        string_fields_[key] = value;
    }

    double totalTimeMs() const {
        return total_time_ms_;
    }

    double avgSampleTimeMs(int fallback_n_items, int fallback_sample_size) const {
        if (!sample_timings_.empty()) {
            double total = 0.0;
            for (const auto& sample : sample_timings_) {
                total += sample.time_ms;
            }
            return total / sample_timings_.size();
        }
        if (fallback_n_items <= 0) return 0.0;
        int sample_size = fallback_sample_size;
        if (sample_size <= 0 || sample_size > fallback_n_items) sample_size = fallback_n_items;
        const int n_samples = (fallback_n_items + sample_size - 1) / sample_size;
        return n_samples > 0 ? total_time_ms_ / n_samples : 0.0;
    }

    double avgStageTimeMs(const std::string& name) const {
        double total = 0.0;
        int count = 0;
        for (const auto& stage : stage_timings_) {
            if (stage.name == name) {
                total += stage.time_ms;
                ++count;
            }
        }
        return count > 0 ? total / count : 0.0;
    }

    const std::vector<BenchmarkSampleTiming>& sampleTimings() const {
        return sample_timings_;
    }

    const std::vector<BenchmarkStageTiming>& stageTimings() const {
        return stage_timings_;
    }

    const std::unordered_map<std::string, double>& numericFields() const {
        return numeric_fields_;
    }

    const std::unordered_map<std::string, std::string>& stringFields() const {
        return string_fields_;
    }

private:
    using Clock = std::chrono::high_resolution_clock;

    bool stopped_ = true;
    bool total_running_ = false;
    bool sample_running_ = false;
    int current_sample_id_ = 0;
    int current_sample_start_ = 0;
    int current_sample_items_ = 0;
    double total_time_ms_ = 0.0;
    Clock::time_point total_start_;
    Clock::time_point sample_start_;
    std::vector<BenchmarkSampleTiming> sample_timings_;
    std::vector<BenchmarkStageTiming> stage_timings_;
    std::unordered_map<std::string, double> numeric_fields_;
    std::unordered_map<std::string, std::string> string_fields_;
};

} // namespace insituann
