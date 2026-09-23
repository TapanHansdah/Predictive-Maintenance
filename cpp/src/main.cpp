#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using json = nlohmann::json;

struct Arguments {
    std::filesystem::path model;
    std::filesystem::path metadata;
    std::filesystem::path data;
    std::filesystem::path output = "cpp_predictions.csv";
    std::size_t benchmark_runs = 1000;
};

struct EngineWindow {
    int last_cycle = 0;
    std::deque<std::vector<float>> rows;
};

struct InferenceMetadata {
    std::size_t window_size = 0;
    std::vector<std::string> feature_columns;
    std::vector<double> scaler_mean;
    std::vector<double> scaler_scale;
};

void print_usage() {
    std::cout
        << "Usage: rul_infer --model MODEL.onnx --metadata METADATA.json "
           "--data test_FD001.txt [--output predictions.csv] "
           "[--benchmark-runs N]\n";
}

Arguments parse_arguments(int argc, char* argv[]) {
    Arguments arguments;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--help" || option == "-h") {
            print_usage();
            std::exit(0);
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("Missing value after " + option);
        }
        const std::string value = argv[++index];
        if (option == "--model") {
            arguments.model = value;
        } else if (option == "--metadata") {
            arguments.metadata = value;
        } else if (option == "--data") {
            arguments.data = value;
        } else if (option == "--output") {
            arguments.output = value;
        } else if (option == "--benchmark-runs") {
            arguments.benchmark_runs = std::stoull(value);
        } else {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }

    if (arguments.model.empty() || arguments.metadata.empty() ||
        arguments.data.empty()) {
        throw std::invalid_argument(
            "--model, --metadata, and --data are required"
        );
    }
    if (arguments.benchmark_runs > 10000000) {
        throw std::invalid_argument("--benchmark-runs must not exceed 10000000");
    }
    return arguments;
}

std::vector<std::string> cmapss_column_names() {
    std::vector<std::string> columns = {
        "unit_id", "cycle", "setting_1", "setting_2", "setting_3"
    };
    for (int sensor = 1; sensor <= 21; ++sensor) {
        columns.push_back("sensor_" + std::to_string(sensor));
    }
    return columns;
}

InferenceMetadata load_metadata(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open metadata file: " + path.string());
    }
    json document;
    input >> document;

    InferenceMetadata metadata;
    metadata.window_size = document.at("window_size").get<std::size_t>();
    metadata.feature_columns =
        document.at("feature_columns").get<std::vector<std::string>>();
    metadata.scaler_mean =
        document.at("scaler_mean").get<std::vector<double>>();
    metadata.scaler_scale =
        document.at("scaler_scale").get<std::vector<double>>();

    if (metadata.window_size == 0 || metadata.feature_columns.empty()) {
        throw std::runtime_error("Metadata has an empty window or feature list");
    }
    const auto feature_count = metadata.feature_columns.size();
    if (metadata.scaler_mean.size() != feature_count ||
        metadata.scaler_scale.size() != feature_count) {
        throw std::runtime_error(
            "Feature count does not match scaler metadata dimensions"
        );
    }
    for (std::size_t index = 0; index < feature_count; ++index) {
        if (!std::isfinite(metadata.scaler_mean[index]) ||
            !std::isfinite(metadata.scaler_scale[index]) ||
            metadata.scaler_scale[index] <= 0.0) {
            throw std::runtime_error(
                "Scaler means must be finite and scales finite and positive"
            );
        }
    }
    return metadata;
}

std::unordered_map<std::string, std::size_t> feature_indices(
    const std::vector<std::string>& feature_names
) {
    const auto columns = cmapss_column_names();
    std::unordered_map<std::string, std::size_t> column_indices;
    for (std::size_t index = 0; index < columns.size(); ++index) {
        column_indices.emplace(columns[index], index);
    }

    std::unordered_map<std::string, std::size_t> selected;
    for (const auto& feature : feature_names) {
        const auto found = column_indices.find(feature);
        if (found == column_indices.end() || feature == "unit_id" ||
            feature == "cycle") {
            throw std::runtime_error("Unknown feature in metadata: " + feature);
        }
        if (!selected.emplace(feature, found->second).second) {
            throw std::runtime_error("Duplicate feature in metadata: " + feature);
        }
    }
    return selected;
}

std::map<int, EngineWindow> load_engine_windows(
    const std::filesystem::path& path,
    const InferenceMetadata& metadata
) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open C-MAPSS input file: " + path.string());
    }
    const auto indices = feature_indices(metadata.feature_columns);
    std::map<int, EngineWindow> engines;
    std::string line;
    std::size_t line_number = 0;
    int last_engine_id = 0;

    while (std::getline(input, line)) {
        ++line_number;
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        std::istringstream row_stream(line);
        std::array<double, 26> row{};
        for (double& value : row) {
            if (!(row_stream >> value) || !std::isfinite(value)) {
                throw std::runtime_error(
                    "Malformed or non-finite value on data line " +
                    std::to_string(line_number)
                );
            }
        }
        std::string extra;
        if (row_stream >> extra) {
            throw std::runtime_error(
                "Expected 26 values on data line " + std::to_string(line_number)
            );
        }
        if (row[0] < 1 || std::floor(row[0]) != row[0] || row[1] < 1 ||
            std::floor(row[1]) != row[1]) {
            throw std::runtime_error(
                "Engine IDs and cycles must be positive integers on data line " +
                std::to_string(line_number)
            );
        }

        const int engine_id = static_cast<int>(row[0]);
        const int cycle = static_cast<int>(row[1]);
        if (engine_id < last_engine_id) {
            throw std::runtime_error(
                "Input engines must be ordered by ascending engine ID"
            );
        }
        auto& engine = engines[engine_id];
        if (cycle <= engine.last_cycle) {
            throw std::runtime_error(
                "Cycles must increase within each engine in the input file"
            );
        }
        engine.last_cycle = cycle;
        last_engine_id = engine_id;

        std::vector<float> scaled(metadata.feature_columns.size());
        for (std::size_t feature = 0; feature < scaled.size(); ++feature) {
            const auto raw_index = indices.at(metadata.feature_columns[feature]);
            scaled[feature] = static_cast<float>(
                (row[raw_index] - metadata.scaler_mean[feature]) /
                metadata.scaler_scale[feature]
            );
        }
        engine.rows.push_back(std::move(scaled));
        if (engine.rows.size() > metadata.window_size) {
            engine.rows.pop_front();
        }
    }

    if (engines.empty()) {
        throw std::runtime_error("C-MAPSS input contains no data rows");
    }
    for (auto& [engine_id, engine] : engines) {
        if (engine.rows.empty()) {
            throw std::runtime_error(
                "No sensor rows available for engine " + std::to_string(engine_id)
            );
        }
        while (engine.rows.size() < metadata.window_size) {
            engine.rows.push_front(engine.rows.front());
        }
    }
    return engines;
}

float run_inference(
    Ort::Session& session,
    Ort::MemoryInfo& memory_info,
    const char* input_name,
    const char* output_name,
    const std::vector<float>& input_data,
    std::size_t window_size,
    std::size_t feature_count
) {
    const std::array<int64_t, 3> shape = {
        1,
        static_cast<int64_t>(window_size),
        static_cast<int64_t>(feature_count)
    };
    auto input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(input_data.data()),
        input_data.size(),
        shape.data(),
        shape.size()
    );
    const char* input_names[] = {input_name};
    const char* output_names[] = {output_name};
    Ort::RunOptions run_options;
    auto outputs = session.Run(
        run_options, input_names, &input_tensor, 1, output_names, 1
    );
    if (outputs.size() != 1 || !outputs[0].IsTensor()) {
        throw std::runtime_error("ONNX model returned an invalid output");
    }
    const auto output_info = outputs[0].GetTensorTypeAndShapeInfo();
    if (output_info.GetElementCount() != 1 ||
        output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("Expected one float RUL prediction from ONNX");
    }
    const float prediction = outputs[0].GetTensorData<float>()[0];
    if (!std::isfinite(prediction) || prediction < 0.0F) {
        throw std::runtime_error("Model returned an invalid RUL prediction");
    }
    return prediction;
}

std::vector<float> flatten_window(const EngineWindow& engine) {
    std::vector<float> flattened;
    if (engine.rows.empty()) {
        throw std::runtime_error("Cannot infer from an empty sensor window");
    }
    const auto feature_count = engine.rows.front().size();
    flattened.reserve(engine.rows.size() * feature_count);
    for (const auto& row : engine.rows) {
        flattened.insert(flattened.end(), row.begin(), row.end());
    }
    return flattened;
}

void write_predictions(
    const std::filesystem::path& output_path,
    const std::map<int, float>& predictions
) {
    if (!output_path.parent_path().empty()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    std::ofstream output(output_path);
    if (!output) {
        throw std::runtime_error("Cannot write predictions file: " + output_path.string());
    }
    output << "engine_id,predicted_rul\n" << std::setprecision(9);
    for (const auto& [engine_id, prediction] : predictions) {
        output << engine_id << ',' << prediction << '\n';
    }
}

void benchmark(
    Ort::Session& session,
    Ort::MemoryInfo& memory_info,
    const char* input_name,
    const char* output_name,
    const std::vector<float>& input_data,
    std::size_t window_size,
    std::size_t feature_count,
    std::size_t run_count
) {
    if (run_count == 0) {
        return;
    }
    const auto warmup_count = std::min<std::size_t>(50, run_count);
    for (std::size_t run = 0; run < warmup_count; ++run) {
        run_inference(
            session, memory_info, input_name, output_name, input_data,
            window_size, feature_count
        );
    }

    std::vector<double> durations;
    durations.reserve(run_count);
    for (std::size_t run = 0; run < run_count; ++run) {
        const auto start = std::chrono::steady_clock::now();
        run_inference(
            session, memory_info, input_name, output_name, input_data,
            window_size, feature_count
        );
        const auto stop = std::chrono::steady_clock::now();
        durations.push_back(
            std::chrono::duration<double, std::micro>(stop - start).count()
        );
    }
    std::sort(durations.begin(), durations.end());
    const double mean =
        std::accumulate(durations.begin(), durations.end(), 0.0) /
        static_cast<double>(durations.size());
    const auto percentile_index = static_cast<std::size_t>(
        std::ceil(0.95 * static_cast<double>(durations.size())) - 1
    );
    std::cout << std::fixed << std::setprecision(2)
              << "CPU inference latency (batch=1, " << run_count
              << " runs): mean=" << mean << " us, median="
              << durations[durations.size() / 2] << " us, p95="
              << durations[percentile_index] << " us\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const auto arguments = parse_arguments(argc, argv);
        const auto metadata = load_metadata(arguments.metadata);
        auto engines = load_engine_windows(arguments.data, metadata);

        Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "cmapss-rul");
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL
        );
        session_options.SetIntraOpNumThreads(1);
        Ort::Session session(
            environment, arguments.model.c_str(), session_options
        );
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
            throw std::runtime_error(
                "Expected an ONNX model with exactly one input and one output"
            );
        }
        const auto input_shape =
            session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape.size() != 3 || input_shape[0] != 1 ||
            input_shape[1] != static_cast<int64_t>(metadata.window_size) ||
            input_shape[2] !=
                static_cast<int64_t>(metadata.feature_columns.size())) {
            throw std::runtime_error(
                "ONNX input shape does not match the preprocessing metadata"
            );
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session.GetInputNameAllocated(0, allocator);
        auto output_name = session.GetOutputNameAllocated(0, allocator);
        Ort::MemoryInfo memory_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::map<int, float> predictions;
        std::vector<float> first_window;
        for (const auto& [engine_id, engine] : engines) {
            auto input_data = flatten_window(engine);
            const float prediction = run_inference(
                session,
                memory_info,
                input_name.get(),
                output_name.get(),
                input_data,
                metadata.window_size,
                metadata.feature_columns.size()
            );
            predictions.emplace(engine_id, prediction);
            if (first_window.empty()) {
                first_window = std::move(input_data);
            }
        }
        write_predictions(arguments.output, predictions);
        std::cout << "Predicted RUL for " << predictions.size()
                  << " engines. Wrote " << arguments.output.string() << '\n';

        benchmark(
            session,
            memory_info,
            input_name.get(),
            output_name.get(),
            first_window,
            metadata.window_size,
            metadata.feature_columns.size(),
            arguments.benchmark_runs
        );
    } catch (const std::exception& error) {
        std::cerr << "rul_infer: " << error.what() << '\n';
        print_usage();
        return 2;
    }
    return 0;
}
