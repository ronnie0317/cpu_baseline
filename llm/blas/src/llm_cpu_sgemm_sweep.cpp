#ifdef USE_MKL
#include <mkl_cblas.h>
#include <mkl_service.h>
#else
#include <cblas.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kDefaultPeakTflops = 2.56;

struct WorkloadOp {
  std::string model;
  std::string op;
  int64_t m = 0;
  int64_t k = 0;
  int64_t n = 0;
  int count = 0;
};

std::string trim(const std::string& input) {
  size_t first = 0;
  while (first < input.size() && std::isspace(static_cast<unsigned char>(input[first]))) ++first;
  size_t last = input.size();
  while (last > first && std::isspace(static_cast<unsigned char>(input[last - 1]))) --last;
  return input.substr(first, last - first);
}

std::vector<std::string> splitComma(const std::string& value) {
  std::vector<std::string> parts;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) parts.push_back(trim(token));
  return parts;
}

int64_t parseI64(const std::string& value, const std::string& name) {
  char* end = nullptr;
  const long long parsed = std::strtoll(value.c_str(), &end, 10);
  if (end == value.c_str() || *end != '\0' || parsed <= 0) {
    throw std::invalid_argument("invalid " + name + ": " + value);
  }
  return static_cast<int64_t>(parsed);
}

int parseInt(const std::string& value, const std::string& name) {
  const int64_t parsed = parseI64(value, name);
  if (parsed > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(name + " is too large: " + value);
  }
  return static_cast<int>(parsed);
}

double parseDouble(const std::string& value, const std::string& name) {
  char* end = nullptr;
  const double parsed = std::strtod(value.c_str(), &end);
  if (end == value.c_str() || *end != '\0' || !(parsed > 0.0)) {
    throw std::invalid_argument("invalid " + name + ": " + value);
  }
  return parsed;
}

std::vector<std::string> parseStringList(const std::string& value) {
  std::vector<std::string> result;
  for (const std::string& item : splitComma(value)) {
    if (!item.empty()) result.push_back(item);
  }
  return result;
}

bool contains(const std::vector<std::string>& values, const std::string& value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

std::string formatDouble(double value, int precision = 10) {
  if (std::isnan(value) || std::isinf(value)) return "";
  std::ostringstream out;
  out << std::setprecision(precision) << value;
  return out.str();
}

std::string csvEscape(const std::string& value) {
  if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
  std::string escaped = "\"";
  for (char c : value) {
    if (c == '"') {
      escaped += "\"\"";
    } else {
      escaped += c;
    }
  }
  escaped += "\"";
  return escaped;
}

void writeCsvRow(std::ostream& out, const std::vector<std::string>& values) {
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out << ',';
    out << csvEscape(values[i]);
  }
  out << '\n';
}

std::string readFirstLine(const std::string& path) {
  std::ifstream f(path);
  std::string line;
  if (f && std::getline(f, line)) return trim(line);
  return "";
}

std::string cpuName() {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("model name", 0) == 0) {
      const size_t colon = line.find(':');
      if (colon != std::string::npos) return trim(line.substr(colon + 1));
    }
  }
  return "";
}

std::string cpuQuotaCores() {
  const std::string line = readFirstLine("/sys/fs/cgroup/cpu.max");
  if (line.empty()) return "";
  std::stringstream stream(line);
  std::string quota;
  std::string period;
  stream >> quota >> period;
  if (quota == "max" || quota.empty() || period.empty()) return "max";
  const double q = std::strtod(quota.c_str(), nullptr);
  const double p = std::strtod(period.c_str(), nullptr);
  if (p <= 0.0) return "";
  return formatDouble(q / p, 6);
}

std::string procStatusValue(const std::string& key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  const std::string prefix = key + ":";
  while (std::getline(f, line)) {
    if (line.rfind(prefix, 0) == 0) return trim(line.substr(prefix.size()));
  }
  return "";
}

int numaNodeCount() {
  int count = 0;
  const std::filesystem::path root("/sys/devices/system/node");
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
    if (!entry.is_directory()) continue;
    const std::string name = entry.path().filename().string();
    if (name.rfind("node", 0) == 0) ++count;
  }
  return count;
}

void setBlasThreads(int threads) {
#ifdef USE_MKL
  mkl_set_num_threads(threads);
#else
  openblas_set_num_threads(threads);
#endif
}

std::string blasVersion() {
#ifdef USE_MKL
  char buffer[256] = {};
  mkl_get_version_string(buffer, sizeof(buffer));
  return buffer;
#else
  return openblas_get_config();
#endif
}

size_t matrixBytes(int64_t rows, int64_t cols, const std::string& name) {
  const uint64_t r = static_cast<uint64_t>(rows);
  const uint64_t c = static_cast<uint64_t>(cols);
  const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (r == 0 || c == 0 || r > max_size / c || r * c > max_size / sizeof(float)) {
    throw std::invalid_argument("matrix byte count overflows size_t for " + name);
  }
  return static_cast<size_t>(r * c * sizeof(float));
}

std::vector<WorkloadOp> readWorkloads(const std::string& requested_path,
                                      const std::vector<std::string>& model_filters) {
  std::vector<std::string> candidates = {requested_path};
  if (requested_path == "llm/workloads.csv") {
    candidates.push_back("workloads.csv");
    candidates.push_back("../workloads.csv");
  }

  std::ifstream file;
  std::string opened_path;
  for (const std::string& path : candidates) {
    file.open(path);
    if (file) {
      opened_path = path;
      break;
    }
    file.clear();
  }
  if (!file) throw std::runtime_error("failed to open workload file: " + requested_path);

  std::vector<WorkloadOp> ops;
  std::string line;
  int line_number = 0;
  while (std::getline(file, line)) {
    ++line_number;
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    const std::vector<std::string> fields = splitComma(line);
    if (fields.size() != 6) {
      throw std::runtime_error(opened_path + ":" + std::to_string(line_number) + ": expected 6 CSV fields");
    }
    if (fields[0] == "model" && fields[1] == "op") continue;
    if (!model_filters.empty() && !contains(model_filters, fields[0])) continue;

    WorkloadOp op;
    op.model = fields[0];
    op.op = fields[1];
    op.m = parseI64(fields[2], "m");
    op.k = parseI64(fields[3], "k");
    op.n = parseI64(fields[4], "n");
    op.count = parseInt(fields[5], "count");
    ops.push_back(op);
  }
  if (ops.empty()) throw std::runtime_error("no workload ops matched the requested filters");
  return ops;
}

struct Options {
  std::string workload = "llm/workloads.csv";
  std::vector<std::string> models;
  int warmup = 1;
  int repeat = 3;
  int threads = 16;
  double peak_tflops = kDefaultPeakTflops;
  std::string backend = CPU_BLAS_BACKEND;
  std::string output;
  bool header = true;
};

void printUsage(const char* program) {
  std::cerr
      << "Usage: " << program << " [options]\n\n"
      << "Options:\n"
      << "  --workload FILE           CSV workload file.\n"
      << "  --models A,B              Optional comma-separated model filter.\n"
      << "  --warmup N                Warmup workload iterations per op (default: 1).\n"
      << "  --repeat N                Timed workload iterations per op (default: 3).\n"
      << "  --threads N               BLAS thread count (default: 16).\n"
      << "  --peak-tflops VALUE       CPU FP32 peak used for utilization (default: 2.56).\n"
      << "  --backend-name VALUE      Backend label written to CSV.\n"
      << "  --output FILE             Write CSV to file instead of stdout.\n"
      << "  --no-header               Omit CSV header.\n"
      << "  --help                    Show this help.\n";
}

Options parseArgs(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto requireValue = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(name + " requires a value");
      return argv[++i];
    };

    if (arg == "--workload") {
      options.workload = requireValue(arg);
    } else if (arg == "--models") {
      options.models = parseStringList(requireValue(arg));
    } else if (arg == "--warmup") {
      options.warmup = parseInt(requireValue(arg), arg);
    } else if (arg == "--repeat") {
      options.repeat = parseInt(requireValue(arg), arg);
    } else if (arg == "--threads") {
      options.threads = parseInt(requireValue(arg), arg);
    } else if (arg == "--peak-tflops") {
      options.peak_tflops = parseDouble(requireValue(arg), arg);
    } else if (arg == "--backend-name") {
      options.backend = requireValue(arg);
    } else if (arg == "--output") {
      options.output = requireValue(arg);
    } else if (arg == "--no-header") {
      options.header = false;
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown option: " + arg);
    }
  }
  return options;
}

std::vector<std::string> baseRow(const Options& options,
                                 const WorkloadOp& op,
                                 const std::string& library,
                                 const std::string& cpu,
                                 const std::string& quota,
                                 const std::string& cpuset,
                                 const std::string& affinity,
                                 int numa_nodes) {
  return {
      op.model, op.op, options.backend, "fp32", "true", "false",
      std::to_string(op.m), std::to_string(op.k), std::to_string(op.n),
      std::to_string(op.count), "0", std::to_string(options.warmup), std::to_string(options.repeat),
      "", "", "", "", formatDouble(options.peak_tflops), "", "", "",
      "", "", "", library, "", "", "ok", "", std::to_string(options.threads),
      cpu, quota, cpuset, affinity, std::to_string(numa_nodes)};
}

std::vector<std::string> errorRow(const Options& options,
                                  const WorkloadOp& op,
                                  const std::string& library,
                                  const std::string& cpu,
                                  const std::string& quota,
                                  const std::string& cpuset,
                                  const std::string& affinity,
                                  int numa_nodes,
                                  const std::string& status,
                                  const std::string& error) {
  auto row = baseRow(options, op, library, cpu, quota, cpuset, affinity, numa_nodes);
  row[27] = status;
  row[28] = error;
  return row;
}

std::vector<std::string> runOne(const Options& options,
                                const WorkloadOp& op,
                                const std::string& library,
                                const std::string& cpu,
                                const std::string& quota,
                                const std::string& cpuset,
                                const std::string& affinity,
                                int numa_nodes) {
  try {
    std::vector<float> a(matrixBytes(op.m, op.k, "A") / sizeof(float), 0.0f);
    std::vector<float> b(matrixBytes(op.k, op.n, "B") / sizeof(float), 0.0f);
    std::vector<float> c(matrixBytes(op.m, op.n, "C") / sizeof(float), 0.0f);
    if (!a.empty()) a[0] = 1.0f;
    if (!b.empty()) b[0] = 1.0f;

    auto launch = [&]() {
      cblas_sgemm(CblasRowMajor,
                  CblasNoTrans,
                  CblasNoTrans,
                  static_cast<int>(op.m),
                  static_cast<int>(op.n),
                  static_cast<int>(op.k),
                  1.0f,
                  a.data(),
                  static_cast<int>(op.k),
                  b.data(),
                  static_cast<int>(op.n),
                  0.0f,
                  c.data(),
                  static_cast<int>(op.n));
    };

    for (int i = 0; i < options.warmup; ++i) {
      for (int j = 0; j < op.count; ++j) launch();
    }

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < options.repeat; ++i) {
      for (int j = 0; j < op.count; ++j) launch();
    }
    const auto stop = std::chrono::steady_clock::now();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    const double count_latency_ms = elapsed_ms / static_cast<double>(options.repeat);
    const double single_latency_ms = count_latency_ms / static_cast<double>(op.count);
    const double single_flops =
        2.0 * static_cast<double>(op.m) * static_cast<double>(op.k) * static_cast<double>(op.n);
    const double count_flops = single_flops * static_cast<double>(op.count);
    const double single_tflops = single_flops / (single_latency_ms * 1.0e-3) / 1.0e12;
    const double weighted_tflops = count_flops / (count_latency_ms * 1.0e-3) / 1.0e12;
    const double utilization_pct = 100.0 * weighted_tflops / options.peak_tflops;

    auto row = baseRow(options, op, library, cpu, quota, cpuset, affinity, numa_nodes);
    row[13] = formatDouble(single_latency_ms);
    row[14] = formatDouble(count_latency_ms);
    row[15] = formatDouble(single_tflops);
    row[16] = formatDouble(weighted_tflops);
    row[18] = formatDouble(utilization_pct);
    return row;
  } catch (const std::bad_alloc& error) {
    return errorRow(options, op, library, cpu, quota, cpuset, affinity, numa_nodes, "oom", error.what());
  } catch (const std::exception& error) {
    return errorRow(options, op, library, cpu, quota, cpuset, affinity, numa_nodes, "error", error.what());
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parseArgs(argc, argv);
    setBlasThreads(options.threads);
    const std::vector<WorkloadOp> workloads = readWorkloads(options.workload, options.models);

    const std::string library = blasVersion();
    const std::string cpu = cpuName();
    const std::string quota = cpuQuotaCores();
    const std::string cpuset = readFirstLine("/sys/fs/cgroup/cpuset.cpus.effective");
    const std::string affinity = procStatusValue("Cpus_allowed_list");
    const int numa_nodes = numaNodeCount();

    std::ostream* output = &std::cout;
    std::ofstream file;
    if (!options.output.empty()) {
      file.open(options.output);
      if (!file) throw std::runtime_error("failed to open output file: " + options.output);
      output = &file;
    }

    if (options.header) {
      writeCsvRow(*output,
                  {"model", "op", "backend", "dtype", "strict_fp32", "tf32_enabled",
                   "m", "k", "n", "count", "beta", "warmup_iters", "repeat_iters",
                   "single_latency_ms", "count_latency_ms", "single_tflops",
                   "weighted_tflops", "peak_tflops", "hardware_utilization_pct",
                   "single_cycle_estimate", "count_cycle_estimate", "sm_clock_khz",
                   "gpu_name", "cuda_version", "library_version", "algo_id",
                   "workspace_mb", "status", "error", "thread_count", "cpu_name",
                   "cpu_quota_cores", "cpuset_cpus", "affinity_cpus", "numa_nodes"});
    }

    for (const WorkloadOp& op : workloads) {
      writeCsvRow(*output, runOne(options, op, library, cpu, quota, cpuset, affinity, numa_nodes));
      output->flush();
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
