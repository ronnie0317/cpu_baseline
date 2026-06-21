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
#include <cstring>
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

std::vector<int64_t> defaultSizes() {
  std::vector<int64_t> sizes;
  for (int64_t n = 128; n <= 32768; n *= 2) {
    sizes.push_back(n);
  }
  return sizes;
}

int autoWarmup(int64_t n) {
  if (n <= 2048) return 3;
  if (n <= 8192) return 2;
  return 1;
}

int autoRepeat(int64_t n) {
  if (n <= 512) return 100;
  if (n <= 1024) return 30;
  if (n <= 2048) return 10;
  if (n <= 4096) return 3;
  return 1;
}

std::string trim(const std::string& input) {
  size_t first = 0;
  while (first < input.size() && std::isspace(static_cast<unsigned char>(input[first]))) ++first;
  size_t last = input.size();
  while (last > first && std::isspace(static_cast<unsigned char>(input[last - 1]))) --last;
  return input.substr(first, last - first);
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

std::vector<int64_t> parseSizes(const std::string& value) {
  std::vector<int64_t> sizes;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) {
    token = trim(token);
    if (!token.empty()) sizes.push_back(parseI64(token, "size"));
  }
  if (sizes.empty()) throw std::invalid_argument("--sizes must contain at least one positive integer");
  return sizes;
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
    const std::string key = "model name";
    if (line.rfind(key, 0) == 0) {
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

struct Options {
  std::vector<int64_t> sizes = defaultSizes();
  int warmup = -1;
  int repeat = -1;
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
      << "  --sizes 128,256,...       Comma-separated square GEMM sizes.\n"
      << "  --warmup N                Warmup iterations per size (default: auto).\n"
      << "  --repeat N                Timed iterations per size (default: auto).\n"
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

    if (arg == "--sizes") {
      options.sizes = parseSizes(requireValue(arg));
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

size_t squareMatrixBytes(int64_t n) {
  const uint64_t n64 = static_cast<uint64_t>(n);
  const uint64_t max_size = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (n64 > max_size / n64 || n64 * n64 > max_size / sizeof(float)) {
    throw std::invalid_argument("matrix byte count overflows size_t");
  }
  return static_cast<size_t>(n64 * n64 * sizeof(float));
}

std::vector<std::string> baseRow(const Options& options,
                                 int64_t n,
                                 int warmup,
                                 int repeat,
                                 const std::string& library,
                                 const std::string& cpu,
                                 const std::string& quota,
                                 const std::string& cpuset,
                                 const std::string& affinity,
                                 int numa_nodes) {
  return {
      options.backend, "fp32", "true", "false",
      std::to_string(n), std::to_string(n), std::to_string(n),
      "1", "0", std::to_string(warmup), std::to_string(repeat),
      "", "", formatDouble(options.peak_tflops), "", "",
      "", "", "", library, "", "",
      "ok", "", std::to_string(options.threads), cpu, quota, cpuset,
      affinity, std::to_string(numa_nodes)};
}

std::vector<std::string> errorRow(const Options& options,
                                  int64_t n,
                                  int warmup,
                                  int repeat,
                                  const std::string& library,
                                  const std::string& cpu,
                                  const std::string& quota,
                                  const std::string& cpuset,
                                  const std::string& affinity,
                                  int numa_nodes,
                                  const std::string& status,
                                  const std::string& error) {
  auto row = baseRow(options, n, warmup, repeat, library, cpu, quota, cpuset, affinity, numa_nodes);
  row[22] = status;
  row[23] = error;
  return row;
}

std::vector<std::string> runOne(const Options& options,
                                int64_t n,
                                const std::string& library,
                                const std::string& cpu,
                                const std::string& quota,
                                const std::string& cpuset,
                                const std::string& affinity,
                                int numa_nodes) {
  const int warmup = options.warmup > 0 ? options.warmup : autoWarmup(n);
  const int repeat = options.repeat > 0 ? options.repeat : autoRepeat(n);

  try {
    const size_t bytes = squareMatrixBytes(n);
    const size_t elements = bytes / sizeof(float);
    std::vector<float> a(elements, 0.0f);
    std::vector<float> b(elements, 0.0f);
    std::vector<float> c(elements, 0.0f);
    if (!a.empty()) a[0] = 1.0f;
    if (!b.empty()) b[0] = 1.0f;

    auto launch = [&]() {
      cblas_sgemm(CblasRowMajor,
                  CblasNoTrans,
                  CblasNoTrans,
                  static_cast<int>(n),
                  static_cast<int>(n),
                  static_cast<int>(n),
                  1.0f,
                  a.data(),
                  static_cast<int>(n),
                  b.data(),
                  static_cast<int>(n),
                  0.0f,
                  c.data(),
                  static_cast<int>(n));
    };

    for (int i = 0; i < warmup; ++i) launch();

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) launch();
    const auto stop = std::chrono::steady_clock::now();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    const double latency_ms = elapsed_ms / static_cast<double>(repeat);
    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    const double tflops = flops / (latency_ms * 1.0e-3) / 1.0e12;
    const double utilization_pct = 100.0 * tflops / options.peak_tflops;

    auto row = baseRow(options, n, warmup, repeat, library, cpu, quota, cpuset, affinity, numa_nodes);
    row[11] = formatDouble(latency_ms);
    row[12] = formatDouble(tflops);
    row[14] = formatDouble(utilization_pct);
    return row;
  } catch (const std::bad_alloc& error) {
    return errorRow(options, n, warmup, repeat, library, cpu, quota, cpuset, affinity, numa_nodes, "oom", error.what());
  } catch (const std::exception& error) {
    return errorRow(options, n, warmup, repeat, library, cpu, quota, cpuset, affinity, numa_nodes, "error", error.what());
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parseArgs(argc, argv);
    setBlasThreads(options.threads);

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
                  {"backend", "dtype", "strict_fp32", "tf32_enabled", "m", "n", "k",
                   "alpha", "beta", "warmup_iters", "repeat_iters", "latency_ms",
                   "tflops", "peak_tflops", "hardware_utilization_pct", "cycle_estimate",
                   "sm_clock_khz", "gpu_name", "cuda_version", "library_version", "algo_id",
                   "workspace_mb", "status", "error", "thread_count", "cpu_name",
                   "cpu_quota_cores", "cpuset_cpus", "affinity_cpus", "numa_nodes"});
    }

    for (int64_t n : options.sizes) {
      writeCsvRow(*output, runOne(options, n, library, cpu, quota, cpuset, affinity, numa_nodes));
      output->flush();
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
