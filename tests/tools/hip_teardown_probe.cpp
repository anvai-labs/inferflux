// Standalone WSL diagnostic. Keep this linked only to HIP so shutdown
// diagnostics can be compared with an inference process on the same host.
#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <string_view>

namespace {
bool Check(hipError_t status, const char *operation) {
  if (status == hipSuccess)
    return true;
  std::fprintf(stderr, "%s failed: %s\n", operation, hipGetErrorString(status));
  return false;
}

bool Exercise(std::string_view mode) {
  constexpr std::size_t kBytes = 4096;
  hipStream_t stream = nullptr;
  void *buffer = nullptr;
  if (mode != "memory" && !Check(hipStreamCreate(&stream), "hipStreamCreate"))
    return false;
  bool ok = mode == "stream" || Check(hipMalloc(&buffer, kBytes), "hipMalloc");
  if (ok && buffer && stream) {
    ok = Check(hipMemsetAsync(buffer, 0, kBytes, stream), "hipMemsetAsync") &&
         Check(hipStreamSynchronize(stream), "hipStreamSynchronize");
  }
  if (buffer)
    ok = Check(hipFree(buffer), "hipFree") && ok;
  if (stream)
    ok = Check(hipStreamDestroy(stream), "hipStreamDestroy") && ok;
  return ok;
}
} // namespace

int main(int argc, char **argv) {
  const std::string_view mode = argc == 2 ? argv[1] : "";
  if (mode != "enumerate" && mode != "stream" && mode != "memory" &&
      mode != "work" && mode != "repeat") {
    std::fprintf(stderr, "Usage: %s enumerate|stream|memory|work|repeat\n",
                 argv[0]);
    return 2;
  }
  int devices = 0;
  if (!Check(hipGetDeviceCount(&devices), "hipGetDeviceCount") || devices < 1)
    return 1;
  if (mode == "enumerate")
    return 0;
  if (!Check(hipSetDevice(0), "hipSetDevice"))
    return 1;
  const int iterations = mode == "repeat" ? 100 : 1;
  for (int i = 0; i < iterations; ++i) {
    if (!Exercise(mode))
      return 1;
  }
  return Check(hipDeviceSynchronize(), "hipDeviceSynchronize") ? 0 : 1;
}
