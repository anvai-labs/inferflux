#include <catch2/catch_amalgamated.hpp>

#include <any>
#include <memory>
#include <string>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#define private public
#include "server/http/http_server.h"
#undef private

#include "runtime/kv_cache/paged_kv_cache.h"
#include "runtime/prefix_cache/radix_prefix_cache.h"
#include "scheduler/scheduler.h"
#include "scheduler/single_model_router.h"
#include "server/auth/api_key_auth.h"
#include "server/metrics/metrics.h"

#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace inferflux {
namespace {

TEST_CASE("Prompt cache subjects separate OIDC claims from local identities",
          "[http_server][prefix_cache]") {
  HttpServer::AuthContext local;
  HttpServer::AuthContext oidc;
  oidc.is_oidc = true;
  for (const auto &subject :
       {std::string("anonymous"),
        ApiKeyAuth::SubjectFromHash(ApiKeyAuth::HashKey("test-key"))}) {
    local.subject = subject;
    oidc.subject = subject;
    CHECK(oidc.CacheSubject() != local.CacheSubject());
    CHECK(oidc.subject == subject);
    CHECK(local.subject == subject);
  }
}

std::unique_ptr<Scheduler>
MakeSchedulerWithPrefix(SimpleTokenizer &tokenizer,
                        std::shared_ptr<PagedKVCache> cache,
                        std::shared_ptr<RadixPrefixCache> prefix_cache) {
  auto device = std::make_shared<CPUDeviceContext>();
  DisaggregatedConfig disagg_config;
  return std::make_unique<Scheduler>(tokenizer, device, std::move(cache),
                                     nullptr, nullptr, std::move(prefix_cache),
                                     FairnessConfig{}, disagg_config);
}

} // namespace

#ifndef _WIN32 // socketpair() not available on Windows
namespace {

std::string ReadAll(int fd) {
  std::string out;
  char buffer[4096];
  while (true) {
    const ssize_t n = ::read(fd, buffer, sizeof(buffer));
    if (n <= 0) {
      break;
    }
    out.append(buffer, static_cast<std::size_t>(n));
  }
  return out;
}

class ToolStreamBackend final : public BackendInterface {
public:
  int prefill_calls{0};
  bool LoadModel(const std::filesystem::path &,
                 const LlamaBackendConfig &) override {
    return true;
  }
  bool IsReady() const override { return true; }
  std::string Name() const override { return "tool_stream_test"; }
  std::vector<UnifiedBatchOutput>
  ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &) override {
    return {};
  }
  PrefillResult Prefill(const std::string &, int) override {
    ++prefill_calls;
    PrefillResult result;
    result.ok = true;
    result.n_past = 1;
    return result;
  }
  int TokenCount(const std::string &text) const override {
    return static_cast<int>(text.size());
  }
  std::string
  Generate(const std::string &, int,
           const std::function<bool(const std::string &, const TokenLogprob *)>
               &on_chunk,
           const std::function<bool()> &, int, std::vector<TokenLogprob> *,
           const std::vector<std::string> &, int * = nullptr) override {
    const std::string text =
        R"(<think>plan</think>Before <tool_call>{"name":"read","arguments":{}}</tool_call> After)";
    if (on_chunk)
      on_chunk(text, nullptr);
    return text;
  }
  std::string Decode(int, int, int max_tokens,
                     const std::function<bool(const std::string &,
                                              const TokenLogprob *)> &on_chunk,
                     const std::function<bool()> &stop, int top_n,
                     std::vector<TokenLogprob> *logprobs, int,
                     const std::vector<std::string> &stop_sequences,
                     int * = nullptr) override {
    return Generate("", max_tokens, on_chunk, stop, top_n, logprobs,
                    stop_sequences);
  }
};

TEST_CASE(
    "HttpServer live responses preserve endpoint reasoning and tool contracts",
    "[http_server][tool_calls][reasoning][completion_wire]") {
  const auto mode =
      GENERATE(0, 1, 2); // chat tools, legacy buffered, legacy SSE
  CAPTURE(mode);
  SimpleTokenizer tokenizer;
  auto backend = std::make_shared<ToolStreamBackend>();
  ModelInfo info;
  info.id = "tool-stream-model";
  info.ready = true;
  auto router = std::make_shared<SingleModelRouter>(backend, info);
  MetricsRegistry metrics;
  Scheduler::Config config;
  config.metrics = &metrics;
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), nullptr,
                      router, nullptr, nullptr, {}, {}, ModelSelectionOptions{},
                      config);
  auto auth = std::make_shared<ApiKeyAuth>();
  auth->AddKey("test-key", {"generate"});
  HttpServer server("127.0.0.1", 0, &scheduler, auth, &metrics, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    HttpServer::TlsConfig{}, 1);
  server.SetModelReady(true);
  server.Start();
  sockaddr_in address{};
  socklen_t length = sizeof(address);
  bool listening = false;
  for (int attempt = 0; attempt < 100; ++attempt) {
    const int fd = server.server_fd_.load();
    if (fd >= 0 &&
        ::getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) ==
            0 &&
        address.sin_port != 0) {
      listening = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE(listening);
  struct Socket {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ~Socket() {
      if (fd >= 0)
        ::close(fd);
    }
  } client;
  REQUIRE(client.fd >= 0);
  timeval timeout{5, 0};
  REQUIRE(::setsockopt(client.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                       sizeof(timeout)) == 0);
  REQUIRE(::connect(client.fd, reinterpret_cast<sockaddr *>(&address),
                    sizeof(address)) == 0);
  std::string body =
      R"({"model":"tool-stream-model","messages":[{"role":"user","content":"read"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":256})";
  if (mode != 0) {
    body = json{{"model", "tool-stream-model"},
                {"prompt", "read"},
                {"stream", mode == 2},
                {"max_tokens", 256},
                {"stream_options", {{"include_usage", true}}}}
               .dump();
  }
  const std::string request =
      std::string("POST ") +
      (mode == 0 ? "/v1/chat/completions" : "/v1/completions") +
      " HTTP/1.1\r\nHost: localhost\r\n"
      "Authorization: Bearer test-key\r\nContent-Type: application/json\r\n"
      "Connection: close\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body;
  REQUIRE(::write(client.fd, request.data(), request.size()) ==
          static_cast<ssize_t>(request.size()));
  const auto response = ReadAll(client.fd);
  server.Stop();
  // This backend has no llama.cpp sequence slots. Generation must use the
  // common interface without attempting a phased llama.cpp prefill.
  CHECK(backend->prefill_calls == 0);
  REQUIRE(response.find("HTTP/1.1 200 OK") != std::string::npos);
  if (mode != 0) {
    const std::string expected =
        R"(<think>plan</think>Before <tool_call>{"name":"read","arguments":{}}</tool_call> After)";
    const auto payload = response.substr(response.find("\r\n\r\n") + 4);
    if (mode == 1) {
      const auto frame = json::parse(payload);
      REQUIRE(frame["object"] == "text_completion");
      REQUIRE(frame["choices"][0]["text"] == expected);
      REQUIRE_FALSE(frame["choices"][0].contains("message"));
    } else {
      REQUIRE(payload.find("data: [DONE]") != std::string::npos);
      std::string text;
      int usage_frames = 0;
      for (std::size_t pos = payload.find("data: ");
           pos != std::string::npos;) {
        const auto end = payload.find("\n\n", pos);
        REQUIRE(end != std::string::npos);
        const auto data = payload.substr(pos + 6, end - pos - 6);
        if (data != "[DONE]") {
          const auto frame = json::parse(data);
          REQUIRE(frame["object"] == "text_completion");
          if (frame.contains("usage"))
            ++usage_frames;
          for (const auto &choice : frame["choices"]) {
            REQUIRE_FALSE(choice.contains("delta"));
            text += choice["text"].get<std::string>();
          }
        }
        pos = payload.find("data: ", end + 2);
      }
      REQUIRE(text == expected);
      REQUIRE(usage_frames == 1);
    }
    return;
  }
  REQUIRE(response.find("data: [DONE]") != std::string::npos);
  std::string reasoning, content, tool_name;
  int usage_frames = 0, finish_frames = 0;
  for (std::size_t pos = response.find("data: "); pos != std::string::npos;) {
    const auto end = response.find("\n\n", pos);
    REQUIRE(end != std::string::npos);
    const auto data = response.substr(pos + 6, end - pos - 6);
    if (data != "[DONE]") {
      const auto frame = json::parse(data);
      if (frame.contains("usage")) {
        ++usage_frames;
        REQUIRE(frame["usage"]["completion_tokens_details"]["reasoning_tokens"]
                    .get<int>() > 0);
        REQUIRE(frame["usage"]["completion_tokens"].get<int>() > 0);
      }
      for (const auto &choice : frame["choices"]) {
        const auto &delta = choice["delta"];
        reasoning += delta.value("reasoning_content", std::string{});
        if (delta.contains("content") && delta["content"].is_string())
          content += delta["content"].get<std::string>();
        if (delta.contains("tool_calls")) {
          for (const auto &call : delta["tool_calls"])
            tool_name += call["function"].value("name", std::string{});
        }
        if (!choice["finish_reason"].is_null()) {
          REQUIRE(choice["finish_reason"] == "tool_calls");
          ++finish_frames;
        }
      }
    }
    pos = response.find("data: ", end + 2);
  }
  REQUIRE(reasoning == "plan");
  REQUIRE(content == "Before  After");
  REQUIRE(tool_name == "read");
  REQUIRE(usage_frames == 1);
  REQUIRE(finish_frames == 1);
}

TEST_CASE(
    "Busy sequence zero returns an overload error instead of a completion",
    "[http_server][page_pressure][completion_wire]") {
  class BusyBackend final : public LlamaCppBackend {
  public:
    bool IsReady() const override { return true; }
    int SequenceCapacity() const override { return 1; }
    int TokenCount(const std::string &) const override { return 1; }
    std::vector<int> TokenizeForCache(const std::string &) const override {
      return {1};
    }
  };
  const auto mode = GENERATE(0, 1, 2); // buffered, streaming, multiple choices
  CAPTURE(mode);
  SimpleTokenizer tokenizer;
  ModelInfo info;
  info.id = "busy";
  info.ready = true;
  auto router = std::make_shared<SingleModelRouter>(
      std::make_shared<BusyBackend>(), info);
  MetricsRegistry metrics;
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), nullptr,
                      router);
  auto lease = scheduler.SlotManager()->AcquireLease(42, 1);
  REQUIRE(lease);
  auto auth = std::make_shared<ApiKeyAuth>();
  auth->AddKey("test-key", {"generate"});
  HttpServer server("127.0.0.1", 0, &scheduler, auth, &metrics, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    HttpServer::TlsConfig{}, 1);
  server.SetModelReady(true);
  const auto body = json{{"model", "busy"},
                         {"prompt", "hello"},
                         {"stream", mode == 1},
                         {"n", mode == 2 ? 2 : 1}}
                        .dump();
  const auto request =
      "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
      "Authorization: Bearer test-key\r\nContent-Type: application/json\r\n"
      "Connection: close\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body;
  int fds[2];
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  REQUIRE(::write(fds[0], request.data(), request.size()) ==
          static_cast<ssize_t>(request.size()));
  REQUIRE(::shutdown(fds[0], SHUT_WR) == 0);
  HttpServer::ClientSession session;
  session.fd = fds[1];
  server.HandleClient(session);
  ::close(fds[1]);
  const auto response = ReadAll(fds[0]);
  ::close(fds[0]);
  INFO(response);
  REQUIRE(scheduler.SlotManager()->ReleaseLease(*lease));
  CHECK(response.find(R"("code":"sequence_overloaded")") != std::string::npos);
  CHECK(response.find("\"choices\"") == std::string::npos);
  if (mode == 1) {
    CHECK(response.find("HTTP/1.1 200") == 0);
    CHECK(response.find("data: [DONE]") != std::string::npos);
  } else {
    CHECK(response.find("HTTP/1.1 503") == 0);
  }
}

TEST_CASE("HttpServer model endpoints expose effective runtime policy",
          "[http_server][model_identity]") {
  SimpleTokenizer tokenizer;
  auto backend = std::make_shared<LlamaCppBackend>();
  backend->ForceReadyForTests();
  ModelInfo info;
  info.id = "runtime-model";
  auto router = std::make_shared<SingleModelRouter>(backend, info);
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), nullptr,
                      router);
  MetricsRegistry metrics;
  auto auth = std::make_shared<ApiKeyAuth>();
  auth->AddKey("admin-key", {"admin", "read"});
  HttpServer server("127.0.0.1", 0, &scheduler, auth, &metrics, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    HttpServer::TlsConfig{}, 1);
  for (const std::string path :
       {"/v1/models", "/v1/models/runtime-model", "/v1/admin/models"}) {
    CAPTURE(path);
    int fds[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    const std::string request =
        "GET " + path +
        " HTTP/1.1\r\n"
        "Host: localhost\r\nAuthorization: Bearer admin-key\r\n\r\n";
    REQUIRE(::write(fds[0], request.data(), request.size()) ==
            static_cast<ssize_t>(request.size()));
    REQUIRE(::shutdown(fds[0], SHUT_WR) == 0);
    HttpServer::ClientSession session;
    session.fd = fds[1];
    server.HandleClient(session);
    ::close(fds[1]);
    const std::string response = ReadAll(fds[0]);
    ::close(fds[0]);
    REQUIRE(response.find("HTTP/1.1 200 OK") != std::string::npos);
    auto body = json::parse(response.substr(response.find("\r\n\r\n") + 4));
    if (path == "/v1/models")
      body = body["data"][0];
    if (path == "/v1/admin/models")
      body = body["models"][0];
    REQUIRE(body["runtime"]["sequence_capacity"].is_null());
    REQUIRE(body["runtime"]["session_handles_enabled"] == false);
    REQUIRE(body["runtime"]["cache_reuse"]["phased"]["prefix"] == false);
    REQUIRE(body["runtime"]["cache_reuse"]["full_generate"]["prefix"] == false);
  }
}

TEST_CASE("HttpServer admin model load preserves placement and resources",
          "[http_server][placement]") {
  class CapturingRouter : public SingleModelRouter {
  public:
    std::vector<ModelLoadSpec> loads;
    std::string LoadModel(const ModelLoadSpec &spec) override {
      loads.push_back(spec);
      return spec.id;
    }
  };
  SimpleTokenizer tokenizer;
  auto router = std::make_shared<CapturingRouter>();
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), nullptr,
                      router);
  MetricsRegistry metrics;
  auto auth = std::make_shared<ApiKeyAuth>();
  auth->AddKey("admin-key", {"admin"});
  HttpServer server("127.0.0.1", 0, &scheduler, auth, &metrics, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    HttpServer::TlsConfig{}, 1);
  const bool invalid = GENERATE(false, true);
  const std::string body =
      invalid
          ? R"({"id":"amd","path":"/a.gguf","device":"rocm:-1"})"
          : R"({"id":"amd","path":"/a.gguf","backend":"rocm","device":"rocm:1","context_size":4096,"gpu_layers":8,"max_parallel_sequences":2,"embedding_batch_size":1,"kv_cache_type":"f16"})";
  int fds[2];
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  const std::string request =
      "POST /v1/admin/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: "
      "Bearer admin-key\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body;
  REQUIRE(::write(fds[0], request.data(), request.size()) ==
          static_cast<ssize_t>(request.size()));
  REQUIRE(::shutdown(fds[0], SHUT_WR) == 0);
  HttpServer::ClientSession session;
  session.fd = fds[1];
  server.HandleClient(session);
  ::close(fds[1]);
  const auto response = ReadAll(fds[0]);
  ::close(fds[0]);
  REQUIRE(response.find(invalid ? "400 Bad Request" : "200 OK") !=
          std::string::npos);
  if (invalid) {
    REQUIRE(router->loads.empty());
  } else {
    REQUIRE(router->loads.size() == 1);
    const auto &spec = router->loads.front();
    REQUIRE(spec.device == "rocm:1");
    REQUIRE(spec.context_size == 4096);
    REQUIRE(spec.gpu_layers == 8);
    REQUIRE(spec.max_parallel_sequences == 2);
    REQUIRE(spec.embedding_batch_size == 1);
    REQUIRE(spec.kv_cache_type == "f16");
  }
}

TEST_CASE("HTTP embeddings use scheduler slices and report evaluated tokens",
          "[http_server][embeddings_admission]") {
  class EmbeddingBackend : public BackendInterface {
  public:
    BackendCapabilities ReportCapabilities() const override {
      BackendCapabilities caps;
      caps.supports_generation = false;
      return caps;
    }
    std::vector<std::size_t> sizes;
    bool LoadModel(const std::filesystem::path &,
                   const LlamaBackendConfig &) override {
      return true;
    }
    std::string Name() const override { return "embedding_test"; }
    std::vector<UnifiedBatchOutput>
    ExecuteUnifiedBatch(const std::vector<UnifiedBatchInput> &) override {
      return {};
    }
    bool IsReady() const override { return true; }
    int TokenCount(const std::string &) const override { return 999; }
    int EmbeddingTokenCount(const std::string &) const override { return 7; }
    std::vector<std::vector<float>>
    EmbedBatch(const std::vector<std::string> &inputs) override {
      sizes.push_back(inputs.size());
      // Exercise valid HTTP half-close while the handler awaits the result.
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      return std::vector<std::vector<float>>(inputs.size(), {0.5f, 1.0f});
    }
  };
  SimpleTokenizer tokenizer;
  auto backend = std::make_shared<EmbeddingBackend>();
  ModelInfo info;
  info.id = "bge-small-en-v1.5";
  info.backend = "cpu";
  auto router = std::make_shared<SingleModelRouter>(backend, info);
  Scheduler scheduler(tokenizer, std::make_shared<CPUDeviceContext>(), nullptr,
                      router);
  MetricsRegistry metrics;
  auto auth = std::make_shared<ApiKeyAuth>();
  auth->AddKey("embedding-test-key", {"read"});
  HttpServer server("127.0.0.1", 0, &scheduler, auth, &metrics, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    HttpServer::TlsConfig{}, 1);
  auto rejected = SelectModelForRequest(
      router.get(), info.id,
      BuildGenerationFeatureRequirements(false, false, false, false),
      ModelSelectionOptions{});
  REQUIRE(rejected.status == ModelSelectionStatus::kUnsupported);
  REQUIRE(rejected.missing_feature == "generation");
  REQUIRE_FALSE(router->ResolveExact(info.id)->capabilities.supports_streaming);
  const auto payload = json({{"model", info.id},
                             {"input", std::vector<std::string>(33, "text")}})
                           .dump();
  int fds[2];
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  const auto request =
      std::string("POST /v1/embeddings HTTP/1.1\r\n") +
      "Host: localhost\r\nAuthorization: Bearer embedding-test-key\r\n" +
      "traceparent: 00-0123456789abcdef0123456789abcdef-0123456789abcdef-01\r\n"
      "x-inferflux-client-request-id: embed-request\r\nContent-Length: " +
      std::to_string(payload.size()) + "\r\n\r\n" + payload;
  REQUIRE(::write(fds[0], request.data(), request.size()) ==
          static_cast<ssize_t>(request.size()));
  REQUIRE(::shutdown(fds[0], SHUT_WR) == 0);
  HttpServer::ClientSession session;
  session.fd = fds[1];
  server.HandleClient(session);
  ::close(fds[1]);
  const auto response = ReadAll(fds[0]);
  ::close(fds[0]);
  REQUIRE(response.find("200 OK") != std::string::npos);
  const auto body = json::parse(response.substr(response.find("\r\n\r\n") + 4));
  REQUIRE(body["model"] == info.id);
  REQUIRE(body["data"].size() == 33);
  REQUIRE(body["data"][32]["index"] == 32);
  REQUIRE(body["usage"]["prompt_tokens"] == 231);
  REQUIRE(body["usage"]["total_tokens"] == 231);
  REQUIRE_FALSE(body["usage"].contains("completion_tokens"));
  REQUIRE(body["client_request_id"] == "embed-request");
  REQUIRE(response.find("traceparent: 00-0123456789abcdef0123456789abcdef-") !=
          std::string::npos);
  REQUIRE(backend->sizes == std::vector<std::size_t>{32, 1});
}

TEST_CASE("HttpServer admin cache endpoint includes memory payload",
          "[http_server]") {
  SimpleTokenizer tokenizer;
  auto paged_kv = std::make_shared<PagedKVCache>(
      16, 1024, PagedKVCache::EvictionPolicy::kLRU);
  auto prefix_cache = std::make_shared<RadixPrefixCache>(
      paged_kv, [](int, std::shared_ptr<inferflux::BackendInterface>) {},
      RadixPrefixCacheLimits{64, 8});
  auto scheduler = MakeSchedulerWithPrefix(tokenizer, paged_kv, prefix_cache);

  const auto retained_blocks = paged_kv->ReserveBlocks(2);
  prefix_cache->Insert(std::vector<int>(32, 7), retained_blocks,
                       /*sequence_id=*/11, {});

  MetricsRegistry metrics;
  MetricsRegistry::MemoryUsageMetrics total{};
  total.reserved_bytes = 4096;
  total.in_use_bytes = 2048;
  total.high_water_bytes = 4096;
  total.evictable_bytes = 512;
  metrics.SetInferfluxCudaModelMemorySnapshot(
      "qwen2.5-3b", total,
      {{"kv_cache", {1024, 1024, 1024, 0}},
       {"batch_ephemeral", {0, 0, 512, 0}}});
  metrics.SetInferfluxCudaKvMemoryBytes(/*total_bytes=*/2048,
                                        /*active_bytes=*/1024,
                                        /*prefix_retained_bytes=*/512,
                                        /*free_bytes=*/512,
                                        /*active_sequences=*/2,
                                        /*prefix_retained_sequences=*/1,
                                        /*free_sequences=*/1,
                                        /*max_sequences=*/4);

  auto auth = std::make_shared<ApiKeyAuth>();
  auth->AddKey("admin-key", {"admin", "read", "generate"});

  HttpServer server("127.0.0.1", 0, scheduler.get(), auth, &metrics, nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    HttpServer::TlsConfig{}, 1);

  int fds[2];
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

  const std::string request = "GET /v1/admin/cache HTTP/1.1\r\n"
                              "Host: localhost\r\n"
                              "Authorization: Bearer admin-key\r\n"
                              "\r\n";
  REQUIRE(::write(fds[0], request.data(),
                  static_cast<unsigned long>(request.size())) ==
          static_cast<ssize_t>(request.size()));
  REQUIRE(::shutdown(fds[0], SHUT_WR) == 0);

  HttpServer::ClientSession session;
  session.fd = fds[1];
  server.HandleClient(session);
  ::close(fds[1]);

  const std::string response = ReadAll(fds[0]);
  ::close(fds[0]);

  REQUIRE(response.find("HTTP/1.1 200 OK") != std::string::npos);
  const auto body_pos = response.find("\r\n\r\n");
  REQUIRE(body_pos != std::string::npos);

  const json body = json::parse(response.substr(body_pos + 4));
  REQUIRE(body["memory"].contains("inferflux_cuda_model"));
  REQUIRE(body["memory"].contains("inferflux_cuda_kv"));
  REQUIRE(body["memory"].contains("paged_kv"));
  REQUIRE(body["prefix_policy"]["adaptive_prefix_retention"] == false);
  REQUIRE(body["prefix_policy"]["checkpoint_budget_bytes"] == 0);
  REQUIRE(body["prefix_policy"]["checkpoint_entries"] == 0);

  REQUIRE(body["memory"]["inferflux_cuda_model"]["model"] == "qwen2.5-3b");
  REQUIRE(body["memory"]["inferflux_cuda_model"]["reserved_bytes"] == 4096);
  REQUIRE(body["memory"]["inferflux_cuda_model"]["domains"]["kv_cache"]
              ["reserved_bytes"] == 1024);

  REQUIRE(body["memory"]["inferflux_cuda_kv"]["total_bytes"] == 2048);
  REQUIRE(body["memory"]["inferflux_cuda_kv"]["prefix_retained_bytes"] == 512);
  REQUIRE(body["memory"]["inferflux_cuda_kv"]["prefix_retained_sequences"] ==
          1);

  REQUIRE(body["memory"]["paged_kv"]["total_blocks"] == 16);
  REQUIRE(body["memory"]["paged_kv"]["max_blocks"] == 16);
  REQUIRE(body["memory"]["paged_kv"]["used_blocks"] == 2);
  REQUIRE(body["memory"]["paged_kv"]["free_blocks"] == 14);
  REQUIRE(body["memory"]["paged_kv"]["page_size_bytes"] == 1024);
  REQUIRE(body["memory"]["paged_kv"]["prefix_retained_blocks"] == 2);
  REQUIRE(body["memory"]["paged_kv"]["prefix_retained_bytes"] == 2048);
  REQUIRE(body["memory"]["paged_kv"]["prefix_live_sequences"] == 1);
}

} // namespace
#endif // _WIN32

} // namespace inferflux
