#pragma once

#include "policy/policy_backend.h"
#include "runtime/speculative/speculative_decoder.h"
#include "scheduler/model_selection.h"
#include "scheduler/scheduler.h"
#include "server/auth/api_key_auth.h"
#include "server/auth/oidc_validator.h"
#include "server/auth/rate_limiter.h"
#include "server/http/completion_payload.h"
#include "server/http/http_utils.h"
#include "server/logging/audit_logger.h"
#include "server/metrics/metrics.h"
#include "server/policy/guardrail.h"

#if INFERFLUX_ENABLE_WEBUI
#include "webui/ui_renderer.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <openssl/ssl.h>

namespace inferflux {

// Backward-compatible alias — delegates to GetHeaderValue in http_utils.h.
inline std::string LookupHeaderValueForTest(const std::string &headers,
                                            const std::string &name) {
  return GetHeaderValue(headers, name);
}

std::string BuildStreamChunkForTest(const std::string &content,
                                    const TokenLogprob *logprob,
                                    bool chat_mode = true);
std::string BuildStreamChunkFastForTest(const std::string &content,
                                        bool chat_mode);

// Test hook for the request-body parser (defined in http_server.cpp).
CompletionRequestPayload ParseJsonPayloadForTest(const std::string &body);

// /v1/tokenize request parse result (W6, three-way co-design: gateways need
// exact token counts without generating).
struct TokenizeRequest {
  bool ok{false};
  std::string error;
  std::string model;
  std::vector<std::string> inputs;
};

// Test hooks for the /v1/tokenize request parser and response builder
// (defined in http_server.cpp).
TokenizeRequest ParseTokenizeRequestForTest(const std::string &body);
std::string BuildTokenizeBodyForTest(const std::string &model,
                                     const std::vector<int> &token_counts);

class HttpServer {
public:
  struct TlsConfig {
    bool enabled{false};
    std::string cert_path;
    std::string key_path;
    // port > 0 serves HTTPS on a dedicated listener bound to bind_host while
    // http_port stays plain (loopback gateway hop); port <= 0 keeps the
    // legacy mode where tls.enabled wraps the main listener itself.
    int port{0};
    std::string bind_host{"0.0.0.0"};
  };

  struct ReadyStatus {
    bool ready{false};
    bool model_loaded{false};
    bool decode_pool_warm{false};
    bool disagg_transport_degraded{false};
    uint64_t disagg_timeout_debt{0};
    uint64_t disagg_timeout_debt_threshold{0};
    uint64_t disagg_timeout_streak{0};
    uint64_t disagg_timeout_streak_threshold{0};
    std::string role{"unified"};
    std::string reason;
    // Native dispatch self-heal state: down-ranked operators keep serving
    // at best-available speed, visibly. Deliberately does NOT flip
    // `ready` (unlike disagg degradation) — throughput is reduced, not
    // broken.
    bool dispatch_degraded{false};
    uint64_t dispatch_divergences{0};
    std::string dispatch_downgraded_operators;
  };

  struct AdminPoolsStatus {
    struct DistributedKVStatus {
      std::optional<int64_t> enqueue_rejections_total;
      std::optional<int64_t> enqueue_exhausted_total;
      std::optional<int64_t> tickets_enqueued_total;
      std::optional<int64_t> tickets_acknowledged_total;
      std::optional<int64_t> tickets_committed_total;
      std::optional<int64_t> tickets_timed_out_total;
    };

    ReadyStatus pool_health;
    std::optional<int64_t> queue_depth;
    std::optional<int64_t> prefill_queue_depth;
    std::optional<int64_t> decode_queue_depth;
    std::optional<int64_t> batch_limit_size;
    std::optional<int64_t> batch_limit_tokens;
    DistributedKVStatus distributed_kv;
  };

  struct AdmissionDecision {
    bool allowed{true};
    int http_status{200};
    std::string error;
    std::string reason;
  };

  // Disaggregated deployment role (§2.5 item 12).
  // kUnified: combined prefill+decode (default; existing behaviour).
  // kPrefill: this instance only runs prefill; /readyz gates on model load.
  // kDecode:  this instance only runs decode; /readyz gates on decode pool.
  enum class PoolRole { kUnified, kPrefill, kDecode };

  HttpServer(std::string host, int port, Scheduler *scheduler,
             std::shared_ptr<ApiKeyAuth> auth, MetricsRegistry *metrics,
             OIDCValidator *oidc, RateLimiter *rate_limiter,
             Guardrail *guardrail, AuditLogger *audit_logger,
             PolicyBackend *policy_store,
             std::shared_ptr<SpeculativeDecoder> speculative_decoder,
             const TlsConfig &tls_config, int num_workers = 4,
             const ModelSelectionOptions &model_selection_options = {});
  ~HttpServer();

  bool Start();
  void Stop();
  void SetModelReady(bool ready) { model_ready_.store(ready); }
  void SetRole(PoolRole role) { role_.store(role, std::memory_order_relaxed); }
  void SetDecodePoolReady(bool ready) {
    decode_pool_ready_.store(ready, std::memory_order_relaxed);
  }
  ReadyStatus EvaluateReadyStatus() const;
  AdminPoolsStatus EvaluateAdminPoolsStatus() const;
  AdmissionDecision EvaluateGenerationAdmissionDecision() const;

private:
  // One bound acceptor. Exactly listener_count_ of the two slots are active
  // (plain http + optional https); a fixed array because the std::atomic fd
  // makes Listener non-movable, which std::vector's allocator requirements
  // reject outright.
  struct Listener {
    std::string name;
    std::string bind_host;
    int port{-1};
    SSL_CTX *ssl_ctx{nullptr};
    std::thread thread;
    std::atomic<int> fd{-1};
  };

  struct ClientSession {
    int fd{-1};
    SSL *ssl{nullptr};
    bool keep_alive{
        false}; // Set to true after successful non-streaming response
  };

  class PendingRead;
  void AcceptLoop(Listener &listener);
  void HandleClient(ClientSession &session);

  struct AuthContext {
    std::string subject{"anonymous"};
    std::unordered_set<std::string> scopes;
    bool is_oidc{false};

    // An issuer can supply a subject equal to "anonymous" or to an existing
    // "api-key:<hash>" identity. Keep audit and rate-limit identities intact.
    std::string CacheSubject() const {
      return is_oidc ? "oidc:" + subject : subject;
    }
  };

  bool ResolveSubject(const std::string &header_blob, AuthContext *ctx) const;
  // Admin-handler prologue shared by the /v1/admin routes: scope check
  // plus router resolution with a 503 reply. Returns nullptr after replying.
  ModelRouter *RequireAdminRouter(const AuthContext &auth_ctx,
                                  ClientSession &session);

  bool RequireScope(const AuthContext &ctx, const std::string &scope,
                    ClientSession &session, const std::string &error_message);

  bool SendAll(ClientSession &session, const std::string &payload);

  // Apply one api-key mutation under the policy lock with rollback on
  // persistence failure. previous_scopes is captured from the policy store
  // before apply and handed to the caller's rollback, so each caller keeps
  // its own restore semantics (POST removes a newly created key when none
  // existed; DELETE restores only a previously existing one). Returns true
  // when the store persisted the mutation. Callers send responses and audit
  // entries after the lock is released.
  bool ApplyApiKeyMutation(
      const std::string &key_hash, const std::function<void()> &apply,
      const std::function<void(const std::optional<std::vector<std::string>> &)>
          &rollback);
  ssize_t Receive(ClientSession &session, char *buffer, std::size_t length);
  void CloseSession(ClientSession &session);

  std::string host_;
  int port_;
  Scheduler *scheduler_;
  std::shared_ptr<ApiKeyAuth> auth_;
  MetricsRegistry *metrics_;
  OIDCValidator *oidc_;
  RateLimiter *rate_limiter_;
  Guardrail *guardrail_;
  AuditLogger *audit_logger_;
  PolicyBackend *policy_store_;
  std::shared_ptr<SpeculativeDecoder> speculative_decoder_;
  mutable std::mutex policy_update_mutex_;
  mutable std::mutex model_selection_mutex_;
  ModelSelectionOptions model_selection_options_;
  std::array<Listener, 2> listeners_;
  int listener_count_{0};
  std::string startup_error_;
  std::atomic<bool> running_{false};
  std::atomic<bool> model_ready_{false};
  std::atomic<PoolRole> role_{PoolRole::kUnified};
  std::atomic<bool> decode_pool_ready_{false};
  bool admission_fail_closed_on_disagg_degraded_{false};
  int readyz_disagg_timeout_debt_threshold_{0};
  int readyz_disagg_timeout_streak_threshold_{3};
#if INFERFLUX_ENABLE_WEBUI
  std::unique_ptr<WebUiRenderer> webui_renderer_;
#endif
  // Mirrors listeners_[0].fd (the plain/primary listener) after Start();
  // -1 before that. Introspection convenience, not a second source of truth.
  std::atomic<int> server_fd_{-1};
#ifdef _WIN32
  bool wsa_initialized_{false};
#endif
  int num_workers_;
  std::vector<std::thread> workers_;
  std::queue<ClientSession> client_queue_;
  std::mutex queue_mutex_;
  // Stop interrupts reads only. The owning worker still drains active
  // responses and closes its descriptor after removing the registration.
  std::unordered_set<int> pending_reads_;
  bool stopping_reads_{false};
  std::condition_variable queue_cv_;

  void WorkerLoop();
};

} // namespace inferflux
