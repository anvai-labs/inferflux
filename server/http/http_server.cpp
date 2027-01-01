#include "server/http/http_server.h"
#include <yaml-cpp/yaml.h>

#include "server/http/completion_payload.h"
#include "server/http/embedding_payload.h"
#include "server/http/model_json.h"

#include "model/model_format.h"
#include "runtime/backends/backend_capabilities.h"
#include "runtime/backends/backend_factory.h"
#include "runtime/backends/cuda/native/dispatch_operator_health.h"
#include "runtime/backends/llama/llama_cpp_backend.h"
#include "runtime/multimodal/image_preprocessor.h"
#include "runtime/string_utils.h"
#include "runtime/text/response_splitter.h"
#include "runtime/thread_name.h"
#include "scheduler/model_selection.h"
#include "server/logging/logger.h"
#include "server/metrics/metrics.h"
#include "server/tracing/span.h"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#define SHUT_RDWR SD_BOTH
#define SHUT_RD SD_RECEIVE
inline int inferflux_close_socket(int fd) { return ::closesocket(fd); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
inline int inferflux_close_socket(int fd) { return ::close(fd); }
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <openssl/err.h>
#include <openssl/ssl.h>

using json = nlohmann::json;

namespace inferflux {

namespace {
// Classify the same exact routes for admission and handler dispatch.
RequestClass ClassifyRequest(const std::string &method,
                             const std::string &path) {
  if (method == "POST") {
    if (path == "/v1/completions" || path == "/v1/chat/completions") {
      return RequestClass::kGeneration;
    }
    if (path == "/v1/embeddings") {
      return RequestClass::kEmbeddings;
    }
  }
  return RequestClass::kOther;
}

// Socket BIO writes can raise SIGPIPE during TLS reads/handshakes as well as
// response writes. Use the per-socket option where available; otherwise block
// only this operation's thread and preserve its mask and pending signal.
class ScopedSocketSignals {
public:
  explicit ScopedSocketSignals(int fd) {
    const int saved_errno = errno;
    (void)fd;
#if defined(SO_NOSIGPIPE)
    // The option remains set for this server-owned socket, including later TLS
    // operations. It does not alter any process-wide signal disposition.
    const int enabled = 1;
    active_ = ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled,
                           sizeof(enabled)) == 0;
#elif !defined(_WIN32)
    (void)fd;
    sigemptyset(&pipe_set_);
    sigaddset(&pipe_set_, SIGPIPE);
    active_ = pthread_sigmask(SIG_BLOCK, &pipe_set_, &previous_mask_) == 0;
    if (active_) {
      sigset_t pending;
      if (sigpending(&pending) != 0) {
        pthread_sigmask(SIG_SETMASK, &previous_mask_, nullptr);
        active_ = false;
      } else {
        previously_pending_ = sigismember(&pending, SIGPIPE) == 1;
      }
    }
#endif
    errno = saved_errno;
  }
  ~ScopedSocketSignals() {
    const int saved_errno = errno;
#if !defined(_WIN32) && !defined(SO_NOSIGPIPE)
    if (active_) {
      sigset_t pending;
      if (!previously_pending_ && sigpending(&pending) == 0 &&
          sigismember(&pending, SIGPIPE) == 1) {
        // A process-directed signal can be consumed by another thread after
        // sigpending. A zero timeout must not leave this worker waiting for it.
        const timespec no_wait{0, 0};
        sigtimedwait(&pipe_set_, nullptr, &no_wait);
      }
      pthread_sigmask(SIG_SETMASK, &previous_mask_, nullptr);
    }
#endif
    errno = saved_errno;
  }
  bool ready() const { return active_; }
  ScopedSocketSignals(const ScopedSocketSignals &) = delete;
  ScopedSocketSignals &operator=(const ScopedSocketSignals &) = delete;

private:
#ifdef _WIN32
  bool active_{true};
#else
  bool active_{false};
#if !defined(SO_NOSIGPIPE)
  bool previously_pending_{false};
  sigset_t pipe_set_{};
  sigset_t previous_mask_{};
#endif
#endif
};

// Kill switch for reasoning separation: when enabled, <think> blocks stay in
// content verbatim (legacy behavior for A/B validation).
bool ReasoningSplitDisabled() {
  static const bool disabled = [] {
    if (const char *env = std::getenv("INFERFLUX_DISABLE_REASONING_SPLIT")) {
      return std::string_view(env) != "0" && std::string_view(env) != "false";
    }
    return false;
  }();
  return disabled;
}

int ParseNonNegativeEnvInt(const char *name, int default_value) {
  const char *raw = std::getenv(name);
  if (!raw || *raw == '\0') {
    return default_value;
  }
  try {
    return std::max(0, std::stoi(raw));
  } catch (const std::exception &) {
    inferflux::log::Warn("http", std::string("Invalid value for ") + name +
                                     ": " + raw + "; using default " +
                                     std::to_string(default_value));
    return default_value;
  }
}

// ParseBoolEnv is provided by runtime/string_utils.h (inferflux::ParseBoolEnv).
// GetHeaderValue is provided by server/http/http_utils.h.

std::string PoolRoleToString(HttpServer::PoolRole role) {
  switch (role) {
  case HttpServer::PoolRole::kPrefill:
    return "prefill";
  case HttpServer::PoolRole::kDecode:
    return "decode";
  case HttpServer::PoolRole::kUnified:
  default:
    return "unified";
  }
}

json OptionalIntToJson(const std::optional<int64_t> &value) {
  return value.has_value() ? json(*value) : json(nullptr);
}

} // namespace

std::string BuildResponse(const std::string &body, int status,
                          std::string_view status_text,
                          const std::string &extra_headers) {
  std::string headers = "HTTP/1.1 " + std::to_string(status) + " " +
                        std::string(status_text) + "\r\n";
  headers += "Content-Type: application/json\r\n";
  headers += "Access-Control-Allow-Origin: *\r\n";
  headers += "Connection: keep-alive\r\n";
  if (!extra_headers.empty()) {
    headers += extra_headers;
  }
  headers += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
  return headers + body;
}

// ChatMessage, Tool, ToolCallResult, CompletionRequestPayload are defined
// in server/http/completion_payload.h.

namespace {

// kKiB/kMiB/kGiB are provided by runtime/string_utils.h (inferflux namespace).

constexpr std::size_t kMaxResponseFormatBytes =
    16ULL * kKiB; // 16 KB cap for schemas/grammars.

} // namespace

// CompletionRequestPayload is defined in server/http/completion_payload.h.

// Model JSON builders (BuildCapabilitiesJson, BuildModelIdentityJson, etc.)
// are defined in server/http/model_json.h/.cpp.

std::string BuildModelNotFoundResponse() {
  return BuildResponse(BuildErrorBody("model_not_found"), 404, "Not Found");
}

bool HasPrefix(const std::string &value, const std::string &prefix) {
  return value.size() >= prefix.size() &&
         value.compare(0, prefix.size(), prefix) == 0;
}

std::string StripPrefix(const std::string &value, const std::string &prefix) {
  if (!HasPrefix(value, prefix)) {
    return value;
  }
  std::string out = value.substr(prefix.size());
  out.erase(out.begin(),
            std::find_if(out.begin(), out.end(),
                         [](unsigned char c) { return !std::isspace(c); }));
  return out;
}

std::string ParseJsonStringField(const std::string &body,
                                 std::string_view field) {
  try {
    const std::string field_name(field);
    auto j = json::parse(body);
    if (j.contains(field_name) && j[field_name].is_string()) {
      return j[field_name].get<std::string>();
    }
  } catch (const json::exception &ex) {
    LogJsonParseFailure("ParseJsonStringField", ex);
  }
  return "";
}

const ModelInfo *FindModelById(const std::vector<ModelInfo> &models,
                               const std::string &model_id) {
  auto it = std::find_if(
      models.begin(), models.end(),
      [&](const ModelInfo &candidate) { return candidate.id == model_id; });
  if (it == models.end()) {
    return nullptr;
  }
  return &(*it);
}

BackendFeatureRequirements
BuildGenerationRequirements(const CompletionRequestPayload &payload,
                            bool speculative_enabled) {
  return BuildGenerationFeatureRequirements(
      payload.stream, payload.logprobs, payload.has_response_format,
      payload.has_images, speculative_enabled && !payload.has_response_format);
}

bool IsDefaultModelAlias(const std::string &model) {
  std::string normalized = model;
  std::transform(
      normalized.begin(), normalized.end(), normalized.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return normalized == "default";
}

CompletionRequestPayload ParseJsonPayload(const std::string &body);

CompletionRequestPayload ParseJsonPayloadForTest(const std::string &body) {
  return ParseJsonPayload(body);
}

CompletionRequestPayload ParseJsonPayload(const std::string &body) {
  CompletionRequestPayload payload;
  if (body.empty()) {
    return payload;
  }
  try {
    auto j = json::parse(body);
    if (j.contains("prompt") && j["prompt"].is_string()) {
      payload.prompt = j["prompt"].get<std::string>();
    }
    if (j.contains("model") && j["model"].is_string()) {
      payload.model = j["model"].get<std::string>();
    }
    if (j.contains("session_id") && j["session_id"].is_string()) {
      payload.session_id = j["session_id"].get<std::string>();
    }
    if (j.contains("client_request_id") && j["client_request_id"].is_string()) {
      payload.client_request_id = j["client_request_id"].get<std::string>();
    }
    if (j.contains("max_tokens") && j["max_tokens"].is_number_integer()) {
      payload.max_tokens = j["max_tokens"].get<int>();
    }
    // OpenAI newer API alias for max_tokens.
    if (j.contains("max_completion_tokens") &&
        j["max_completion_tokens"].is_number_integer()) {
      payload.max_tokens = j["max_completion_tokens"].get<int>();
    }
    if (j.contains("stream") && j["stream"].is_boolean()) {
      payload.stream = j["stream"].get<bool>();
    }
    // OpenAI logprobs:
    //  Chat: logprobs (bool) + top_logprobs (int, 1-20)
    //  Completions: logprobs (int, 0-5) — treat as top_logprobs count
    if (j.contains("logprobs")) {
      auto &lp = j["logprobs"];
      if (lp.is_boolean()) {
        payload.logprobs = lp.get<bool>();
      } else if (lp.is_number_integer()) {
        int n = lp.get<int>();
        if (n > 0) {
          payload.logprobs = true;
          payload.top_logprobs = std::min(n, 20);
        }
      }
    }
    if (j.contains("top_logprobs") && j["top_logprobs"].is_number_integer()) {
      int n = j["top_logprobs"].get<int>();
      payload.top_logprobs = std::min(std::max(n, 0), 20);
      if (payload.top_logprobs > 0) {
        payload.logprobs = true;
      }
    }
    if (j.contains("temperature") && j["temperature"].is_number()) {
      payload.temperature = j["temperature"].get<float>();
    }
    if (j.contains("top_p") && j["top_p"].is_number()) {
      payload.top_p = j["top_p"].get<float>();
    }
    if (j.contains("top_k") && j["top_k"].is_number_integer()) {
      payload.top_k = j["top_k"].get<int>();
    }
    if (j.contains("min_p") && j["min_p"].is_number()) {
      payload.min_p = j["min_p"].get<float>();
    }
    if (j.contains("frequency_penalty") && j["frequency_penalty"].is_number()) {
      payload.frequency_penalty = j["frequency_penalty"].get<float>();
    }
    if (j.contains("presence_penalty") && j["presence_penalty"].is_number()) {
      payload.presence_penalty = j["presence_penalty"].get<float>();
    }
    if (j.contains("repetition_penalty") &&
        j["repetition_penalty"].is_number()) {
      payload.repetition_penalty = j["repetition_penalty"].get<float>();
    }
    if (j.contains("seed") && j["seed"].is_number_integer()) {
      payload.seed = j["seed"].get<uint32_t>();
    }
    // OpenAI `logit_bias` parameter: map token IDs to bias values.
    // Bias values should be between -100 and 100.
    if (j.contains("logit_bias") && j["logit_bias"].is_object()) {
      for (auto &[key, value] : j["logit_bias"].items()) {
        if (value.is_number()) {
          int token_id = std::stoi(key);
          float bias = value.get<float>();
          // Clamp bias to OpenAI's allowed range [-100, 100]
          bias = std::max(-100.0f, std::min(100.0f, bias));
          payload.logit_bias[token_id] = bias;
        }
      }
    }
    // OpenAI-compatible: response_format controls structured output.
    if (j.contains("response_format") && j["response_format"].is_object()) {
      auto &rf = j["response_format"];
      if (rf.contains("type") && rf["type"].is_string()) {
        payload.has_response_format = true;
        payload.response_format_type = rf["type"].get<std::string>();
        auto type = payload.response_format_type;

        if (type == "json_object" || type == "json_schema") {
          payload.json_mode = true;
          if (rf.contains("schema")) {
            payload.response_format_schema = rf["schema"].dump();
          }
          if (rf.contains("json_schema")) {
            const auto &js = rf["json_schema"];
            if (js.is_object() && js.contains("schema") &&
                js["schema"].is_object() &&
                (js.contains("name") || js.contains("strict"))) {
              // OpenAI contract: json_schema is a wrapper {name, schema,
              // strict}; only the inner schema object converts to a grammar.
              // Converting the wrapper itself yields a no-op "any JSON"
              // grammar (no type/properties keywords) that silently fails to
              // constrain generation. The name/strict markers distinguish a
              // real wrapper from a bare inlined schema that happens to
              // define a "schema" property of its own.
              payload.response_format_schema = js["schema"].dump();
            } else if (js.is_object()) {
              // Bare inlined schema (no wrapper markers). Unknown keywords
              // are ignored by JSON Schema, so an object carrying a "schema"
              // property stays a valid schema in its own right.
              payload.response_format_schema = js.dump();
            } else {
              payload.response_format_ok = false;
              payload.response_format_error =
                  "response_format json_schema.schema must be a JSON object";
            }
          }
          if (payload.response_format_schema.size() > kMaxResponseFormatBytes) {
            payload.response_format_ok = false;
            payload.response_format_error =
                "response_format schema exceeds 16KB limit";
          }
          if (type == "json_schema" && payload.response_format_schema.empty()) {
            payload.response_format_ok = false;
            payload.response_format_error =
                "response_format json_schema requires a schema definition";
          }
        } else if (type == "grammar") {
          if (rf.contains("grammar") && rf["grammar"].is_string()) {
            payload.response_format_grammar = rf["grammar"].get<std::string>();
            if (payload.response_format_grammar.size() >
                kMaxResponseFormatBytes) {
              payload.response_format_ok = false;
              payload.response_format_error =
                  "response_format grammar exceeds 16KB limit";
            }
          } else {
            payload.response_format_ok = false;
            payload.response_format_error =
                "response_format grammar missing 'grammar' string";
          }
          if (rf.contains("root") && rf["root"].is_string()) {
            payload.response_format_root = rf["root"].get<std::string>();
          }
        } else if (type == "text" || type.empty()) {
          payload.has_response_format = false; // treat as default behavior.
        } else {
          payload.response_format_ok = false;
          payload.response_format_error =
              "Unsupported response_format.type '" + type + "'";
        }
      } else {
        payload.response_format_ok = false;
        payload.response_format_error = "response_format.type must be a string";
      }
    }
    if (j.contains("messages") && j["messages"].is_array()) {
      for (const auto &msg : j["messages"]) {
        ChatMessage m;
        if (msg.contains("role") && msg["role"].is_string()) {
          m.role = msg["role"].get<std::string>();
        }
        if (msg.contains("content")) {
          if (msg["content"].is_string()) {
            m.content = msg["content"].get<std::string>();
          } else if (msg["content"].is_array()) {
            // §2.2: OpenAI multipart content — extract text and image_url
            // parts.
            auto mm =
                ImagePreprocessor::ProcessContentArray(msg["content"].dump());
            m.content = mm.text;
            if (!mm.images.empty()) {
              payload.has_images = true;
              for (auto &img : mm.images) {
                payload.images.push_back(std::move(img));
              }
            }
          }
        }
        if (!m.role.empty() || !m.content.empty()) {
          payload.messages.push_back(std::move(m));
        }
      }
    }
    // §2.3: parse tool definitions.
    if (j.contains("tools") && j["tools"].is_array()) {
      payload.has_tool_schema = true;
      for (const auto &t : j["tools"]) {
        if (!t.is_object())
          continue;
        Tool tool;
        if (t.contains("type") && t["type"].is_string()) {
          tool.type = t["type"].get<std::string>();
        }
        if (t.contains("function") && t["function"].is_object()) {
          const auto &f = t["function"];
          if (f.contains("name") && f["name"].is_string()) {
            tool.function.name = f["name"].get<std::string>();
          }
          if (f.contains("description") && f["description"].is_string()) {
            tool.function.description = f["description"].get<std::string>();
          }
          if (f.contains("parameters")) {
            tool.function.parameters = f["parameters"];
          }
        }
        if (!tool.function.name.empty()) {
          if (payload.first_tool_name.empty()) {
            payload.first_tool_name = tool.function.name;
          }
          payload.tools.push_back(std::move(tool));
        }
      }
    }
    if (j.contains("tool_choice")) {
      if (j["tool_choice"].is_string()) {
        payload.tool_choice = j["tool_choice"].get<std::string>();
      } else if (j["tool_choice"].is_object()) {
        // {"type":"function","function":{"name":"..."}} — required + specific
        // fn.
        payload.tool_choice = "required";
        const auto &tc = j["tool_choice"];
        if (tc.contains("function") && tc["function"].is_object() &&
            tc["function"].contains("name") &&
            tc["function"]["name"].is_string()) {
          payload.tool_choice_function =
              tc["function"]["name"].get<std::string>();
        }
      }
    }
    // `stop`: string or array of strings (up to 4).
    if (j.contains("stop")) {
      if (j["stop"].is_string()) {
        payload.stop.push_back(j["stop"].get<std::string>());
      } else if (j["stop"].is_array()) {
        for (const auto &s : j["stop"]) {
          if (s.is_string() && !s.get<std::string>().empty()) {
            payload.stop.push_back(s.get<std::string>());
            if (payload.stop.size() >= 4)
              break;
          }
        }
      }
    }
    // stream_options.include_usage: emit token counts in a final SSE chunk.
    if (j.contains("stream_options") && j["stream_options"].is_object()) {
      const auto &so = j["stream_options"];
      if (so.contains("include_usage") && so["include_usage"].is_boolean()) {
        payload.stream_include_usage = so["include_usage"].get<bool>();
      }
    }
    // `n`: number of completions to return (1-10).
    if (j.contains("n") && j["n"].is_number_integer()) {
      payload.n = std::min(std::max(j["n"].get<int>(), 1), 10);
    }
    // `best_of`: generate this many completions, return top n (best_of >= n).
    if (j.contains("best_of") && j["best_of"].is_number_integer()) {
      payload.best_of = std::min(std::max(j["best_of"].get<int>(), 1), 20);
    }
    // Enforce best_of >= n (clamp up rather than error at parse time).
    if (payload.best_of < payload.n) {
      payload.best_of = payload.n;
    }
  } catch (const json::exception &ex) {
    LogJsonParseFailure("ParseJsonPayload", ex);
    // Return defaults on parse failure.
  }
  return payload;
}

// /v1/tokenize (W6, three-way co-design): exact token counts for a prompt
// or prompt list, using the resolved model's tokenizer — no generation, no
// KV state. Input parsing mirrors /v1/embeddings (string or array of
// strings; non-string array items skipped).
TokenizeRequest ParseTokenizeRequest(const std::string &body) {
  TokenizeRequest req;
  if (body.empty()) {
    req.error = "request body is required";
    return req;
  }
  try {
    auto j = json::parse(body);
    if (j.contains("model") && j["model"].is_string()) {
      req.model = j["model"].get<std::string>();
    }
    if (j.contains("input")) {
      if (j["input"].is_string()) {
        req.inputs.push_back(j["input"].get<std::string>());
      } else if (j["input"].is_array()) {
        for (const auto &item : j["input"]) {
          if (item.is_string()) {
            req.inputs.push_back(item.get<std::string>());
          }
        }
      }
    }
  } catch (const json::exception &ex) {
    LogJsonParseFailure("tokenize.post", ex);
    req.error = "invalid JSON body";
    return req;
  }
  if (req.inputs.empty()) {
    req.error = "input is required";
    return req;
  }
  req.ok = true;
  return req;
}

// Response carries one count per input (same order) plus their sum, so a
// single call can price a whole batched request.
std::string BuildTokenizeBody(const std::string &model,
                              const std::vector<int> &token_counts) {
  json j;
  j["object"] = "tokenize";
  j["model"] = model;
  json tokens = json::array();
  int total = 0;
  for (int count : token_counts) {
    tokens.push_back(count);
    total += count;
  }
  j["tokens"] = tokens;
  j["input_tokens"] = total;
  return SerializeJsonUtf8Safe(j);
}

TokenizeRequest ParseTokenizeRequestForTest(const std::string &body) {
  return ParseTokenizeRequest(body);
}

std::string BuildTokenizeBodyForTest(const std::string &model,
                                     const std::vector<int> &token_counts) {
  return BuildTokenizeBody(model, token_counts);
}

std::string FlattenMessages(const std::vector<ChatMessage> &messages) {
  std::string prompt;
  for (const auto &message : messages) {
    if (!prompt.empty()) {
      prompt.append("\n");
    }
    std::string role = message.role.empty() ? "user" : message.role;
    prompt.append(role);
    prompt.append(": ");
    prompt.append(message.content);
  }
  return prompt;
}

// §2.3: builds a system-level preamble that teaches the model the tool-call
// protocol.
std::string BuildToolSystemPrompt(const std::vector<Tool> &tools,
                                  const std::string &required_function = {}) {
  std::string s = "You have access to the following tools:\n\n";
  for (const auto &t : tools) {
    s += "- " + t.function.name;
    if (!t.function.description.empty()) {
      s += ": " + t.function.description;
    }
    s += "\n";
    if (!t.function.parameters.is_null() && !t.function.parameters.empty()) {
      s += "  Parameters: " + t.function.parameters.dump() + "\n";
    }
  }
  s += "\nWhen you want to call a tool, respond with ONLY this JSON (no other "
       "text):\n";
  s +=
      "{\"tool_call\":{\"name\":\"<function_name>\",\"arguments\":{<args>}}}\n";
  if (!required_function.empty()) {
    s +=
        "\nYou MUST call the function named '" + required_function +
        "'. Do not call any other function and do not respond with plain text.";
  }
  return s;
}

// §2.3: multi-format tool call detection.
//
// Recognised output formats (model-native):
//   1. InferFlux preamble format  :
//   {"tool_call":{"name":"...","arguments":{...}}}
//   2. OpenAI-style / Generic JSON: {"name":"...","arguments":{...}}
//   3. Hermes / Llama-3.1 XML     :
//   <tool_call>{"name":"...","arguments":{...}}</tool_call>
//   4. Mistral                    : [TOOL_CALLS]
//   [{"name":"...","arguments":{...}}]
//
// Returns the first detected tool call or an empty result.

// Build logprobs JSON for one result (shared helper).
// Chat format: {"content":[...]}; completions format: {tokens, token_logprobs,
// top_logprobs}.
static json BuildLogprobsJson(const InferenceResult &result, bool chat_mode) {
  if (result.logprobs.empty())
    return nullptr;
  if (chat_mode) {
    json content = json::array();
    for (const auto &tlp : result.logprobs) {
      json top_arr = json::array();
      for (const auto &[alt_tok, alt_lp] : tlp.top_logprobs) {
        std::vector<int> alt_bytes;
        alt_bytes.reserve(alt_tok.size());
        for (unsigned char c : alt_tok)
          alt_bytes.push_back(static_cast<int>(c));
        top_arr.push_back(
            {{"token", alt_tok}, {"logprob", alt_lp}, {"bytes", alt_bytes}});
      }
      content.push_back({{"token", tlp.token},
                         {"logprob", tlp.logprob},
                         {"bytes", tlp.bytes},
                         {"top_logprobs", top_arr}});
    }
    return {{"content", content}};
  } else {
    json tokens_arr = json::array();
    json token_logprobs_arr = json::array();
    json top_logprobs_arr = json::array();
    for (const auto &tlp : result.logprobs) {
      tokens_arr.push_back(tlp.token);
      token_logprobs_arr.push_back(tlp.logprob);
      json alt_map = json::object();
      for (const auto &[alt_tok, alt_lp] : tlp.top_logprobs)
        alt_map[alt_tok] = alt_lp;
      top_logprobs_arr.push_back(alt_map);
    }
    return {{"tokens", tokens_arr},
            {"token_logprobs", token_logprobs_arr},
            {"top_logprobs", top_logprobs_arr}};
  }
}

// Process-wide monotonic completion-id sequence. Shared by the buffered
// body builder below and the streaming setup in HandleClient so every
// completion id on every path is unique within the process (epoch-ms plus
// this counter; ids are correlation handles, not durable keys).
std::atomic<uint64_t> completion_seq{0};

// Multi-result overload: used when n>1 or best_of>1.
// total_completion_tokens covers all generated completions (including
// best_of candidates not returned), matching OpenAI's usage counting.
std::string BuildCompletionBody(
    const std::vector<InferenceResult> &results, int total_completion_tokens,
    const CompletionRequestPayload &request, bool chat_mode,
    const std::vector<ToolCallExtraction> &tool_calls,
    const std::string &reasoning_content = {}, int reasoning_tokens = 0,
    ChatTemplateFamily chat_template_family = ChatTemplateFamily::kChatML) {
  auto now = std::chrono::system_clock::now();
  auto ts =
      std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch())
          .count();
  std::string id_prefix = chat_mode ? "chatcmpl-" : "cmpl-";
  int prompt_toks = results.empty() ? 0 : results[0].prompt_tokens;

  // Unique per call: epoch-ms alone collides for concurrent requests, so a
  // process-wide monotonic counter disambiguates (and survives same-ms
  // bursts). Restart repeats are acceptable — ids are correlation handles,
  // not durable keys. The counter is file-scoped so the streaming path
  // (HandleClient) draws from the same sequence — a seconds-resolution id
  // there collided for concurrent streams starting in the same second.
  const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          now.time_since_epoch())
                          .count();

  json j;
  j["id"] = id_prefix + std::to_string(now_ms) + "-" +
            std::to_string(completion_seq.fetch_add(1) + 1);
  j["object"] = chat_mode ? "chat.completion" : "text_completion";
  j["created"] = ts;
  // Resolved model: report what actually served (capability fallback can
  // change it); fall back to the request string when unavailable.
  if (!results.empty() && !results[0].model_id.empty()) {
    j["model"] = results[0].model_id;
  } else {
    j["model"] = request.model;
  }
  if (!request.client_request_id.empty()) {
    // Echo the caller's correlation id (header x-inferflux-client-request-id)
    // so gateways can join request and response without guessing.
    j["client_request_id"] = request.client_request_id;
  }
  j["usage"] = {{"prompt_tokens", prompt_toks},
                {"completion_tokens", total_completion_tokens},
                {"total_tokens", prompt_toks + total_completion_tokens}};
  // Per-request cache split and timings. cached_tokens is always emitted —
  // an explicit 0 on a miss — and prompt_tokens stays inclusive of the cached
  // portion; consumers derive fresh input as prompt − cached. All choices
  // share one prompt, so results[0] carries the request-level numbers.
  int cached_toks = 0;
  double duration_ms = -1.0;
  double ttft_ms = -1.0;
  if (!results.empty()) {
    cached_toks = results[0].cached_prompt_tokens;
    duration_ms = results[0].duration_ms;
    ttft_ms = results[0].time_to_first_token_ms;
  }
  j["usage"]["prompt_tokens_details"] = {{"cached_tokens", cached_toks}};
  if (duration_ms >= 0.0) {
    j["usage"]["duration_ms"] = duration_ms;
  }
  if (ttft_ms >= 0.0) {
    j["usage"]["time_to_first_token_ms"] = ttft_ms;
  }

  // Reasoning separation: split <think> blocks out of each result's
  // completion so the user-facing content is clean and the reasoning rides
  // in its own response field. No-op when the model emits no <think> tag.
  int reasoning_tokens_total = 0;

  json choices = json::array();
  for (int i = 0; i < static_cast<int>(results.size()); ++i) {
    std::string per_result_content = results[i].completion;
    std::string per_result_reasoning;
    if (chat_mode && !ReasoningSplitDisabled()) {
      auto parts =
          ResponseSplitter::Split(chat_template_family, results[i].completion);
      per_result_content = std::move(parts.content);
      per_result_reasoning = std::move(parts.reasoning);
      reasoning_tokens_total +=
          static_cast<int>(per_result_reasoning.size() > 0 ? 1 : 0);
    }
    if (per_result_reasoning.empty() && i == 0 && !reasoning_content.empty()) {
      // Caller pre-split the completion (streaming handler) and passed the
      // reasoning in; the internal split above found nothing left to strip.
      per_result_reasoning = reasoning_content;
    }
    auto choice = json::array();
    (void)choice;
    json choice_json;
    if (chat_mode) {
      const auto empty_extraction = ToolCallExtraction{};
      const auto &ex = (i < static_cast<int>(tool_calls.size()))
                           ? tool_calls[i]
                           : empty_extraction;
      const auto &tcs = ex.calls;
      json message = {{"role", "assistant"}};
      if (!tcs.empty()) {
        // Non-streaming tool calls ride message.tool_calls with finish_reason
        // "tool_calls", mirroring the streaming emitter
        // (BuildToolCallStreamChunks) and the OpenAI chat shape. The tool-call
        // text is removed from visible content; anything the model wrote
        // around it stays in content (null when the completion was purely
        // tool calls).
        json tc_arr = json::array();
        for (const auto &tc : tcs) {
          tc_arr.push_back(BuildToolCallEntry(tc, std::nullopt));
        }
        message["tool_calls"] = std::move(tc_arr);
        message["content"] =
            ex.remaining_text.empty() ? json(nullptr) : json(ex.remaining_text);
      } else {
        message["content"] = per_result_content;
      }
      if (!per_result_reasoning.empty()) {
        message["reasoning_content"] = per_result_reasoning;
      }
      choice_json = {{"index", i},
                     {"message", std::move(message)},
                     {"logprobs", json::object()},
                     {"finish_reason",
                      !tcs.empty() ? std::string("tool_calls")
                                   : std::string(results[i].finish_reason_length
                                                     ? "length"
                                                     : "stop")}};
    } else {
      choice_json = {{"index", i},
                     {"text", per_result_content},
                     {"finish_reason",
                      results[i].finish_reason_length ? "length" : "stop"}};
    }
    choices.push_back(std::move(choice_json));
  }
  j["choices"] = choices;
  // Reasoning token count: the internal per-result split is authoritative
  // (piece-classified); fall back to the caller-supplied count when the
  // completion arrived pre-split.
  const int effective_reasoning_tokens =
      reasoning_tokens_total > 0 ? reasoning_tokens_total : reasoning_tokens;
  if (effective_reasoning_tokens > 0) {
    j["usage"]["completion_tokens_details"] = {
        {"reasoning_tokens", effective_reasoning_tokens}};
  }
  return SerializeJsonUtf8Safe(j);
}

// Single-result overload: preserves the original call sites unchanged.
std::string BuildCompletionBody(
    const InferenceResult &result, const CompletionRequestPayload &request,
    bool chat_mode, ToolCallExtraction extraction = {},
    const std::string &reasoning_content = {}, int reasoning_tokens = 0,
    ChatTemplateFamily chat_template_family = ChatTemplateFamily::kChatML) {
  return BuildCompletionBody(
      std::vector<InferenceResult>{result}, result.completion_tokens, request,
      chat_mode, std::vector<ToolCallExtraction>{std::move(extraction)},
      reasoning_content, reasoning_tokens, chat_template_family);
}

std::string BuildErrorBody(const std::string &error) {
  // OpenAI-style error envelope: SDK clients expect
  // error.message/type/code; the specific code doubles as the legacy
  // machine-readable tag (e.g. "rate_limited", "policy_persist_failed").
  return json({{"error",
                {{"message", error},
                 {"type", "inferflux_error"},
                 {"code", error}}}})
      .dump();
}

std::vector<std::string> SplitForStreaming(const std::string &text) {
  std::vector<std::string> chunks;
  std::string current;
  for (char c : text) {
    current.push_back(c);
    if (std::isspace(static_cast<unsigned char>(c))) {
      chunks.push_back(current);
      current.clear();
    }
  }
  if (!current.empty()) {
    chunks.push_back(current);
  }
  if (chunks.empty()) {
    chunks.push_back(text);
  }
  return chunks;
}

// JSON string escaping for the fast streaming frame builder. Only the two
// characters JSON mandates plus control chars need escaping; UTF-8 payload
// passes through untouched.
void AppendJsonEscaped(std::string &out, std::string_view text) {
  for (unsigned char c : text) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20) {
        char buf[7];
        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
        out += buf;
      } else {
        out += static_cast<char>(c);
      }
    }
  }
}

// Fixed-schema chat.completion.chunk delta frame without nlohmann — the
// per-token json build/dump showed up as measurable server overhead at
// decode rates. Produces byte-identical framing to BuildStreamChunk for
// plain content deltas (no logprobs).
std::string BuildStreamChunkFast(const std::string &id, std::string_view model,
                                 std::time_t ts, std::string_view content,
                                 bool chat_mode = true) {
  std::string out;
  out.reserve(content.size() + model.size() + id.size() + 128);
  out += "{\"id\":\"";
  AppendJsonEscaped(out, id);
  out += chat_mode ? "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   : "\",\"object\":\"text_completion\",\"created\":";
  out += std::to_string(ts);
  out += ",\"model\":\"";
  AppendJsonEscaped(out, model);
  out += chat_mode ? "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                   : "\",\"choices\":[{\"index\":0,\"text\":\"";
  AppendJsonEscaped(out, content);
  out += chat_mode ? "\"},\"finish_reason\":null}]}"
                   : "\",\"logprobs\":null,\"finish_reason\":null}]}";
  return "data: " + out + "\n\n";
}

// Streaming reasoning delta (#W1): same framing as BuildStreamChunkFast but
// the piece rides in delta.reasoning_content so OpenAI-compatible reasoning
// consumers can separate it from user-visible content.
std::string BuildStreamReasoningChunkFast(const std::string &id,
                                          std::string_view model,
                                          std::time_t ts,
                                          std::string_view reasoning) {
  std::string out;
  out.reserve(reasoning.size() + model.size() + id.size() + 128);
  out += "{\"id\":\"";
  AppendJsonEscaped(out, id);
  out += "\",\"object\":\"chat.completion.chunk\",\"created\":";
  out += std::to_string(ts);
  out += ",\"model\":\"";
  AppendJsonEscaped(out, model);
  out += "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"";
  AppendJsonEscaped(out, reasoning);
  out += "\"},\"finish_reason\":null}]}";
  return "data: " + out + "\n\n";
}

// Batches several generated pieces into one SSE frame. Stop-string trimming
// happens upstream (ApplyStop in the executor) so pieces arriving here are
// already safe to emit; batching only changes frame granularity, not bytes.
// Defaults preserve today's one-frame-per-piece behavior; raise
// INFERFLUX_SERVER_SSE_FLUSH_TOKENS / _BYTES to amortize socket writes and
// JSON framing.
struct SseStreamChunker {
  bool chat_mode{true};
  int flush_tokens{1};
  std::size_t flush_bytes{4096};

  std::string buf;
  int pieces_in_buf{0};

  static SseStreamChunker FromEnv() {
    SseStreamChunker c;
    if (const char *t = std::getenv("INFERFLUX_SERVER_SSE_FLUSH_TOKENS")) {
      c.flush_tokens = std::max(1, std::atoi(t));
    }
    if (const char *b = std::getenv("INFERFLUX_SERVER_SSE_FLUSH_BYTES")) {
      c.flush_bytes = std::max<size_t>(1, static_cast<size_t>(std::atoll(b)));
    }
    return c;
  }

  void Append(std::string_view piece) {
    buf += piece;
    ++pieces_in_buf;
  }

  bool ShouldFlush() const {
    return pieces_in_buf >= flush_tokens || buf.size() >= flush_bytes;
  }

  bool Empty() const { return buf.empty(); }

  std::string TakeFrame(const std::string &id, std::string_view model,
                        std::time_t ts) {
    std::string frame = BuildStreamChunkFast(
        id, model, ts, buf.empty() ? std::string_view() : std::string_view(buf),
        chat_mode);
    buf.clear();
    pieces_in_buf = 0;
    return frame;
  }
};

// `logprob` is non-null when the caller collected per-token logprobs (i.e.
// the request had logprobs=true with streaming).  Ignored on finish chunks.
std::string BuildStreamChunk(const std::string &id, std::string_view model,
                             std::time_t ts, const std::string &content,
                             bool finish,
                             std::string_view finish_reason = "stop",
                             const TokenLogprob *logprob = nullptr,
                             bool chat_mode = true) {
  json j;
  j["id"] = id;
  j["object"] = chat_mode ? "chat.completion.chunk" : "text_completion";
  j["created"] = ts;
  j["model"] = model;

  if (!chat_mode) {
    json choice = {{"index", 0},
                   {"text", finish ? "" : content},
                   {"logprobs", nullptr},
                   {"finish_reason", nullptr}};
    if (finish) {
      choice["finish_reason"] = finish_reason;
    } else if (logprob != nullptr) {
      InferenceResult result;
      result.logprobs.push_back(*logprob);
      choice["logprobs"] = BuildLogprobsJson(result, false);
    }
    j["choices"] = json::array({choice});
    return "data: " + SerializeJsonUtf8Safe(j) + "\n\n";
  }
  if (finish) {
    j["choices"] = json::array({{{"index", 0},
                                 {"delta", json::object()},
                                 {"finish_reason", finish_reason}}});
  } else {
    json choice = {{"index", 0},
                   {"delta", {{"content", content}}},
                   {"finish_reason", nullptr}};
    if (logprob != nullptr) {
      // Per-token logprob in OpenAI streaming format.
      json top_arr = json::array();
      for (const auto &[alt_tok, alt_lp] : logprob->top_logprobs) {
        std::vector<int> alt_bytes;
        for (unsigned char c : alt_tok)
          alt_bytes.push_back(static_cast<int>(c));
        top_arr.push_back(
            {{"token", alt_tok}, {"logprob", alt_lp}, {"bytes", alt_bytes}});
      }
      choice["logprobs"] = {
          {"content", json::array({{{"token", logprob->token},
                                    {"logprob", logprob->logprob},
                                    {"bytes", logprob->bytes},
                                    {"top_logprobs", top_arr}}})}};
    }
    j["choices"] = json::array({choice});
  }
  return "data: " + SerializeJsonUtf8Safe(j) + "\n\n";
}

std::string BuildStreamChunkForTest(const std::string &content,
                                    const TokenLogprob *logprob,
                                    bool chat_mode) {
  return BuildStreamChunk(chat_mode ? "chatcmpl-test" : "cmpl-test",
                          "test-model", 0, content, false, "stop", logprob,
                          chat_mode);
}

std::string BuildStreamChunkFastForTest(const std::string &content,
                                        bool chat_mode) {
  return BuildStreamChunkFast(chat_mode ? "chatcmpl-test" : "cmpl-test",
                              "test-model", 0, content, chat_mode);
}

// §2.3: emit SSE delta sequence for a streaming tool call response.
// Sequence per OpenAI spec:
//   1. role=assistant, content=null
//   2. tool_calls[0] with id + type + function.name + empty arguments
//   3. tool_calls[0] function.arguments (full JSON string)
//   4. finish_reason=tool_calls, empty delta

std::string BuildApiKeysPayload(const std::vector<PolicyKeyEntry> &keys) {
  json arr = json::array();
  for (const auto &k : keys) {
    arr.push_back({{"key", k.key}, {"scopes", k.scopes}});
  }
  return json({{"api_keys", arr}}).dump();
}

// Build an SSL_CTX for a PEM certificate/key pair. Returns nullptr and fills
// *error on failure. check_key_match additionally verifies the key belongs to
// the certificate (used by the dedicated HTTPS listener, which must fail
// closed rather than discover the mismatch on a client handshake).
static SSL_CTX *BuildSslCtx(const std::string &cert_path,
                            const std::string &key_path, bool check_key_match,
                            std::string *error) {
  SSL_load_error_strings();
  OpenSSL_add_ssl_algorithms();
  // Append the OpenSSL error queue's top entry: without it a failed key load
  // is indistinguishable from a truncated file, a passphrase, or a format
  // the linked TLS library cannot read.
  auto last_error = [] {
    const unsigned long code = ERR_get_error();
    char buf[256];
    ERR_error_string_n(code, buf, sizeof(buf));
    return std::string(buf);
  };
  SSL_CTX *ctx = SSL_CTX_new(TLS_server_method());
  if (!ctx) {
    *error = "failed to initialize TLS context";
    return nullptr;
  }
  SSL_CTX_set_ecdh_auto(ctx, 1);
  if (SSL_CTX_use_certificate_file(ctx, cert_path.c_str(), SSL_FILETYPE_PEM) <=
      0) {
    *error = "failed to load TLS certificate " + cert_path + " (" +
             last_error() + ")";
    SSL_CTX_free(ctx);
    return nullptr;
  }
  if (SSL_CTX_use_PrivateKey_file(ctx, key_path.c_str(), SSL_FILETYPE_PEM) <=
      0) {
    *error = "failed to load TLS key " + key_path + " (" + last_error() + ")";
    SSL_CTX_free(ctx);
    return nullptr;
  }
  if (check_key_match && SSL_CTX_check_private_key(ctx) != 1) {
    *error = "private key does not match certificate " + cert_path;
    SSL_CTX_free(ctx);
    return nullptr;
  }
  return ctx;
}

HttpServer::HttpServer(std::string host, int port, Scheduler *scheduler,
                       std::shared_ptr<ApiKeyAuth> auth,
                       MetricsRegistry *metrics, OIDCValidator *oidc,
                       RateLimiter *rate_limiter, Guardrail *guardrail,
                       AuditLogger *audit_logger, PolicyBackend *policy_store,
                       std::shared_ptr<SpeculativeDecoder> speculative_decoder,
                       const TlsConfig &tls_config, int num_workers,
                       const ModelSelectionOptions &model_selection_options)
    : host_(std::move(host)), port_(port), scheduler_(scheduler),
      auth_(std::move(auth)), metrics_(metrics), oidc_(oidc),
      rate_limiter_(rate_limiter), guardrail_(guardrail),
      audit_logger_(audit_logger), policy_store_(policy_store),
      speculative_decoder_(std::move(speculative_decoder)),
      model_selection_options_(model_selection_options),
      num_workers_(num_workers > 0 ? num_workers : 4) {
  admission_fail_closed_on_disagg_degraded_ =
      ParseBoolEnv("INFERFLUX_ADMISSION_FAIL_CLOSED_ON_DISAGG_DEGRADED", false);
  readyz_disagg_timeout_streak_threshold_ = ParseNonNegativeEnvInt(
      "INFERFLUX_READYZ_DISAGG_TIMEOUT_STREAK_THRESHOLD", 3);
  readyz_disagg_timeout_debt_threshold_ =
      ParseNonNegativeEnvInt("INFERFLUX_READYZ_DISAGG_TIMEOUT_DEBT_THRESHOLD",
                             readyz_disagg_timeout_streak_threshold_ > 0
                                 ? readyz_disagg_timeout_streak_threshold_ * 2
                                 : 0);
#if INFERFLUX_ENABLE_WEBUI
  webui_renderer_ = std::make_unique<WebUiRenderer>();
#endif
  if (tls_config.port > 0) {
    // Dedicated-listener mode: the main listener stays plain HTTP (loopback
    // gateway hop) and HTTPS is served separately. This is an explicit
    // operator contract, so certificate problems fail closed at Start()
    // instead of silently downgrading to HTTP.
    if (tls_config.enabled) {
      inferflux::log::Warn(
          "http", "tls.enabled is ignored when tls.port is set; the main "
                  "listener stays plain HTTP and HTTPS is served on tls.port");
    }
    if (tls_config.cert_path.empty() || tls_config.key_path.empty()) {
      startup_error_ =
          "tls.port requires tls.cert_path and tls.key_path; refusing to "
          "start without a certificate";
      inferflux::log::Error("http", startup_error_);
      return;
    }
    std::string error;
    SSL_CTX *ctx = BuildSslCtx(tls_config.cert_path, tls_config.key_path,
                               /*check_key_match=*/true, &error);
    if (!ctx) {
      startup_error_ = "https listener: " + error;
      inferflux::log::Error("http", startup_error_);
      return;
    }
    Listener &http = listeners_[0];
    listener_count_ = 2;
    http.name = "http";
    http.bind_host = host_;
    http.port = port_;
    Listener &https = listeners_[1];
    https.name = "https";
    https.bind_host =
        tls_config.bind_host.empty() ? "0.0.0.0" : tls_config.bind_host;
    https.port = tls_config.port;
    https.ssl_ctx = ctx;
    std::cout << "[http] plain listener " << http.bind_host << ":" << port_
              << "; HTTPS listener " << https.bind_host << ":"
              << tls_config.port << " using cert=" << tls_config.cert_path
              << std::endl;
  } else if (tls_config.enabled) {
    // Legacy same-port mode: TLS wraps the main listener; certificate
    // problems keep the historical silent fallback to plain HTTP — the
    // listener MUST still be configured, or Start() would bind nothing and
    // leave a zombie process that serves no port at all.
    listener_count_ = 1;
    Listener &http = listeners_[0];
    http.name = "http";
    http.bind_host = host_;
    http.port = port_;
    if (tls_config.cert_path.empty() || tls_config.key_path.empty()) {
      inferflux::log::Warn(
          "http", "TLS enabled without cert/key; falling back to HTTP");
    } else {
      std::string error;
      SSL_CTX *ctx = BuildSslCtx(tls_config.cert_path, tls_config.key_path,
                                 /*check_key_match=*/false, &error);
      if (!ctx) {
        inferflux::log::Error("http", error + "; falling back to HTTP");
      } else {
        http.ssl_ctx = ctx;
        std::cout << "[http] TLS enabled using cert=" << tls_config.cert_path
                  << std::endl;
      }
    }
  } else {
    listener_count_ = 1;
    Listener &http = listeners_[0];
    http.name = "http";
    http.bind_host = host_;
    http.port = port_;
  }
}

HttpServer::~HttpServer() {
  Stop();
  for (int i = 0; i < listener_count_; ++i) {
    if (listeners_[i].ssl_ctx) {
      SSL_CTX_free(listeners_[i].ssl_ctx);
      listeners_[i].ssl_ctx = nullptr;
    }
  }
}

HttpServer::ReadyStatus HttpServer::EvaluateReadyStatus() const {
  ReadyStatus status;
  const PoolRole role = role_.load(std::memory_order_relaxed);
  status.role = PoolRoleToString(role);
  // Dispatch self-heal visibility (does not flip `ready`): divergences and
  // down-ranked operators from the load-time probe / runtime telemetry.
  status.dispatch_divergences =
      GlobalMetrics().GetInferfluxCudaDispatchDivergences();
  status.dispatch_degraded =
      status.dispatch_divergences > 0 ||
      InferfluxCudaOperatorHealth::Instance().AnyUnhealthy();
  status.dispatch_downgraded_operators =
      InferfluxCudaOperatorHealth::Instance().Describe();
  status.disagg_timeout_debt_threshold =
      static_cast<uint64_t>(readyz_disagg_timeout_debt_threshold_);
  status.disagg_timeout_streak_threshold =
      static_cast<uint64_t>(readyz_disagg_timeout_streak_threshold_);

  if (role == PoolRole::kDecode) {
    if (scheduler_ && scheduler_->Router()) {
      status.model_loaded = !scheduler_->Router()->DefaultModelId().empty();
    } else {
      status.model_loaded = model_ready_.load(std::memory_order_relaxed);
    }
    status.decode_pool_warm = scheduler_ &&
                              scheduler_->ConfiguredDecodeWorkers() > 0 &&
                              scheduler_->LiveDecodeWorkers() ==
                                  scheduler_->ConfiguredDecodeWorkers();
    status.ready = status.model_loaded && status.decode_pool_warm;
    if (!status.ready) {
      status.reason = !status.model_loaded ? "no model backend loaded"
                                           : "decode pool not ready";
    }
  } else {
    if (scheduler_ && scheduler_->Router()) {
      status.model_loaded = !scheduler_->Router()->DefaultModelId().empty();
    } else {
      status.model_loaded = model_ready_.load(std::memory_order_relaxed);
    }
    status.decode_pool_warm = !scheduler_ ||
                              scheduler_->ConfiguredDecodeWorkers() == 0 ||
                              scheduler_->LiveDecodeWorkers() ==
                                  scheduler_->ConfiguredDecodeWorkers();
    status.ready = status.model_loaded;
    if (!status.ready) {
      status.reason = "no model backend loaded";
    }
  }

  const bool should_check_disagg =
      metrics_ && scheduler_ && scheduler_->HasKVTransport() &&
      role != PoolRole::kPrefill &&
      (readyz_disagg_timeout_streak_threshold_ > 0 ||
       readyz_disagg_timeout_debt_threshold_ > 0);
  if (should_check_disagg) {
    status.disagg_timeout_debt = metrics_->GetDisaggKVTimeoutDebt();
    status.disagg_timeout_streak = metrics_->GetDisaggKVTimeoutStreak();
    const bool streak_degraded =
        status.disagg_timeout_streak_threshold > 0 &&
        status.disagg_timeout_streak >= status.disagg_timeout_streak_threshold;
    const bool debt_degraded =
        status.disagg_timeout_debt_threshold > 0 &&
        status.disagg_timeout_debt >= status.disagg_timeout_debt_threshold;
    status.disagg_transport_degraded = streak_degraded || debt_degraded;
    if (status.disagg_transport_degraded && status.ready) {
      status.ready = false;
      status.reason = "distributed kv transport degraded";
    }
  }

  return status;
}

HttpServer::AdminPoolsStatus HttpServer::EvaluateAdminPoolsStatus() const {
  AdminPoolsStatus status;
  status.pool_health = EvaluateReadyStatus();
  if (!metrics_) {
    return status;
  }

  status.queue_depth = static_cast<int64_t>(metrics_->GetQueueDepth());
  status.prefill_queue_depth =
      static_cast<int64_t>(metrics_->GetPrefillQueueDepth());
  status.decode_queue_depth =
      static_cast<int64_t>(metrics_->GetDecodeQueueDepth());
  status.batch_limit_size =
      static_cast<int64_t>(metrics_->GetSchedulerBatchLimitSize());
  status.batch_limit_tokens =
      static_cast<int64_t>(metrics_->GetSchedulerBatchLimitTokens());
  status.distributed_kv.enqueue_rejections_total =
      static_cast<int64_t>(metrics_->GetDisaggKVEnqueueRejections());
  status.distributed_kv.enqueue_exhausted_total =
      static_cast<int64_t>(metrics_->GetDisaggKVEnqueueExhausted());
  status.distributed_kv.tickets_enqueued_total =
      static_cast<int64_t>(metrics_->GetDisaggKVTicketsEnqueued());
  status.distributed_kv.tickets_acknowledged_total =
      static_cast<int64_t>(metrics_->GetDisaggKVTicketsAcknowledged());
  status.distributed_kv.tickets_committed_total =
      static_cast<int64_t>(metrics_->GetDisaggKVTicketsCommitted());
  status.distributed_kv.tickets_timed_out_total =
      static_cast<int64_t>(metrics_->GetDisaggKVTicketsTimedOut());
  return status;
}

HttpServer::AdmissionDecision
HttpServer::EvaluateGenerationAdmissionDecision() const {
  AdmissionDecision decision;
  if (!admission_fail_closed_on_disagg_degraded_) {
    return decision;
  }

  const ReadyStatus ready_status = EvaluateReadyStatus();
  if (!ready_status.disagg_transport_degraded) {
    return decision;
  }

  decision.allowed = false;
  decision.http_status = 503;
  decision.error = "distributed_kv_transport_degraded";
  decision.reason = ready_status.reason.empty()
                        ? "distributed kv transport degraded"
                        : ready_status.reason;
  return decision;
}

// Create, bind and listen on one acceptor socket. Returns the fd, or -1 with
// a logged error. Extracted verbatim from the former Run() prologue so bind
// failures are observable from Start() instead of killing a background thread
// while the process keeps idling.
static int BindListener(const std::string &host, int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    std::perror("socket");
#ifdef _WIN32
    inferflux::log::Error("http", "socket() failed, WSAGetLastError=" +
                                      std::to_string(WSAGetLastError()));
#endif
    return -1;
  }

  int opt = 1;
#ifdef _WIN32
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char *>(&opt), sizeof(opt));
#else
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = inet_addr(host.c_str());

  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    std::perror("bind");
    inferflux::log::Error("http", "failed to bind " + host + ":" +
                                      std::to_string(port) + ": " +
                                      std::string(std::strerror(errno)));
    inferflux_close_socket(fd);
    return -1;
  }

  if (::listen(fd, 128) < 0) {
    std::perror("listen");
    inferflux::log::Error("http", "failed to listen on " + host + ":" +
                                      std::to_string(port));
    inferflux_close_socket(fd);
    return -1;
  }
  return fd;
}

// Serialize registration, shutdown and removal under the same lock. A
// descriptor cannot be closed and recycled while Stop is waking it.
class HttpServer::PendingRead {
public:
  PendingRead(HttpServer &server, int fd) : server_(server), fd_(fd) {
    std::lock_guard<std::mutex> lock(server_.queue_mutex_);
    if (!server_.stopping_reads_)
      registered_ = server_.pending_reads_.insert(fd_).second;
  }
  ~PendingRead() {
    if (registered_) {
      std::lock_guard<std::mutex> lock(server_.queue_mutex_);
      server_.pending_reads_.erase(fd_);
    }
  }
  PendingRead(const PendingRead &) = delete;
  PendingRead &operator=(const PendingRead &) = delete;
  explicit operator bool() const { return registered_; }

private:
  HttpServer &server_;
  int fd_;
  bool registered_{false};
};

bool HttpServer::Start() {
  if (running_) {
    return true;
  }
  if (!startup_error_.empty()) {
    inferflux::log::Error("http", startup_error_);
    return false;
  }
  if (listener_count_ == 0) {
    // Defense in depth: a constructor path that configured no listener is a
    // bug, never a serving mode.
    inferflux::log::Error("http", "no listener configured; refusing to start");
    return false;
  }
#ifdef _WIN32
  WSADATA wsa_data;
  int wsa_err = WSAStartup(MAKEWORD(2, 2), &wsa_data);
  if (wsa_err != 0) {
    inferflux::log::Error("http", "WSAStartup failed with error: " +
                                      std::to_string(wsa_err));
    return false;
  }
  wsa_initialized_ = true;
#endif
  // Bind every listener before starting workers so a port conflict is a
  // synchronous startup failure instead of a silent dead listener.
  for (int i = 0; i < listener_count_; ++i) {
    Listener &listener = listeners_[i];
    int fd = BindListener(listener.bind_host, listener.port);
    if (fd < 0) {
      for (int j = 0; j < i; ++j) {
        int bound_fd = listeners_[j].fd.exchange(-1);
        if (bound_fd >= 0) {
          inferflux_close_socket(bound_fd);
        }
      }
      running_ = false;
#ifdef _WIN32
      if (wsa_initialized_) {
        WSACleanup();
        wsa_initialized_ = false;
      }
#endif
      return false;
    }
    listener.fd.store(fd);
  }
  if (listener_count_ > 0) {
    server_fd_.store(listeners_[0].fd.load());
  }
  stopping_reads_ = false;
  running_ = true;
  // Start worker threads.
  for (int i = 0; i < num_workers_; ++i) {
    workers_.emplace_back(&HttpServer::WorkerLoop, this);
  }
  for (int i = 0; i < listener_count_; ++i) {
    listeners_[i].thread =
        std::thread(&HttpServer::AcceptLoop, this, std::ref(listeners_[i]));
  }
  return true;
}

void HttpServer::Stop() {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stopping_reads_ || (!running_ && workers_.empty()))
      return;
    running_ = false;
    stopping_reads_ = true;
    for (const int fd : pending_reads_)
      ::shutdown(fd, SHUT_RD);
  }
  // Close every listening socket to unblock the accept() calls.
  for (int i = 0; i < listener_count_; ++i) {
    int fd = listeners_[i].fd.exchange(-1);
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
      inferflux_close_socket(fd);
    }
  }
  server_fd_.store(-1);
  // Wake all worker threads.
  queue_cv_.notify_all();
  for (int i = 0; i < listener_count_; ++i) {
    if (listeners_[i].thread.joinable()) {
      listeners_[i].thread.join();
    }
  }
  for (auto &w : workers_) {
    if (w.joinable()) {
      w.join();
    }
  }
  workers_.clear();
  // Drain any remaining clients in the queue.
  std::lock_guard<std::mutex> lock(queue_mutex_);
  while (!client_queue_.empty()) {
    auto session = std::move(client_queue_.front());
    client_queue_.pop();
    CloseSession(session);
  }
#ifdef _WIN32
  if (wsa_initialized_) {
    WSACleanup();
    wsa_initialized_ = false;
  }
#endif
}

void HttpServer::WorkerLoop() {
  SetCurrentThreadName("if-http");
  while (true) {
    ClientSession session;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock,
                     [this] { return !client_queue_.empty() || !running_; });
      if (!running_ && client_queue_.empty()) {
        return;
      }
      session = std::move(client_queue_.front());
      client_queue_.pop();
    }
    if (session.fd >= 0) {
      // HTTP/1.1 keep-alive: process multiple requests on the same
      // connection until the client closes it or an error occurs.
      constexpr int kMaxKeepAliveRequests = 100;
      for (int ka = 0; ka < kMaxKeepAliveRequests && running_; ++ka) {
        HandleClient(session);
        if (!session.keep_alive)
          break;
      }
      CloseSession(session);
    }
  }
}

void HttpServer::AcceptLoop(Listener &listener) {
  SetCurrentThreadName("if-accept");
  const int fd = listener.fd.load();
  if (fd < 0) {
    return;
  }
  try {
    while (running_) {
      sockaddr_in client_addr;
      socklen_t client_len = sizeof(client_addr);
      int client_fd =
          ::accept(fd, reinterpret_cast<sockaddr *>(&client_addr), &client_len);
      if (client_fd < 0) {
        break; // Socket closed by Stop() or error — exit loop.
      }
      if (!running_) {
        inferflux_close_socket(client_fd);
        break;
      }
      // Disable Nagle's algorithm for low-latency responses (especially SSE).
      {
        int nodelay = 1;
#ifdef _WIN32
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY,
                     reinterpret_cast<const char *>(&nodelay), sizeof(nodelay));
#else
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay,
                     sizeof(nodelay));
#endif
      }
      // Socket deadlines: without them a stalled SSE client's kernel send
      // buffer fills and ::send() blocks FOREVER inside the scheduler's decode
      // worker (on_token -> SendAll), freezing token generation for every
      // request on that worker — one remote client can halt the whole server.
      // SO_SNDTIMEO turns that into a failed send -> SendAll returns false ->
      // the stream is canceled. SO_RCVTIMEO bounds idle keep-alive reads so a
      // slowloris client cannot pin a worker forever.
      {
        static const int send_timeout_sec = [] {
          int v = ParseNonNegativeEnvInt("INFERFLUX_HTTP_SEND_TIMEOUT_SEC", 30);
          return v > 0 ? v : 30;
        }();
        static const int recv_timeout_sec = [] {
          int v =
              ParseNonNegativeEnvInt("INFERFLUX_HTTP_RECV_TIMEOUT_SEC", 120);
          return v > 0 ? v : 120;
        }();
#ifdef _WIN32
        DWORD send_tv = static_cast<DWORD>(send_timeout_sec * 1000);
        DWORD recv_tv = static_cast<DWORD>(recv_timeout_sec * 1000);
        ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO,
                     reinterpret_cast<const char *>(&send_tv), sizeof(send_tv));
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO,
                     reinterpret_cast<const char *>(&recv_tv), sizeof(recv_tv));
#else
        struct timeval send_tv;
        send_tv.tv_sec = send_timeout_sec;
        send_tv.tv_usec = 0;
        struct timeval recv_tv;
        recv_tv.tv_sec = recv_timeout_sec;
        recv_tv.tv_usec = 0;
        ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &send_tv,
                     sizeof(send_tv));
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &recv_tv,
                     sizeof(recv_tv));
#endif
      }
      ClientSession session;
      session.fd = client_fd;
      if (listener.ssl_ctx) {
        SSL *ssl = SSL_new(listener.ssl_ctx);
        if (!ssl) {
          inferflux_close_socket(client_fd);
          continue;
        }
        SSL_set_fd(ssl, client_fd);
        ScopedSocketSignals socket_signals(client_fd);
        const bool accepted = [&] {
          PendingRead read(*this, client_fd);
          return read && socket_signals.ready() && SSL_accept(ssl) == 1;
        }();
        if (!accepted) {
          // TLS handshake failures were silent historically; on the dedicated
          // HTTPS listener they are the operator's primary misconfiguration
          // signal (wrong CA, wrong SNI probe, plaintext probe), so log them.
          // Throttled: an unauthenticated plaintext probe or internet scanner
          // must not be able to flood the log with one line per connection.
          static std::atomic<int> handshake_failures{0};
          const int failures = handshake_failures.fetch_add(1);
          if (failures == 0 || failures % 100 == 0) {
            inferflux::log::Warn("http",
                                 listener.name + ": TLS handshake failed (" +
                                     std::to_string(failures + 1) +
                                     " total; sample logged every 100)");
          }
          SSL_free(ssl);
          inferflux_close_socket(client_fd);
          continue;
        }
        session.ssl = ssl;
      }
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        // Bounded accept backlog: idle/slow connections must not accumulate
        // without limit (with N workers, N stalled clients already halt
        // request processing; an unbounded queue additionally lets a
        // connection flood grow memory without bound). Reject by closing —
        // the client sees a dropped connection and can retry.
        static const std::size_t max_pending = [] {
          int v = ParseNonNegativeEnvInt(
              "INFERFLUX_HTTP_MAX_PENDING_CONNECTIONS", 256);
          return v > 0 ? static_cast<std::size_t>(v) : 256;
        }();
        if (client_queue_.size() >= max_pending) {
          lock.unlock();
          // The handshake already completed for TLS sessions — free the SSL
          // object too or every rejected connection leaks its buffers (an
          // unauthenticated flood would grow listener memory without bound,
          // relocating the exact hazard the bound exists to stop).
          if (session.ssl) {
            SSL_free(session.ssl);
            session.ssl = nullptr;
          }
          inferflux_close_socket(client_fd);
          continue;
        }
        client_queue_.push(std::move(session));
      }
      queue_cv_.notify_one();
    }
  } catch (const std::exception &exc) {
    running_ = false;
    inferflux::log::Error(
        "http",
        listener.name + " accept loop exited unexpectedly: " + exc.what());
    // Unblock the sibling acceptor(s) so Stop() can join cleanly instead of
    // leaving a half-dead server.
    for (int i = 0; i < listener_count_; ++i) {
      int peer_fd = listeners_[i].fd.exchange(-1);
      if (peer_fd >= 0) {
        ::shutdown(peer_fd, SHUT_RDWR);
        inferflux_close_socket(peer_fd);
      }
    }
  } catch (...) {
    running_ = false;
    inferflux::log::Error("http",
                          listener.name + " accept loop exited unexpectedly");
    for (int i = 0; i < listener_count_; ++i) {
      int peer_fd = listeners_[i].fd.exchange(-1);
      if (peer_fd >= 0) {
        ::shutdown(peer_fd, SHUT_RDWR);
        inferflux_close_socket(peer_fd);
      }
    }
  }

  // If Stop() hasn't already closed the socket, close it now.
  int expected = fd;
  if (listener.fd.compare_exchange_strong(expected, -1)) {
    inferflux_close_socket(fd);
  }
}

bool HttpServer::ResolveSubject(const std::string &headers,
                                AuthContext *ctx) const {
  ctx->subject = "anonymous";
  ctx->is_oidc = false;
  ctx->scopes.clear();
  bool require_auth =
      (auth_ && auth_->HasKeys()) || (oidc_ && oidc_->Enabled());
  if (!require_auth) {
    ctx->scopes.insert("read");
    ctx->scopes.insert("generate");
    return true;
  }
  // RFC 9110 §5.1/§11.1: field names and the auth-scheme are case-insensitive
  // (lowercase "authorization" is what hyper/reqwest and most HTTP/2-era
  // clients send).
  std::string token = ExtractBearerToken(headers);
  if (token.empty()) {
    return false;
  }
  if (auth_ && auth_->HasKeys()) {
    auto hash = ApiKeyAuth::HashKey(token);
    if (auth_->IsAllowedByHash(hash)) {
      ctx->subject = ApiKeyAuth::SubjectFromHash(hash);
      auto scopes = auth_->ScopesByHash(hash);
      ctx->scopes.insert(scopes.begin(), scopes.end());
      return true;
    }
  }
  if (oidc_ && oidc_->Enabled()) {
    std::string sub;
    if (oidc_->Validate(token, &sub)) {
      ctx->subject = sub.empty() ? "oidc-user" : sub;
      ctx->is_oidc = true;
      ctx->scopes.insert("generate");
      ctx->scopes.insert("read");
      return true;
    }
  }
  return false;
}

bool HttpServer::ApplyApiKeyMutation(
    const std::string &key_hash, const std::function<void()> &apply,
    const std::function<void(const std::optional<std::vector<std::string>> &)>
        &rollback) {
  std::lock_guard<std::mutex> policy_lock(policy_update_mutex_);
  std::optional<std::vector<std::string>> previous_scopes;
  for (const auto &entry : policy_store_->ApiKeys()) {
    if (entry.key == key_hash) {
      previous_scopes = entry.scopes;
      break;
    }
  }

  apply();
  if (!policy_store_->Save()) {
    rollback(previous_scopes);
    return false;
  }
  return true;
}

bool HttpServer::RequireScope(const AuthContext &ctx, const std::string &scope,
                              ClientSession &session,
                              const std::string &error_message) {
  if (ctx.scopes.find(scope) != ctx.scopes.end()) {
    return true;
  }
  auto payload =
      BuildResponse(BuildErrorBody(error_message.empty() ? "insufficient_scope"
                                                         : error_message),
                    403, "Forbidden");
  SendAll(session, payload);
  if (audit_logger_) {
    audit_logger_->Log(ctx.subject, "", "insufficient_scope", error_message);
  }
  return false;
}

// Admin-handler prologue shared by the /v1/admin routes: enforces the
// admin scope and resolves the scheduler's model router, replying 503 on
// unavailability. Returns nullptr after replying.
ModelRouter *HttpServer::RequireAdminRouter(const AuthContext &auth_ctx,
                                            ClientSession &session) {
  if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
    return nullptr;
  }
  auto *router = scheduler_ ? scheduler_->Router() : nullptr;
  if (!router) {
    SendAll(session, BuildResponse(BuildErrorBody("router_unavailable"), 503,
                                   "Service Unavailable"));
  }
  return router;
}

// Synthetic no-backend tool call: the stub answers tool-driving requests with
// a deterministic call so clients can exercise their tool loops model-free.
static ToolCallResult MakeStubToolCall(const std::string &function_name,
                                       json arguments) {
  ToolCallResult tc;
  tc.detected = true;
  tc.function_name = function_name.empty() ? "stub_tool" : function_name;
  tc.call_id = "call_stub_" + tc.function_name;
  tc.arguments_json = arguments.dump();
  return tc;
}

void HttpServer::HandleClient(ClientSession &session) {
  // Reset keep-alive flag for this request.
  session.keep_alive = false;
  // RAII guard: decrement connections and record latency on all exit paths.
  auto req_start = std::chrono::steady_clock::now();
  struct ConnectionGuard {
    MetricsRegistry *metrics;
    std::chrono::steady_clock::time_point start;
    ~ConnectionGuard() {
      if (metrics) {
        auto elapsed = std::chrono::steady_clock::now() - start;
        double ms = std::chrono::duration<double, std::milli>(elapsed).count();
        metrics->RecordLatency(ms);
        metrics->DecrementConnections();
      }
    }
  } guard{metrics_, req_start};
  if (metrics_) {
    metrics_->IncrementConnections();
  }

  // Dynamically read the full HTTP request: headers + body based on
  // Content-Length.
  constexpr std::size_t kInitialBuf = 4096;
  constexpr std::size_t kMaxRequest = 16ULL * kMiB; // 16 MB hard limit
  std::string request;
  request.resize(kInitialBuf);
  std::size_t total = 0;
  std::size_t header_end_pos = std::string::npos;

  // Phase 1: read until we find the end-of-headers marker.
  while (header_end_pos == std::string::npos) {
    if (total >= request.size()) {
      if (request.size() >= kMaxRequest) {
        auto response = BuildResponse(BuildErrorBody("request_too_large"), 413,
                                      "Payload Too Large");
        SendAll(session, response);
        return;
      }
      request.resize(std::min(request.size() * 2, kMaxRequest));
    }
    ssize_t bytes = Receive(session, &request[total], request.size() - total);
    if (bytes <= 0) {
      return;
    }
    total += static_cast<std::size_t>(bytes);
    request.resize(total); // Shrink to actual for find()
    header_end_pos = request.find("\r\n\r\n");
    if (header_end_pos == std::string::npos) {
      // Grow for next iteration.
      request.resize(std::max(total + kInitialBuf, total * 2));
    }
  }

  // Phase 2: parse Content-Length and read remaining body bytes.
  std::size_t body_start = header_end_pos + 4;
  std::size_t content_length = 0;
  if (header_end_pos != std::string::npos) {
    // Case-insensitive lookup over the header block only (RFC 9110 §5.1), so
    // mixed-case spellings and body bytes cannot affect the parse.
    std::string cl_value =
        GetHeaderValue(request.substr(0, header_end_pos), "content-length");
    if (!cl_value.empty()) {
      try {
        content_length = std::stoull(cl_value);
      } catch (const std::exception &ex) {
        log::Debug("http_server",
                   "Invalid Content-Length header: " + std::string(ex.what()));
      }
    }
  }

  if (content_length > kMaxRequest) {
    auto response = BuildResponse(BuildErrorBody("request_too_large"), 413,
                                  "Payload Too Large");
    SendAll(session, response);
    return;
  }

  std::size_t needed = body_start + content_length;
  if (needed > total) {
    request.resize(needed);
    while (total < needed) {
      ssize_t bytes = Receive(session, &request[total], needed - total);
      if (bytes <= 0) {
        return;
      }
      total += static_cast<std::size_t>(bytes);
    }
  }
  request.resize(total);

  auto header_end = header_end_pos;
  std::string headers =
      header_end == std::string::npos ? request : request.substr(0, header_end);
  std::string body = header_end == std::string::npos
                         ? std::string()
                         : request.substr(header_end + 4);
  auto first_line_end = headers.find("\r\n");
  std::string first_line = headers.substr(0, first_line_end);
  auto method_end = first_line.find(' ');
  auto path_end = first_line.find(' ', method_end + 1);
  std::string method = first_line.substr(0, method_end);
  std::string path =
      first_line.substr(method_end + 1, path_end - method_end - 1);

  // HTTP/1.1 defaults to keep-alive unless the client sends Connection: close.
  {
    auto conn_hdr = GetHeaderValue(headers, "Connection");
    bool client_wants_close = false;
    for (auto &c : conn_hdr)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (conn_hdr.find("close") != std::string::npos) {
      client_wants_close = true;
    }
    // Enable keep-alive for non-streaming requests (streaming uses the
    // connection for the event stream and closes when done).
    session.keep_alive = !client_wants_close;
  }

#if INFERFLUX_ENABLE_WEBUI
  if (method == "GET" && path == "/ui") {
    // Serve a static HTML shell. The browser's JavaScript fetches the model
    // list via the authenticated /v1/models endpoint rather than embedding
    // server-side state here — this keeps /ui unauthenticated (safe for
    // browser navigation) while avoiding model ID disclosure to unauthenticated
    // callers.
    std::string body = webui_renderer_
                           ? webui_renderer_->RenderIndex("")
                           : "<html><body><h1>InferFlux UI</h1></body></html>";
    std::string response = "HTTP/1.1 200 OK\r\n"
                           "Content-Type: text/html; charset=utf-8\r\n"
                           "Cache-Control: no-cache\r\n"
                           "Content-Length: " +
                           std::to_string(body.size()) + "\r\n\r\n" + body;
    SendAll(session, response);
    return;
  }
#endif

  // Unauthenticated health/readiness probes.
  if (method == "GET" && path == "/healthz") {
    // Liveness probe: always 200 while the process is running.
    // Use /readyz for readiness (model loaded + pool warm).
    bool ready = model_ready_.load();
    json j = {{"status", "ok"}, {"model_ready", ready}};
    SendAll(session, BuildResponse(j.dump()));
    return;
  }
  if (method == "GET" && path == "/livez") {
    SendAll(session, BuildResponse(json({{"status", "ok"}}).dump()));
    return;
  }
  if (method == "GET" && path == "/readyz") {
    const ReadyStatus ready_status = EvaluateReadyStatus();
    json body = {{"status", ready_status.ready ? "ready" : "not_ready"},
                 {"role", ready_status.role},
                 {"model_loaded", ready_status.model_loaded},
                 {"decode_pool_warm", ready_status.decode_pool_warm}};
    if ((ready_status.disagg_timeout_streak_threshold > 0 ||
         ready_status.disagg_timeout_debt_threshold > 0) &&
        scheduler_ && scheduler_->HasKVTransport()) {
      body["disagg_timeout_debt"] = ready_status.disagg_timeout_debt;
      body["disagg_timeout_debt_threshold"] =
          ready_status.disagg_timeout_debt_threshold;
      body["disagg_timeout_streak"] = ready_status.disagg_timeout_streak;
      body["disagg_timeout_streak_threshold"] =
          ready_status.disagg_timeout_streak_threshold;
      body["disagg_transport_degraded"] =
          ready_status.disagg_transport_degraded;
    }
    if (ready_status.dispatch_degraded) {
      body["dispatch_degraded"] = ready_status.dispatch_degraded;
      body["dispatch_divergences"] = ready_status.dispatch_divergences;
      body["dispatch_downgraded_operators"] =
          ready_status.dispatch_downgraded_operators;
    }
    if (!ready_status.ready)
      body["reason"] = ready_status.reason;
    int status_code = ready_status.ready ? 200 : 503;
    std::string status_text = ready_status.ready ? "OK" : "Service Unavailable";
    SendAll(session, BuildResponse(body.dump(), status_code, status_text));
    return;
  }

  // CORS preflight.
  if (method == "OPTIONS") {
    std::string cors_headers =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, "
        "x-inferflux-session-id, x-inferflux-client-request-id, "
        "traceparent\r\n"
        "Access-Control-Max-Age: 86400\r\n"
        "Content-Length: 0\r\n\r\n";
    SendAll(session, cors_headers);
    return;
  }

  AuthContext auth_ctx;
  if (!ResolveSubject(headers, &auth_ctx)) {
    auto response =
        BuildResponse(BuildErrorBody("unauthorized"), 401, "Unauthorized");
    SendAll(session, response);
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "unauthorized",
                         "missing or invalid credentials");
    }
    return;
  }
  const auto request_class = ClassifyRequest(method, path);
  const auto rate_decision =
      rate_limiter_ ? rate_limiter_->Admit(auth_ctx.subject, request_class)
                    : RateLimitDecision{};
  if (!rate_decision.allowed) {
    std::string error = BuildErrorBody("rate_limited");
    std::string limit_headers =
        "Retry-After: 1\r\nX-RateLimit-Limit: per-minute bucket\r\n"
        "X-RateLimit-Remaining: 0\r\n";
    if (rate_decision.endpoint_policy) {
      auto payload = json::parse(error);
      payload["error"]["rate_limit"] = {
          {"scope", RequestClassName(rate_decision.scope)},
          {"requests_per_minute", rate_decision.requests_per_minute},
          {"retry_after_seconds", rate_decision.retry_after_seconds}};
      error = payload.dump();
      limit_headers =
          "Retry-After: " + std::to_string(rate_decision.retry_after_seconds) +
          "\r\nX-RateLimit-Limit: " +
          std::to_string(rate_decision.requests_per_minute) +
          "\r\nX-RateLimit-Remaining: 0\r\nX-RateLimit-Scope: " +
          RequestClassName(rate_decision.scope) + "\r\n";
    }
    SendAll(session,
            BuildResponse(error, 429, "Too Many Requests", limit_headers));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "rate_limited",
                         "token bucket exceeded");
    }
    return;
  }

  if (method == "GET" && path == "/metrics") {
    if (!RequireScope(auth_ctx, "read", session, "metrics scope required")) {
      return;
    }
    std::string metrics_body = metrics_ ? metrics_->RenderPrometheus() : "";
    std::string metrics_headers =
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; "
        "version=0.0.4\r\nContent-Length: " +
        std::to_string(metrics_body.size()) + "\r\n\r\n";
    SendAll(session, metrics_headers + metrics_body);
    return;
  }

  if (method == "GET" && path == "/v1/admin/guardrails") {
    if (!guardrail_) {
      SendAll(session, BuildResponse(BuildErrorBody("guardrail_disabled"), 503,
                                     "Unavailable"));
      return;
    }
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    auto list = guardrail_->Blocklist();
    SendAll(session, BuildResponse(json({{"blocklist", list}}).dump()));
    return;
  }

  if (method == "PUT" && path == "/v1/admin/guardrails") {
    if (!guardrail_) {
      SendAll(session, BuildResponse(BuildErrorBody("guardrail_disabled"), 503,
                                     "Unavailable"));
      return;
    }
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    std::vector<std::string> list;
    try {
      auto j = json::parse(body);
      if (j.contains("blocklist") && j["blocklist"].is_array()) {
        list = j["blocklist"].get<std::vector<std::string>>();
      }
    } catch (const json::exception &ex) {
      LogJsonParseFailure("admin.guardrails.put", ex);
    }
    auto start = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> policy_lock(policy_update_mutex_);
      auto previous_blocklist = guardrail_->Blocklist();
      auto previous_store_blocklist = policy_store_
                                          ? policy_store_->GuardrailBlocklist()
                                          : std::vector<std::string>{};

      guardrail_->UpdateBlocklist(list);
      if (policy_store_) {
        policy_store_->SetGuardrailBlocklist(list);
        if (!policy_store_->Save()) {
          policy_store_->SetGuardrailBlocklist(previous_store_blocklist);
          guardrail_->UpdateBlocklist(previous_blocklist);
          SendAll(session,
                  BuildResponse(BuildErrorBody("policy_persist_failed"), 500,
                                "Internal Server Error"));
          if (audit_logger_) {
            audit_logger_->Log(auth_ctx.subject, "", "policy_persist_failed",
                               "guardrail_update");
          }
          return;
        }
      }
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    std::cout << "[policy] guardrail update applied in " << elapsed.count()
              << " ms" << std::endl;
    SendAll(session, BuildResponse(json({{"status", "ok"}}).dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "guardrail_update",
                         "updated blocklist");
    }
    return;
  }

  if (method == "GET" && path == "/v1/admin/pools") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    const AdminPoolsStatus pools = EvaluateAdminPoolsStatus();
    json payload{
        {"status", "ok"},
        {"pool_health",
         {{"ready", pools.pool_health.ready},
          {"http_status", pools.pool_health.ready ? 200 : 503},
          {"role", pools.pool_health.role},
          {"reason", pools.pool_health.reason},
          {"model_loaded", pools.pool_health.model_loaded},
          {"decode_pool_warm", pools.pool_health.decode_pool_warm},
          {"disagg_transport_degraded",
           pools.pool_health.disagg_transport_degraded},
          {"disagg_timeout_debt", pools.pool_health.disagg_timeout_debt},
          {"disagg_timeout_debt_threshold",
           pools.pool_health.disagg_timeout_debt_threshold},
          {"disagg_timeout_streak", pools.pool_health.disagg_timeout_streak},
          {"disagg_timeout_streak_threshold",
           pools.pool_health.disagg_timeout_streak_threshold}}},
        {"scheduler",
         {{"queue_depth", OptionalIntToJson(pools.queue_depth)},
          {"prefill_queue_depth", OptionalIntToJson(pools.prefill_queue_depth)},
          {"decode_queue_depth", OptionalIntToJson(pools.decode_queue_depth)},
          {"batch_limit_size", OptionalIntToJson(pools.batch_limit_size)},
          {"batch_limit_tokens", OptionalIntToJson(pools.batch_limit_tokens)}}},
        {"distributed_kv",
         {{"enqueue_rejections_total",
           OptionalIntToJson(pools.distributed_kv.enqueue_rejections_total)},
          {"enqueue_exhausted_total",
           OptionalIntToJson(pools.distributed_kv.enqueue_exhausted_total)},
          {"tickets_enqueued_total",
           OptionalIntToJson(pools.distributed_kv.tickets_enqueued_total)},
          {"tickets_acknowledged_total",
           OptionalIntToJson(pools.distributed_kv.tickets_acknowledged_total)},
          {"tickets_committed_total",
           OptionalIntToJson(pools.distributed_kv.tickets_committed_total)},
          {"tickets_timed_out_total",
           OptionalIntToJson(pools.distributed_kv.tickets_timed_out_total)}}},
    };
    SendAll(session, BuildResponse(payload.dump()));
    return;
  }

  if (method == "GET" && path == "/v1/admin/rate_limit") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    const auto policy = rate_limiter_ ? rate_limiter_->Snapshot()
                                      : RateLimitSnapshot{0, "default", {}};
    json payload = {{"tokens_per_minute", policy.requests_per_minute}};
    if (policy.endpoints.Enabled()) {
      payload["requests_per_minute"] = policy.requests_per_minute;
      payload["aggregate_source"] = policy.source;
      payload["endpoint_limits_source"] = "startup_yaml";
      payload["endpoint_limits"] = json::object();
      auto add = [&](const char *name, const auto &bucket) {
        if (bucket) {
          payload["endpoint_limits"][name] = {
              {"requests_per_minute", bucket->requests_per_minute},
              {"burst", bucket->burst}};
        }
      };
      add("generation", policy.endpoints.generation);
      add("embeddings", policy.endpoints.embeddings);
    }
    SendAll(session, BuildResponse(payload.dump()));
    return;
  }

  if (method == "PUT" && path == "/v1/admin/rate_limit") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    int value = 0;
    bool valid = false;
    try {
      auto j = json::parse(body);
      if (j.contains("endpoint_limits")) {
        SendAll(session, BuildResponse(
                             BuildErrorBody("endpoint_limits_are_startup_only"),
                             400, "Bad Request"));
        return;
      }
      if (j.contains("tokens_per_minute") &&
          j["tokens_per_minute"].is_number_integer()) {
        const auto &requested = j["tokens_per_minute"];
        if (rate_limiter_ && rate_limiter_->Snapshot().endpoints.Enabled()) {
          const auto maximum = std::numeric_limits<int>::max();
          const bool in_range =
              requested.is_number_unsigned()
                  ? (requested.get<std::uint64_t>() > 0 &&
                     requested.get<std::uint64_t>() <=
                         static_cast<std::uint64_t>(maximum))
                  : (requested.get<std::int64_t>() > 0 &&
                     requested.get<std::int64_t>() <= maximum);
          if (!in_range) {
            SendAll(
                session,
                BuildResponse(
                    BuildErrorBody("tokens_per_minute_must_be_positive_int32"),
                    400, "Bad Request"));
            return;
          }
        }
        value = requested.get<int>();
        valid = true;
      }
    } catch (const json::exception &ex) {
      LogJsonParseFailure("admin.rate_limit.put", ex);
    }
    if (!valid) {
      SendAll(session,
              BuildResponse(BuildErrorBody("tokens_per_minute is required"),
                            400, "Bad Request"));
      return;
    }
    auto start = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> policy_lock(policy_update_mutex_);
      const auto previous = rate_limiter_ ? rate_limiter_->Snapshot()
                                          : RateLimitSnapshot{0, "default", {}};
      if (previous.endpoints.Enabled() && value <= 0) {
        SendAll(session, BuildResponse(BuildErrorBody(
                                           "positive_aggregate_limit_required"),
                                       400, "Bad Request"));
        return;
      }
      int previous_limit = previous.requests_per_minute;
      int previous_store_limit =
          policy_store_ ? policy_store_->RateLimitPerMinute() : 0;

      if (rate_limiter_) {
        rate_limiter_->UpdateLimit(value);
      }
      if (policy_store_) {
        policy_store_->SetRateLimitPerMinute(value);
        if (!policy_store_->Save()) {
          policy_store_->SetRateLimitPerMinute(previous_store_limit);
          if (rate_limiter_) {
            rate_limiter_->UpdateLimit(previous_limit, previous.source);
          }
          SendAll(session,
                  BuildResponse(BuildErrorBody("policy_persist_failed"), 500,
                                "Internal Server Error"));
          if (audit_logger_) {
            audit_logger_->Log(auth_ctx.subject, "", "policy_persist_failed",
                               "rate_limit_update");
          }
          return;
        }
      }
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    std::cout << "[policy] rate-limit update applied in " << elapsed.count()
              << " ms" << std::endl;
    SendAll(session, BuildResponse(json({{"status", "ok"}}).dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "rate_limit_update",
                         std::to_string(value));
    }
    return;
  }

  if (method == "GET" && path == "/v1/admin/api_keys") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    if (!policy_store_) {
      SendAll(session, BuildResponse(BuildErrorBody("policy_store_disabled"),
                                     503, "Unavailable"));
      return;
    }
    auto keys = policy_store_->ApiKeys();
    SendAll(session, BuildResponse(BuildApiKeysPayload(keys)));
    return;
  }

  if (method == "POST" && path == "/v1/admin/api_keys") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    if (!policy_store_) {
      SendAll(session, BuildResponse(BuildErrorBody("policy_store_disabled"),
                                     503, "Unavailable"));
      return;
    }
    std::string key;
    std::vector<std::string> scopes;
    try {
      auto j = json::parse(body);
      if (j.contains("key") && j["key"].is_string()) {
        key = j["key"].get<std::string>();
      }
      if (j.contains("scopes") && j["scopes"].is_array()) {
        scopes = j["scopes"].get<std::vector<std::string>>();
      }
    } catch (const json::exception &ex) {
      LogJsonParseFailure("admin.api_keys.post", ex);
    }
    if (key.empty()) {
      SendAll(session, BuildResponse(BuildErrorBody("key is required"), 400,
                                     "Bad Request"));
      return;
    }
    auto start = std::chrono::steady_clock::now();
    const std::string key_hash = ApiKeyAuth::HashKey(key);
    const bool persisted = ApplyApiKeyMutation(
        key_hash,
        [&] {
          auth_->AddKey(key, scopes);
          policy_store_->SetApiKey(key, scopes);
        },
        [&](const std::optional<std::vector<std::string>> &previous) {
          if (previous.has_value()) {
            auth_->AddKeyHashed(key_hash, *previous);
            policy_store_->SetApiKey(key, *previous);
          } else {
            auth_->RemoveKey(key);
            policy_store_->RemoveApiKey(key);
          }
        });
    if (!persisted) {
      SendAll(session, BuildResponse(BuildErrorBody("policy_persist_failed"),
                                     500, "Internal Server Error"));
      if (audit_logger_) {
        audit_logger_->Log(auth_ctx.subject, "", "policy_persist_failed",
                           "api_key_upsert");
      }
      return;
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    std::cout << "[policy] api-key upsert applied in " << elapsed.count()
              << " ms" << std::endl;
    SendAll(session, BuildResponse(json({{"status", "ok"}}).dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "api_key_upsert",
                         ApiKeyAuth::SubjectFromHash(key_hash));
    }
    return;
  }

  if (method == "DELETE" && path == "/v1/admin/api_keys") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    if (!policy_store_) {
      SendAll(session, BuildResponse(BuildErrorBody("policy_store_disabled"),
                                     503, "Unavailable"));
      return;
    }
    std::string key;
    try {
      auto j = json::parse(body);
      if (j.contains("key") && j["key"].is_string()) {
        key = j["key"].get<std::string>();
      }
    } catch (const json::exception &ex) {
      LogJsonParseFailure("admin.api_keys.delete", ex);
    }
    if (key.empty()) {
      SendAll(session, BuildResponse(BuildErrorBody("key is required"), 400,
                                     "Bad Request"));
      return;
    }
    auto start = std::chrono::steady_clock::now();
    const std::string key_hash = ApiKeyAuth::HashKey(key);
    const bool persisted = ApplyApiKeyMutation(
        key_hash,
        [&] {
          auth_->RemoveKey(key);
          policy_store_->RemoveApiKey(key);
        },
        [&](const std::optional<std::vector<std::string>> &previous) {
          if (previous.has_value()) {
            auth_->AddKeyHashed(key_hash, *previous);
            policy_store_->SetApiKey(key, *previous);
          }
        });
    if (!persisted) {
      SendAll(session, BuildResponse(BuildErrorBody("policy_persist_failed"),
                                     500, "Internal Server Error"));
      if (audit_logger_) {
        audit_logger_->Log(auth_ctx.subject, "", "policy_persist_failed",
                           "api_key_remove");
      }
      return;
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    std::cout << "[policy] api-key removal applied in " << elapsed.count()
              << " ms" << std::endl;
    SendAll(session, BuildResponse(json({{"status", "ok"}}).dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "api_key_remove",
                         ApiKeyAuth::SubjectFromHash(key_hash));
    }
    return;
  }

  if (method == "GET" && path == "/v1/admin/models") {
    auto *router = RequireAdminRouter(auth_ctx, session);
    if (!router) {
      return;
    }
    auto models = router->ListModels();
    std::string default_id = router->DefaultModelId();
    json payload;
    payload["default_model"] = default_id;
    payload["models"] = json::array();
    for (const auto &info : models) {
      auto model = BuildAdminModelJson(info, default_id);
      const auto backend = router->GetBackend(info.id);
      model["runtime"] = BuildModelRuntimeJson(
          info, backend.get(), scheduler_->PrefixReuseEnabled(),
          scheduler_->SessionHandlesEnabled());
      payload["models"].push_back(std::move(model));
    }
    SendAll(session, BuildResponse(payload.dump()));
    return;
  }

  if (method == "POST" && path == "/v1/admin/models") {
    auto *router = RequireAdminRouter(auth_ctx, session);
    if (!router) {
      return;
    }
    ModelLoadSpec spec;
    bool set_default = false;
    try {
      auto j = json::parse(body);
      // JSON is a YAML subset. Both ingress paths use the same typed parser.
      if (j.contains("format") &&
          (!j["format"].is_string() ||
           NormalizeModelFormat(j["format"].get<std::string>()).empty())) {
        throw std::invalid_argument("invalid model format");
      }
      spec = ParseModelLoadSpec(YAML::Load(j.dump()));
      set_default = spec.make_default;
    } catch (const std::exception &ex) {
      SendAll(session,
              BuildResponse(BuildErrorBody(ex.what()), 400, "Bad Request"));
      return;
    }
    const auto &path_value = spec.path;
    const auto &requested_format = spec.format;
    if (path_value.empty()) {
      SendAll(session, BuildResponse(BuildErrorBody("path is required"), 400,
                                     "Bad Request"));
      return;
    }
    if (!requested_format.empty() && !IsModelFormatValue(requested_format) &&
        NormalizeModelFormat(requested_format) != "auto") {
      SendAll(session, BuildResponse(BuildErrorBody("invalid model format"),
                                     400, "Bad Request"));
      return;
    }
    auto id = router->LoadModel(spec);
    if (id.empty()) {
      const std::string load_error = router->LastLoadError();
      if (HasPrefix(load_error, "model_conflict:") ||
          HasPrefix(load_error, "placement_")) {
        const bool conflict = HasPrefix(load_error, "model_conflict:");
        SendAll(session,
                BuildResponse(
                    json({{"error", "load_rejected"}, {"reason", load_error}})
                        .dump(),
                    conflict ? 409 : 422,
                    conflict ? "Conflict" : "Unprocessable Entity"));
        return;
      }
      if (HasPrefix(load_error, "backend_policy_violation:")) {
        const std::string reason =
            StripPrefix(load_error, "backend_policy_violation:");
        json payload{
            {"error",
             {{"message", "backend_policy_violation"},
              {"type", "inferflux_error"},
              {"code", "backend_policy_violation"}}},
            {"reason",
             reason.empty() ? "backend policy rejected model load" : reason},
        };
        SendAll(session,
                BuildResponse(payload.dump(), 422, "Unprocessable Entity"));
        return;
      }
      if (!load_error.empty()) {
        SendAll(
            session,
            BuildResponse(
                json({{"error", "load_failed"}, {"reason", load_error}}).dump(),
                500, "Internal Server Error"));
        return;
      }
      SendAll(session, BuildResponse(BuildErrorBody("load_failed"), 500,
                                     "Internal Server Error"));
      return;
    }
    if (set_default) {
      router->SetDefaultModel(id);
    }
    SendAll(session,
            BuildResponse(json({{"status", "ok"}, {"id", id}}).dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, id, "model_load", path_value);
    }
    return;
  }

  if (method == "DELETE" && path == "/v1/admin/models") {
    auto *router = RequireAdminRouter(auth_ctx, session);
    if (!router) {
      return;
    }
    std::string id = ParseJsonStringField(body, "id");
    if (id.empty()) {
      SendAll(session, BuildResponse(BuildErrorBody("id is required"), 400,
                                     "Bad Request"));
      return;
    }
    // Distinguish a genuinely unknown id from a model whose backend is still
    // referenced (pending requests, retained state): the router only reports
    // failure, the advisory reference snapshot says which (issue #283).
    const long live_references = router->ModelReferenceCount(id);
    if (!router->UnloadModel(id)) {
      if (live_references > 1) {
        SendAll(
            session,
            BuildResponse(
                json({{"error",
                       {{"message", "model is held by " +
                                        std::to_string(live_references) +
                                        " live references (pending requests or "
                                        "retained state); release them first"},
                        {"type", "inferflux_error"},
                        {"code", "model_in_use"}}}})
                    .dump(),
                409, "Conflict"));
      } else {
        SendAll(session, BuildModelNotFoundResponse());
      }
      return;
    }
    SendAll(session, BuildResponse(json({{"status", "ok"}}).dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, id, "model_unload",
                         "Removed via admin API");
    }
    return;
  }

  if (method == "PUT" && path == "/v1/admin/models/default") {
    auto *router = RequireAdminRouter(auth_ctx, session);
    if (!router) {
      return;
    }
    std::string id = ParseJsonStringField(body, "id");
    if (id.empty()) {
      SendAll(session, BuildResponse(BuildErrorBody("id is required"), 400,
                                     "Bad Request"));
      return;
    }
    if (!router->SetDefaultModel(id)) {
      SendAll(session, BuildModelNotFoundResponse());
      return;
    }
    SendAll(
        session,
        BuildResponse(json({{"status", "ok"}, {"default_model", id}}).dump()));
    return;
  }

  if (method == "GET" && path == "/v1/admin/routing") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    ModelSelectionOptions current;
    {
      std::lock_guard<std::mutex> lock(model_selection_mutex_);
      current = model_selection_options_;
    }
    json payload{
        {"allow_default_fallback",
         current.allow_capability_fallback_for_default},
        {"require_ready_backend", current.require_ready_backend},
        {"fallback_scope",
         CapabilityFallbackScopeToString(current.capability_fallback_scope)},
    };
    SendAll(session, BuildResponse(payload.dump()));
    return;
  }

  if (method == "PUT" && path == "/v1/admin/routing") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    ModelSelectionOptions updated;
    {
      std::lock_guard<std::mutex> lock(model_selection_mutex_);
      updated = model_selection_options_;
    }
    bool touched = false;
    try {
      auto j = json::parse(body);
      if (j.contains("allow_default_fallback")) {
        if (!j["allow_default_fallback"].is_boolean()) {
          SendAll(session,
                  BuildResponse(BuildErrorBody(
                                    "allow_default_fallback must be a boolean"),
                                400, "Bad Request"));
          return;
        }
        updated.allow_capability_fallback_for_default =
            j["allow_default_fallback"].get<bool>();
        touched = true;
      }
      if (j.contains("require_ready_backend")) {
        if (!j["require_ready_backend"].is_boolean()) {
          SendAll(session,
                  BuildResponse(
                      BuildErrorBody("require_ready_backend must be a boolean"),
                      400, "Bad Request"));
          return;
        }
        updated.require_ready_backend = j["require_ready_backend"].get<bool>();
        touched = true;
      }
      if (j.contains("fallback_scope")) {
        if (!j["fallback_scope"].is_string()) {
          SendAll(session, BuildResponse(BuildErrorBody(
                                             "fallback_scope must be a string"),
                                         400, "Bad Request"));
          return;
        }
        const std::string scope_value = j["fallback_scope"].get<std::string>();
        if (!IsCapabilityFallbackScopeValue(scope_value)) {
          SendAll(session,
                  BuildResponse(
                      BuildErrorBody("fallback_scope must be any_compatible or "
                                     "same_path_only"),
                      400, "Bad Request"));
          return;
        }
        updated.capability_fallback_scope =
            ParseCapabilityFallbackScope(scope_value);
        touched = true;
      }
    } catch (const json::exception &) {
      SendAll(session, BuildResponse(BuildErrorBody("invalid JSON body"), 400,
                                     "Bad Request"));
      return;
    }
    if (!touched) {
      SendAll(session, BuildResponse(BuildErrorBody(
                                         "at least one routing policy field is "
                                         "required"),
                                     400, "Bad Request"));
      return;
    }

    {
      std::lock_guard<std::mutex> policy_lock(policy_update_mutex_);
      ModelSelectionOptions previous;
      {
        std::lock_guard<std::mutex> lock(model_selection_mutex_);
        previous = model_selection_options_;
        model_selection_options_ = updated;
      }
      if (scheduler_) {
        scheduler_->UpdateModelSelectionOptions(updated);
      }
      if (policy_store_) {
        auto previous_store_policy = policy_store_->RoutingPolicy();
        RoutingPolicyEntry routing_policy;
        routing_policy.allow_default_fallback =
            updated.allow_capability_fallback_for_default;
        routing_policy.require_ready_backend = updated.require_ready_backend;
        routing_policy.fallback_scope =
            CapabilityFallbackScopeToString(updated.capability_fallback_scope);
        policy_store_->SetRoutingPolicy(routing_policy);
        if (!policy_store_->Save()) {
          if (previous_store_policy.has_value()) {
            policy_store_->SetRoutingPolicy(*previous_store_policy);
          } else {
            policy_store_->ClearRoutingPolicy();
          }
          {
            std::lock_guard<std::mutex> lock(model_selection_mutex_);
            model_selection_options_ = previous;
          }
          if (scheduler_) {
            scheduler_->UpdateModelSelectionOptions(previous);
          }
          SendAll(session,
                  BuildResponse(BuildErrorBody("policy_persist_failed"), 500,
                                "Internal Server Error"));
          if (audit_logger_) {
            audit_logger_->Log(auth_ctx.subject, "", "policy_persist_failed",
                               "routing_policy_update");
          }
          return;
        }
      }
    }

    json payload{
        {"status", "ok"},
        {"allow_default_fallback",
         updated.allow_capability_fallback_for_default},
        {"require_ready_backend", updated.require_ready_backend},
        {"fallback_scope",
         CapabilityFallbackScopeToString(updated.capability_fallback_scope)},
    };
    SendAll(session, BuildResponse(payload.dump()));
    if (audit_logger_) {
      audit_logger_->Log(auth_ctx.subject, "", "routing_policy_update",
                         payload.dump());
    }
    return;
  }

  // ── Prefix cache admin endpoints (Workstream C) ──────────────────────────
  // GET  /v1/admin/cache       — live cache size/capacity + hit/miss metrics
  // POST /v1/admin/cache/warm  — pre-seed a cache entry with raw BPE token IDs

  if (method == "GET" && path == "/v1/admin/cache") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    auto *cache = scheduler_ ? scheduler_->PrefixCache() : nullptr;
    auto *paged_kv = scheduler_ ? scheduler_->Cache() : nullptr;
    auto cm = GlobalMetrics().GetCacheMetrics();
    const auto inferflux_cuda_model_memory =
        metrics_ ? metrics_->GetInferfluxCudaModelMemorySnapshot()
                 : MetricsRegistry::InferfluxCudaModelMemorySnapshot{};
    const auto inferflux_cuda_kv_memory =
        metrics_ ? metrics_->GetInferfluxCudaKvMemorySnapshot()
                 : MetricsRegistry::InferfluxCudaKvMemorySnapshot{};
    const auto paged_kv_usage =
        paged_kv ? paged_kv->GetUsageSnapshot() : PagedKVCache::UsageSnapshot{};
    const auto prefix_memory =
        cache ? cache->MemorySnapshot() : RadixPrefixMemorySnapshot{};
    const auto policy =
        scheduler_ ? scheduler_->PrefixCacheStatus() : PrefixPolicyStatus{};
    double hit_rate = (cm.hits + cm.misses) > 0
                          ? static_cast<double>(cm.hits) /
                                static_cast<double>(cm.hits + cm.misses)
                          : 0.0;
    json memory_domains = json::object();
    for (const auto &entry : inferflux_cuda_model_memory.domains) {
      memory_domains[entry.first] = {
          {"reserved_bytes", static_cast<int64_t>(entry.second.reserved_bytes)},
          {"in_use_bytes", static_cast<int64_t>(entry.second.in_use_bytes)},
          {"high_water_bytes",
           static_cast<int64_t>(entry.second.high_water_bytes)},
          {"evictable_bytes",
           static_cast<int64_t>(entry.second.evictable_bytes)},
      };
    }
    json payload{
        {"size", cache ? static_cast<int64_t>(cache->Size()) : 0},
        {"capacity", cache ? cache->Capacity() : 0},
        {"prefix_policy",
         {{"adaptive_prefix_retention", policy.adaptive_prefix_retention},
          {"checkpoint_budget_bytes", policy.checkpoint_budget_bytes},
          {"checkpoint_bytes", policy.checkpoint_bytes},
          {"checkpoint_entries", policy.checkpoint_entries},
          {"checkpoint_restores", policy.checkpoint_restores},
          {"checkpoint_saves", policy.checkpoint_saves},
          {"skipped_donations", policy.skipped_donations}}},
        {"hits", static_cast<int64_t>(cm.hits)},
        {"misses", static_cast<int64_t>(cm.misses)},
        {"hit_rate", hit_rate},
        {"partial_hits", static_cast<int64_t>(cm.partial_hits)},
        {"matched_tokens", static_cast<int64_t>(cm.matched_tokens)},
        {"kv_reuse_count", static_cast<int64_t>(cm.kv_reuse_count)},
        {"kv_reuse_tokens", static_cast<int64_t>(cm.kv_reuse_tokens)},
        {"memory",
         {{"inferflux_cuda_model",
           {{"model", inferflux_cuda_model_memory.model_label},
            {"reserved_bytes", static_cast<int64_t>(inferflux_cuda_model_memory
                                                        .total.reserved_bytes)},
            {"in_use_bytes", static_cast<int64_t>(inferflux_cuda_model_memory
                                                      .total.in_use_bytes)},
            {"high_water_bytes",
             static_cast<int64_t>(
                 inferflux_cuda_model_memory.total.high_water_bytes)},
            {"evictable_bytes",
             static_cast<int64_t>(
                 inferflux_cuda_model_memory.total.evictable_bytes)},
            {"domains", std::move(memory_domains)}}},
          {"inferflux_cuda_kv",
           {{"total_bytes",
             static_cast<int64_t>(inferflux_cuda_kv_memory.total_bytes)},
            {"active_bytes",
             static_cast<int64_t>(inferflux_cuda_kv_memory.active_bytes)},
            {"prefix_retained_bytes",
             static_cast<int64_t>(
                 inferflux_cuda_kv_memory.prefix_retained_bytes)},
            {"free_bytes",
             static_cast<int64_t>(inferflux_cuda_kv_memory.free_bytes)},
            {"active_sequences", inferflux_cuda_kv_memory.active_sequences},
            {"prefix_retained_sequences",
             inferflux_cuda_kv_memory.prefix_retained_sequences},
            {"free_sequences", inferflux_cuda_kv_memory.free_sequences},
            {"max_sequences", inferflux_cuda_kv_memory.max_sequences}}},
          {"paged_kv",
           {{"total_blocks", static_cast<int64_t>(paged_kv_usage.total_blocks)},
            {"max_blocks", static_cast<int64_t>(paged_kv_usage.max_blocks)},
            {"used_blocks", static_cast<int64_t>(paged_kv_usage.used_blocks)},
            {"free_blocks", static_cast<int64_t>(paged_kv_usage.free_blocks)},
            {"page_size_bytes",
             static_cast<int64_t>(paged_kv_usage.page_size_bytes)},
            {"total_bytes", static_cast<int64_t>(paged_kv_usage.total_bytes())},
            {"used_bytes", static_cast<int64_t>(paged_kv_usage.used_bytes())},
            {"free_bytes", static_cast<int64_t>(paged_kv_usage.free_bytes())},
            {"prefix_retained_blocks",
             static_cast<int64_t>(prefix_memory.unique_retained_blocks)},
            {"prefix_retained_bytes",
             static_cast<int64_t>(prefix_memory.retained_bytes)},
            {"prefix_live_sequences",
             static_cast<int64_t>(prefix_memory.live_sequences)}}}}}};
    SendAll(session, BuildResponse(payload.dump()));
    return;
  }

  if (method == "POST" && path == "/v1/admin/cache/warm") {
    if (!RequireScope(auth_ctx, "admin", session, "admin scope required")) {
      return;
    }
    auto *cache = scheduler_ ? scheduler_->PrefixCache() : nullptr;
    if (!cache) {
      SendAll(session, BuildResponse(BuildErrorBody("cache_unavailable"), 503,
                                     "Service Unavailable"));
      return;
    }
    const auto j = json::parse(body, nullptr, false);
    const auto valid_ids = [](const json &ids) {
      return ids.is_array() && !ids.empty() &&
             std::all_of(ids.begin(), ids.end(), [](const json &id) {
               return id.is_number_integer() && id >= 0 &&
                      id.get<uint64_t>() <= std::numeric_limits<int>::max();
             });
    };
    if (!j.contains("tokens") || !valid_ids(j["tokens"])) {
      SendAll(session, BuildResponse(BuildErrorBody("invalid_cache_tokens"),
                                     400, "Bad Request"));
      return;
    }
    // Older clients supplied page IDs. Accept the wire format without
    // ever adopting caller-provided pages or creating a reusable KV donor.
    if (j.contains("block_table") && !valid_ids(j["block_table"])) {
      SendAll(session, BuildResponse(BuildErrorBody("invalid_block_table"), 400,
                                     "Bad Request"));
      return;
    }
    if (!cache->Insert(j["tokens"].get<std::vector<int>>(), {}, -1, nullptr)) {
      SendAll(session, BuildResponse(BuildErrorBody("prefix_warm_declined"),
                                     409, "Conflict"));
      return;
    }
    SendAll(session,
            BuildResponse(json({{"status", "ok"},
                                {"metadata_only", true},
                                {"size", static_cast<int64_t>(cache->Size())}})
                              .dump()));
    return;
  }

  // ── OpenAI-standard /v1/models
  // ────────────────────────────────────────────── GET /v1/models          —
  // list all registered models (read scope) GET /v1/models/{id}     — describe
  // a single model (read scope)
  //
  // Distinct from the admin-only /v1/admin/models (load/unload/default).
  // Every OpenAI-compatible SDK (LangChain, LlamaIndex, openai-python) calls
  // this endpoint to discover available models.
  static constexpr std::size_t kV1ModelsPrefixLen = 11; // "/v1/models/"
  if (method == "GET" &&
      (path == "/v1/models" ||
       (path.size() > kV1ModelsPrefixLen &&
        path.substr(0, kV1ModelsPrefixLen) == "/v1/models/"))) {
    if (!RequireScope(auth_ctx, "read", session, "read scope required")) {
      return;
    }
    auto *router = scheduler_ ? scheduler_->Router() : nullptr;
    auto models = router ? router->ListModels() : std::vector<ModelInfo>{};
    // Epoch for created timestamp — use a stable server-start approximation.
    const auto created_ts = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());

    if (path == "/v1/models") {
      json data = json::array();
      for (const auto &m : models) {
        auto model = BuildOpenAIModelJson(m, created_ts);
        const auto backend = router->GetBackend(m.id);
        model["runtime"] = BuildModelRuntimeJson(
            m, backend.get(), scheduler_->PrefixReuseEnabled(),
            scheduler_->SessionHandlesEnabled());
        data.push_back(std::move(model));
      }
      SendAll(session,
              BuildResponse(json({{"object", "list"}, {"data", data}}).dump()));
      return;
    }

    // /v1/models/{id}
    std::string model_id = path.substr(kV1ModelsPrefixLen); // strip prefix
    if (const ModelInfo *model = FindModelById(models, model_id)) {
      auto payload = BuildOpenAIModelJson(*model, created_ts);
      const auto backend = router->GetBackend(model->id);
      payload["runtime"] = BuildModelRuntimeJson(
          *model, backend.get(), scheduler_->PrefixReuseEnabled(),
          scheduler_->SessionHandlesEnabled());
      SendAll(session, BuildResponse(payload.dump()));
      return;
    }
    SendAll(session, BuildModelNotFoundResponse());
    return;
  }

  // ── POST /v1/embeddings ──────────────────────────────────────────────────
  // OpenAI-compatible embeddings endpoint.  Two llama_context instances share
  // one llama_model* so weights are in RAM only once (structurally impossible
  // across process boundaries).  Requires "read" scope.
  if (request_class == RequestClass::kEmbeddings) {
    if (!RequireScope(auth_ctx, "read", session, "read scope required")) {
      return;
    }
    std::string embed_model;
    std::string embedding_encoding = "float";
    std::vector<std::string> inputs;
    try {
      auto j = json::parse(body);
      if (j.contains("encoding_format")) {
        if (!j["encoding_format"].is_string() ||
            (j["encoding_format"] != "float" &&
             j["encoding_format"] != "base64")) {
          SendAll(session,
                  BuildResponse(
                      BuildErrorBody("encoding_format must be float or base64"),
                      400, "Bad Request"));
          return;
        }
        embedding_encoding = j["encoding_format"].get<std::string>();
      }
      if (j.contains("model") && j["model"].is_string()) {
        embed_model = j["model"].get<std::string>();
      }
      if (j.contains("input")) {
        if (j["input"].is_string()) {
          inputs.push_back(j["input"].get<std::string>());
        } else if (j["input"].is_array()) {
          for (const auto &item : j["input"]) {
            if (item.is_string()) {
              inputs.push_back(item.get<std::string>());
            }
          }
        }
      }
    } catch (const json::exception &ex) {
      LogJsonParseFailure("embeddings.post", ex);
    }
    if (inputs.empty() || inputs.size() > 4096) {
      SendAll(session,
              BuildResponse(BuildErrorBody("input requires 1 to 4096 strings"),
                            400, "Bad Request"));
      return;
    }

    // Resolve backend with capability-aware fallback semantics.
    auto *router = scheduler_ ? scheduler_->Router() : nullptr;
    std::shared_ptr<BackendInterface> embed_backend;
    std::string resolved_model = embed_model.empty() ? "default" : embed_model;
    if (router) {
      BackendFeatureRequirements requirements =
          BuildEmbeddingFeatureRequirements();
      ModelSelectionOptions embedding_options;
      {
        std::lock_guard<std::mutex> lock(model_selection_mutex_);
        embedding_options = model_selection_options_;
      }
      embedding_options.require_ready_backend = true;
      auto selection = SelectModelForRequest(router, embed_model, requirements,
                                             embedding_options);
      if (selection.status == ModelSelectionStatus::kNotFound &&
          !embed_model.empty() && !IsDefaultModelAlias(embed_model)) {
        SendAll(session, BuildResponse(BuildErrorBody("model_not_found"), 404,
                                       "Not Found"));
        if (audit_logger_) {
          audit_logger_->Log(auth_ctx.subject, embed_model, "model_not_found",
                             "Unknown embeddings model");
        }
        return;
      }
      if (selection.status == ModelSelectionStatus::kUnsupported) {
        if (metrics_) {
          metrics_->RecordCapabilityRejection(selection.info.backend,
                                              selection.missing_feature);
        }
        SendAll(session,
                BuildResponse(
                    BuildErrorBody(selection.reason.empty()
                                       ? "Selected model does not support "
                                         "embeddings"
                                       : selection.reason),
                    422, "Unprocessable Entity"));
        if (audit_logger_) {
          audit_logger_->Log(auth_ctx.subject,
                             selection.info.id.empty() ? resolved_model
                                                       : selection.info.id,
                             "capability_reject",
                             selection.reason.empty() ? "embeddings unsupported"
                                                      : selection.reason);
        }
        return;
      }
      if (selection.status == ModelSelectionStatus::kSelected) {
        embed_backend = selection.backend;
        if (!selection.info.id.empty()) {
          resolved_model = selection.info.id;
        }
        if (selection.used_fallback && metrics_) {
          metrics_->RecordCapabilityRouteFallback(
              selection.fallback_from_backend, selection.info.backend,
              selection.fallback_feature.empty() ? "unsupported_feature"
                                                 : selection.fallback_feature);
        }
      }
    }
    if (!embed_backend || !embed_backend->IsReady()) {
      SendAll(session, BuildResponse(BuildErrorBody("no_backend"), 503,
                                     "Service Unavailable"));
      return;
    }

    // Join the same scheduler as generation. It yields large arrays between
    // bounded embedding batches, retaining model ownership across slices.
    InferenceRequest request;
    request.model = resolved_model;
    request.embedding_inputs = inputs;
    request.client_request_id =
        GetHeaderValue(headers, "x-inferflux-client-request-id");
    request.cancellation_flag = std::make_shared<std::atomic<bool>>(false);
    auto cancellation = request.cancellation_flag;
    const auto request_context = tracing::ChildContext(
        tracing::ParseTraceparent(GetHeaderValue(headers, "traceparent")));
    request.trace_id = request_context.trace_id;
    auto future = scheduler_->Embed(std::move(request));
    while (future.wait_for(std::chrono::milliseconds(50)) !=
           std::future_status::ready) {
#ifndef _WIN32
      // Read-side EOF may be a valid HTTP half-close. Darwin also reports
      // POLLHUP for SHUT_WR, so only Linux's stronger hangup indication is
      // usable here. Other POSIX platforms cancel on socket errors; a clean
      // peer close may remain undetectable until the response write.
      pollfd socket{session.fd, POLLIN, 0};
      short cancelled_events = POLLERR | POLLNVAL;
#ifdef __linux__
      cancelled_events |= POLLHUP;
#endif
      if (::poll(&socket, 1, 0) > 0 && (socket.revents & cancelled_events)) {
        cancellation->store(true);
        return;
      }
#endif
    }
    const auto result = future.get();
    if (result.no_backend) {
      SendAll(session, BuildResponse(BuildErrorBody(result.completion), 503,
                                     "Service Unavailable"));
      return;
    }
    json data = json::array();
    const int total_tokens = result.prompt_tokens;
    resolved_model = result.model_id;
    for (std::size_t idx = 0; idx < result.embeddings.size(); ++idx) {
      data.push_back(
          {{"object", "embedding"},
           {"embedding", BuildEmbeddingValue(result.embeddings[idx],
                                             embedding_encoding == "base64")},
           {"index", static_cast<int>(idx)}});
    }

    json resp = {
        {"object", "list"},
        {"data", data},
        {"model", resolved_model},
        {"usage",
         {{"prompt_tokens", total_tokens}, {"total_tokens", total_tokens}}}};
    const auto correlation =
        GetHeaderValue(headers, "x-inferflux-client-request-id");
    if (!correlation.empty()) {
      resp["client_request_id"] = correlation;
    }
    std::string response_headers;
    if (request_context.valid()) {
      response_headers =
          "traceparent: " + request_context.ToTraceparent() + "\r\n";
    }
    if (!correlation.empty()) {
      response_headers +=
          "x-inferflux-client-request-id: " + correlation + "\r\n";
    }
    SendAll(session, BuildResponse(resp.dump(), 200, "OK", response_headers));
    return;
  }

  if (method == "POST" && path == "/v1/tokenize") {
    if (!RequireScope(auth_ctx, "read", session, "read scope required")) {
      return;
    }
    auto req = ParseTokenizeRequest(body);
    if (!req.ok) {
      SendAll(session,
              BuildResponse(BuildErrorBody(req.error), 400, "Bad Request"));
      return;
    }

    // Tokenization needs no special capability — any loaded model brings a
    // tokenizer — so resolve with default (empty) requirements, mirroring
    // the embeddings flow otherwise.
    auto *router = scheduler_ ? scheduler_->Router() : nullptr;
    std::shared_ptr<BackendInterface> tokenize_backend;
    std::string resolved_model = req.model.empty() ? "default" : req.model;
    if (router) {
      BackendFeatureRequirements requirements;
      ModelSelectionOptions tokenize_options;
      {
        std::lock_guard<std::mutex> lock(model_selection_mutex_);
        tokenize_options = model_selection_options_;
      }
      tokenize_options.require_ready_backend = true;
      auto selection = SelectModelForRequest(router, req.model, requirements,
                                             tokenize_options);
      if (selection.status == ModelSelectionStatus::kNotFound &&
          !req.model.empty() && !IsDefaultModelAlias(req.model)) {
        SendAll(session, BuildResponse(BuildErrorBody("model_not_found"), 404,
                                       "Not Found"));
        if (audit_logger_) {
          audit_logger_->Log(auth_ctx.subject, req.model, "model_not_found",
                             "Unknown tokenize model");
        }
        return;
      }
      if (selection.status == ModelSelectionStatus::kUnsupported) {
        SendAll(session,
                BuildResponse(BuildErrorBody(selection.reason.empty()
                                                 ? "Selected model does not "
                                                   "support tokenization"
                                                 : selection.reason),
                              422, "Unprocessable Entity"));
        return;
      }
      if (selection.status == ModelSelectionStatus::kSelected) {
        tokenize_backend = selection.backend;
        if (!selection.info.id.empty()) {
          resolved_model = selection.info.id;
        }
      }
    }
    if (!tokenize_backend || !tokenize_backend->IsReady()) {
      SendAll(session, BuildResponse(BuildErrorBody("no_backend"), 503,
                                     "Service Unavailable"));
      return;
    }

    std::vector<int> counts;
    counts.reserve(req.inputs.size());
    for (const auto &input : req.inputs) {
      counts.push_back(tokenize_backend->TokenCount(input));
    }
    SendAll(session, BuildResponse(BuildTokenizeBody(resolved_model, counts)));
    return;
  }

  if (request_class == RequestClass::kGeneration) {
    if (!RequireScope(auth_ctx, "generate", session,
                      "generate scope required")) {
      return;
    }
    auto parsed = ParseJsonPayload(body);
    auto LogToolEvent = [](const std::string &line) {
      if (const char *path = std::getenv("INFERFLUX_LOG_TOOL_CALLS")) {
        std::ofstream out(path, std::ios::app);
        if (out) {
          out << line << std::endl;
        }
      }
    };
    if (!parsed.response_format_ok) {
      auto payload = BuildResponse(BuildErrorBody(parsed.response_format_error),
                                   400, "Bad Request");
      SendAll(session, payload);
      return;
    }

    InferenceRequest req;
    // Note: req.prompt is set below after the tool/template block which
    // handles both the messages chat path and the direct prompt path.
    if (parsed.max_tokens > 0) {
      req.max_tokens = parsed.max_tokens;
    }
    req.model = parsed.model;
    req.cache_subject = auth_ctx.CacheSubject();
    req.session_id = parsed.session_id;
    if (req.session_id.empty()) {
      req.session_id = GetHeaderValue(headers, "x-inferflux-session-id");
    }
    req.client_request_id = parsed.client_request_id;
    if (req.client_request_id.empty()) {
      req.client_request_id =
          GetHeaderValue(headers, "x-inferflux-client-request-id");
    }
    // Header and body are equivalent inputs to the public echo contract.
    // Response serialization consumes the parsed payload below, while the
    // scheduler/logging path consumes req, so keep the resolved value in both.
    parsed.client_request_id = req.client_request_id;
    req.json_mode = parsed.json_mode;
    if (parsed.has_response_format) {
      req.response_format.has_format = true;
      req.response_format.type = parsed.response_format_type;
      req.response_format.schema = parsed.response_format_schema;
      req.response_format.grammar = parsed.response_format_grammar;
      req.response_format.root = parsed.response_format_root;
    }
    req.stream = parsed.stream;
    if (parsed.logprobs) {
      req.collect_logprobs = true;
      // top_logprobs=0 means selected-token logprob only (no alternatives).
      // CollectLogprob skips the O(V log V) partial-sort when top_n==0.
      req.logprob_top_n = parsed.top_logprobs; // 0-20, already clamped above
    }

    // Sampling parameters (temperature, top_p, top_k, etc.).
    req.sampling = {parsed.temperature,
                    parsed.top_p,
                    parsed.top_k,
                    parsed.min_p,
                    parsed.frequency_penalty,
                    parsed.presence_penalty,
                    parsed.repetition_penalty,
                    /*penalty_last_n=*/64,
                    parsed.seed,
                    parsed.logit_bias};

    // Stop sequences.
    req.stop = parsed.stop;

    // §2.2: attach decoded images (populated when messages contain image_url
    // parts).
    if (parsed.has_images) {
      req.has_images = true;
      req.images = std::move(parsed.images);
      GlobalMetrics().RecordImagePreprocess(static_cast<int>(req.images.size()),
                                            0.0);
    }

    // W3C Trace Context (OBS-2): propagate trace-id from incoming traceparent
    // header.
    {
      std::string tp_header = GetHeaderValue(headers, "traceparent");
      if (!tp_header.empty()) {
        auto parent_ctx = tracing::ParseTraceparent(tp_header);
        req.trace_id = parent_ctx.trace_id;
      }
    }

    // §2.3: tool schema injection + model-native chat template formatting.
    bool use_tools = (parsed.has_tool_schema || !parsed.tools.empty()) &&
                     parsed.tool_choice != "none";
    if (path == "/v1/completions" && use_tools) {
      SendAll(session, BuildResponse(
                           BuildErrorBody("tools require /v1/chat/completions"),
                           400, "Bad Request"));
      return;
    }
    if (use_tools && std::getenv("INFERFLUX_LOG_TOOL_CALLS")) {
      std::cout << "[tools] request provided " << parsed.tools.size()
                << " tool definition(s); choice=" << parsed.tool_choice
                << std::endl;
    }
    if (use_tools) {
      LogToolEvent("request tools=" + std::to_string(parsed.tools.size()) +
                   " choice=" + parsed.tool_choice);
    }

    // §2.3 model-native chat template path.
    // When a real model is loaded, format the conversation using the model's
    // built-in template (llama_chat_apply_template).  Tool definitions are
    // injected as the first system message so the model-specific role tokens
    // wrap them correctly.
    //
    // /v1/completions with a raw prompt is auto-wrapped as a user message so
    // instruct-tuned models receive proper chat formatting.  This eliminates
    // the semantic divergence between native and llama.cpp backends that occurs
    // when raw text is fed to instruction-tuned models without special tokens.
    //
    // When no model is available (stub mode) or the template is unsupported,
    // we fall back to FlattenMessages + BuildToolSystemPrompt.
    bool use_native_template = false;

    // Auto-wrap raw /v1/completions prompt as a chat user message.
    if (!parsed.prompt.empty() && parsed.messages.empty()) {
      parsed.messages.push_back({/*role=*/"user", /*content=*/parsed.prompt});
      parsed.prompt.clear();
    }

    if (!parsed.messages.empty()) {
      auto *router = scheduler_->Router();
      if (router) {
        auto *info = router->Resolve(parsed.model);
        if (info) {
          auto backend = router->GetBackend(info->id);
          if (backend && backend->IsReady()) {
            // Build message list: prepend tool schema as system message if
            // needed.
            std::vector<std::pair<std::string, std::string>> msgs;
            if (use_tools && !parsed.tools.empty()) {
              msgs.push_back(
                  {"system", BuildToolSystemPrompt(
                                 parsed.tools, parsed.tool_choice_function)});
            }
            for (const auto &m : parsed.messages) {
              if (!m.role.empty() || !m.content.empty()) {
                msgs.push_back({m.role, m.content});
              }
            }
            auto tmpl = backend->FormatChatMessages(
                msgs, /*add_assistant_prefix=*/true);
            if (tmpl.valid) {
              req.prompt = tmpl.prompt;
              req.chat_template_family = tmpl.family;
              use_native_template = true;
              LogToolEvent("native_template=true msgs=" +
                           std::to_string(msgs.size()));
            }
          }
        }
      }
    }

    if (!use_native_template) {
      // Fallback: flat concatenation + preamble injection (stub / unsupported
      // template models).
      if (!parsed.prompt.empty()) {
        req.prompt = parsed.prompt;
      } else if (!parsed.messages.empty()) {
        req.prompt = FlattenMessages(parsed.messages);
      }
      if (use_tools && !parsed.tools.empty()) {
        std::string tool_prefix =
            BuildToolSystemPrompt(parsed.tools, parsed.tool_choice_function);
        req.prompt =
            req.prompt.empty() ? tool_prefix : tool_prefix + "\n" + req.prompt;
      }
    }

    // Snapshotted before scheduler_->Generate(std::move(req)) below leaves
    // req in a moved-from state — mirrors the existing
    // stream_collect_logprobs pattern for the same reason.
    ChatTemplateFamily chat_template_family = req.chat_template_family;
    // Stub mode has no loaded backend whose tokenizer metadata can identify
    // the response format. Detect harmony's unambiguous channel marker in the
    // canned completion so model-free contract tests exercise the same parser
    // a ready gpt-oss backend selects. Plain text and <think> stubs retain the
    // ChatML-family default.
    if (!use_native_template) {
      if (const char *stub = std::getenv("INFERFLUX_STUB_COMPLETION")) {
        if (DetectChatTemplateFamily(stub) == ChatTemplateFamily::kHarmony) {
          chat_template_family = ChatTemplateFamily::kHarmony;
        }
      }
    }

    req.priority = static_cast<int>(auth_ctx.scopes.count("admin") ? 10 : 0);
    if (req.prompt.empty()) {
      auto payload =
          BuildResponse(BuildErrorBody("prompt or messages are required"), 400,
                        "Bad Request");
      SendAll(session, payload);
      return;
    }

    const auto admission = EvaluateGenerationAdmissionDecision();
    if (!admission.allowed) {
      auto payload =
          BuildResponse(BuildErrorBody(admission.error), admission.http_status,
                        "Service Unavailable");
      SendAll(session, payload);
      if (audit_logger_) {
        audit_logger_->Log(auth_ctx.subject, parsed.model, admission.error,
                           admission.reason);
      }
      return;
    }

    if (auto *router = scheduler_ ? scheduler_->Router() : nullptr) {
      ModelSelectionOptions generation_options;
      {
        std::lock_guard<std::mutex> lock(model_selection_mutex_);
        generation_options = model_selection_options_;
      }
      generation_options.require_ready_backend = false;
      auto selection = SelectModelForRequest(
          router, parsed.model,
          BuildGenerationRequirements(
              parsed, speculative_decoder_ && speculative_decoder_->Enabled()),
          generation_options);
      if (selection.status == ModelSelectionStatus::kNotFound &&
          !parsed.model.empty() && !IsDefaultModelAlias(parsed.model)) {
        auto payload =
            BuildResponse(BuildErrorBody("model_not_found"), 404, "Not Found");
        SendAll(session, payload);
        if (audit_logger_) {
          audit_logger_->Log(auth_ctx.subject, parsed.model, "model_not_found",
                             "Unknown requested model");
        }
        return;
      }
      if (selection.status == ModelSelectionStatus::kUnsupported) {
        if (metrics_) {
          metrics_->RecordCapabilityRejection(selection.info.backend,
                                              selection.missing_feature);
        }
        auto payload = BuildResponse(
            BuildErrorBody(selection.reason.empty()
                               ? "Selected model does not support "
                                 "requested features"
                               : selection.reason),
            422, "Unprocessable Entity");
        SendAll(session, payload);
        if (audit_logger_) {
          audit_logger_->Log(
              auth_ctx.subject,
              selection.info.id.empty() ? parsed.model : selection.info.id,
              "capability_reject",
              selection.reason.empty() ? "requested feature unsupported"
                                       : selection.reason);
        }
        return;
      }
    }

    // Internal prompt templating must never change the public wire dialect.
    const bool chat_mode = (path == "/v1/chat/completions");

    // /v1/completions is deprecated per OpenAI API (Jan 2024).
    // Log once and add Deprecation header to response.
    const bool is_legacy_completions =
        (path == "/v1/completions" && !chat_mode);
    if (is_legacy_completions) {
      static std::once_flag warned;
      std::call_once(warned, [] {
        inferflux::log::Warn(
            "server",
            "/v1/completions is deprecated; use /v1/chat/completions instead");
      });
    }
    std::string guard_reason;
    if (guardrail_ && guardrail_->Enabled()) {
      // Scan only caller-authored text: the raw completions prompt and
      // user-role chat turns. DELIBERATE SCOPE: system prompts and tool
      // results are machine-assembled context that routinely quotes repo
      // content, and keyword-blocking those hard-400s the request - because
      // agent clients replay their context on every turn, a single flagged
      // tool result would poison the session permanently. Consequence (for
      // hostile-client analysis): text moved into a system role evades the
      // keyword scan; use OPA policies on the same endpoint for content
      // policy that must see the full prompt.
      std::string guard_text = parsed.prompt;
      for (const auto &m : parsed.messages) {
        if (m.role == "user") {
          guard_text += m.content;
          guard_text += '\n';
        }
      }
      if (!guardrail_->Check(guard_text, &guard_reason)) {
        auto payload =
            BuildResponse(BuildErrorBody(guard_reason), 400, "Bad Request");
        SendAll(session, payload);
        if (audit_logger_) {
          audit_logger_->Log(auth_ctx.subject, parsed.model, "blocked",
                             guard_reason);
        }
        return;
      }
    }
    // ── Multi-completion path (n>1 or best_of>1) ──────────────────────────
    // Must be handled before the streaming setup because n>1 is incompatible
    // with SSE streaming (no way to interleave independent completion tokens).
    if (parsed.n > 1 || parsed.best_of > 1) {
      if (parsed.stream) {
        SendAll(session,
                BuildResponse(
                    BuildErrorBody("n>1 and best_of not supported with stream"),
                    400, "Bad Request"));
        return;
      }
      const int n_return = parsed.n;
      const int n_generate = parsed.best_of; // best_of >= n enforced at parse

      // For best_of ranking we need per-token logprobs; force them internally
      // even when the caller did not request them.
      bool need_internal_logprobs =
          (n_generate > n_return) && !req.collect_logprobs;
      if (need_internal_logprobs) {
        req.collect_logprobs = true;
        // logprob_top_n stays 0: only selected-token logprob needed for sum.
      }

      std::vector<std::future<InferenceResult>> futures;
      futures.reserve(n_generate);
      try {
        for (int i = 0; i < n_generate; ++i) {
          InferenceRequest cur = req;
          // Give each generation a different seed so results vary.
          if (i > 0) {
            cur.sampling.seed = (parsed.seed == UINT32_MAX)
                                    ? UINT32_MAX
                                    : parsed.seed + static_cast<uint32_t>(i);
          }
          futures.push_back(scheduler_->Generate(std::move(cur)));
        }
      } catch (const std::exception &ex) {
        if (metrics_)
          metrics_->RecordError();
        SendAll(session,
                BuildResponse(BuildErrorBody(ex.what()), 500, "Error"));
        return;
      }

      std::vector<InferenceResult> all_results;
      all_results.reserve(n_generate);
      int total_completion_tokens = 0;
      for (auto &f : futures) {
        auto r = f.get();
        total_completion_tokens += r.completion_tokens;
        all_results.push_back(std::move(r));
      }
      if (std::any_of(all_results.begin(), all_results.end(),
                      [](const auto &r) { return r.sequence_overloaded; })) {
        if (metrics_)
          metrics_->RecordError();
        SendAll(session, BuildResponse(BuildErrorBody("sequence_overloaded"),
                                       503, "Service Unavailable"));
        return;
      }

      // If best_of > n, rank by cumulative logprob and keep top n.
      if (n_generate > n_return) {
        auto cumlogprob = [](const InferenceResult &r) -> double {
          double s = 0.0;
          for (const auto &tlp : r.logprobs)
            s += static_cast<double>(tlp.logprob);
          return s;
        };
        std::sort(all_results.begin(), all_results.end(),
                  [&](const InferenceResult &a, const InferenceResult &b) {
                    return cumlogprob(a) > cumlogprob(b);
                  });
        all_results.resize(n_return);
        // Strip logprobs if they were only needed for ranking.
        if (need_internal_logprobs) {
          for (auto &r : all_results)
            r.logprobs.clear();
        }
      }

      // Reasoning separation (#W1): strip <think> blocks from the visible
      // completion; the extracted reasoning rides in its own response field
      // and the token count in usage details. No-op when the output has no
      // <think> block.
      int reasoning_tokens = 0;
      std::string reasoning_content;
      if (chat_mode && !ReasoningSplitDisabled()) {
        for (auto &r : all_results) {
          auto parts = inferflux::ResponseSplitter::Split(chat_template_family,
                                                          r.completion);
          if (!parts.reasoning.empty()) {
            reasoning_content = parts.reasoning;
            // 1 per choice with reasoning — a "billed reasoning present"
            // indicator consistent with the single-completion (also 1) and
            // streaming (piece count) paths, NOT a byte length (ADR-0006).
            reasoning_tokens += 1;
            r.completion = std::move(parts.content);
          }
        }
      }

      // Detect tool calls per choice.
      std::vector<ToolCallExtraction> per_result_extractions;
      per_result_extractions.reserve(all_results.size());
      for (auto &r : all_results) {
        if (use_tools) {
          bool is_stub =
              r.no_backend || r.completion.find("No model backend is loaded") !=
                                  std::string::npos;
          if (is_stub && !parsed.tools.empty()) {
            per_result_extractions.push_back(ToolCallExtraction{
                {MakeStubToolCall(parsed.tools.front().function.name,
                                  json{{"reason", "no_model_available"}})},
                ""});
          } else {
            per_result_extractions.push_back(DetectToolCalls(r.completion));
          }
        } else {
          per_result_extractions.push_back({});
        }
      }

      // Record aggregate metrics using the first result for token counts.
      if (metrics_ && !all_results.empty() && !all_results[0].no_backend &&
          !IsBackendEmptyResponse(all_results[0])) {
        metrics_->RecordSuccess(all_results[0].prompt_tokens,
                                total_completion_tokens);
      }
      if (audit_logger_ && !all_results.empty()) {
        audit_logger_->LogRequest(auth_ctx.subject, parsed.model, req.prompt,
                                  all_results[0].completion,
                                  all_results[0].prompt_tokens,
                                  total_completion_tokens);
      }

      SpanContext mc_parent;
      mc_parent.trace_id = req.trace_id;
      SpanContext mc_ctx = tracing::ChildContext(mc_parent);
      std::string mc_trace_hdr;
      if (mc_ctx.valid())
        mc_trace_hdr = "traceparent: " + mc_ctx.ToTraceparent() + "\r\n";

      SendAll(session,
              BuildResponse(
                  BuildCompletionBody(all_results, total_completion_tokens,
                                      parsed, chat_mode, per_result_extractions,
                                      reasoning_content, reasoning_tokens,
                                      chat_template_family),
                  200, "OK", mc_trace_hdr));
      return;
    }
    // ── End multi-completion path ──────────────────────────────────────────

    // Build a child SpanContext for this request so downstream services can
    // correlate spans. The traceparent is emitted in the response header.
    SpanContext parent_ctx;
    parent_ctx.trace_id = req.trace_id;
    SpanContext request_ctx = tracing::ChildContext(parent_ctx);
    std::string trace_response_header;
    if (request_ctx.valid()) {
      trace_response_header =
          "traceparent: " + request_ctx.ToTraceparent() + "\r\n";
    }
    if (!parsed.client_request_id.empty()) {
      trace_response_header +=
          "x-inferflux-client-request-id: " + parsed.client_request_id + "\r\n";
    }
    if (is_legacy_completions) {
      trace_response_header +=
          "Deprecation: true\r\n"
          "Sunset: 2025-06-01\r\n"
          "Link: </v1/chat/completions>; rel=\"successor-version\"\r\n";
    }

    std::string stream_id;
    std::time_t stream_ts = 0;
    auto stream_mutex = std::make_shared<std::mutex>();
    auto stream_active = std::make_shared<std::atomic<bool>>(false);
    auto stream_had_chunk = std::make_shared<std::atomic<bool>>(false);
    auto stream_cancel_flag = std::make_shared<std::atomic<bool>>(false);
    // Declared here (outer scope) so they're visible in both the streaming
    // setup block and the post-Generate streaming completion block.
    auto token_buffer = std::make_shared<std::vector<std::string>>();
    auto sse_chunker =
        std::make_shared<SseStreamChunker>(SseStreamChunker::FromEnv());
    sse_chunker->chat_mode = chat_mode;
    // Reasoning separation on the streaming path (#W1): one splitter per
    // request; on_token drains reasoning deltas out of the tag-aware state
    // machine before content reaches the SSE chunker. The emitted-byte
    // counters let the completion block emit only the Finish() residual.
    // Plain size_t is safe across threads: the counters are written by the
    // decode worker inside on_token and read after future.get(), which
    // synchronizes with it.
    auto stream_splitter = (!chat_mode || ReasoningSplitDisabled())
                               ? std::shared_ptr<inferflux::ResponseSplitter>{}
                               : std::make_shared<inferflux::ResponseSplitter>(
                                     chat_template_family);
    auto stream_emitted_reasoning_bytes = std::make_shared<std::size_t>(0);
    auto stream_emitted_content_bytes = std::make_shared<std::size_t>(0);
    auto stream_reasoning_piece_count = std::make_shared<std::size_t>(0);
    bool buffer_tokens = use_tools;
    if (parsed.stream) {
      stream_ts = std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();
      stream_active->store(true);
      // SSE consumes the connection — disable keep-alive for this session.
      session.keep_alive = false;
      // Same uniqueness scheme as the buffered body builder (epoch-ms +
      // process-wide counter): a seconds-resolution id collided for
      // concurrent streams starting in the same second, and Sandhi keys
      // meter-side correlation on this id (ADR-0006).
      const auto stream_now_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::system_clock::now().time_since_epoch())
              .count();
      stream_id = (chat_mode ? "chatcmpl-" : "cmpl-") +
                  std::to_string(stream_now_ms) + "-" +
                  std::to_string(completion_seq.fetch_add(1) + 1);
      std::string stream_headers = "HTTP/1.1 200 OK\r\n"
                                   "Content-Type: text/event-stream\r\n"
                                   "Cache-Control: no-cache\r\n"
                                   "Connection: keep-alive\r\n" +
                                   trace_response_header + "\r\n";
      if (!SendAll(session, stream_headers)) {
        return;
      }
      req.cancellation_flag = stream_cancel_flag;
      ClientSession *stream_session = &session;
      std::string stream_model = parsed.model;
      // §2.3: when tools are active we cannot stream tokens as content deltas
      // because we don't know until the full completion arrives whether the
      // model produced a tool_call JSON envelope or plain text.  Buffer all
      // tokens during generation; after Generate() returns either:
      //   a) tool_call detected  → discard buffer, emit tool_calls delta
      //   sequence b) no tool_call        → replay buffer as content deltas,
      //   then stop chunk
      // When use_tools=false the buffer is never populated and the normal
      // per-token streaming path runs unchanged.
      bool stream_collect_logprobs = req.collect_logprobs;
      // Emits one reasoning delta frame under the stream mutex; returns false
      // when the stream died (peer closed), mirroring the content path.
      auto send_reasoning_delta =
          [this, stream_session, stream_mutex, stream_active, stream_had_chunk,
           stream_cancel_flag, stream_id, stream_model,
           stream_ts](std::string_view reasoning) -> bool {
        std::string payload = BuildStreamReasoningChunkFast(
            stream_id, stream_model, stream_ts, reasoning);
        std::lock_guard<std::mutex> lock(*stream_mutex);
        if (!stream_active->load()) {
          return false;
        }
        if (!SendAll(*stream_session, payload)) {
          stream_active->store(false);
          stream_cancel_flag->store(true);
          return false;
        }
        stream_had_chunk->store(true);
        return true;
      };
      req.on_token =
          [this, stream_session, stream_mutex, stream_active, stream_had_chunk,
           stream_cancel_flag, stream_id, stream_model, stream_ts, token_buffer,
           buffer_tokens, sse_chunker, stream_collect_logprobs, stream_splitter,
           stream_emitted_reasoning_bytes, stream_emitted_content_bytes,
           stream_reasoning_piece_count, send_reasoning_delta,
           chat_mode](const std::string &chunk, const TokenLogprob *lp) {
            if (chunk.empty() || !stream_active->load()) {
              return;
            }
            if (buffer_tokens) {
              // Accumulate without sending; will be replayed or discarded
              // below.
              std::lock_guard<std::mutex> lock(*stream_mutex);
              token_buffer->push_back(chunk);
              return;
            }
            // Reasoning separation (#W1): classify the piece before it reaches
            // the content path. Reasoning deltas go out as their own frames;
            // content continues through the regular chunker/logprob pipeline.
            std::string content_piece;
            if (stream_splitter) {
              stream_splitter->Feed(chunk);
              auto parts = stream_splitter->Drain();
              if (!parts.reasoning.empty()) {
                ++*stream_reasoning_piece_count;
                if (!send_reasoning_delta(parts.reasoning)) {
                  return;
                }
                *stream_emitted_reasoning_bytes += parts.reasoning.size();
              }
              if (parts.content.empty()) {
                return; // piece classified entirely as reasoning
              }
              content_piece = std::move(parts.content);
            } else {
              content_piece = chunk;
            }
            // When logprobs are requested emit the token as a single SSE
            // delta (no splitting) so the logprob is paired 1:1 with its token.
            // The logprob describes the full generated token even when the
            // reasoning boundary split it; it rides the content fragment.
            if (stream_collect_logprobs && lp != nullptr) {
              std::string payload =
                  BuildStreamChunk(stream_id, stream_model, stream_ts,
                                   content_piece, false, "stop", lp, chat_mode);
              std::lock_guard<std::mutex> lock(*stream_mutex);
              if (!stream_active->load()) {
                return;
              }
              if (!SendAll(*stream_session, payload)) {
                stream_active->store(false);
                stream_cancel_flag->store(true);
                return;
              }
              // Logprob frames bypass the chunker; account for the bytes so
              // the EOS residual logic does not re-emit them as a duplicate
              // trailing content frame.
              *stream_emitted_content_bytes += content_piece.size();
              stream_had_chunk->store(true);
              return;
            }
            sse_chunker->Append(content_piece);
            *stream_emitted_content_bytes += content_piece.size();
            if (!sse_chunker->ShouldFlush()) {
              return;
            }
            std::lock_guard<std::mutex> lock(*stream_mutex);
            if (!stream_active->load()) {
              return;
            }
            if (!SendAll(*stream_session,
                         sse_chunker->TakeFrame(stream_id, stream_model,
                                                stream_ts))) {
              stream_active->store(false);
              stream_cancel_flag->store(true);
              return;
            }
            stream_had_chunk->store(true);
          };
    }

    const std::string audit_prompt = req.prompt;
    try {
      auto future = scheduler_->Generate(std::move(req));
      auto result = future.get();
      if (result.sequence_overloaded) {
        if (metrics_)
          metrics_->RecordError();
        const auto error = BuildErrorBody("sequence_overloaded");
        if (parsed.stream) {
          std::lock_guard<std::mutex> lock(*stream_mutex);
          stream_active->store(false);
          SendAll(session, "data: " + error + "\n\ndata: [DONE]\n\n");
        } else {
          SendAll(session, BuildResponse(error, 503, "Unavailable",
                                         trace_response_header));
        }
        return;
      }
      if (result.no_backend) {
        if (metrics_) {
          metrics_->RecordError();
        }
        if (parsed.stream) {
          // SSE headers were already sent. Complete the stream body rather than
          // sending a second HTTP response (which would corrupt the framing).
          ToolCallResult nb_tc;
          if (use_tools &&
              (!parsed.tools.empty() || !parsed.first_tool_name.empty())) {
            std::string fname = !parsed.tools.empty()
                                    ? parsed.tools.front().function.name
                                    : parsed.first_tool_name;
            if (fname.empty())
              fname = "stub_tool";
            nb_tc.detected = true;
            nb_tc.function_name = fname;
            nb_tc.call_id = "call_stub_" + fname;
            nb_tc.arguments_json =
                json{{"reason", "no_model_available"}}.dump();
          }
          {
            std::lock_guard<std::mutex> lock(*stream_mutex);
            bool stub_split_reasoning = false;
            if (nb_tc.detected) {
              SendAll(session,
                      BuildToolCallStreamChunks(
                          stream_id, parsed.model, stream_ts,
                          std::vector<ToolCallResult>{std::move(nb_tc)}));
            } else {
              std::string stub_content = result.completion;
              if (stream_splitter) {
                // Reasoning separation applies to the stub path too, so
                // model-free CI (INFERFLUX_STUB_COMPLETION with a <think>
                // or harmony-channel block) exercises the streaming
                // contract end-to-end.
                auto parts = inferflux::ResponseSplitter::Split(
                    chat_template_family, stub_content);
                if (!parts.reasoning.empty()) {
                  stub_split_reasoning = true;
                  SendAll(session, BuildStreamReasoningChunkFast(
                                       stream_id, parsed.model, stream_ts,
                                       parts.reasoning));
                }
                stub_content = std::move(parts.content);
              }
              SendAll(session, BuildStreamChunk(stream_id, parsed.model,
                                                stream_ts, stub_content, false,
                                                "stop", nullptr, chat_mode));
              SendAll(session,
                      BuildStreamChunk(stream_id, parsed.model, stream_ts, "",
                                       true, "stop", nullptr, chat_mode));
            }
            if (parsed.stream_include_usage) {
              // Terminal usage frame on every path — gateways key billing on
              // it, so the stub path must not be the lone omission.
              json usage_frame = {
                  {"id", stream_id},
                  {"object",
                   chat_mode ? "chat.completion.chunk" : "text_completion"},
                  {"created", stream_ts},
                  {"model", parsed.model},
                  {"choices", json::array()},
                  {"usage",
                   {{"prompt_tokens", result.prompt_tokens},
                    {"completion_tokens", result.completion_tokens},
                    {"total_tokens",
                     result.prompt_tokens + result.completion_tokens}}}};
              usage_frame["usage"]["prompt_tokens_details"] = {
                  {"cached_tokens", result.cached_prompt_tokens}};
              if (result.duration_ms >= 0.0) {
                usage_frame["usage"]["duration_ms"] = result.duration_ms;
              }
              if (result.time_to_first_token_ms >= 0.0) {
                usage_frame["usage"]["time_to_first_token_ms"] =
                    result.time_to_first_token_ms;
              }
              if ((stream_reasoning_piece_count &&
                   *stream_reasoning_piece_count > 0) ||
                  stub_split_reasoning) {
                const int reasoning_tokens =
                    stub_split_reasoning
                        ? 1
                        : static_cast<int>(*stream_reasoning_piece_count);
                usage_frame["usage"]["completion_tokens_details"] = {
                    {"reasoning_tokens", reasoning_tokens}};
              }
              SendAll(session,
                      "data: " + SerializeJsonUtf8Safe(usage_frame) + "\n\n");
            }
            SendAll(session, "data: [DONE]\n\n");
          }
          stream_active->store(false);
        } else {
          auto payload =
              BuildResponse(BuildCompletionBody(result, parsed, chat_mode,
                                                ToolCallExtraction{}, {}, 0,
                                                chat_template_family),
                            200, "OK", trace_response_header);
          SendAll(session, payload);
        }
        if (audit_logger_) {
          audit_logger_->Log(auth_ctx.subject, parsed.model, "no_backend",
                             result.completion);
        }
        return;
      }
      if (metrics_ && !IsBackendEmptyResponse(result)) {
        metrics_->RecordSuccess(result.prompt_tokens, result.completion_tokens);
        metrics_->RecordModelTokens(result.model_id, "", result.prompt_tokens,
                                    result.completion_tokens);
        metrics_->RecordSpeculative(result.speculative.total_chunks,
                                    result.speculative.accepted_chunks,
                                    result.speculative.reused_tokens);
      }
      if (audit_logger_) {
        audit_logger_->LogRequest(auth_ctx.subject, parsed.model, audit_prompt,
                                  result.completion, result.prompt_tokens,
                                  result.completion_tokens);
      }
      // Reasoning separation must precede tool-call detection: thinking
      // models (Qwen3 hybrid) deliberate inside <think> blocks, and a tool
      // call written during deliberation is not a real call. Splitting first
      // also keeps <think> text out of the extraction residual (it would
      // otherwise be duplicated into content alongside reasoning_content).
      if (chat_mode && !ReasoningSplitDisabled()) {
        auto parts = inferflux::ResponseSplitter::Split(chat_template_family,
                                                        result.completion);
        if (!parts.reasoning.empty()) {
          result.reasoning_content = std::move(parts.reasoning);
          result.completion = std::move(parts.content);
          result.reasoning_tokens = 1;
        }
      }

      // §2.3: detect tool calls in model output — models chain several
      // calls per completion (e.g. write then run), so extract them all.
      ToolCallExtraction extraction;
      if (use_tools) {
        bool stub_completion =
            result.no_backend ||
            result.completion.find("No model backend is loaded") !=
                std::string::npos;
        LogToolEvent("tool_state no_backend=" +
                     std::to_string(result.no_backend) + " contains_stub=" +
                     std::to_string(
                         result.completion.find("No model backend is loaded") !=
                         std::string::npos));
        if (stub_completion &&
            (!parsed.tools.empty() || !parsed.first_tool_name.empty())) {
          std::string fallback_name = !parsed.tools.empty()
                                          ? parsed.tools.front().function.name
                                          : parsed.first_tool_name;
          if (fallback_name.empty()) {
            fallback_name = "stub_tool";
          }
          json arguments = {
              {"reason", "no_model_available"},
              {"hint", "set INFERFLUX_MODEL_PATH or configure models[]"}};
          extraction = ToolCallExtraction{
              {MakeStubToolCall(fallback_name, arguments)}, ""};
          std::string log_line = "[tools] stub tool call for " + fallback_name;
          LogToolEvent(log_line);
          std::cout << log_line << std::endl;
          if (audit_logger_) {
            audit_logger_->Log(auth_ctx.subject, parsed.model, "tool_call_stub",
                               arguments.dump());
          }
        } else {
          extraction = DetectToolCalls(result.completion);
        }
      }
      if (parsed.stream) {
        {
          std::lock_guard<std::mutex> lock(*stream_mutex);
          if (stream_active->load()) {
            const std::string stream_finish_reason =
                result.finish_reason_length ? "length" : "stop";
            // Set when the buffered-replay path splits reasoning out of the
            // buffer: on_token never fed the splitter there, so the piece
            // counter alone would miss it in the usage frame.
            bool replay_split_reasoning = false;
            if (stream_splitter && !buffer_tokens) {
              // Flush the tag holdback and emit what the streaming path has
              // not sent yet: a trailing partial-tag suffix (content) or
              // unterminated think-block bytes (reasoning). Reasoning always
              // precedes content in generation order, so the residual keeps
              // wire order.
              auto tail = stream_splitter->Finish();
              const std::string residual_reasoning =
                  tail.reasoning.substr(*stream_emitted_reasoning_bytes);
              if (!residual_reasoning.empty()) {
                SendAll(session, BuildStreamReasoningChunkFast(
                                     stream_id, parsed.model, stream_ts,
                                     residual_reasoning));
                stream_had_chunk->store(true);
              }
              const std::string residual_content =
                  tail.content.substr(*stream_emitted_content_bytes);
              if (!residual_content.empty()) {
                sse_chunker->Append(residual_content);
              }
            }
            if (!buffer_tokens && !sse_chunker->Empty()) {
              // Flush any buffered content deltas before the finish frame.
              SendAll(session, sse_chunker->TakeFrame(stream_id, parsed.model,
                                                      stream_ts));
              stream_had_chunk->store(true);
            }
            if (!extraction.calls.empty()) {
              // §2.3: emit structured tool_calls delta sequence (role →
              // per-call name/args → finish).
              SendAll(session,
                      BuildToolCallStreamChunks(
                          stream_id, parsed.model, stream_ts, extraction.calls,
                          buffer_tokens ? result.reasoning_content : "",
                          buffer_tokens ? extraction.remaining_text : ""));
            } else if (buffer_tokens && !token_buffer->empty()) {
              // Model produced plain text despite tools[] being present (no
              // tool call detected).  Replay the buffered tokens as content
              // deltas; reasoning separation applies to the replay so
              // think-tagged output stays correct on the buffered path too.
              std::string replay;
              for (const auto &tok : *token_buffer) {
                replay += tok;
              }
              std::string replay_content = replay;
              if (stream_splitter) {
                auto parts = inferflux::ResponseSplitter::Split(
                    chat_template_family, replay);
                if (!parts.reasoning.empty()) {
                  replay_split_reasoning = true;
                  SendAll(session, BuildStreamReasoningChunkFast(
                                       stream_id, parsed.model, stream_ts,
                                       parts.reasoning));
                }
                replay_content = std::move(parts.content);
              }
              for (const auto &piece : SplitForStreaming(replay_content)) {
                SendAll(session, BuildStreamChunk(stream_id, parsed.model,
                                                  stream_ts, piece, false,
                                                  "stop", nullptr, chat_mode));
              }
              SendAll(session, BuildStreamChunk(
                                   stream_id, parsed.model, stream_ts, "", true,
                                   stream_finish_reason, nullptr, chat_mode));
            } else {
              SendAll(session, BuildStreamChunk(
                                   stream_id, parsed.model, stream_ts, "", true,
                                   stream_finish_reason, nullptr, chat_mode));
            }
            if (parsed.stream_include_usage) {
              json uc;
              uc["id"] = stream_id;
              uc["object"] =
                  chat_mode ? "chat.completion.chunk" : "text_completion";
              uc["created"] = stream_ts;
              uc["model"] = parsed.model;
              uc["choices"] = json::array();
              uc["usage"] = {{"prompt_tokens", result.prompt_tokens},
                             {"completion_tokens", result.completion_tokens},
                             {"total_tokens",
                              result.prompt_tokens + result.completion_tokens}};
              // Same per-request telemetry as the non-streaming usage body:
              // explicit cached 0 on a miss, TTFT only when streamed.
              uc["usage"]["prompt_tokens_details"] = {
                  {"cached_tokens", result.cached_prompt_tokens}};
              if (result.duration_ms >= 0.0) {
                uc["usage"]["duration_ms"] = result.duration_ms;
              }
              if (result.time_to_first_token_ms >= 0.0) {
                uc["usage"]["time_to_first_token_ms"] =
                    result.time_to_first_token_ms;
              }
              const int buffered_reasoning_tokens =
                  buffer_tokens ? result.reasoning_tokens : 0;
              if (*stream_reasoning_piece_count > 0 || replay_split_reasoning ||
                  buffered_reasoning_tokens > 0) {
                uc["usage"]["completion_tokens_details"] = {
                    {"reasoning_tokens",
                     buffered_reasoning_tokens > 0 ? buffered_reasoning_tokens
                     : replay_split_reasoning
                         ? 1
                         : static_cast<int>(*stream_reasoning_piece_count)}};
              }
              SendAll(session, "data: " + uc.dump() + "\n\n");
            }
            SendAll(session, "data: [DONE]\n\n");
          }
        }
        stream_active->store(false);
        return;
      } else {
        // Chat reasoning was separated before tool detection above.
        // Legacy completions retain the backend text verbatim.
        auto payload = BuildResponse(
            BuildCompletionBody(result, parsed, chat_mode,
                                std::move(extraction), result.reasoning_content,
                                result.reasoning_tokens, chat_template_family),
            200, "OK", trace_response_header);
        SendAll(session, payload);
      }
    } catch (const std::exception &ex) {
      if (metrics_) {
        metrics_->RecordError();
      }
      auto payload = BuildResponse(BuildErrorBody(ex.what()), 500, "Error");
      SendAll(session, payload);
      if (audit_logger_) {
        audit_logger_->Log(auth_ctx.subject, parsed.model, "error", ex.what());
      }
    }
    return;
  }

  auto response = BuildResponse(BuildErrorBody("not_found"), 404, "Not Found");
  SendAll(session, response);
  if (audit_logger_) {
    audit_logger_->Log(auth_ctx.subject, "", "not_found", path);
  }
}

bool HttpServer::SendAll(ClientSession &session, const std::string &payload) {
  ScopedSocketSignals socket_signals(session.fd);
  if (!socket_signals.ready()) {
    return false;
  }
  std::string connection_scoped_payload;
  const std::string *wire_payload = &payload;
  if (!session.keep_alive) {
    constexpr std::string_view kKeepAlive = "Connection: keep-alive\r\n";
    auto pos = payload.find(kKeepAlive);
    if (pos != std::string::npos) {
      connection_scoped_payload = payload;
      connection_scoped_payload.replace(pos, kKeepAlive.size(),
                                        "Connection: close\r\n");
      wire_payload = &connection_scoped_payload;
    }
  }
  const char *data = wire_payload->c_str();
  std::size_t remaining = wire_payload->size();
  // WALL-CLOCK deadline for TLS retries: on a blocking socket BIO an
  // SO_SNDTIMEO expiry surfaces as WANT_WRITE from SSL_write, and each
  // retry blocks another full send-timeout — a retry COUNT alone would
  // multiply the intended deadline by the cap (64 x 30s ~ 32 minutes with
  // SendAll running on a scheduler decode worker). Bound the total time
  // instead; plain sockets get the deadline directly from the kernel.
  static const int send_timeout_sec = [] {
    int v = ParseNonNegativeEnvInt("INFERFLUX_HTTP_SEND_TIMEOUT_SEC", 30);
    return v > 0 ? v : 30;
  }();
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::seconds(static_cast<long long>(send_timeout_sec));
  while (remaining > 0) {
    int sent = 0;
    if (session.ssl) {
      sent = SSL_write(session.ssl, data, static_cast<int>(remaining));
      if (sent <= 0) {
        int err = SSL_get_error(session.ssl, sent);
        if ((err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) &&
            std::chrono::steady_clock::now() < deadline) {
          continue;
        }
        return false;
      }
    } else {
      sent = static_cast<int>(::send(session.fd, data, remaining, 0));
      if (sent <= 0) {
        if (errno == EINTR) {
          continue;
        }
        // EAGAIN/EWOULDBLOCK here means the SO_SNDTIMEO deadline hit: the
        // peer is not draining — fail so the caller can cancel the stream.
        return false;
      }
    }
    data += sent;
    remaining -= static_cast<std::size_t>(sent);
  }
  return true;
}

ssize_t HttpServer::Receive(ClientSession &session, char *buffer,
                            std::size_t length) {
  PendingRead read(*this, session.fd);
  if (!read)
    return -1;
  if (session.ssl) {
    ScopedSocketSignals socket_signals(session.fd);
    if (!socket_signals.ready()) {
      return -1;
    }
    // Same wall-clock bound as SendAll: a retry count would multiply the
    // recv deadline by the cap (64 x 120s ~ 2.1 hours pinning an HTTP
    // worker on an idle TLS keep-alive connection).
    static const int recv_timeout_sec = [] {
      int v = ParseNonNegativeEnvInt("INFERFLUX_HTTP_RECV_TIMEOUT_SEC", 120);
      return v > 0 ? v : 120;
    }();
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::seconds(static_cast<long long>(recv_timeout_sec));
    while (true) {
      int received = SSL_read(session.ssl, buffer, static_cast<int>(length));
      if (received > 0) {
        return received;
      }
      int err = SSL_get_error(session.ssl, received);
      if ((err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) &&
          std::chrono::steady_clock::now() < deadline) {
        continue;
      }
      return -1;
    }
  }
  while (true) {
    ssize_t received = ::recv(session.fd, buffer, length, 0);
    if (received < 0 && errno == EINTR) {
      continue;
    }
    return received;
  }
}

void HttpServer::CloseSession(ClientSession &session) {
  if (session.ssl) {
    ScopedSocketSignals socket_signals(session.fd);
    if (socket_signals.ready()) {
      SSL_shutdown(session.ssl);
    }
    SSL_free(session.ssl);
    session.ssl = nullptr;
  }
  if (session.fd >= 0) {
    inferflux_close_socket(session.fd);
    session.fd = -1;
  }
}

} // namespace inferflux
