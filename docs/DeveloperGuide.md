# Developer Guide (Canonical OSS)

**Status:** Done (Canonical)

```mermaid
flowchart LR
    A[Build] --> B[Change Code]
    B --> C[Run Tests]
    C --> D[Update Docs]
    D --> E[Open PR]
```

## 1) Source Layout (Contributor View)

| Path | Role |
|---|---|
| `runtime/` | backend execution, KV/cache, structured output |
| `scheduler/` | batching, fairness, routing/model selection |
| `server/` | HTTP APIs, auth, metrics, startup wiring |
| `cli/` | `inferctl` commands and argument contracts |
| `model/` | format/tokenizer helpers |
| `tests/` | unit + integration suites |
| `scripts/` | build/dev/test/benchmark helpers |
| `docs/` | canonical docs + deep-dive references |

## 2) Build Matrix

| Build | Command |
|---|---|
| Default release | `./scripts/build.sh` |
| Incremental CMake loop | `cmake -S . -B build && cmake --build build -j` |
| CPU-only | `cmake -S . -B build -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF -DENABLE_MPS=OFF && cmake --build build -j` |
| Coverage | `cmake -S . -B build-cov -DENABLE_COVERAGE=ON -DCMAKE_BUILD_TYPE=Debug && cmake --build build-cov -j` |

The llama.cpp v1.3.0 HIP backend requires ROCm 6.3 or newer. Check the
[WSL2 setup for the R9700](ROCM_INSTALLATION_GUIDE_WSL.md) for the tested
toolchain. Rebuild consumers of shared llama.cpp libraries after upgrading
because the Linux SONAME changed from `libllama.so.0` to `libllama.so.1`.

### Validate the optional vision build

The default build keeps vision disabled. To check the pinned llama.cpp
image decoder, build the upstream `mtmd` target through InferFlux.
Use a fresh directory when the submodule revision changes.

```bash
git submodule update --init --recursive
cmake -S . -B build-vision -DCMAKE_BUILD_TYPE=Release -DENABLE_MTMD=ON \
  -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF -DENABLE_MPS=OFF -DENABLE_VULKAN=OFF
cmake --build build-vision --target inferfluxd inferflux_tests -j
./build-vision/inferflux_tests '[mtmd]'
./build-vision/inferflux_tests '[multimodal]~[mtmd]'
```

The first test decodes a PNG and checks pixel values and ownership.
The second checks preprocessing. Neither requires model weights. Vision
generation also requires a compatible model and projector. The optional
FFmpeg video decoder stays off by default.

## 3) Local Development Loop

### Run server quickly

```bash
./scripts/run_dev.sh --config config/server.yaml
```

### Run CLI against local server

```bash
./build/inferctl status --api-key dev-key-123
./build/inferctl models --json --api-key dev-key-123
./build/inferctl completion --prompt "dev smoke" --max-tokens 16 --api-key dev-key-123
```

## 4) Test Matrix

```mermaid
graph TD
    A[Tests] --> B[Unit: inferflux_tests]
    A --> C[Integration: ctest Python suites]
    A --> D[Contract gates]
    A --> E[Trusted main GPU gates]

    D --> D1[Model identity]
    D --> D2[Embeddings routing]
    D --> D3[CLI admin arg contract]
    D --> D4[Throughput gate contracts]
    E --> E1[CUDA model-backed]
    E --> E2[ROCm model-backed]
```

### Core commands

```bash
# Unit + integration baseline
ctest --test-dir build --output-on-failure --timeout 90

# Canonical docs contract gate
python3 scripts/check_docs_contract.py

# Focused suites
ctest --test-dir build -R ModelIdentityTests --output-on-failure -V
ctest --test-dir build -R EmbeddingsRoutingTests --output-on-failure -V
ctest --test-dir build -R IntegrationCLIAdminArgContract --output-on-failure -V
ctest --test-dir build -R ThroughputGateContractTests --output-on-failure -V
ctest --test-dir build -R ThroughputGateFailureContractTests --output-on-failure -V
```

### Throughput gate harness

```bash
./scripts/benchmark.sh throughput-gate \
  --server-bin ./build/inferfluxd \
  --config config/server.cuda.yaml \
  --backend cuda \
  --model tinyllama \
  --min-batch-size-max 2 \
  --min-batch-size-utilization 0.06
```

Pull requests use hosted portable and CUDA compile checks. The persistent GPU
runner accepts trusted `main` workflow code only; see
[GPU CI Bootstrap](GPU_CI_BOOTSTRAP.md). Never add a `pull_request` trigger to
`gpu-gates.yml` without a disposable isolated runner and a new security review.

## 5) Coding Conventions

| Area | Contract |
|---|---|
| Language | C++17 |
| Ownership | prefer RAII and `std::unique_ptr` |
| Naming | files/functions snake_case, types PascalCase, constants `kName`, members `name_` |
| Formatting | clang-format (2-space indentation, sorted includes) |
| Namespace | use `inferflux` |

## 6) API/CLI Contract Discipline

When changing request handling or CLI flags:

1. Update implementation (`server/http/http_server.cpp` and/or `cli/main.cpp`).
2. Add or update focused tests in `tests/unit` or `tests/integration`.
3. Update canonical docs:
- [API Surface](API_SURFACE.md)
- [Quickstart](Quickstart.md)
- [README](index.md)
- [INDEX](INDEX.md)

## 7) Documentation Discipline

All release-facing docs must follow [DOCS_STYLE_GUIDE](DOCS_STYLE_GUIDE.md).

Minimum for doc-related PRs:
- include one diagram near top
- include one contract table near top
- ensure examples are executable against current CLI/API
- avoid marketing-only prose without concrete contracts

## 8) Pull Request Checklist

- [ ] Build succeeds (`cmake --build build -j`)
- [ ] Relevant tests pass (`ctest --test-dir build ...`)
- [ ] New behavior covered by focused tests/contracts
- [ ] Canonical docs updated when user-visible behavior changed
- [ ] Docs contract gate passes (`python3 scripts/check_docs_contract.py`)
- [ ] GPU/runtime changes have a green exact-SHA post-merge dual-GPU gate before release

## 9) Advanced Design and Backend References

| Topic | Doc |
|---|---|
| Backend implementation details | [BACKEND_DEVELOPMENT](BACKEND_DEVELOPMENT.md) |
| Backend value matrix + parity principles | [Architecture](Architecture.md) |
| KV/slot lifecycle (radix cache, #162 slot fix) | [Architecture](Architecture.md), `runtime/scheduler/sequence_slot_manager.*` |
| Common backend types + refactor guidance | [BACKEND_DEVELOPMENT](BACKEND_DEVELOPMENT.md) |
| EP/TP scaling | [features/README](features/README.md) (FTR-005 distributed lifecycle) |

## 10) Related Docs

- Runtime and architecture: [Architecture](Architecture.md)
- API map: [API Surface](API_SURFACE.md)
- Admin operations: [Admin Guide](AdminGuide.md)
- Release process: [ReleaseProcess](ReleaseProcess.md)
- Deep-dive references: [Archive Index](ARCHIVE_INDEX.md)
