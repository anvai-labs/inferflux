# Trusted Dual-GPU CI Bootstrap

**Status:** Operational; hosted checks protect `main`

```mermaid
flowchart LR
  A[Register restricted runner] --> B[Pin model asset]
  B --> C[CUDA gate]
  C --> D[ROCm gate]
  D --> E[Retain exact-SHA evidence]
  E --> F[Protect main hosted checks]
```

## Required Infrastructure

| Item | Contract |
|---|---|
| Runner | Dedicated Linux x64 runner labeled `self-hosted,linux,x64,gpu,cuda,rocm,dual-gpu` |
| NVIDIA | RTX 4000 Ada, compute capability 8.9, 20 GB |
| AMD | Radeon AI PRO R9700, `gfx1201`, 32 GB, ROCm 7.2 |
| Model | Read-only TinyLlama GGUF pinned by digest outside the repository |
| Toolchain | Pinned driver/CUDA/CMake versions recorded in job output |
| Isolation | Clean build and result directory per workflow run |

## Repository Configuration

1. Register one runner in `inferflux-gpu-trusted-staging`; do not register two
   agents that could contend for the same host.
2. Restrict the group to `gpu-gates.yml@refs/heads/main`. The workflow has no
   `pull_request` trigger, so public fork code never reaches the persistent host.
3. Set `INFERFLUX_GPU_MODEL_PATH` to a pinned runner-local GGUF model.
4. Run CUDA and then ROCm jobs; the shared runner serializes them.
5. Retain logs and raw evidence on success and failure.
6. Protect `main`; require hosted CPU checks on pull requests and require the
   dual-GPU workflow as post-merge/release evidence.

The runner group is restricted to
`gpu-gates.yml@refs/heads/main`; `INFERFLUX_ENABLE_DUAL_GPU_GATE=true` enables
the serial CUDA/ROCm jobs. This trust boundary follows
[ADR-0005](adr/ADR-0005-trusted-gpu-release-evidence.md).

## Protected Branch Contract

The following GitHub-hosted checks are required, strict, and enforced for
administrators. Force pushes and branch deletion are disabled.

| Required check | Contract |
|---|---|
| `Build & Test (ubuntu-latest)` | Complete model-free suite and contract assertions |
| `Build & Test (macos-latest, MPS)` | macOS runtime and unit coverage |
| `Build (macos-latest, MLX flag)` | MLX configuration compiles |
| `CUDA compile check (ubuntu-latest)` | Server and existing CUDA-enabled unit tests compile on a hosted runner; no GPU execution |
| `Build check (Vulkan)` | Vulkan configuration compiles |
| `GGUF & Quantization Tests (ubuntu-latest)` | Portable GGUF contracts pass |
| `Coverage (ubuntu-latest)` | Coverage build, tests, and upload pass |
| `clang-format check` | Touched C++ remains formatted |

The hosted CUDA compile job builds both `inferfluxd` and `inferflux_tests`.
CPU-only builds omit native GPU test translation units, so compiling the server
alone cannot validate those tests. Run 36018825702 exposed an invalid readiness
method in the existing native embedding-geometry fixture before CUDA runtime
tests could start. The fixture is corrected in place; no duplicate test suite is
added. Compilation remains distinct from exact-SHA model-backed GPU acceptance.

`Dual-GPU gate result` is deliberately absent from pull-request requirements;
it is required by the release process for the exact promoted SHA.

## WSL Listener Lifecycle

The runner registration persists; the listener needs starting again after a
host reboot. Run it as a transient user systemd unit, not from a terminal: a
`setsid nohup` listener died with the agent session that started it
(2026-10-23, failing a running job on lease expiry), and the unit also pins
the GPU tool directories into PATH — the same-process dual gate has no
"Expose installed GPU tools" step of its own and resolves `nvcc` and `hipcc`
from the runner's environment (2026-10-23: a default-PATH unit failed its
mixed configure with `No CMAKE_CUDA_COMPILER could be found`):

```bash
cd /home/vsingh/actions-runner-inferflux-gpu
systemd-run --user --unit=inferflux-gpu-runner \
  --working-directory=/home/vsingh/actions-runner-inferflux-gpu \
  --setenv=PATH=/usr/lib/wsl/lib:/usr/local/cuda/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  ./run.sh
```

The unit vanishes on reboot, so re-run the command after one; if the unit
still exists (for example after a manual stop), start it again with
`systemctl --user start inferflux-gpu-runner`. Logs:
`journalctl --user -u inferflux-gpu-runner`. Confirm GitHub reports the runner
online before enabling a gate:

```bash
gh api orgs/anvai-labs/actions/runners/28012 \
  --jq '{name,status,busy,labels:[.labels[].name]}'
```

The listener inherits its launch environment, so the unit's PATH matters
beyond the dual gate: a minimal non-login PATH may omit WSL's `nvidia-smi`
even though the driver and models are present. The GPU workflow adds existing
WSL/CUDA/ROCm tool directories to `GITHUB_PATH` before device checks, so each job can
resolve the installed tools without a privileged system-wide symlink.
Wait until the existing listener is idle before restarting it; preserve its registration.

The trusted workflow sets `INFERFLUX_TEST_PORT_BASE=28081`; CUDA and ROCm
model gates use 28081 and 28082 serially. Stub and TLS suites honor the base
offset, using ports through 28090; reserve 28091/28092 for TLS failure fixtures. The separate opt-in same-process gate uses
28085/18794 after these suites finish. Other fixtures retain their declared
ports (for example SHM smoke 18082 and native metrics 18083). Optional
`IntegrationSSE`, enabled only when `INFERFLUX_MODEL_PATH` is set, still uses
18080 and does not honor this base; do not enable it against an occupied port.

Preflight these ports before dispatch. Identity services now occupy 18080/18081;
do not stop them to make a test pass. For standalone CPU suites use an explicitly
verified-free `INFERFLUX_TEST_PORT_BASE` and retain failures from port conflicts.
Never stop or reconfigure serving Qwen 8080 just to free a test port. Separately
authorized GPU-memory maintenance must use the service manager, preserve rollback
and persisted cache, and verify readiness after recovery.

Do not rerun `config.sh` during ordinary startup. If the listener reports
that GitHub deleted its registration, confirm the group is empty and the
old listener has stopped before recovering the same host. Check that the
group still allows only the trusted workflow on main. After recovery,
verify the new ID and labels in the group, then update the status command
here and in `AGENTS.md`. Recovery registration requires
a fresh token from `POST /orgs/anvai-labs/actions/runners/registration-token`
and these values: group `inferflux-gpu-trusted-staging`, name
`aiserver1-dual-gpu`, and labels
`gpu,cuda,rocm,dual-gpu,rtx4000-ada,radeon-ai-pro-r9700,compute-89,gfx1201,gpu-20gb,gpu-32gb`.
Never write the token to documentation, logs, or source control.

## Promotion Evidence

The runner, model variable, dual-GPU jobs, and protected hosted checks are
operational. Four consecutive trusted-main runs passed on August 22-23, 2026,
including retained CUDA and ROCm artifacts. TD-002 remains open until the
release checklist is exercised against an exact-SHA GPU result.

## Bench Host Hardware


## Reference System: AI Server 1

| Component | Detail |
|-----------|--------|
| **CPU** | AMD Ryzen 9 7950X (AM5, 16C/32T) |
| **Motherboard** | Gigabyte X870E AORUS MASTER (BIOS F11, AMI) |
| **GPU 1** | AMD Radeon AI PRO R9700 (32GB VRAM, RDNA 4, gfx1201) |
| **GPU 2** | NVIDIA RTX 4000 Ada Generation (20GB VRAM, Ada Lovelace) |
| **OS** | Windows 11 + WSL2 (Ubuntu) |
| **ROCm** | 7.2 (Windows native + WSL) |
| **CUDA** | 12.4 (WSL via dxgkrnl paravirtualization) |

## PCIe Slot Layout

The X870E AORUS MASTER has three physical x16 slots with different electrical configurations:

| Slot | Physical | Electrical | Root Port | Current GPU |
|------|----------|-----------|-----------|-------------|
| **Slot 1** (top) | x16 | PCIe 5.0 x16 | CPU GPP0 | AMD R9700 |
| **Slot 2** (middle) | x16 | PCIe 4.0 x4 | Chipset GPP7 | NVIDIA RTX 4000 Ada |
| **Slot 3** (bottom) | x16 | PCIe 3.0 x4 (configurable to Gen4 in BIOS) | Chipset GPP8 | Empty |

**Important:** Slots 2 and 3 are chipset-connected (X870E chipset switch), NOT directly from the CPU. They are independent from Slot 1's CPU root port. Slot 2/3 bandwidth (PCIe 4.0 x4 = 8 GB/s) is sufficient for LLM inference since token generation is compute-bound, not PCIe-bandwidth-bound.

## Dual GPU Setup

### Required BIOS Settings

These settings **must** be enabled for dual GPU operation:

1. **Settings -> IO Ports -> Above 4G Decoding** -> **Enabled** (required for two large-VRAM GPUs: 32GB + 20GB)
2. **Settings -> IO Ports -> IOMMU** -> **Enabled**
3. **Settings -> IO Ports -> PCIEX4_1** -> **Enabled** (explicitly enable Slot 2)
4. **Settings -> Miscellaneous -> Slot 3 Gen** -> Set to **Gen4** if using Slot 3

### Ghost Device Issue (Windows)

When a GPU is moved between slots, Windows caches the old PCI device entry as a "ghost" device with **Status: Disconnected**. This prevents the GPU from being detected in the new slot. The ghost device blocks driver initialization because Windows tries to match the cached instance ID (which includes the old bus topology) instead of creating a new one.

**Symptoms:**
- Device shows `Status: Unknown` or `Status: Disconnected` in Device Manager
- `DEVPKEY_Device_IsPresent: False`
- `nvidia-smi` fails: "couldn't communicate with the NVIDIA driver"
- No new errors in Event Log (driver doesn't even attempt initialization)
- Fan may not spin (GPU stuck in pre-init power state)

**Fix — Remove ghost devices before moving GPUs between slots:**

```powershell
# Run from Admin PowerShell on Windows
# Remove the ghost GPU device (use actual Instance ID from Device Manager)
pnputil /remove-device "PCI\VEN_10DE&DEV_27B2&SUBSYS_181B10DE&REV_A1\4&D0BDF66&0&0009"

# Remove associated ghost audio devices
pnputil /remove-device "PCI\VEN_10DE&DEV_22BC&SUBSYS_181B10DE&REV_A1\4&D0BDF66&0&0109"

# Rescan for hardware changes
pnputil /scan-devices
```

**Prevention:** Always remove ghost device entries before physically moving a GPU to a different slot and rebooting.

### Verified Working Topology

```
PCIROOT(0)
  +-- GPP0 (CPU, PCIe 5.0 x16)
  |     +-- AMD PCIe Switch (1002:1478 upstream / 1002:1479 downstream)
  |           +-- AMD Radeon AI PRO R9700 (Bus 3, Gen5 x16)
  |
  +-- GPP1 (CPU, NVMe)
  |     +-- Samsung NVMe SSD
  |
  +-- GPP7 (Chipset, PCIe 4.0)
  |     +-- AMD X870E Chipset Switch (1022:43F4/43F5)
  |           +-- DP40 -> NVIDIA RTX 4000 Ada (Gen4 x4)
  |           +-- (other ports: USB, SATA, empty expansion)
  |
  +-- GPP8 (Chipset)
        +-- ASMedia USB4 Switch (Slot 3, currently empty)
```

### Diagnostic Commands

Check GPU status from WSL:
```bash
# List all display adapters with status
powershell.exe -Command "Get-PnpDevice -Class Display | Select-Object Status,FriendlyName | Format-Table -AutoSize"

# Check PCIe link for a specific device
powershell.exe -Command "Get-PnpDeviceProperty -InstanceId '<INSTANCE_ID>' -KeyName 'DEVPKEY_PciDevice_CurrentLinkWidth','DEVPKEY_PciDevice_CurrentLinkSpeed','DEVPKEY_Device_IsPresent' | Select-Object KeyName,Data | Format-List"

# Check NVIDIA GPU from elevated PowerShell
nvidia-smi

# List devices with problems
pnputil /enum-devices /problem

# List all display class devices with driver status
pnputil /enum-devices /class Display
```

Check GPU status from WSL (Linux side):
```bash
# AMD ROCm
rocm-smi

# NVIDIA CUDA (via WSL dxgkrnl)
nvidia-smi
```

## InferFlux Backend Mapping

| GPU | InferFlux Backend | Config |
|-----|------------------|--------|
| AMD R9700 (32GB) | `rocm` (llama.cpp HIP) | `config/server.rocm.qwen14b.yaml` |
| NVIDIA RTX 4000 Ada (20GB) | `cuda` / `inferflux_cuda` / `llama_cpp_cuda` | `config/server.cuda.yaml` |

Both GPUs can run InferFlux simultaneously on different ports for multi-model serving or A/B testing between backends.

## Bifurcation Note

The X870E AORUS MASTER does **not** support PCIe x16 -> x8/x8 bifurcation for dual GPU in the top slot. The second and third slots are hardwired x4 from the chipset. If M2B_CPU or M2C_CPU M.2 slots are populated, the top x16 GPU slot drops to x8, but those freed lanes go to M.2 storage, not to another GPU slot.

## Optional frozen Qwen cache acceptance

The trusted `gpu-gates.yml` workflow has an opt-in `frozen_cache_acceptance`
dispatch input. Its default is false. The additional step runs inside the CUDA
job, after its ordinary TinyLlama gate and before the ROCm job, under the existing
`inferflux-dual-gpu` concurrency group. A shell launched outside Actions cannot
participate in that GitHub concurrency group and is not equivalent release
evidence under ADR-0005.

Promote the reviewed harness and workflow to `main` first. Configure these
repository variables with an operator-verified source/build relationship and
approved asset hashes; the paths and hashes are not credentials:

| Variable | Meaning |
|---|---|
| `INFERFLUX_GPU_CACHE_BUNDLE_SHA256` | SHA-256 of the approved bundle's `SHA256SUMS` |
| `INFERFLUX_GPU_CACHE_MANIFEST_SHA256` | SHA-256 of its `manifest.json` |
| `INFERFLUX_GPU_CACHE_MODEL_PATH` | Absolute runner-local Qwen GGUF path |
| `INFERFLUX_GPU_CACHE_MODEL_SHA256` | SHA-256 of that GGUF |
| `INFERFLUX_GPU_CACHE_SANDHI_BINARY` | Absolute path of the independently reviewed Sandhi executable |
| `INFERFLUX_GPU_CACHE_SANDHI_SHA256` | SHA-256 of that executable |
| `INFERFLUX_GPU_CACHE_SANDHI_SOURCE` | Full reviewed Sandhi source commit used to build it |

The approved capture lives at the fixed runner-local path
`/tmp/victor-member-replay-63ad80a3f502`. The harness verifies the pinned checksum
inventory, every listed file, the separately pinned manifest, ordered request
paths, and request hashes. It reads this bundle as **data only**: its `replay.py`,
writer code, captured shell commands, and returned tool calls are never executed.
A different capture requires a reviewed update of the fixed path and approval
pins. Keep the model and capture outside the repository; do not upload either as
workflow artifacts.

```bash
gh workflow run gpu-gates.yml --ref main -f frozen_cache_acceptance=true
```

The main-owned `scripts/frozen_gpu_cache_acceptance.py` launches only the CUDA
binary built by that job and the pinned Sandhi executable. The origin listens on
`127.0.0.1:28084`, and Sandhi on `127.0.0.1:18793`; occupied ports fail preflight.
The generated private configuration explicitly selects `llama_cpp_cuda`, disables
backend fallback and session handles, allocates 32,768 context tokens across two
sequences, and offloads eight layers. The historically named `runtime.mps_layers`
setting feeds `LlamaBackendConfig.gpu_layers` for this explicit CUDA backend.
Startup logs must confirm the eight-layer placement, and model metadata must
confirm the backend and 16,384-token per-sequence capacity. CPU-resident layers
make this partial CUDA execution, not full GPU offload.

Preflight requires at least 6 GiB of NVIDIA free memory and 24 GiB of available
host memory. These conservative admission checks are not a guarantee of model
allocation success. Failure leaves the shared ROCm service on port 8080 intact.
Only unauthenticated health probes touch that shared service, before and after
acceptance and every five seconds while owned services run. An unhealthy probe
terminates only the owned test processes. The harness never stops, reloads,
reconfigures, or flushes the shared service or its cache.

Failure artifacts retain completed wire-call counts and, when backend
reconciliation is reached, at most 64 allowlisted diagnostic records (known
backend/model/stage identities, hashes, token counts and sequence/lease fields).
Unknown diagnostic values are null; raw process logs, prompts, responses and
credentials are never exported. Retained observations do not mark a failed gate
accepted. Backend identity is checked against `CUDABackend::Name()` in CPU
contracts before GPU execution.

The frozen five requests each run directly and through Sandhi, preserving their
payload values and per-arm order. The limits are ten inference calls, 128 KiB per
payload, 4,096 requested completion tokens per call, and a 30-minute overall
deadline. The two arms share the isolated origin cache and execute direct first;
no cold-cache or independent-cache claim is made. Generated responses do not feed
later requests. Zero reported cache tokens are acceptable if all observations
reconcile.

Origin and admin credentials and the minted replay virtual key are ephemeral.
Sandhi's existing loopback-only environment bootstrap also registers its local
demo virtual key for this instance; the harness uses the minted scoped key.
Private configuration, policy state, SQLite files, and bounded process logs stay
in a private temporary directory or memory and are removed at cleanup. The
workflow uploads only `cache-acceptance.json`, containing provenance hashes,
request identifiers generated during this run, token counts, execution paths,
and health/cleanup outcomes. It verifies wire → SQLite → bounded C4 export →
dashboard conservation, then reconciles wire prompt counts and accepted cache
reuse against the executing backend's final diagnostics. Diagnostic prompt-token
hashes must agree between each pair of identical payloads.

This acceptance covers this frozen member on the updated partial CUDA runtime.
It does not establish the original 40-call WS-E cause, exact completion-tokenizer
accounting, a full mixed-provider team run, or Qwen ROCm acceptance. The ordinary
serialized ROCm gate still follows and remains required for the workflow result.
CPU-only contract validation for the new harness is registered with CTest as
`FrozenGpuCacheAcceptanceContractTests` and can also run directly:

```bash
python3 tests/integration/frozen_gpu_cache_acceptance_test.py
```
