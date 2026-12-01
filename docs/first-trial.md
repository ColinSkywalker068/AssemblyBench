# First agentic fragment assembly trial

The staged task is `assemblybench/mug-i00-standard` with geometry privileges.
It uses the released three-fragment Breaking Bad mug at seed 7, with the
existing two Marvin arms and Sharpa Wave hands. The trusted sidecar uses the
existing 50 Hz environment, 10-second chunk cap, automatic attachment and
sequence-independent terminal checker. [Agent instruction](../trial/instruction.md)

## Run configuration

| Setting | Value |
| --- | --- |
| Runner | Native Harbor 0.23.0 `codex`, one concurrent trial, one attempt |
| Agent model and reasoning | `openai/gpt-6-astra`, `xhigh`, existing ChatGPT subscription login |
| Agent limits | 3,600 s, 2 CPUs, 10 GiB RAM, 10 GiB storage, 1,024 processes, no GPU |
| Simulator limits | Separate service, 2 CPUs, 6 GiB RAM, 1,024 processes, CPU OSMesa |
| Simulation | Paused between calls, 50 Hz control, up to 10 s per action chunk |
| Resets | 20, each restores the frozen start and checks the state digest |
| Additional caps | No token or control-step cap |
| Isolation | EFE allowlist, provider-side tools disabled, separate network-disabled verifier |

The agent image receives the pinned SDK and MCP bridge and the read-only geometry
mount at `/opt/geometry`. The mount contains three metric, fragment-local OBJs
and `graph.json`, with two genuine mate edges. It carries no world poses or
physical metadata. The simulator image and its private artifacts use a separate
build context and service. The agent build context uses an explicit allowlist.
Harbor configures agent egress and the verifier retrieves the sidecar record.

Harbor's Codex path records messages, tool calls, generated commands, wall time
and token usage. Keep generated scripts in `/app/output` if they are to be copied
as files. The simulator's JSONL logs episode transitions and HTTP calls without
request bodies. It stores a synchronized robot trajectory and video per episode,
attachment events, and a trusted terminal result. Partial metrics include
relative pose errors, aligned interface counts, and the largest component
connected by correct, stable bonds. The final verdict uses the existing complete
assembly predicate and its dwell check. Earlier episodes remain private evidence.
At session end, the Harbor collect hook stops remaining agent work before
collecting the simulator's verdict. A submitted motion stops at the next control
boundary once collection is requested.

## Prepare and launch

```bash
cd /local_data/yz11445/projects/AssemblyBench
workspace=/local_data/yz11445
bench_python="$workspace/envs/assemblybench/bin/python"
bundle="$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65_filtered"
trial="$workspace/experiments/AssemblyBench/first-trial"

# These commands need fresh destination directories when preparing another copy.
"$bench_python" scripts/preflight_first_trial.py "$bundle" "$trial/preflight"
"$bench_python" scripts/package_first_trial.py "$bundle" "$trial/mug-i00-standard"

# On a Harbor host with a working Docker Compose backend and EFE egress support.
# CODEX_HOME must identify the existing Codex subscription login.
scripts/launch_first_trial.sh "$trial/mug-i00-standard/job.json"
```

The staged job and preflight already exist at the Maxwell paths above.
`ASSEMBLYBENCH_HARBOR` can specify the Harbor executable on another capable host.
Set `CODEX_AUTH_JSON_PATH` to that host's authorized login file when needed.
The launch uses Harbor's CPU and memory limit policies.
[Prepared job](/local_data/yz11445/experiments/AssemblyBench/first-trial/mug-i00-standard/job.json)

## Validation and launch status

The disposable mug preflight ran with the original EFE SDK code and the MCP
bridge. It captured four calibrated RGB-D views, exercised joint chunks and
hold, checked state against both clients and reproduced the frozen start on
reset. Geometry validation matched the three mesh files to the scene bundle and
reconstructed the target from the two relative edges. Restricted HTTP routes
and scene-link FK queries were refused. Both finish and the Harbor collection
signal yielded valid private receipts, robot trajectories, and H.264 video,
which the upstream DexHand verifier accepted. The terminal regression also
exercises a successful native bond and a spent reset allowance.
[Preflight receipt](/local_data/yz11445/experiments/AssemblyBench/first-trial/preflight/preflight.json) ·
[Preflight video](/local_data/yz11445/experiments/AssemblyBench/first-trial/preflight/finish/replay.mp4)

The Harbor launch exited before creating the trial. Maxwell has no available
Docker installation or daemon, and rootless user namespace creation was denied.
The staged context, mounts, and Harbor configuration were checked statically.
Container image startup, runtime filesystem and network isolation, model usage
logging, and a full evaluated agent session remain unverified. No evaluated
agent session or model requests started. A Docker-capable Harbor host with
working egress enforcement is required to proceed.
[Launch log](/local_data/yz11445/experiments/AssemblyBench/first-trial/launch-attempt.log)

## EFE reuse and deviations

Task packaging follows the pinned DexHand standard task. The native Codex
harness, egress allowlist, resource monitor, RCB1 clients, MCP tool schemas,
collect order, and DexHand live-verdict reader come from EFE commit
`3407d5f731a3a2ba8d5db337af41fb8456ae6dec`. Its standard task specifies 4 GiB
agent RAM; this trial uses the requested 10 GiB. Geometry is the only added
agent privilege. This pilot fixes seed 7, uses native Harbor usage accounting
with direct subscription inference, and sets the token and control-step caps
as requested. The AssemblyBench sidecar captures video and the trajectory
during execution. Simulator crash recovery is unavailable in this pilot.
The base EFE runner resolves the Codex CLI at setup and logs its version.
[EFE DexHand task](https://github.com/mll-lab-nu/embodied-first-exam/tree/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/tasks/dexhand/dexhand-pot-shelf-transfer-i00-standard) ·
[EFE running protocol](https://github.com/mll-lab-nu/embodied-first-exam/blob/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/docs/protocol/running.md)
