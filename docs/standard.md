# EFE standard-mode service

AssemblyBench serves EFE `eai-standard/3.0` over HTTP. The EFE Python client
and the `efe-robot` MCP stdio bridge share one MuJoCo simulator. The
[agent instruction](standard-agent.md) describes the robot interface.

## Launch on Maxwell

```bash
cd /local_data/yz11445/projects/AssemblyBench
workspace=/local_data/yz11445
bench_python="$workspace/envs/assemblybench/bin/python"
bundle="$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65_filtered"

"$bench_python" -m pip install -c constraints.txt -e '.[test]'
MUJOCO_GL=osmesa LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$bench_python" -m assemblybench.standard.server "$bundle" --seed 7 --port 8000
```

Wait for the listening message. In another terminal, use the same workspace,
interpreter and repository directory.

```bash
"$bench_python" scripts/standard_example.py --base http://127.0.0.1:8000 \
  --output "$workspace/experiments/AssemblyBench/standard_example"

"$bench_python" -m assemblybench.standard.mcp --base http://127.0.0.1:8000 \
  --workspace "$workspace/experiments/AssemblyBench/mcp_workspace"
```

For MCP, configure the second command as an stdio server named `efe-robot`
in the agent client and use absolute interpreter and workspace paths. Start
the HTTP server once per episode. Both transports use the same host and port.
The package also installs `assemblybench-standard` and `assemblybench-mcp`.

The service binds to localhost by default. For isolated agent runs, give the
agent the HTTP address and its own MCP workspace. Keep the sim process,
scene assets and trusted benchmark files in the simulator's execution
environment. The adapter supplies the protocol boundary. Process and
filesystem isolation are responsibilities of the deployment.

The original shared EFE client has no `reset()` method. Use the MCP
`reset` tool, `requests.post(url + "/reset", json={"cameras": ["overview"]})`
with EFE's RCB1 decoder, or the upstream client's
`r._post("/reset", {"cameras": ["overview"]}, [], timeout=120)`.

## Protocol and implementation

The seven endpoints are `GET /spec`, `GET /status`, `POST /observe`,
`POST /submit`, `POST /kinematics`, `POST /reset`, and `POST /finish`.
`/observe`, `/submit`, and `/reset` answer with EFE RCB1. The HTTP SDK sends
float32 action arrays. The upstream MCP bridge sends float64 for inline rows
and preserves an action file's dtype. The service accepts packed real numeric
arrays with elements up to eight bytes. MCP shares the upstream tool schemas and file
output. EFE carries status in each tool's response metadata.

The native 500 Hz physics loop takes ten substeps per 50 Hz control step.
Standard mode advances only on a valid submit or hold. A fixed seed is set by
the server operator. Development resets can be repeated. For EFE reset
discovery, `budget.reset` and `resets_left` use a fixed positive sentinel until
`finish`. Step and wall-time budgets are disabled. After `finish`, `spec`
and `status` remain available. The private assembly manager still runs at
physics substeps, including during holds. It cannot end the public episode.

The EFE recorder keeps the last three simulated seconds of RGB and robot
measurements for all cameras by default at 10 fps, plus chunk endpoints. A
history request can return current depth with `depth="last"`. For depth
movies, request `depth="frames"` when executing the chunk. H.264 MP4 uses
the vendored EFE recorder and the pinned FFmpeg dependency. The service
checks its 240-image per-call limit before stepping or reading history.
Current-frame reads and reset return frames when MP4 is requested.

FK and wrist IK use scratch MuJoCo data and publish named robot links and
fingertip frames. The FK joint vector matches `joint_pos`; IK without a
seed starts from the robot's home targets. Cartesian rows follow DexJoCo's
per-side pose and finger layout in AssemblyBench left-then-right order.
For `linear` execution, the first interpolated wrist pose starts from
FK of the previous joint command. The server plans joint targets for each
row using IK before physical execution. A rejected row and any following
rows remain unexecuted. Sensor reads and kinematics never step physics.

## Upstream components and scope

Pinned source is Embodied First Exam commit
`3407d5f731a3a2ba8d5db337af41fb8456ae6dec`. Its MIT license is included
with the standard-mode source in `assemblybench/_efe/standard/LICENSE`.
The RCB1 codec and MCP runtime, tool schemas, and test client retain the
upstream source. The shared Python SDK has one packaging import adjustment.
The shared-layer helper extract retains request validation, depth encoding,
the recorder, history, spec validation and kinematics request/response
utilities. It takes the recorder ring explicitly for each service instance.
The kinematics parser checks JSON number types and normalizes large finite
quaternions safely.
AssemblyBench supplies episode lifecycle, robot actuation, scratch
kinematics, sensor callbacks, and a serial HTTP handler with JSON error
responses.
[EFE protocol](https://github.com/mll-lab-nu/embodied-first-exam/blob/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/docs/protocol/eai-standard.md) ·
[EFE OpenAPI](https://github.com/mll-lab-nu/embodied-first-exam/blob/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/docs/protocol/eai-standard.openapi.yaml)

DexHand provides the joint order and proprioception conventions. DexJoCo
provides the Cartesian layout and timing conventions. AssemblyBench's
Marvin wrists use IK and position servos. The default Sharpa Wave provides
58 joint targets. Wuji's 54 targets are derived through the same adapter.
[DexHand server](https://github.com/mll-lab-nu/embodied-first-exam/blob/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/embodied_first_exam/benchmarks/dexhand/sim/server.py) ·
[DexJoCo server](https://github.com/mll-lab-nu/embodied-first-exam/blob/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/embodied_first_exam/benchmarks/dexjoco/sim/server.py)

This service covers standard mode for development. Realtime and privileged
interfaces, evaluation budgets and policies, crash recovery, operation
journaling, and watchdogs are deferred.

## Verification

The released mug scene ran with the original EFE Python SDK and the vendored
MCP bridge. The published OpenAPI validator accepted all 21 checked HTTP
responses across the seven routes. The run captured calibrated 640 × 480
RGB-D from four cameras and made both arms and both hands move in one
six-step joint chunk. A three-step Cartesian chunk solved both wrist targets.
MCP and the SDK agreed on step 12 of the same episode before reset.
[Live receipt](/local_data/yz11445/experiments/AssemblyBench/efe_standard_verified/receipt.json) ·
[Joint motion video](/local_data/yz11445/experiments/AssemblyBench/efe_standard_verified/joint_chunk/table.mp4)

The pinned EFE frame and MCP toy self-tests passed. The legacy live checker
reported 282 passes and six failures. It expects a numeric wall-clock budget
and the per-call watchdog field. Its allowlists also flag current spec keys
and reset counters documented by the protocol. Its RGB-D, timing, projection,
kinematics and endpoint privacy checks passed.
[Legacy live checker report](/local_data/yz11445/experiments/AssemblyBench/efe_standard_example/upstream/report.json)

Run the interface suite with the installed robot assets and OSMesa.

```bash
MUJOCO_GL=osmesa LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$bench_python" -m pytest -q tests/test_standard.py tests/test_standard_kinematics.py tests/test_standard_mcp.py
```

The tests include a trusted mating fixture. A hold engages its native bond
and reaches the simulator's private success condition while the standard
episode stays active. The live mug run exercised the interface through robot
motion. Completing the mug with an external agent is outside this phase.
