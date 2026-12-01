# Astra with a personal ChatGPT subscription

This launcher bundles the RAX subscription adapter used by the Assembly Sim
mug launcher and uses a dedicated personal OAuth profile. That launcher
asked Astra to select a fragment and gave a virtual holder the placement
job. AssemblyBench instead sends public camera and robot observations and executes
bounded robot commands through the 50 Hz MuJoCo control interface.
The runner keeps object poses, target transforms, mating relationships
and intermediate correctness scores in the simulator process.

The bundled adapter discovers `gpt-6-astra` through the dedicated profile and
refreshes it when needed. `--rax-frontend` still selects an existing external
checkout of the RAX frontend. `--profile` selects a particular account profile.

## Sign in on a new workstation

Follow the simulator setup in the [WSL deployment guide](wsl-deployment.md).
Install the optional subscription dependencies and sign in with your personal
ChatGPT account from the Ubuntu terminal.

```bash
.venv/bin/python -m pip install -c constraints.txt -e '.[subscription]'
scripts/run_astra.sh --subscription-login
scripts/run_astra.sh --check-subscription
```

Open the authorization URL in your local browser while the command is running.
The callback listens on `127.0.0.1:14565`. Select **RAX Assembly Research**
when confirming the app's access. The login and model discovery steps make
no inference requests. The default profile on a new workstation is
`~/.config/assemblybench/subscription/profile.json`, or the corresponding
path under `XDG_CONFIG_HOME`. Keep it in an owner-only directory outside the
clone. On Maxwell the existing RAX profile is selected if the new default
profile is absent.

The direct launcher uses the RAX profile. Harbor's EFE job uses a separate
Codex CLI sign-in. [Harbor deployment](wsl-deployment.md#efe-style-harbor-evaluation)

## Run on Maxwell

```bash
cd /local_data/yz11445/projects/AssemblyBench
workspace=/local_data/yz11445
bundle="$workspace/datasets/generated/AssemblyBench/mug_b88bcf_fractured_65_filtered"

# Discover the model on the existing profile without running inference.
scripts/run_astra.sh --check-subscription

# Local camera and motion smoke test with a scripted substitute.
scripts/run_astra.sh "$bundle" --dry-run --seed 7 \
  --output "$workspace/experiments/AssemblyBench/my_astra_dry_run"

# Launch an episode with the original RAX usage acknowledgments.
scripts/run_astra.sh "$bundle" --seed 7 --max-turns 30 --steps 1500 \
  --confirm-credits-disabled --accept-no-output-cap \
  --output "$workspace/experiments/AssemblyBench/my_astra_episode"
```

Use fresh output directories. Use a current bundle from `assemblybench convert`
with a valid volume-filter receipt. The example bundle on Maxwell already
has one. The same entry point is available as `assemblybench astra` or
`python -m assemblybench.astra`. The shell script uses OSMesa CPU rendering and
selects `ASSEMBLYBENCH_PYTHON`, the clone's `.venv`, or the Maxwell interpreter
when available.

For a live episode, confirm in ChatGPT usage settings that post-limit credits
are disabled for the RAX app. The subscription route has no server output-token
cap. `--max-turns` limits model decisions locally, `--timeout` sets the transport
timeout, and `--steps` is the simulator horizon. Each motion or wait can
advance at most three simulated seconds. Use `--require-release` for the
benchmark's optional release success criterion.

## Agent tools and receipts

- `observe` returns calibrated RGB frames and measured robot state. Request
  depth to use `pixel_to_world` for up to 16 image pixels. New observations
  and any physical advancement invalidate earlier depth frames.
- `move_joints` drives selected arm or finger groups in radians.
  `move_wrists` solves joint-limited endpoint IK for a world-frame wrist
  pose and accepts independent finger targets. The commands interpolate
  joint targets, with no obstacle planner or scripted grasp.
- `wait` advances held targets. `finish_episode` records the agent's
  conclusion. The simulator alone determines success.

The initial view is an RGB overview with calibrated depth available to
query. The agent can select the overview, table and both wrist views. Physics
stays paused during inference. Completed calls execute at most once.
Malformed arguments to a known, correlatable tool get a rejection.
Three consecutive rejections stop the episode. Incomplete responses, unknown
tools and duplicate call IDs stop before another action.

The private run directory contains the configuration, decision and episode
receipts, the conversation with camera inputs, API requests/responses and
timings, and `applied_actions.npy`. Replaying nonempty actions through
`assemblybench run --actions` requires the same bundle, seed, hand, arrangement,
release criterion, step horizon, and simulator revision. Observation-only
episodes have an empty action trace.
The subscription transport replays the conversation locally with response
storage disabled. Images and reasoning items are retained in the local run
directory. The runs use the same Responses function call and result lifecycle
as the original robot-control experiments. [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
