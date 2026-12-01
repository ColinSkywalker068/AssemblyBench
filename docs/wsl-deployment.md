# Deploy AssemblyBench on WSL 2

Start here when moving the Maxwell pilot to an Intel or AMD Windows PC. The
reference scene is the three-fragment Breaking Bad mug `fractured_65` with seed
7. Deploy it, exercise the robot interface without inference, and record
startup and response times before starting a scored Harbor job.

## Prepare Ubuntu and Docker

Use Ubuntu 24.04 in WSL 2 so Python 3.12 is available. In Docker Desktop enable
the WSL 2 engine, Linux containers, and integration for the Ubuntu distribution.
From Ubuntu, `docker version` should show a server, `docker compose version`
should report v2, and `docker buildx version` should succeed. Put source,
datasets and Docker bind mounts in Ubuntu's Linux filesystem, under your Linux
home directory. [WSL 2 setup](https://docs.docker.com/desktop/features/wsl/) · [Bind-mount performance](https://docs.docker.com/desktop/features/wsl/best-practices/#optimise-file-system-performance-with-bind-mounts)

Run the following in Ubuntu. Install any missing system packages on the local
PC and authenticate Git for access to the private GitHub repository.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv libosmesa6 libgl1 libegl1 ffmpeg git curl

mkdir -p "$HOME/projects"
cd "$HOME/projects"
git clone https://github.com/ColinSkywalker068/AssemblyBench.git
cd AssemblyBench

repo="$PWD"
work="$HOME/assemblybench-local"
mkdir -p "$work"
python3.12 -m venv .venv
export ASSEMBLYBENCH_PYTHON="$repo/.venv/bin/python"
"$ASSEMBLYBENCH_PYTHON" -m pip install -c constraints.txt -e '.[test,subscription]'

# EFE's mesh builder uses its original MuJoCo pin in a separate environment.
python3.12 -m venv "$work/venv-assets"
builder="$work/venv-assets/bin/python"
"$builder" -m pip install -r assemblybench/_efe/requirements-assets.txt
export ASSEMBLYBENCH_ROBOT_ASSETS="$work/robot-assets"
"$builder" -m assemblybench.robot_assets "$ASSEMBLYBENCH_ROBOT_ASSETS" \
    --build-dir "$work/robot-build"

export MUJOCO_GL=osmesa
export OPENBLAS_NUM_THREADS=1
```

Keep `ASSEMBLYBENCH_ROBOT_ASSETS`, `ASSEMBLYBENCH_PYTHON`, `repo`, and `work`
set in subsequent shells used for these commands.

## Import three mug samples

Obtain `everyday_compressed.zip` from the official Breaking Bad release. The
reference copy is 395,696,097 bytes. The importer extracts three selected
patterns. The derived OBJ bundles remain local under `$work/mugs` because
the `everyday` meshes inherit ShapeNet's redistribution terms.
[Dataset release](https://doi.org/10.5683/SP3/LZNPKB) · [PartNet terms](https://huggingface.co/datasets/ShapeNet/PartNet-archive/blob/main/README.md)

| Output bundle | Retained fragments | Use |
| --- | ---: | --- |
| `mug_fractured_65` | 3 | Original seed-7 Harbor evaluation |
| `mug_fractured_57` | 2 | Smaller standalone manipulation scene |
| `mug_mode_6` | 5 | Larger standalone manipulation scene |

```bash
archive=/path/to/everyday_compressed.zip
sha256sum "$archive"
# Reference SHA-256
# f291b15b04403b9bf1e9f8913a8f586b1bda4fceef53850e47a2960001fd98fd
bash scripts/import_mug_samples.sh "$archive" "$work/mugs"
bundle="$work/mugs/mug_fractured_65"

time "$ASSEMBLYBENCH_PYTHON" scripts/preflight_first_trial.py \
    "$bundle" "$work/preflight-01"
```

The preflight saves calibrated images and checks the EFE HTTP and MCP clients,
frozen reset, geometry export, and terminal evidence. Use fresh directories for
each run. For the runtime comparison, time an RGB-D observation and a short
robot action on the same seed and record both wall and simulated time. The
Maxwell VM advanced 3.48 simulated seconds during the 60-minute agent budget.

## Run the Harbor smoke test

Install the EFE package from the same pinned revision in an independent
environment. This supplies Harbor 0.23.0 and EFE's runner integration.
[Pinned EFE packaging](https://github.com/mll-lab-nu/embodied-first-exam/blob/3407d5f731a3a2ba8d5db337af41fb8456ae6dec/pyproject.toml)

```bash
python3.12 -m venv "$work/venv-harbor"
"$work/venv-harbor/bin/python" -m pip install \
    'embodied-first-exam @ git+https://github.com/mll-lab-nu/embodied-first-exam.git@3407d5f731a3a2ba8d5db337af41fb8456ae6dec'
export ASSEMBLYBENCH_HARBOR="$work/venv-harbor/bin/harbor"
"$ASSEMBLYBENCH_HARBOR" --version

task="$work/tasks/mug-i00-standard"
"$ASSEMBLYBENCH_PYTHON" scripts/package_first_trial.py "$bundle" "$task" \
    --jobs-dir "$work/eval-jobs"
```

Append this readiness check once to the newly staged `$task/task.toml`. It
waits for the simulator before the agent clock starts. The TCP check leaves
the robot episode untouched.

```toml
[environment.healthcheck]
command = "python -c 'import socket; socket.create_connection((\"127.0.0.1\", 8000), timeout=3).close()'"
start_period_sec = 900
start_interval_sec = 5
timeout_sec = 15
retries = 1
```

```bash
"$ASSEMBLYBENCH_HARBOR" run -p "$task" -a nop --jobs-dir "$work/smoke-jobs" \
    --cpus limit --memory limit -y
```

The no-op job should finalize and collect a simulator receipt through the
separate verifier. An assembly score of zero is expected for the no-op job.
Confirm Docker enforces the CPU and memory caps, the agent sees the geometry
mount read-only, and the egress sidecar permits an allowed host while denying
an unlisted host before calling the run equivalent to the Maxwell pilot. If
Harbor reports that allowlist mode is unsupported, use the job log to diagnose
Docker's kernel support while keeping the task's network policy enabled.

## Run with your personal ChatGPT subscription

There are two launchers with separate sign-ins.

### Astra directly in AssemblyBench

The bundled RAX adapter uses a personal ChatGPT browser login. First run the
dry run. The account owner should perform browser sign-in from their own
terminal and keep the private profile in Ubuntu's filesystem. See the
[subscription guide](astra.md) for account and usage details.

```bash
scripts/run_astra.sh "$bundle" --dry-run --seed 7 --max-turns 3 \
    --output "$work/astra-dry-run-01"
scripts/run_astra.sh --subscription-login
scripts/run_astra.sh --check-subscription

# Run after confirming the RAX app's usage settings and accepting its output terms.
scripts/run_astra.sh "$bundle" --seed 7 --max-turns 1 --steps 80 \
    --confirm-credits-disabled --accept-no-output-cap \
    --output "$work/astra-live-smoke-01"
```

### EFE-style Harbor evaluation

Sign in to the Codex CLI locally with ChatGPT and set `CODEX_AUTH_JSON_PATH` to
that authorized file. Use the same Ubuntu distro and Linux filesystem for the
login and launcher. Keep the credential outside the clone and task package.

```bash
export CODEX_AUTH_JSON_PATH="$HOME/.codex/auth.json"
scripts/launch_first_trial.sh "$task/job.json"
```

The job is configured for GPT-6 Astra at `xhigh`, one attempt, 60 minutes,
20 resets, two CPU cores and 10 GiB of agent RAM. The simulator has separate
limits. Save the job directory, terminal receipt, replay and simulator timing
for the next comparison. [Evaluation task details](first-trial.md)
