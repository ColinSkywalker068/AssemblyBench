"""Run Astra against AssemblyBench using the existing personal subscription transport."""
import argparse
from copy import deepcopy
import importlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import sys

import numpy as np

from .astra_tools import INSTRUCTIONS, InvalidArguments, RobotTools, parse_call
from .environment import Environment, EnvironmentConfig
from .evaluation import AssemblyCriteria

MODEL = "gpt-6-astra"
DEFAULT_FRONTEND = Path(__file__).resolve().with_name("_subscription")
_LEGACY_PROFILE = Path("/local_data/yz11445/tools/rax-subscription/personal/profile.json")


def subscription_backend(frontend):
    """Load the same local RAX OAuth and inference modules Assembly Sim uses."""
    frontend = frontend.resolve()
    if frontend == DEFAULT_FRONTEND:
        from ._subscription import subscription_auth, subscription_inference

        return subscription_auth, subscription_inference

    modules = ("subscription_auth", "subscription_inference")
    for name in modules:
        source = frontend / f"{name}.py"
        if not source.is_file():
            raise ValueError(f"Missing RAX subscription backend at {source}")
        existing = sys.modules.get(name)
        if existing is not None and Path(getattr(existing, "__file__", "")).resolve() != source:
            raise ValueError(f"A different {name} is already loaded")
    sys.path.insert(0, str(frontend))
    try:
        auth, inference = (importlib.import_module(name) for name in modules)
    finally:
        sys.path.pop(0)
    if inference.MODEL != MODEL:
        raise ValueError("The installed RAX transport does not select gpt-6-astra")
    return auth, inference


def existing_subscription_profile(auth, profile):
    if profile is not None:
        return profile.expanduser()
    if auth.__package__ == "assemblybench._subscription" and not auth.DEFAULT_PROFILE.exists() and _LEGACY_PROFILE.is_file():
        return _LEGACY_PROFILE
    return auth.DEFAULT_PROFILE


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _result_public(result):
    return json.dumps(result, allow_nan=False, separators=(",", ":"))


def run_episode(env, agent_factory, output, *, max_turns):
    """Run an append-only Responses function loop over synchronized MuJoCo steps."""
    tools = RobotTools(env)
    specs = tools.tool_specs()
    items, decisions, seen = [], [], set()
    consecutive_rejections = 0
    receipt = {"model": MODEL, "outcome": "turn_limit", "success": False, "turns": 0, "steps": 0,
               "rejected_calls": 0}
    try:
        env.reset(images=False)
        initial, images = tools.observe(["overview"], depth=True)
        items.append({"role": "user", "content": [
            {"type": "input_text", "text": _result_public({"interface": tools.description(), "observation": initial})},
            *images,
        ]})
        agent = agent_factory()
        if agent.model != MODEL:
            raise ValueError("Expected the original gpt-6-astra model")
        for turn in range(1, max_turns + 1):
            label = f"turn_{turn:03d}"
            receipt["turns"] = turn
            request = {
                "model": agent.model, "instructions": INSTRUCTIONS, "input": deepcopy(items), "tools": specs,
                "tool_choice": "required", "parallel_tool_calls": False, "store": False,
                "include": ["reasoning.encrypted_content"],
            }
            answer = agent.generate(request, label)
            decision = {"turn": turn, "usage": answer.get("usage") if isinstance(answer, dict) else None}
            decisions.append(decision)
            rejection = None
            try:
                call_id, name, arguments, response_items = parse_call(answer, tools.catalog)
            except InvalidArguments as error:
                call_id, name, arguments, response_items = error.call_id, error.name, None, error.items
                rejection = str(error)
            if call_id in seen:
                raise ValueError("Duplicate function call ID; no tool executed")
            seen.add(call_id)
            decision.update(tool=name, arguments=arguments)
            previous_steps = len(tools.actions)
            if rejection is None:
                try:
                    result, camera_images = tools.call(name, arguments)
                except ValueError as error:
                    if len(tools.actions) > previous_steps:
                        raise
                    rejection = str(error)
            if rejection is not None:
                result, camera_images = {"accepted": False, "executed": False, "error": rejection, "steps": 0}, []
            if result.get("accepted") is False:
                receipt["rejected_calls"] += 1
                consecutive_rejections += 1
            else:
                consecutive_rejections = 0
            decision["result"] = result
            decision["images"] = sum(image["type"] == "input_image" for image in camera_images)
            items.extend(response_items)
            items.append({"type": "function_call_output", "call_id": call_id, "output": _result_public(result)})
            if camera_images:
                items.append({"role": "user", "content": camera_images})
            _write(output / "decisions.json", decisions)
            if tools.outcome:
                receipt["outcome"] = tools.outcome
                break
            if consecutive_rejections == 3:
                receipt["outcome"] = "invalid_tool_call_limit"
                break
    except KeyboardInterrupt:
        receipt["outcome"] = "interrupted"
        raise
    except Exception as error:
        receipt["outcome"] = "error"
        receipt["error_type"] = type(error).__name__
        raise
    finally:
        receipt.update(success=tools.outcome == "success", steps=len(tools.actions), summary=tools.model_summary)
        _write(output / "decisions.json", decisions)
        _write(output / "conversation.json", items)
        _write(output / "episode.json", receipt)
        np.save(output / "applied_actions.npy", np.asarray(tools.actions).reshape(-1, len(env.action_names)))
    return receipt


class _DryRunAgent:
    """Exercise the same runner and native controls without a provider request."""
    model = MODEL

    def __init__(self, output):
        self.output = output

    def generate(self, request, label):
        turn = int(label.rsplit("_", 1)[1])
        motions = [
            ("observe", {"cameras": ["table", "left_wrist_camera"], "depth": True}),
            ("pixel_to_world", {"camera": "table", "pixels": [[20, 20]]}),
            ("move_wrists", None),
            ("wait", {"seconds": .2}),
            ("finish_episode", {"summary": "Local sensor and motion smoke test complete."}),
        ]
        name, arguments = motions[min(turn, len(motions)) - 1]
        if name == "move_wrists":
            prior = next(item for item in reversed(request["input"])
                         if item.get("type") == "function_call_output"
                         and "robot" in json.loads(item["output"]))
            wrist = json.loads(prior["output"])["robot"]["wrist_xyz_wxyz"]["left"]
            arguments = {"left": {"xyz": [wrist[0] + .01, *wrist[1:3]], "quaternion_wxyz": wrist[3:]}, "seconds": .4}
        response = {"model": MODEL, "status": "completed", "output": [
            {"type": "function_call", "name": name, "call_id": label, "arguments": _result_public(arguments)}
        ]}
        _write(self.output / f"{label}_request.json", request)
        _write(self.output / f"{label}_response.json", response)
        return response


def add_arguments(parser):
    parser.add_argument("bundle", nargs="?", type=Path, help="released Breaking Bad fragment bundle")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="exercise local tools without subscription inference")
    mode.add_argument("--check-subscription", action="store_true", help="check access to Astra without generating a response")
    mode.add_argument("--subscription-login", action="store_true", help="authorize a local RAX profile in the browser")
    parser.add_argument("--login-port", type=int, default=14565, help="loopback browser callback port")
    parser.add_argument("--rax-frontend", type=Path, default=DEFAULT_FRONTEND, help="override the bundled RAX adapter")
    parser.add_argument("--profile", type=Path, help="private RAX profile path")
    parser.add_argument("--confirm-credits-disabled", action="store_true",
                        help="confirm post-limit credits are disabled for the RAX subscription app")
    parser.add_argument("--accept-no-output-cap", action="store_true",
                        help="acknowledge the subscription route's lack of a server output-token cap")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arrangement", choices=("scattered", "organized"), default="scattered")
    parser.add_argument("--hand", choices=("sharpa", "wuji"), default="sharpa")
    parser.add_argument("--robot-assets", type=Path)
    parser.add_argument("--steps", type=int, default=1500, help="native 50 Hz control-step horizon")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--require-release", action="store_true")
    parser.add_argument("--timeout", type=float, default=120., help="subscription request timeout in seconds")


def execute(args, parser):
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if args.subscription_login:
        if not 1 <= args.login_port <= 65535:
            parser.error("--login-port must be between 1 and 65535")
        if find_spec("jwt") is None or find_spec("cryptography") is None:
            parser.error("install the AssemblyBench subscription extra before logging in")
        auth, _ = subscription_backend(args.rax_frontend)
        profile = args.profile.expanduser() if args.profile else auth.DEFAULT_PROFILE
        auth.login(profile, port=args.login_port)
        return
    if args.check_subscription:
        auth, backend = subscription_backend(args.rax_frontend)
        profile = existing_subscription_profile(auth, args.profile)
        backend.require_astra(backend.api_call(profile, "models", timeout=args.timeout))
        print(f"{MODEL} is available on the existing subscription profile.")
        return
    if args.bundle is None or args.output is None:
        parser.error("an episode requires a released bundle and --output")
    if args.max_turns < 1 or args.steps < 1:
        parser.error("--max-turns and --steps must be positive")
    if not args.dry_run and not (args.confirm_credits_disabled and args.accept_no_output_cap):
        parser.error("subscription inference requires --confirm-credits-disabled and --accept-no-output-cap")
    if args.output.exists():
        parser.error("use a fresh output directory")

    config = EnvironmentConfig(seed=args.seed, arrangement=args.arrangement, hand=args.hand, max_steps=args.steps)
    criteria = AssemblyCriteria(require_release=args.require_release)
    with Environment(args.bundle, config=config, robot_assets=args.robot_assets, criteria=criteria) as env:
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        api = args.output / "api"
        api.mkdir()
        _write(args.output / "configuration.json", {
            "model": MODEL, "auth": "dry-run" if args.dry_run else "chatgpt-subscription",
            "bundle": str(args.bundle.resolve()), "bundle_sha256": env.bundle.bundle_hash,
            "environment": vars(config), "criteria": vars(criteria), "max_turns": args.max_turns,
            "robot_assets": str(args.robot_assets.resolve()) if args.robot_assets else None,
            "server_output_token_cap": None, "fallback": False,
        })
        def make_agent():
            if args.dry_run:
                return _DryRunAgent(api)
            auth, backend = subscription_backend(args.rax_frontend)
            profile = existing_subscription_profile(auth, args.profile)
            return backend.SubscriptionAgent(profile, api, timeout=args.timeout,
                                             accept_no_output_cap=args.accept_no_output_cap)

        receipt = run_episode(env, make_agent, args.output, max_turns=args.max_turns)
        print(json.dumps(receipt, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="assemblybench astra", description=__doc__)
    add_arguments(parser)
    execute(parser.parse_args(argv), parser)


if __name__ == "__main__":
    main()
