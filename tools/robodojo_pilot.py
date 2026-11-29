"""Run and verify the two-replicate RoboDojo pilot through the native CLI."""
from argparse import ArgumentParser
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
from urllib.request import urlopen
from uuid import UUID, uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPLICATES = ("replicate-01", "replicate-02")
POLICY = "DisproofRUA"
EMBODIMENT = "arx_x5"
MODE = "joint"
SERVICES = ("segmentation_endpoint", "reconstruction_endpoint", "grasp_model_endpoint")
ASSETS = ("x5_urdf", "x5_mounts", "fixed_fixture", "grasp_geometry_path", "curobo_python")
PUBLIC_ASSETS = {"x5_urdf": "Assets/Robots/x5/X5A.urdf",
                 "x5_mounts": "env_cfg/robot/dual_x5.yml", "fixed_fixture": "env_cfg/scene/default.yml"}
CONTROL_FIELDS = {f"{side}_{key}" for side in ("left", "right")
                  for key in ("arm_joint_state", "ee_joint_state")}
EVENTS = {
    "harness": {"case_timeout", "idle_completion_limit", "model_recovery"},
    "runtime": {"action", "robotics_timing"},
}
MOTION_EVENTS = {"motion_plan", "motion_check", "motion_execution",
                 "motion_preview", "motion_preview_execution"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_spec(path: Path) -> tuple[dict, str]:
    source = path.read_bytes()
    return json.loads(source), hashlib.sha256(source).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different existing record: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temp.write_bytes(data)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def quotas(spec: dict) -> dict[str, int]:
    generalization = spec["generalization"]
    other = spec["other_tasks"]
    if (len(set(generalization)) != 12 or len(set(other)) != 22
            or set(generalization) & set(other)):
        raise ValueError("Expected 12 Generalization and 22 other base tasks")
    return {**{task: 10 for task in other},
            **{name: 5 for task in generalization for name in (task, task + "_random")}}


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def service_profile(config: dict) -> dict:
    checks = {}
    for key in SERVICES:
        with urlopen(config[key], timeout=5) as response:
            health = json.load(response)
        if health.get("ready") is not True:
            raise ValueError(f"{key} is not ready")
        if key == "segmentation_endpoint":
            checks["sam2_weights"] = [health["checkpoint_sha256"]]
        elif key == "reconstruction_endpoint":
            checks["da3_weights"] = sorted(health["model"]["weights"].values())
            checks["da3_resolution"] = int(health["model"]["resolution"])
        else:
            checks["graspgenx_weights"] = sorted(health["checkpoint_sha256"].values())
    for key, hashes in checks.items():
        if key.endswith("_weights") and (not hashes or any(
                not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)):
            raise ValueError(f"Cannot verify {key}")
    return checks


def environment_profile(policy_env: str, sim_env: str) -> dict:
    profiles = {}
    for role, env in (("policy", policy_env), ("sim", sim_env)):
        prefix = Path(env)
        python = prefix / "bin/python"
        if prefix.is_absolute() and python.is_file() and not (prefix / "conda-meta").is_dir():
            packages = json.loads(subprocess.check_output(
                [str(python), "-m", "pip", "list", "--format=json"], text=True))
            normalized = sorted((row["name"], row["version"]) for row in packages)
            normalized.append(("python", subprocess.check_output(
                [str(python), "--version"], text=True).strip()))
        else:
            selector = "--prefix" if prefix.is_absolute() else "--name"
            packages = json.loads(subprocess.check_output(
                ["conda", "list", selector, env, "--json"], text=True))
            normalized = sorted((row["name"], row["version"], row["build_string"]) for row in packages)
        if not normalized:
            raise ValueError(f"Empty {role} environment")
        profiles[role] = hashlib.sha256(encoded(normalized)).hexdigest()
    return profiles


def verify_code(release: str) -> None:
    paths = ("src", "adapter", "tools", "pyproject.toml")
    if (subprocess.run(["git", "diff", "--quiet", release, "--", *paths], cwd=ROOT).returncode
            or git(ROOT, "ls-files", "--others", "--exclude-standard", "--", *paths)):
        raise ValueError("The policy source differs from the frozen release; results-only commits are allowed")


@dataclass(frozen=True)
class Pilot:
    robodojo: Path
    work: Path
    replicate: str
    spec: dict
    spec_sha256: str

    @property
    def policy_dir(self) -> Path:
        return self.robodojo / "XPolicyLab/policy" / POLICY

    @property
    def output(self) -> Path:
        return self.work / "export" / self.replicate

    def verify_peer_profile(self, output: Path, profile: dict) -> None:
        peer = next(name for name in REPLICATES if name != self.replicate)
        path = output.parent / peer / "profile.json"
        if path.exists() and read_json(path) != profile:
            raise ValueError("Other replicate has a different profile")

    @property
    def state(self) -> dict:
        state = read_json(self.work / "pilot.json")
        if state["replicate"] != self.replicate or state["robodojo"] != str(self.robodojo):
            raise ValueError("Work directory belongs to a different replicate or evaluator checkout")
        if state["profile"]["spec_sha256"] != self.spec_sha256:
            raise ValueError("The supplied spec does not match the staged evaluation")
        return state

    def result_dir(self, task: str, state: dict) -> Path:
        return (self.robodojo / "eval_result/RoboDojo" / task / POLICY / EMBODIMENT
                / f"{self.spec['seed']}_ckpt_name={state['ckpt']},action_type={MODE}")

    def native_result(self, task: str, state: dict) -> Path:
        return self.result_dir(task, state) / state["run_id"] / "_result.json"

    def stage(self, deploy_path: Path, stack_path: Path, release_ref: str,
              policy_env: str, sim_env: str) -> None:
        if self.work.is_relative_to(ROOT) or self.work.is_relative_to(self.robodojo):
            raise ValueError("Use a private working directory outside both checkouts")
        release = git(ROOT, "rev-parse", "--verify", f"{release_ref}^{{commit}}")
        verify_code(release)
        for path, key in ((self.robodojo, "robodojo_commit"),
                          (self.robodojo / "XPolicyLab", "xpolicylab_commit")):
            if git(path, "rev-parse", "HEAD") != self.spec[key]:
                raise ValueError(f"Wrong pinned revision for {key}")
        self.validate_sim_config()
        config = yaml.safe_load(deploy_path.read_text())
        for key in (*ASSETS, "disproof_rua_settings"):
            path = Path(config[key]).expanduser()
            if not path.is_absolute():
                raise ValueError(f"Use an absolute path for {key}")
            resolved = path.resolve(strict=True)
            # Invoking a venv's Python through its symlink target changes the environment.
            config[key] = str(path if key == "curobo_python" else resolved)
        for key, relative in PUBLIC_ASSETS.items():
            if Path(config[key]) != (self.robodojo / relative).resolve(strict=True):
                raise ValueError(f"{key} must use the pinned evaluator's {relative}")
        for key in SERVICES:
            if not config[key]:
                raise ValueError(f"Configure the same service stack on both machines: {key}")
        settings = read_json(Path(config["disproof_rua_settings"]))
        if not settings.get("agent_user"):
            raise ValueError("Prepare an isolated non-root Agent account and set agent_user")
        for key in ("model", "reasoning_effort"):
            if settings.get(key) != self.spec[key]:
                raise ValueError(f"Expected {key}={self.spec[key]}")
        if settings.get("max_output_tokens", 8192) is not None:
            raise ValueError("Use the shared inference profile without a harness output-token cap")
        stack = read_json(stack_path)
        keys = ("codex", "curobo", "sam2", "da3", "graspgenx", "sim_assets")
        if set(stack) != set(keys) or not all(isinstance(stack[key], str) and stack[key] for key in keys):
            raise ValueError(f"Shared stack JSON must record pinned versions/checksums for {', '.join(keys)}")
        if any(len(value) > 400 or not re.fullmatch(r"[\w., :+/@=()-]+", value) for value in stack.values()):
            raise ValueError("Use short version and checksum labels only in stack JSON")
        codex_path = Path(settings["codex_path"]).expanduser().resolve(strict=True)
        profile = {
            "code_commit": release, "spec_sha256": self.spec_sha256,
            "stack": stack, "codex_sha256": file_hash(codex_path),
            "control_assets": {key: file_hash(Path(config[key])) for key in ASSETS if key != "curobo_python"},
            "inference": {key: settings.get(key) for key in (
                "model", "reasoning_effort", "max_output_tokens",
                "model_context_window", "model_auto_compact_token_limit", "tool_images_as_user_messages")},
            "model_access": "codex_login" if settings.get("codex_auth_file") else "api",
            "layouts_sha256": layout_digest(self.robodojo, self.spec),
            "service_weights": service_profile(config),
            "environment_packages_sha256": environment_profile(policy_env, sim_env),
        }
        fingerprint = hashlib.sha256(encoded(profile)).hexdigest()
        self.verify_peer_profile(self.output, profile)
        state_path = self.work / "pilot.json"
        if state_path.exists():
            state = read_json(state_path)
            if (state["profile"] != profile or state["replicate"] != self.replicate
                    or state["robodojo"] != str(self.robodojo)):
                raise ValueError("Existing run uses a different profile or checkout")
        else:
            state = {
                "profile": profile, "replicate": self.replicate, "robodojo": str(self.robodojo),
                "run_id": "pilot-" + uuid4().hex, "ckpt": "disproof-rua-" + fingerprint[:12],
            }
        self.work.mkdir(mode=0o700, parents=True, exist_ok=True)
        private = self.work / "settings.json"
        settings.update(
            private_paths=list(dict.fromkeys([*settings.get("private_paths", []), str(ROOT),
                                              str(self.robodojo), str(self.work)])),
            save_trace=True, codex_sha256=profile["codex_sha256"],
        )
        config.update(policy_name=POLICY, protocol="ws", env_cfg_type=EMBODIMENT,
                      action_type=MODE, eval_batch=False, disproof_rua_settings=str(private),
                      disproof_rua_output=str(self.work / "sessions"))
        settings_bytes = encoded(settings)
        deploy_bytes = yaml.safe_dump(config).encode()
        write_once(self.work / "deployment.json", encoded({
            "deploy": hashlib.sha256(deploy_bytes).hexdigest(),
            "settings": hashlib.sha256(settings_bytes).hexdigest(),
        }))
        private.write_bytes(settings_bytes)
        private.chmod(0o600)
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        adapter = ROOT / "adapter/robodojo"
        for name in ("deploy.py", "__init__.py", "README.md"):
            shutil.copy2(adapter / name, self.policy_dir / name)
        for path in (adapter / "xpolicylab").iterdir():
            if path.is_file():
                shutil.copy2(path, self.policy_dir / path.name)
        (self.policy_dir / "deploy.yml").write_bytes(deploy_bytes)
        write_once(state_path, encoded(state))
        print(f"Staged {self.replicate}, seed {self.spec['seed']}, profile {fingerprint}", flush=True)

    def validate_sim_config(self) -> None:
        env_path = f"env_cfg/{EMBODIMENT}.yml"
        expected = yaml.safe_load(git(self.robodojo, "show", f"HEAD:{env_path}"))
        vision = expected["observation"]["vision"]
        vision.update(intrinsic_matrix=True, extrinsic_matrix=True)
        if (vision.get("depth") is not False or vision.get("approximate_depth") is not False
                or yaml.safe_load((self.robodojo / env_path).read_text()) != expected):
            raise ValueError("Use pinned arx_x5 config with only RGB intrinsics/extrinsics enabled")
        for path, excluded in ((self.robodojo, ("XPolicyLab", env_path)),
                               (self.robodojo / "XPolicyLab", ("policy/DisproofRUA",))):
            paths = tuple(f":(exclude){name}" for name in excluded)
            if git(path, "diff", "--name-only", "HEAD", "--", ".", *paths):
                raise ValueError(f"Unexpected tracked changes in {path}")
        if git(self.robodojo, "ls-files", "--others", "--exclude-standard", "--",
               "env", "env_cfg", "src/eval_client", "task", "scripts", "utils"):
            raise ValueError("Unexpected untracked files in evaluator source")

    def run(self, tasks: list[str], policy_env: str, sim_env: str, gpu: str,
            agreed_profile: str, dry_run: bool = False) -> None:
        state = self.state
        if hashlib.sha256(encoded(state["profile"])).hexdigest() != agreed_profile:
            raise ValueError("This machine does not match the shared stage profile")
        verify_code(state["profile"]["code_commit"])
        self.validate_sim_config()
        for path, key in ((self.robodojo, "robodojo_commit"),
                          (self.robodojo / "XPolicyLab", "xpolicylab_commit")):
            if git(path, "rev-parse", "HEAD") != self.spec[key]:
                raise ValueError(f"Wrong pinned revision for {key}")
        adapter = ROOT / "adapter/robodojo"
        for path in (adapter / "deploy.py", adapter / "xpolicylab/model.py",
                     *(adapter / "xpolicylab").glob("*.sh")):
            if file_hash(self.policy_dir / path.name) != file_hash(path):
                raise ValueError("Staged policy is out of date; repeat stage before running")
        deployment = read_json(self.work / "deployment.json")
        if (deployment["deploy"] != file_hash(self.policy_dir / "deploy.yml")
                or deployment["settings"] != file_hash(self.work / "settings.json")):
            raise ValueError("Staged deploy.yml or private settings changed")
        config = yaml.safe_load((self.policy_dir / "deploy.yml").read_text())
        if service_profile(config) != state["profile"]["service_weights"]:
            raise ValueError("Inference services differ from the frozen profile")
        if environment_profile(policy_env, sim_env) != state["profile"]["environment_packages_sha256"]:
            raise ValueError("The policy or simulator environment differs from the frozen profile")
        expected = quotas(self.spec)
        for task in tasks:
            limit = expected[task]
            native = self.native_result(task, state)
            completed = native_count(native, limit)
            if completed:
                self.checked_records(task, native)
            if completed == limit:
                print(f"{task}: already has {limit} native results", flush=True)
                continue
            resume = native.parent.parent / f"_resume_{state['run_id']}.json"
            if completed and not resume.exists():
                raise ValueError(f"{task} has {completed}/{limit} results but no native resume manifest")
            audit = self.work / "audit" / task
            log = self.work / "logs" / f"{task}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            audit.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "EVAL_ENV_TYPE": "sim",
                   "DISPROOF_RUA_ROOT": str(ROOT), "DISPROOF_RUA_ROBODOJO_AUDIT": str(audit),
                   "ROBODOJO_RUN_ID": state["run_id"], "ROBODOJO_FATAL_RESTART_COUNT": "0"}
            cmd = ["bash", "scripts/robodojo.sh", "eval", "--policy-dir", str(self.policy_dir),
                   "--policy-env", policy_env, "--eval-env", sim_env, "--env-cfg", EMBODIMENT,
                   "--action-type", MODE, "--task", task, "--ckpt", state["ckpt"],
                   "--seed", str(self.spec["seed"]), "--eval-num", str(limit),
                   "--policy-gpu", gpu, "--env-gpu", gpu]
            if dry_run:
                subprocess.run([*cmd, "--dry-run"], cwd=self.robodojo, env=env, check=True)
                continue
            print(f"{task}: {completed}/{limit}; following native log {log}", flush=True)
            with log.open("ab") as stream, subprocess.Popen(
                    cmd, cwd=self.robodojo, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True) as child:
                try:
                    status = child.wait()
                except BaseException:
                    stop_process_group(child)
                    raise
            completed = native_count(native, limit)
            if status or completed != limit:
                raise RuntimeError(f"Stopped at {task} ({completed}/{limit}, exit {status}). See {log}")
            self.checked_records(task, native)
            print(f"{task}: {completed}/{limit}, audit verified", flush=True)

    def checked_records(self, task: str, native: Path) -> list[tuple[Path, bytes]]:
        scores = read_json(native)
        records = episode_records(self.work, task, self.spec["seed"], scores)
        return [*records, (Path(task) / "_result.json", public_native(native, scores))]

    def status(self) -> None:
        state = self.state
        complete = 0
        for task, limit in quotas(self.spec).items():
            count = native_count(self.native_result(task, state), limit)
            complete += count
            if count != limit:
                print(f"{task}: {count}/{limit}")
        print(f"{self.replicate}: {complete}/340 native outcomes")

    def export(self, results_dir: Path | None = None) -> None:
        state = self.state
        verify_code(state["profile"]["code_commit"])
        output = self.output if results_dir is None else results_dir / self.replicate
        self.verify_peer_profile(output, state["profile"])
        entries = []
        for task, limit in quotas(self.spec).items():
            native = self.native_result(task, state)
            if native_count(native, limit) != limit:
                raise ValueError(f"{task} has not completed its native quota")
            entries.extend(self.checked_records(task, native))
        if len(entries) != 340 * 3 + len(quotas(self.spec)):
            raise ValueError("Expected exactly 340 publishable records")
        for path, data in entries:
            write_once(output / path, data)
        write_once(output / "profile.json", encoded(state["profile"]))
        verify_replicate(output, self.spec)
        print(f"Verified 340 exported records in {output}")


def stop_process_group(child) -> None:
    """Finish the subprocess group before propagating an operator interruption."""
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def native_count(path: Path, limit: int) -> int:
    if not path.exists():
        return 0
    native = read_json(path)
    count = native["eval_time"]
    layouts = {row["layout_id"] for row in native["details"].values()}
    if not 0 <= count <= limit or count != len(layouts) or count != len(native["details"]):
        raise ValueError(f"Native result has invalid coverage: {path}")
    return count


def layout_digest(robodojo: Path, spec: dict) -> str:
    """Fingerprint native layout assets without exposing any content to the Actor."""
    root = robodojo / f"Assets/Eval_Layout/RoboDojo/{EMBODIMENT}/{spec['seed']}"
    digest = hashlib.sha256()
    for task, limit in quotas(spec).items():
        layouts = sorted(path for path in root.glob(f"{task}_*.json")
                         if re.fullmatch(rf"{task}_\d+\.json", path.name))
        if len(layouts) < limit:
            raise ValueError(f"Missing official layout assets for {task}, seed {spec['seed']}")
        for path in layouts:
            digest.update(encoded([path.name, file_hash(path)]))
    return digest.hexdigest()


def private_result(path: Path, session: str) -> dict:
    record = read_json(path / "result.json")
    if record["case"]["id"] != session or record.get("error"):
        raise ValueError(f"Missing or unsuccessful policy receipt: {session}")
    return record


def public_native(path: Path, scores: dict) -> bytes:
    if (scores.keys() != {"score", "eval_time", "success_rate", "details"}
            or any(row.keys() != {"layout_id", "success", "score"} for row in scores["details"].values())):
        raise ValueError(f"Review native result for unexpected fields before publishing: {path}")
    return path.read_bytes()


def small_events(session: Path) -> bytes:
    """Select structured command outcomes, not raw model, tool, or provider messages."""
    lines = []
    with (session / "trace.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            source, kind = item["source"], item["kind"]
            if kind not in EVENTS.get(source, set()):
                continue
            payload = item["payload"]
            if not isinstance(payload, Mapping):
                continue
            result = payload.get("result")
            fields = {key: payload[key] for key in ("device", "name", "kind", "started_s", "ended_s")
                      if key in payload}
            if isinstance(result, Mapping):
                fields["status"] = result.get("status")
            if kind == "model_recovery":
                fields["attempt"] = payload.get("attempt")
            lines.append(encoded({"source": source, "event": kind, **fields}))
    source = session / "official_actions.jsonl"
    if source.exists():
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                kind = item["kind"]
                if kind not in MOTION_EVENTS:
                    continue
                fields = {key: item[key] for key in ("step", "status", "commands", "strategy") if key in item}
                report = item.get("report")
                if isinstance(report, Mapping):
                    fields["status"] = report.get("status")
                lines.append(encoded({"source": "adapter", "event": kind, **fields}))
    return gzip.compress(b"".join(lines), mtime=0)


def episode_records(work: Path, task: str, seed: int, native: dict) -> list:
    entries = []
    for ordinal, official in native["details"].items():
        layout = official["layout_id"]
        receipt = read_json(work / "audit" / task / f"{int(ordinal):07d}.json")
        if receipt["layout_id"] != layout:
            raise ValueError(f"{task} episode {ordinal}: audit receipt does not match official layout")
        session_id = UUID(hex=receipt["session_id"]).hex
        path = work / "sessions" / session_id
        result = private_result(path, session_id)
        actions = receipt["actions"]
        if (len(actions) > receipt["step_limit"]
                or any(row["step"] != i or row["origin"] not in {"agent", "hold"}
                       or row["action"].keys() != CONTROL_FIELDS for i, row in enumerate(actions, 1))):
            raise ValueError(f"Invalid native joint trace: {task} layout {layout}")
        folder = Path(task) / f"layout-{layout:03d}"
        episode = {"schema": 1, "task": task, "seed": seed, "layout_id": layout, "session_id": session_id,
                   "official_episode_index": int(ordinal), "official_success": official["success"],
                   "official_score": official["score"], "elapsed_s": result["elapsed_s"],
                   "step_limit": receipt["step_limit"], "executed_steps": len(actions),
                   "codex_status": result["codex_status"]}
        entries.extend([(folder / "episode.json", encoded(episode)),
                        (folder / "actions.jsonl.gz", gzip.compress(b"".join(map(encoded, actions)), mtime=0)),
                        (folder / "events.jsonl.gz", small_events(path))])
    return entries


def verify_replicate(path: Path, spec: dict) -> dict[tuple[str, int], str]:
    keys = {}
    sessions = set()
    expected = quotas(spec)
    official = {}
    for task, limit in expected.items():
        native = path / task / "_result.json"
        if native_count(native, limit) != limit:
            raise ValueError(f"Incomplete native result in {native}")
        official[task] = read_json(native)["details"]
    for episode_file in path.glob("*/*/episode.json"):
        row = read_json(episode_file)
        key = (row["task"], row["layout_id"])
        if (key in keys or row["session_id"] in sessions or row["seed"] != spec["seed"]
                or row["task"] not in expected or episode_file.parent != path / row["task"] / f"layout-{key[1]:03d}"
                or official[row["task"]].get(str(row["official_episode_index"])) !=
                {"layout_id": row["layout_id"], "success": row["official_success"], "score": row["official_score"]}
                or not all(episode_file.with_name(name).is_file()
                           for name in ("actions.jsonl.gz", "events.jsonl.gz"))):
            raise ValueError(f"Conflicting or incomplete record: {episode_file}")
        keys[key] = row["session_id"]
        sessions.add(row["session_id"])
    if any(sum(key[0] == task for key in keys) != limit for task, limit in expected.items()):
        raise ValueError(f"Invalid per-task coverage in {path}")
    return keys


def verify_pair(results_dir: Path, spec: dict, spec_sha256: str) -> None:
    left, right = (results_dir / replicate for replicate in REPLICATES)
    profile = read_json(left / "profile.json")
    if profile != read_json(right / "profile.json"):
        raise ValueError("Replicates do not use the same profile")
    if profile["spec_sha256"] != spec_sha256:
        raise ValueError("The supplied spec does not match the exported evaluation")
    left_records, right_records = verify_replicate(left, spec), verify_replicate(right, spec)
    if left_records.keys() != right_records.keys():
        raise ValueError("Official layout IDs differ between replicates; report the discrepancy")
    if set(left_records.values()) & set(right_records.values()):
        raise ValueError("A session ID was used by both replicates")
    print("Verified 680 records: 340 matching task/layout pairs at the same seed")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Pinned spec.json from the evaluation repository")
    parser.add_argument("--robodojo", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--replicate", choices=REPLICATES)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("--deploy", required=True, type=Path)
    stage.add_argument("--stack", required=True, type=Path)
    stage.add_argument("--release", required=True)
    stage.add_argument("--policy-env", required=True)
    stage.add_argument("--sim-env", required=True)
    run = commands.add_parser("run")
    run.add_argument("--policy-env", required=True)
    run.add_argument("--sim-env", required=True)
    run.add_argument("--profile", required=True, help="Agreed profile hash printed by stage on both machines")
    run.add_argument("--dry-run", action="store_true", help="Use the official CLI dry-run without starting Isaac or the model")
    run.add_argument("--gpu", default="0")
    run.add_argument("--task", action="append", help="One runnable variant; default is all 46")
    commands.add_parser("status")
    export = commands.add_parser("export")
    export.add_argument("--results-dir", type=Path, help="Output parent directory (defaults to WORK/export)")
    pair = commands.add_parser("verify-pair")
    pair.add_argument("--results-dir", type=Path, required=True, help="Parent directory containing both replicates")
    args = parser.parse_args()
    try:
        spec, spec_sha256 = read_spec(args.spec)
        if args.command == "verify-pair":
            verify_pair(args.results_dir, spec, spec_sha256)
            return
        if not (args.robodojo and args.work and args.replicate):
            parser.error("--robodojo, --work and --replicate are required")
        pilot = Pilot(args.robodojo.resolve(), args.work.resolve(), args.replicate, spec, spec_sha256)
        if args.command == "stage":
            pilot.stage(args.deploy, args.stack, args.release, args.policy_env, args.sim_env)
        elif args.command == "run":
            tasks = args.task or list(quotas(spec))
            if unknown := set(tasks) - quotas(spec).keys():
                parser.error(f"Unknown runnable tasks: {sorted(unknown)}")
            pilot.run(tasks, args.policy_env, args.sim_env, args.gpu, args.profile, args.dry_run)
        elif args.command == "status":
            pilot.status()
        else:
            pilot.export(args.results_dir)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped; keep the native results, resume manifest and private work directory.\n")


if __name__ == "__main__":
    main()
