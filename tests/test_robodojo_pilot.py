"""Pilot coverage, sealed trajectories, and evaluator-side audit without GPU."""
from dataclasses import replace
import gzip
import hashlib
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from adapter.robodojo import deploy
from tools import robodojo_pilot as pilot


COMMAND = {field: [0.0] for field in pilot.CONTROL_FIELDS}


@pytest.fixture
def protocol(tmp_path):
    path = tmp_path / "eval-repository/spec.json"
    spec = {
        "seed": 0, "model": "fixture-model", "reasoning_effort": "high",
        "robodojo_commit": "fixture-robodojo", "xpolicylab_commit": "fixture-xpolicylab",
        "generalization": ["push_T", "stack_bowls", *(f"varied_{index}" for index in range(10))],
        "other_tasks": [f"task_{index}" for index in range(22)],
    }
    pilot.write_once(path, pilot.encoded(spec))
    return pilot.read_spec(path)


def test_evaluator_records_accepted_agent_and_hold_steps(tmp_path, monkeypatch):
    target = tmp_path / "audit"
    monkeypatch.setenv("DISPROOF_RUA_ROBODOJO_AUDIT", str(target))
    session_id = uuid4().hex
    count = [0]
    env = SimpleNamespace(num_envs=1, step_lim=3, take_action_cnt=count, env_seeds=[8],
                          success_nums=1, fail_nums=1, is_episode_end=lambda: count[0] == 3,
                          get_obs=lambda: {"state": COMMAND}, take_action=lambda _: count.__setitem__(0, count[0] + 1))
    actions = iter((None, [COMMAND], []))

    def call(func_name, obs=None):
        if func_name == "get_action":
            return next(actions)
        if func_name == "update_obs":
            assert "layout_id" not in repr(obs)
        if func_name == "trial_end":
            assert obs == {}
            return {"session_id": session_id}

    deploy.eval_one_episode(env, SimpleNamespace(call=call))
    receipt = pilot.read_json(target / "0000002.json")
    assert (receipt["session_id"], receipt["layout_id"], receipt["step_limit"]) == (session_id, 8, 3)
    assert [(row["step"], row["origin"]) for row in receipt["actions"]] == [(1, "agent"), (2, "hold"), (3, "hold")]
    assert all(row["action"] == COMMAND for row in receipt["actions"])


def test_policy_quota_stops_local_native_process_without_receipt(tmp_path, monkeypatch):
    target = tmp_path / "audit"
    monkeypatch.setenv("DISPROOF_RUA_ROBODOJO_AUDIT", str(target))
    env = SimpleNamespace(num_envs=1, step_lim=3, take_action_cnt=[0],
                          is_episode_end=lambda: False, get_obs=lambda: {"state": {}})

    def call(func_name, obs=None):
        if func_name == "get_action":
            raise RuntimeError("insufficient_quota")

    with pytest.raises(SystemExit, match="insufficient_quota"):
        deploy.eval_one_episode(env, SimpleNamespace(call=call))
    assert not target.exists()


def native_results(limit, layout_offset=0):
    return {"eval_time": limit, "score": 0., "success_rate": 0.,
            "details": {str(i): {"layout_id": i + layout_offset, "success": False, "score": 0.}
                        for i in range(limit)}}


def write_run_records(job):
    state = {"profile": {"code_commit": "same", "spec_sha256": job.spec_sha256}, "replicate": job.replicate,
             "robodojo": str(job.robodojo), "run_id": job.replicate, "ckpt": "same"}
    pilot.write_once(job.work / "pilot.json", pilot.encoded(state))
    for task, limit in pilot.quotas(job.spec).items():
        native = native_results(limit)
        for ordinal, row in native["details"].items():
            session_id = uuid4().hex
            session = job.work / "sessions" / session_id
            pilot.write_once(session / "result.json", pilot.encoded({
                "case": {"id": session_id}, "elapsed_s": 0.5, "codex_status": "interrupted",
            }))
            pilot.write_once(session / "trace.jsonl", pilot.encoded({
                "source": "provider", "kind": "raw", "payload": "keep private",
            }) + pilot.encoded({
                "source": "runtime", "kind": "action",
                "payload": {"name": "move_to", "result": {"status": "success", "message": "keep private"}},
            }))
            receipt = {"session_id": session_id, "layout_id": row["layout_id"], "step_limit": 1,
                       "actions": [{"step": 1, "origin": "agent", "action": COMMAND}]}
            pilot.write_once(job.work / "audit" / task / f"{int(ordinal):07d}.json", pilot.encoded(receipt))
        pilot.write_once(job.native_result(task, state), pilot.encoded(native))


def test_exports_have_680_paired_results(tmp_path, monkeypatch, protocol):
    spec, spec_sha256 = protocol
    assert len(pilot.quotas(spec)) == 46
    assert sum(pilot.quotas(spec).values()) == 340
    monkeypatch.setattr(pilot, "verify_code", lambda _: None)
    first = pilot.Pilot(tmp_path / "RoboDojo", tmp_path / "work-01", pilot.REPLICATES[0], spec, spec_sha256)
    second = pilot.Pilot(first.robodojo, tmp_path / "work-02", pilot.REPLICATES[1], spec, spec_sha256)
    write_run_records(first)
    write_run_records(second)
    first.export()
    first.export()
    results = first.work / "export"
    second.export(results)
    left, right = (results / name for name in pilot.REPLICATES)
    pilot.verify_pair(results, spec, spec_sha256)
    data = gzip.decompress((left / "stack_bowls/layout-000/events.jsonl.gz").read_bytes())
    assert b"move_to" in data and b"keep private" not in data
    with pytest.raises(ValueError, match="does not match the exported evaluation"):
        pilot.verify_pair(results, spec, "0" * 64)
    (right / "profile.json").write_bytes(pilot.encoded({"code_commit": "different"}))
    with pytest.raises(ValueError, match="same profile"):
        pilot.verify_pair(results, spec, spec_sha256)


def test_export_rejects_mismatched_layout_or_count(tmp_path):
    native = native_results(1)
    receipt = tmp_path / "audit/push_T/0000000.json"
    pilot.write_once(receipt, pilot.encoded({"layout_id": 2}))
    with pytest.raises(ValueError, match="does not match official layout"):
        pilot.episode_records(tmp_path, "push_T", 0, native)
    native["eval_time"] = 2
    path = tmp_path / "_result.json"
    pilot.write_once(path, pilot.encoded(native))
    with pytest.raises(ValueError, match="invalid coverage"):
        pilot.native_count(path, 5)


def test_native_resume_reuses_same_target_and_run_id(tmp_path, monkeypatch, protocol):
    spec, spec_sha256 = protocol
    job = pilot.Pilot(tmp_path / "RoboDojo", tmp_path / "local", pilot.REPLICATES[0], spec, spec_sha256)
    state = {"profile": {"code_commit": "same", "spec_sha256": spec_sha256,
                         "service_weights": {}, "environment_packages_sha256": {}},
             "run_id": "pilot-1", "ckpt": "release", "replicate": job.replicate, "robodojo": str(job.robodojo)}
    pilot.write_once(job.work / "pilot.json", pilot.encoded(state))
    pilot.write_once(job.work / "settings.json", b"settings")
    pilot.write_once(job.policy_dir / "deploy.yml", b"deploy")
    pilot.write_once(job.work / "deployment.json", pilot.encoded({
        "deploy": pilot.file_hash(job.policy_dir / "deploy.yml"),
        "settings": pilot.file_hash(job.work / "settings.json"),
    }))
    monkeypatch.setattr(pilot, "verify_code", lambda _: None)
    monkeypatch.setattr(pilot.Pilot, "validate_sim_config", lambda _: None)
    monkeypatch.setattr(pilot, "service_profile", lambda _: {})
    monkeypatch.setattr(pilot, "environment_profile", lambda *args: {})
    monkeypatch.setattr(pilot, "git", lambda path, *args: spec[
        "xpolicylab_commit" if path.name == "XPolicyLab" else "robodojo_commit"])
    adapter = pilot.ROOT / "adapter/robodojo"
    for path in (adapter / "deploy.py", *(adapter / "xpolicylab").iterdir()):
        if path.is_file():
            pilot.write_once(job.policy_dir / path.name, path.read_bytes())
    native = job.native_result("push_T", state)
    pilot.write_once(native, pilot.encoded(native_results(2)))
    pilot.write_once(native.parent.parent / "_resume_pilot-1.json", b"{}")
    checked = []
    monkeypatch.setattr(pilot.Pilot, "checked_records",
                        lambda self, task, file: checked.append(pilot.read_json(file)["eval_time"]))
    calls = []

    class FakeEval:
        def __init__(self, cmd, **kwargs):
            calls.append((cmd, kwargs["env"]))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            native.write_bytes(pilot.encoded(native_results(5)))
            return 0

    monkeypatch.setattr(pilot.subprocess, "Popen", FakeEval)
    digest = hashlib.sha256(pilot.encoded(state["profile"])).hexdigest()
    with pytest.raises(ValueError, match="does not match the staged evaluation"):
        replace(job, spec_sha256="0" * 64).run(["push_T"], "policy", "sim", "0", digest)
    assert not calls
    job.run(["push_T"], "policy", "sim", "0", digest)
    job.run(["push_T"], "policy", "sim", "0", digest)
    (command, env), = calls
    assert command[command.index("--eval-num") + 1] == "5"
    assert command[command.index("--seed") + 1] == str(spec["seed"])
    assert env["ROBODOJO_RUN_ID"] == "pilot-1"
    assert env["EVAL_ENV_TYPE"] == "sim"
    assert checked == [2, 5, 5]


def test_stage_keeps_private_paths_and_virtualenv_launcher(tmp_path, monkeypatch, protocol):
    spec, spec_sha256 = protocol
    job = pilot.Pilot(tmp_path / "RoboDojo", tmp_path / "private", pilot.REPLICATES[0], spec, spec_sha256)
    monkeypatch.setattr(pilot, "verify_code", lambda _: None)
    monkeypatch.setattr(pilot.Pilot, "validate_sim_config", lambda _: None)
    monkeypatch.setattr(pilot, "layout_digest", lambda *args: "same-layouts")
    monkeypatch.setattr(pilot, "service_profile", lambda _: {"weights": ["same"]})
    monkeypatch.setattr(pilot, "environment_profile", lambda *args: {"policy": "same", "sim": "same"})

    def revisions(root, *args):
        return {"XPolicyLab": spec["xpolicylab_commit"], "RoboDojo": spec["robodojo_commit"]}.get(root.name, "v2")

    monkeypatch.setattr(pilot, "git", revisions)
    config = {}
    for key, relative in pilot.PUBLIC_ASSETS.items():
        path = job.robodojo / relative
        pilot.write_once(path, b"public")
        config[key] = str(path)
    for key in pilot.SERVICES:
        config[key] = "http://localhost:1"
    settings, codex, geometry = (tmp_path / name for name in ("settings.json", "codex", "geometry.json"))
    pilot.write_once(codex, b"codex")
    pilot.write_once(geometry, b"geometry")
    interpreter = tmp_path / "venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(codex)
    config.update(disproof_rua_settings=str(settings), curobo_python=str(interpreter), grasp_geometry_path=str(geometry))
    pilot.write_once(settings, pilot.encoded({
        "codex_path": str(codex), "codex_auth_file": "/example/do-not-publish.json",
        "model": spec["model"], "reasoning_effort": "high", "max_output_tokens": None, "agent_user": "isolated",
    }))
    deploy_path = tmp_path / "deploy.yml"
    pilot.write_once(deploy_path, pilot.encoded(config))
    stack = tmp_path / "stack.json"
    pilot.write_once(stack, pilot.encoded({
        key: "pinned" for key in ("codex", "curobo", "sam2", "da3", "graspgenx", "sim_assets")
    }))
    job.stage(deploy_path, stack, "v2", "policy", "sim")
    job.stage(deploy_path, stack, "v2", "policy", "sim")
    staged = pilot.yaml.safe_load((job.policy_dir / "deploy.yml").read_text())
    assert staged["curobo_python"] == str(interpreter)
    assert job.state["profile"]["spec_sha256"] == spec_sha256
    assert "/example/do-not-publish.json" not in json.dumps(job.state["profile"])
    assert str(job.robodojo) in pilot.read_json(job.work / "settings.json")["private_paths"]
