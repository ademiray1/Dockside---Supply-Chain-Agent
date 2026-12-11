import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from dockside import diagnose, pins
from dockside.k8s import render_lws
from dockside.planner import ClusterSpec, plan_serving
from dockside.runs import compare_runs, config_hash, sim_env

ROOT = Path(__file__).resolve().parents[1]

NCCL_LOG = (
    "2026-12-08 ERROR [Rank 7] Watchdog caught collective operation timeout: "
    "WorkNCCL(SeqNum=4101, OpType=ALLREDUCE, NumelIn=8192, NumelOut=8192, "
    "Timeout(ms)=600000) ran for 600012 milliseconds before timing out.\n"
)


def test_diagnose_nccl_timeout_names_rank_and_op():
    fs = diagnose.diagnose(NCCL_LOG)
    assert fs[0].kind == "nccl_collective_timeout"
    assert "ranks [7]" in fs[0].evidence and "ALLREDUCE" in fs[0].evidence


def test_diagnose_oom_and_kv_pressure():
    fs = diagnose.diagnose(
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        'vllm:gpu_cache_usage_perc{m="x"} 0.99\nvllm:num_preemptions_total{m="x"} 12\n',
    )
    assert {f.kind for f in fs} == {"cuda_oom", "kv_cache_pressure"}


def test_diagnose_clean_logs_has_no_findings():
    assert diagnose.diagnose("INFO all good", "vllm:gpu_cache_usage_perc 0.2\n") == []


def test_repo_images_are_all_pinned():
    assert pins.unpinned(ROOT) == []


def test_lint_catches_tag_only_image(tmp_path):
    (tmp_path / "deploy").mkdir()
    (tmp_path / "deploy" / "x.yaml").write_text("containers:\n  - image: vllm/vllm-openai:latest\n")
    bad = pins.unpinned(tmp_path)
    assert [ref for _, _, ref in bad] == ["vllm/vllm-openai:latest"]


def test_render_lws_for_two_node_plan():
    p = plan_serving("llama-3.1-70b", "h100-80g", ClusterSpec(2, 8), tp=8, pp=2)
    lws, svc = yaml.safe_load_all(render_lws(p, 8))
    tmpl = lws["spec"]["leaderWorkerTemplate"]
    assert tmpl["size"] == 2 and lws["spec"]["replicas"] == 1
    leader = tmpl["leaderTemplate"]["spec"]["containers"][0]
    assert leader["resources"]["limits"]["nvidia.com/gpu"] == 8
    assert "--pipeline-parallel-size 2" in leader["command"][-1]
    assert "@sha256:" in leader["image"]
    assert svc["kind"] == "Service"


def test_committed_lws_matches_generator():
    p = plan_serving("llama-3.1-70b", "h100-80g", ClusterSpec(2, 8), tp=8, pp=2,
                     max_model_len=32768, max_num_seqs=128)
    committed = (ROOT / "deploy/k8s/overlays/gpu-vllm/lws.yaml").read_text(encoding="utf-8")
    assert committed.strip() == render_lws(p, 8).strip(), "regenerate with `dockside plan ... --emit k8s`"


@pytest.mark.skipif(not shutil.which("kubectl"), reason="kubectl not installed")
@pytest.mark.parametrize("overlay", ["cpu-sim", "gpu-vllm"])
def test_kustomize_overlays_render(overlay):
    out = subprocess.run(["kubectl", "kustomize", str(ROOT / "deploy/k8s/overlays" / overlay)],
                         capture_output=True, text=True, check=True).stdout
    kinds = {d["kind"] for d in yaml.safe_load_all(out) if d}
    assert {"Namespace", "PriorityClass", "Job"} <= kinds


def test_sim_env_injects_fault_on_one_replica_only():
    plan = plan_serving("llama-3.1-8b", "h100-80g", ClusterSpec(1, 2), tp=1).to_dict()
    env = sim_env({"model": "llama-3.1-8b", "sim": {"fault": "kv_oom", "fault_replica": 1}}, plan)
    assert "FAULT_0=none" in env and "FAULT_1=kv_oom" in env


def test_config_hash_is_order_independent():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_compare_runs_reports_deltas():
    row = {"concurrency": 1, "ttft_p50_ms": 10.0, "e2e_p50_ms": 100.0, "output_tok_per_s": 50.0}
    a = {"bench": [row], "conformance": [{"name": "chat", "passed": True}]}
    b = {"bench": [{**row, "ttft_p50_ms": 12.0}], "conformance": [{"name": "chat", "passed": False}]}
    c = compare_runs(a, b)
    assert c["bench"][0]["delta_pct"] == 20.0 and c["conformance_changed"] == ["chat"]
