"""Render a multinode vLLM deployment for a plan: one LeaderWorkerSet group per replica,
one pod per node, Ray across pods, TP inside the node and PP across nodes."""

from __future__ import annotations

import yaml

from .planner import GPUS, MODELS, ServingPlan

VLLM_IMAGE = (
    "vllm/vllm-openai:v0.11.0@sha256:014a95f21c9edf6abe0aea6b07353f96baa4ec291c427bb1176dc7c93a85845c"
)


def render_lws(plan: ServingPlan, gpus_per_node: int, image: str = VLLM_IMAGE,
               namespace: str = "dockside") -> str:
    gpu = GPUS[plan.gpu]
    res = gpu.resource_name
    per_replica = plan.tp * plan.pp
    pods = max(1, per_replica // gpus_per_node)
    gpus_per_pod = min(per_replica, gpus_per_node)
    args = " ".join(plan.vllm_args(MODELS[plan.model].name)[2:])
    leader_cmd = ("ray start --head --port=6379 && " if pods > 1 else "") + (
        f"vllm serve {args} --port 8000"
    )
    worker_cmd = "ray start --address=$(LWS_LEADER_ADDRESS):6379 --block"

    def container(cmd: str, leader: bool) -> dict:
        c = {
            "name": "vllm-leader" if leader else "vllm-worker",
            "image": image,
            "command": ["/bin/sh", "-c", cmd],
            "env": [
                {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf-token", "key": "token", "optional": True}}},
                {"name": "NCCL_DEBUG", "value": "WARN"},
                {"name": "NCCL_SOCKET_IFNAME", "value": "eth0"},  # set to the fabric NIC
                {"name": "TORCH_NCCL_ASYNC_ERROR_HANDLING", "value": "1"},
            ],
            "resources": {"limits": {res: gpus_per_pod}, "requests": {res: gpus_per_pod}},
            "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
        }
        if leader:
            c["ports"] = [{"containerPort": 8000, "name": "http"}]
            c["readinessProbe"] = {"httpGet": {"path": "/health", "port": 8000},
                                   "periodSeconds": 10, "failureThreshold": 60}
        return c

    def pod(cmd: str, leader: bool) -> dict:
        return {
            "metadata": {"labels": {"app": "vllm", "role": "leader" if leader else "worker"}},
            "spec": {
                "priorityClassName": "rack-inference-high",
                "nodeSelector": {"dockside.io/accelerator": plan.gpu},
                "tolerations": [{"key": res, "operator": "Exists", "effect": "NoSchedule"}],
                "containers": [container(cmd, leader)],
                "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}}],
            },
        }

    lws = {
        "apiVersion": "leaderworkerset.x-k8s.io/v1",
        "kind": "LeaderWorkerSet",
        "metadata": {"name": f"vllm-{plan.model}", "namespace": namespace,
                     "annotations": {"dockside.io/plan": f"tp={plan.tp},pp={plan.pp}"}},
        "spec": {
            "replicas": plan.replicas,
            "leaderWorkerTemplate": {
                "size": pods,
                "restartPolicy": "RecreateGroupOnPodRestart",  # a TP/PP group fails as one
                "leaderTemplate": pod(leader_cmd, True),
                "workerTemplate": pod(worker_cmd, False),
            },
        },
    }
    svc = {
        "apiVersion": "v1", "kind": "Service",
        "metadata": {"name": "vllm", "namespace": namespace},
        "spec": {"selector": {"app": "vllm", "role": "leader"},
                 "ports": [{"port": 8000, "targetPort": 8000, "name": "http"}]},
    }
    return yaml.safe_dump_all([lws, svc], sort_keys=False)
