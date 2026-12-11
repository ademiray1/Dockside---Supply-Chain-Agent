import pytest

from dockside.planner import MODELS, ClusterSpec, plan_serving, recommend, rl_split

ONE_NODE = ClusterSpec(1, 8)
TWO_NODES = ClusterSpec(2, 8)


def test_kv_bytes_per_token_llama8b():
    # 2 * 32 layers * 8 kv heads * 128 head_dim * 2 bytes = 128 KiB
    assert MODELS["llama-3.1-8b"].kv_bytes_per_token == 131072


def test_70b_does_not_fit_on_one_h100():
    p = plan_serving("llama-3.1-70b", "h100-80g", ONE_NODE, tp=1)
    assert not p.fits
    assert any("OOM" in w for w in p.warnings)


def test_70b_fits_with_tp4_and_tp_shrinks_weights():
    p4 = plan_serving("llama-3.1-70b", "h100-80g", ONE_NODE, tp=4, max_model_len=8192)
    p8 = plan_serving("llama-3.1-70b", "h100-80g", ONE_NODE, tp=8, max_model_len=8192)
    assert p4.fits and p8.fits
    assert p8.weights_gib_per_gpu == pytest.approx(p4.weights_gib_per_gpu / 2, rel=0.01)
    assert p8.kv_tokens_per_replica > p4.kv_tokens_per_replica


def test_tp_across_nodes_is_flagged_and_costs_more():
    inside = plan_serving("llama-3.1-405b", "h100-80g", TWO_NODES, tp=8, pp=2)
    across = plan_serving("llama-3.1-405b", "h100-80g", TWO_NODES, tp=16, pp=1)
    assert across.tp_spans_nodes and not inside.tp_spans_nodes
    assert across.est_tp_allreduce_ms_per_token > inside.est_tp_allreduce_ms_per_token
    assert any("scale-out fabric" in w for w in across.warnings)


def test_recommend_prefers_fitting_layouts_inside_a_node():
    best = recommend("llama-3.1-70b", "h100-80g", TWO_NODES, max_model_len=8192)[0]
    assert best.fits and not best.tp_spans_nodes
    assert best.tp * best.pp <= 8


def test_unpublished_bandwidth_is_not_invented():
    p = plan_serving("llama-3.1-70b", "crescent-island-160g", ONE_NODE, tp=1, max_model_len=8192)
    assert p.est_decode_ms_per_token is None
    assert any("not published" in w for w in p.warnings)


def test_vllm_args_include_ray_when_multinode():
    p = plan_serving("llama-3.1-405b", "h100-80g", TWO_NODES, tp=8, pp=2)
    args = p.vllm_args("m")
    assert args[args.index("--tensor-parallel-size") + 1] == "8"
    assert args[args.index("--pipeline-parallel-size") + 1] == "2"
    assert "ray" in args


def test_rl_split_matches_24_train_8_gen():
    s = rl_split("llama-3.1-8b", "b200-180g", ClusterSpec(4, 8), gen_nodes=1, gen_tp=2)
    assert (s.train_gpus, s.gen_gpus) == (24, 8)
    assert s.gen_plan.replicas == 4


def test_recommend_prefers_tp_over_pp_at_equal_size():
    plans = recommend("llama-3.1-70b", "h100-80g", TWO_NODES, max_model_len=32768)
    best = plans[0]
    same_size = [p for p in plans if p.tp * p.pp == best.tp * best.pp]
    assert best.pp == min(p.pp for p in same_size)
    assert best.est_decode_ms_per_token == min(p.est_decode_ms_per_token for p in same_size)
