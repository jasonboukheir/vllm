# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def policy(computed=(500, 500), lengths=(1024, 1025)):
    rows = [
        SimpleNamespace(
            request_id=str(i),
            num_computed_tokens=n,
            num_prompt_tokens=length,
            num_output_tokens=0,
            is_prefill_chunk=True,
            has_encoder_inputs=False,
            num_output_placeholders=0,
            next_decode_eligible_step=0,
        )
        for i, (n, length) in enumerate(zip(computed, lengths, strict=True))
    ]
    return SimpleNamespace(
        running=rows,
        adaptive_long_prefill_threshold=True,
        policy=SchedulingPolicy.FCFS,
        current_step=4,
        _last_wide_prefill=None,
        _qwen4_cpu_replay=False,
        block_size=128,
        num_prefill_lookahead=7,
    )


@pytest.mark.parametrize(
    "reason",
    [
        "waiting",
        "decoder",
        "encoder",
        "pending",
        "deferred",
        "priority",
        "fixed",
        "no-budget",
        "no-cap",
        "only-one",
    ],
)
def test_original_admission_and_decode_rules(reason):
    state = policy()
    if reason == "decoder":
        state.running[1].is_prefill_chunk = False
    elif reason == "encoder":
        state.running[1].has_encoder_inputs = True
    elif reason == "pending":
        state.running[1].num_output_placeholders = 1
    elif reason == "deferred":
        state.running[1].next_decode_eligible_step = 5
    elif reason == "priority":
        state.policy = SchedulingPolicy.PRIORITY
    elif reason == "fixed":
        state.adaptive_long_prefill_threshold = False
    elif reason == "only-one":
        state.running.pop()
    assert (
        Scheduler._wide_prefill_plan(
            state,
            0 if reason == "no-cap" else 512,
            int(reason == "waiting"),
            0 if reason == "no-budget" else 2048,
            7,
        )
        is None
    )


def test_together_budget_includes_drafts_and_keeps_nonempty_tail():
    s = policy((1024, 1024, 1024, 1024), (1529, 1530, 1531, 1532))
    full = Scheduler._wide_prefill_plan(s, 512, 0, 2056, 7)
    assert full == {str(i): 505 + i for i in range(4)}
    s._last_wide_prefill = None
    limited = Scheduler._wide_prefill_plan(s, 512, 0, 2048, 7)
    assert sum(limited.values()) < sum(full.values())
    assert all(full[i] - n >= 7 and (1024 + n) % 128 == 0 for i, n in limited.items())
    assert sum(limited.values()) + 4 * 7 <= 2048


def test_no_progress_restores_scheduler_and_resumes():
    state = policy(computed=(512, 768), lengths=(8192, 9000))
    assert Scheduler._wide_prefill_plan(state, 512, 0, 2048, 7) == {"0": 2048}
    assert Scheduler._wide_prefill_plan(state, 512, 0, 2048, 7) is None
    state.running[0].num_computed_tokens += 2048
    assert Scheduler._wide_prefill_plan(state, 512, 0, 2048, 7) == {"1": 2048}


@pytest.mark.parametrize(
    "scenario",
    ["balanced", "early-cancel", "late-cancel", "late-arrival", "unequal", "pressure"],
)
def test_live_requests_finish_and_release_slots(tmp_path, scenario):
    OPTConfig(max_position_embeddings=16384).save_pretrained(tmp_path)
    sched = create_scheduler(
        model=str(tmp_path),
        scheduler_cls=Scheduler,
        skip_tokenizer_init=True,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        max_model_len=16384,
        long_prefill_token_threshold=512,
        long_prefill_token_threshold_adaptive=True,
        block_size=128,
        num_blocks=68 if scenario == "pressure" else 512,
    )
    lengths = (
        (5000, 5010, 5080, 5100) if scenario != "unequal" else (27, 900, 6100, 12901)
    )
    reqs = {}
    for i, length in enumerate(lengths):
        (req,) = create_requests(
            1,
            num_tokens=length,
            req_ids=[str(i)],
            max_tokens=3,
            ignore_eos=True,
            block_size=128,
        )
        reqs[str(i)] = req
        if scenario != "late-arrival" or i < 3:
            sched.add_request(req)
    cancel_step = {"early-cancel": 1, "late-cancel": 7}.get(scenario)
    completions = {}
    preemptions = set()
    for step in range(80):
        if not sched.requests:
            break
        if step == cancel_step:
            sched.finish_requests("2", RequestStatus.FINISHED_ABORTED)
            assert "2" not in sched.requests
        if scenario == "late-arrival" and step == 4:
            sched.add_request(reqs["3"])
        out = sched.schedule()
        cells = out.num_scheduled_tokens
        assert sum(cells.values()) <= 2048
        assert cells or (scenario == "pressure" and out.preempted_req_ids)
        preemptions.update(out.preempted_req_ids or ())
        if scenario != "pressure":
            assert not out.preempted_req_ids
        if scenario == "balanced" and step == 0:
            assert cells == dict.fromkeys(reqs, 512)
        if cancel_step is not None and step >= cancel_step:
            assert "2" not in cells
        if scenario == "late-arrival" and step == 4:
            assert 0 < cells["3"] <= 512
        values = []
        for i in cells:
            req = reqs[i]
            complete = req.num_computed_tokens >= req.num_prompt_tokens
            if complete:
                completions.setdefault(i, step)
            values.append([1] if complete else [])
        sched.update_from_output(
            out, ModelRunnerOutput(req_ids=list(cells), sampled_token_ids=values)
        )
    assert not sched.requests
    live = {i for i in reqs if i != "2" or cancel_step is None}
    assert completions.keys() == live and all(
        reqs[i].num_output_tokens == 3 for i in live
    )
    if scenario == "balanced":
        assert len(set(completions.values())) == 1
    if scenario == "pressure":
        assert preemptions and any(req.num_preemptions > 0 for req in reqs.values())
    if scenario == "unequal":
        assert completions["0"] < completions["3"]


@pytest.mark.parametrize(
    "qwen_replay,capacity,keep_owner",
    [
        (False, 16000, False),
        (True, None, False),
        (True, 16128, False),
        (True, 16127, True),
    ],
)
def test_prefix_leader_keeps_budget_only_with_matching_waiters(
    qwen_replay, capacity, keep_owner
):
    owner, follower = policy(computed=(2048, 0), lengths=(8192, 8192)).running
    hashes = [str(i) for i in range(64)]
    owner.block_hashes = hashes
    owner.status = RequestStatus.RUNNING
    follower.block_hashes = hashes.copy()
    follower.status = RequestStatus.WAITING
    follower.get_max_cache_hit_length = lambda: 8191
    s = policy()
    s._qwen4_cpu_replay = qwen_replay
    s.cache_config = SimpleNamespace(kv_cache_size_tokens=capacity)
    s.running = [owner]
    s.waiting = [follower]
    s.async_kv_waiting = s.kv_holding_waiting = []
    s.hash_block_size = 128
    s.num_hash_lookahead_tokens = 1
    s.max_num_scheduled_tokens = 2048
    s.kv_cache_manager = SimpleNamespace(prefix_cache_lookup_enabled=lambda req: True)
    s._waiting_for_shared_prefix = lambda req, owners: (
        Scheduler._waiting_for_shared_prefix(s, req, owners)
    )
    assert Scheduler._wide_prefill_plan(s, 512, 1, 2048, 7) == {"0": 2048}
    owner.num_computed_tokens = 8064
    assert Scheduler._wide_prefill_plan(s, 512, 1, 2048, 7) == (
        {"0": 2048} if keep_owner else None
    )
    owner.num_computed_tokens = 4096
    follower.block_hashes[62] = "disjoint"
    assert Scheduler._wide_prefill_plan(s, 512, 1, 2048, 7) is None
