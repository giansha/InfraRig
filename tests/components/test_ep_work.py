"""Route and physical cost checks independent of the cluster recipe."""

from fractions import Fraction

import pytest


def test_topk_selects_distinct_experts_before_aggregating_to_ranks():
    from infrarig.components.comm.routing import route

    # Two experts on rank 1. Token 0 selects both, including a tie. Token 1
    # selects experts 0 and 2. Each token comes from a different rank.
    plan = route(("b", (1, 1), 8, ((0, 9, 9), (7, 1, 4))), (0, 1, 1), 2)
    assert plan.counts == ((0, 1, 1), (1, 0, 1))
    assert plan.traffic == ((0, 2), (1, 1))
    assert plan.expert_load == (1, 1, 2)
    assert plan.assignments == 4


def test_topk_tie_order_by_expert_id_and_no_rank_receives_impossible_assignments():
    from infrarig.components.comm.routing import route

    plan = route(("job", (1, 0), 8, ((9, 9, 9),)), (0, 1, 1), 2)
    assert plan.expert_load == (1, 1, 0)
    balanced = route(("job", (64, 64, 64, 64), 4096), (0, 1, 2, 3), 2)
    assert balanced.expert_load == (128, 128, 128, 128)
    hot = route(("job", (64, 64, 64, 64), 4096), (0, 1, 2, 3), 2, hot=(2,))
    assert hot.expert_load[2] == max(hot.expert_load) == 256
    assert sum(hot.expert_load) == 512


@pytest.mark.parametrize(
    "batch,placement,k",
    [
        (("x", (1, 0), 8), (1,), 2),
        (("x", (0, 0), 8), (0, 1), 1),
        (("x", (0, 1), 8, ((1,),)), (0, 1), 1),
        (("x", (1, 1), 8, ((1, 4),)), (0, 1), 1),
        (("x", (1, 1), 8, ((1, 4), (4, float("nan")))), (0, 1), 1),
        (("x", (0, 1), 8), (0, 2), 1),
        (("x", (1, True), 8), (0, 1), 1),
        (("x", (1, 1), 8), (0, 1), 0),
    ],
)
def test_reject_invalid_assignment_inputs(batch, placement, k):
    from infrarig.components.comm.routing import route

    with pytest.raises(ValueError):
        route(batch, placement, k)


def test_roofline_work_accounts_for_active_weights_once_and_no_idle_traffic():
    from infrarig.components.operators import expert_work, roofline
    from infrarig.components.comm.routing import route

    plan = route(("b", (2, 0), 4, ((7, 8, 0), (7, 8, 0))), (0, 0, 1), 2)
    work = expert_work(plan, 0, flops_per_token=5, weight_bytes=10)
    assert work == (20, 52)  # two expert weights and 4 x (read + write) x 4 bytes
    assert expert_work(plan, 1, flops_per_token=5, weight_bytes=10) == (0, 0)
    flow = roofline("sm", "mem", *work)
    assert flow.remaining == 20
    assert dict(flow.demands) == {"sm": 1, "mem": Fraction(52, 20)}
