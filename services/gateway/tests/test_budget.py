"""Token budget and budget stores, as plain Python with a fake clock."""
import asyncio

import pytest

from policies import Identity, TokenBudget
from stores import FallbackBudgetStore, LocalBudgetStore


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class BrokenRedis:
    name = "redis"
    calls = 0

    async def reserve(self, *a):
        BrokenRedis.calls += 1
        raise ConnectionError("redis down")

    async def adjust(self, *a):
        raise ConnectionError("redis down")


def run(coro):
    return asyncio.run(coro)


ALICE = Identity("alice", "key", 1000)


def make_budget(clock, primary=None, divisor=1, events=None):
    store = FallbackBudgetStore(primary, LocalBudgetStore(clock), fallback_divisor=divisor,
                                on_fallback=(events.append if events is not None else None),
                                clock=clock)
    return TokenBudget(store, window_s=60, clock=clock)


def test_reserve_until_the_window_is_used_up():
    clock = Clock(1000.0)          # window [960, 1020)
    b = make_budget(clock)
    assert run(b.reserve(ALICE, 600)).allowed
    second = run(b.reserve(ALICE, 600))
    assert not second.allowed
    assert second.used == 600 and second.limit == 1000
    assert second.retry_after_s == 20   # until the window ends at 1020


def test_refund_returns_unused_tokens():
    clock = Clock(1000.0)
    b = make_budget(clock)
    first = run(b.reserve(ALICE, 600))
    run(b.settle(first.reservation, 150))      # the answer used only 150
    assert run(b.reserve(ALICE, 600)).allowed  # 150 + 600 <= 1000


def test_settle_is_idempotent_and_can_charge_more():
    clock = Clock(1000.0)
    b = make_budget(clock)
    r = run(b.reserve(ALICE, 300)).reservation
    run(b.settle(r, 900))       # the prompt was digit-heavy: real cost 900
    run(b.settle(r, 0))         # second call ignored
    assert not run(b.reserve(ALICE, 200)).allowed   # 900 + 200 > 1000


def test_new_window_starts_fresh():
    clock = Clock(1000.0)
    b = make_budget(clock)
    assert run(b.reserve(ALICE, 1000)).allowed
    assert not run(b.reserve(ALICE, 1)).allowed
    clock.t = 1021.0
    assert run(b.reserve(ALICE, 1000)).allowed


def test_users_do_not_share_a_budget():
    clock = Clock(1000.0)
    b = make_budget(clock)
    assert run(b.reserve(ALICE, 1000)).allowed
    assert run(b.reserve(Identity("bob", "key", 1000), 1000)).allowed


def test_redis_failure_falls_back_to_a_per_task_share():
    clock = Clock(1000.0)
    events = []
    BrokenRedis.calls = 0
    b = make_budget(clock, primary=BrokenRedis(), divisor=2, events=events)
    first = run(b.reserve(ALICE, 400))
    assert first.allowed and first.reservation.backend == "local"
    assert not run(b.reserve(ALICE, 200)).allowed        # local share: 1000 / 2 gateway tasks
    assert events and BrokenRedis.calls == 1             # second call skipped Redis: circuit open
    clock.t += 6                                          # after the cool-down Redis is tried again
    run(b.reserve(Identity("carol", "key", 1000), 10))
    assert BrokenRedis.calls == 2


def test_estimate_counts_prompt_and_answer():
    assert TokenBudget.estimate(prompt_chars=400, max_tokens=200) == 100 + 64 + 200


def test_retry_after_never_zero():
    clock = Clock(1019.9)
    b = make_budget(clock)
    assert b.retry_after_s() == 1


@pytest.mark.parametrize("amount", [1, 999, 1000])
def test_exact_limit_is_allowed(amount):
    b = make_budget(Clock())
    assert run(b.reserve(ALICE, amount)).allowed
