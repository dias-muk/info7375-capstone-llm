"""Budget stores: where the per-user token counters live.

  RedisBudgetStore     ElastiCache Redis, shared by every gateway task (W6:
                       a per-task counter is wrong once gateway_count > 1; W11:
                       the PaymentService kept charges in task memory and lost them)
  LocalBudgetStore     a dict in this task; used only when Redis is unreachable
  FallbackBudgetStore  tries Redis with a short timeout; on failure it uses the
                       local store and stays away from Redis for a cool-down,
                       the simplest circuit breaker (W4 theory, Nygard)

Failure choice (W6 graceful degradation vs the midterm's fail closed): the
budget fails OPEN to a per-task limit, because admission control still guards
the decode slots. A Redis outage costs fairness, not availability.
"""
import asyncio
import time
from typing import Callable, Optional, Tuple


class LocalBudgetStore:
    name = "local"

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._data = {}

    def _get(self, key: str) -> int:
        value, expires = self._data.get(key, (0, 0.0))
        if expires and expires <= self._clock():
            self._data.pop(key, None)
            return 0
        return value

    async def reserve(self, key: str, amount: int, limit: int, ttl_s: int) -> Tuple[bool, int]:
        current = self._get(key)
        if current + amount > limit:
            return False, current
        self._data[key] = (current + amount, self._clock() + ttl_s)
        return True, current + amount

    async def adjust(self, key: str, delta: int, ttl_s: int) -> None:
        current = self._get(key)
        self._data[key] = (max(0, current + delta), self._clock() + ttl_s)

    async def peek(self, key: str) -> int:
        return self._get(key)


class RedisBudgetStore:
    """INCRBY and EXPIRE in one MULTI/EXEC, so a key never lives without a TTL
    (the W6L2 rate limiter ran them as two commands). Over the limit, the
    increment is taken back with DECRBY and the request is refused, the
    W6L2 combined_decrement 'restore on reject' move."""

    name = "redis"

    def __init__(self, client):
        self.client = client

    async def reserve(self, key: str, amount: int, limit: int, ttl_s: int) -> Tuple[bool, int]:
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.incrby(key, amount)
            pipe.expire(key, ttl_s)
            used, _ = await pipe.execute()
        if used > limit:
            await self.client.decrby(key, amount)
            return False, used - amount
        return True, used

    async def adjust(self, key: str, delta: int, ttl_s: int) -> None:
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.incrby(key, delta)
            pipe.expire(key, ttl_s)
            await pipe.execute()

    async def peek(self, key: str) -> int:
        value = await self.client.get(key)
        return int(value) if value else 0


class FallbackBudgetStore:
    def __init__(
        self,
        primary,
        fallback: LocalBudgetStore,
        timeout_s: float = 0.5,
        cooldown_s: float = 5.0,
        fallback_divisor: int = 1,
        on_fallback: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.primary = primary
        self.fallback = fallback
        self.timeout_s = timeout_s
        self.cooldown_s = cooldown_s
        self.divisor = max(1, fallback_divisor)
        self.on_fallback = on_fallback or (lambda reason: None)
        self.clock = clock
        self._open_until = 0.0

    @property
    def degraded(self) -> bool:
        return self.primary is None or self.clock() < self._open_until

    def _trip(self, reason: str) -> None:
        self._open_until = self.clock() + self.cooldown_s
        self.on_fallback(reason)

    async def reserve(self, key: str, amount: int, limit: int, ttl_s: int):
        if not self.degraded:
            try:
                ok, used = await asyncio.wait_for(
                    self.primary.reserve(key, amount, limit, ttl_s), self.timeout_s)
                return ok, used, self.primary.name
            except Exception as exc:  # noqa: BLE001 - any Redis failure degrades
                self._trip(type(exc).__name__)
        else:
            self.on_fallback("circuit open" if self.primary is not None else "no redis configured")
        # Each gateway task gets its share of the user's limit.
        ok, used = await self.fallback.reserve(key, amount, max(1, limit // self.divisor), ttl_s)
        return ok, used, self.fallback.name

    async def peek(self, key: str) -> int:
        if not self.degraded:
            try:
                return await asyncio.wait_for(self.primary.peek(key), self.timeout_s)
            except Exception as exc:  # noqa: BLE001
                self._trip(type(exc).__name__)
        return await self.fallback.peek(key)

    async def adjust(self, key: str, delta: int, ttl_s: int, backend: str) -> None:
        store = self.primary if backend == getattr(self.primary, "name", None) else self.fallback
        try:
            await asyncio.wait_for(store.adjust(key, delta, ttl_s), self.timeout_s)
        except Exception as exc:  # noqa: BLE001 - a lost refund only over-charges
            self._trip(type(exc).__name__)


# ----------------------------------------------------------------------------
# Small key-value store with TTL, for Idempotency-Key records and usage counters.
# Same shape as the budget store: Redis shared by all gateway tasks, a per-task
# dict while Redis is unreachable (W7: idempotency records must be shared across
# servers and survive restarts, which only the Redis path gives).
# ----------------------------------------------------------------------------
class LocalKV:
    name = "local"

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._data = {}

    def _live(self, key):
        item = self._data.get(key)
        if item and item[1] <= self._clock():
            self._data.pop(key, None)
            return None
        return item

    async def get(self, key: str) -> Optional[str]:
        item = self._live(key)
        return item[0] if item else None

    async def set_nx(self, key: str, value: str, ttl_s: int) -> bool:
        if self._live(key):
            return False
        self._data[key] = (value, self._clock() + ttl_s)
        return True

    async def set(self, key: str, value: str, ttl_s: int) -> None:
        self._data[key] = (value, self._clock() + ttl_s)

    async def delete(self, key: str) -> None:
        self._data.pop(key, None)

    async def incr(self, key: str, delta: int, ttl_s: int) -> int:
        item = self._live(key)
        value = int(item[0]) + delta if item else delta
        self._data[key] = (str(value), self._clock() + ttl_s)
        return value


class RedisKV:
    name = "redis"

    def __init__(self, client):
        self.client = client

    async def get(self, key: str) -> Optional[str]:
        value = await self.client.get(key)
        return value.decode() if isinstance(value, bytes) else value

    async def set_nx(self, key: str, value: str, ttl_s: int) -> bool:
        # SET NX EX in one atomic command: the W7 'atomic insert-if-absent'
        return bool(await self.client.set(key, value, nx=True, ex=ttl_s))

    async def set(self, key: str, value: str, ttl_s: int) -> None:
        await self.client.set(key, value, ex=ttl_s)

    async def delete(self, key: str) -> None:
        await self.client.delete(key)

    async def incr(self, key: str, delta: int, ttl_s: int) -> int:
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.incrby(key, delta)
            pipe.expire(key, ttl_s)
            value, _ = await pipe.execute()
        return int(value)


class FallbackKV:
    """Redis first; on a failure, the local dict and a short cool-down."""

    def __init__(self, primary, fallback: LocalKV, timeout_s: float = 0.5, cooldown_s: float = 5.0,
                 on_fallback: Optional[Callable[[str], None]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.primary = primary
        self.fallback = fallback
        self.timeout_s = timeout_s
        self.cooldown_s = cooldown_s
        self.on_fallback = on_fallback or (lambda reason: None)
        self.clock = clock
        self._open_until = 0.0

    async def _call(self, method: str, *args):
        if self.primary is not None and self.clock() >= self._open_until:
            try:
                return await asyncio.wait_for(getattr(self.primary, method)(*args), self.timeout_s)
            except Exception as exc:  # noqa: BLE001 - degrade, never fail the request
                self._open_until = self.clock() + self.cooldown_s
                self.on_fallback(type(exc).__name__)
        return await getattr(self.fallback, method)(*args)

    async def get(self, key):
        return await self._call("get", key)

    async def set_nx(self, key, value, ttl_s):
        return await self._call("set_nx", key, value, ttl_s)

    async def set(self, key, value, ttl_s):
        return await self._call("set", key, value, ttl_s)

    async def delete(self, key):
        return await self._call("delete", key)

    async def incr(self, key, delta, ttl_s):
        return await self._call("incr", key, delta, ttl_s)
