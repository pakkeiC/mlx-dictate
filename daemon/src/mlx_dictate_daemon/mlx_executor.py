"""Single-threaded executor serializing all MLX Metal GPU work.

MLX Metal command buffers are not safe to drive concurrently from multiple threads.
All model loads, ASR inferences, and LLM cleanups run through this single shared worker.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


class MLXExecutor:
    """Serializes all MLX calls onto one dedicated worker thread."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-gpu")
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def run(self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Execute *fn(*args, **kwargs)* on the single MLX GPU thread."""
        loop = asyncio.get_running_loop()
        call = partial(fn, *args, **kwargs) if (args or kwargs) else fn
        async with self._get_lock():
            return await loop.run_in_executor(self._pool, call)

    def shutdown(self) -> None:
        """Tear down the underlying single-thread pool."""
        self._pool.shutdown(wait=False)
