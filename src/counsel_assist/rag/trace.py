from __future__ import annotations

from collections import OrderedDict

from counsel_assist.models import RetrievalTrace


class TraceRegistry:
    def __init__(self, capacity: int = 2000) -> None:
        self.capacity = capacity
        self._items: OrderedDict[str, RetrievalTrace] = OrderedDict()

    def put(self, trace: RetrievalTrace) -> None:
        self._items[trace.id] = trace
        self._items.move_to_end(trace.id)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def get(self, trace_id: str) -> RetrievalTrace | None:
        return self._items.get(trace_id)
