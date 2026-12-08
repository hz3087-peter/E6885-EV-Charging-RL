"""Deterministic allocation over the connected-session view."""
from dataclasses import dataclass
from bisect import bisect_right


@dataclass(frozen=True)
class Request:
    key: str
    port: int
    arrival: float
    deadline: float
    remaining: float

    def laxity(self, now, limit):
        return (self.deadline - now) / 3600 - self.remaining / limit


@dataclass(frozen=True)
class DispatchView:
    now: float
    next_tick: float
    price: float
    limit: float
    requests: tuple


@dataclass(frozen=True)
class Rule:
    name: str
    budget: float
    theta: float = 0.0


class PriceSchedule:
    """Deterministic public tariff. Prefix integrals support cheaper-time queries."""

    def __init__(self, start, end, slot, tariff):
        self.start, self.end, self.slot = start, end, slot
        self.rates = [tariff(start + step * slot) for step in range(int((end-start) // slot) + 1)]
        self.transitions = [start + i * slot for i in range(1, len(self.rates)) if self.rates[i] != self.rates[i-1]]
        self.cheaper_hours = {}
        for rate in set(self.rates):
            totals = [0]
            for value in self.rates:
                totals.append(totals[-1] + int(value < rate))
            self.cheaper_hours[rate] = totals

    def rate(self, time):
        return self.rates[min(len(self.rates) - 1, int((time - self.start) // self.slot))]

    def next_change(self, time):
        index = bisect_right(self.transitions, time)
        return self.transitions[index] if index < len(self.transitions) else self.end

    def cheaper(self, start, end, reference):
        if end <= start:
            return 0.0
        totals = self.cheaper_hours[reference]

        def before(time):
            idx, rem = divmod(time - self.start, self.slot)
            idx = int(idx)
            return totals[idx] * self.slot + rem * (self.rates[idx] < reference)

        return (before(end) - before(start)) / 3600


def allocate(rule, view, schedule):
    """Return (request, kW) pairs. Ties always end in FIFO, port, key."""
    if rule.name == 'idle' or not view.requests:
        return []
    queue = view.requests
    if rule.name == 'cost_aware':
        queue = [r for r in queue if r.laxity(view.now, view.limit) <= rule.theta or
                 r.remaining > view.limit * schedule.cheaper(view.next_tick, r.deadline, view.price) + 1e-8]
    if not queue:
        return []
    if rule.name == 'equal_share':
        share = min(view.limit, rule.budget / len(queue))
        return [(r, share) for r in queue]

    def rank(req):
        tie = (req.arrival, req.port, req.key)
        if rule.name == 'edf':
            return (req.deadline,) + tie
        if rule.name in ('llf', 'cost_aware'):
            return (req.laxity(view.now, view.limit),) + tie
        if rule.name == 'immediate':
            return tie
        raise ValueError(f'Unknown dispatch rule {rule.name}')

    assigned = []
    budget = rule.budget
    for req in sorted(queue, key=rank):
        power = min(view.limit, budget)
        if power <= 0:
            break
        assigned.append((req, power))
        budget -= power
    return assigned
