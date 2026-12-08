"""Continuous, event-driven replay with 15-minute decision ticks."""
from collections import defaultdict
from datetime import datetime
from math import cos, fsum, pi, sin
from zoneinfo import ZoneInfo

import numpy as np
from .baselines import DispatchView, PriceSchedule, Request, Rule, allocate


def tariff(local, spec):
    period = 2
    if local.weekday() < 5:
        if 12 <= local.hour < 18:
            period = 0
        elif 8 <= local.hour < 12 or 18 <= local.hour < 23:
            period = 1
    return spec['summer_rates' if 6 <= local.month < 10 else 'winter_rates'][period]


class CompensatedTotal:
    """Kahan summation keeps episode totals within the frozen absolute tolerance."""

    def __init__(self):
        self.value = self.correction = 0.0

    def add(self, value):
        delta = value - self.correction
        updated = self.value + delta
        self.correction = (updated - self.value) - delta
        self.value = updated


class Environment:
    def __init__(self, trace, cfg, proto, penalty, urgency=False, shaped=False,
                 capacity=None, port_kw=None, flat=False, record_sessions=False):
        self.trace = trace
        self.cfg, self.proto = cfg, proto
        self.penalty = penalty
        self.urgency, self.shaped = urgency, shaped
        self.capacity = cfg['capacity_kw']['nominal'] if capacity is None else capacity
        self.port_kw = cfg['nominal_port_kw'] if port_kw is None else port_kw
        if self.capacity <= 0 or self.port_kw <= 0:
            raise ValueError('Power limits must be positive')
        self.slot = proto['decision_minutes'] * 60
        self.size = len(trace.ports)
        self.dimension = 7 + 4 * self.size + (self.size + 2 if urgency else 0)
        self.scale = proto['normalization']
        self.reward_scale = self.scale['price_usd_per_kwh'] * self.scale['energy_kwh_training_p95']
        self.energy_tol = proto['evaluation']['energy_roundoff_kwh']
        self.power_tol = proto['evaluation']['power_roundoff_kw']
        self.gamma = proto['dqn']['discount']
        self.n_ticks = int((trace.end - trace.start) // self.slot)
        if trace.end - trace.start != self.n_ticks * self.slot:
            raise ValueError('Partition not aligned to the UTC decision grid')
        zone = ZoneInfo(cfg['timezone'])
        self.local = [datetime.fromtimestamp(trace.start+i*self.slot, zone) for i in range(self.n_ticks+1)]
        self.price = PriceSchedule(trace.start, trace.end, self.slot,
                                   lambda t: cfg['tariff']['flat_control'] if flat else
                                   tariff(self.local[round((t-trace.start)/self.slot)], cfg['tariff']))
        self.clock = np.asarray([(sin(2*pi*(t.hour+t.minute/60)/24), cos(2*pi*(t.hour+t.minute/60)/24),
                                  t.weekday() < 5, self.price.rates[i] / self.scale['price_usd_per_kwh'],
                                  self.price.rates[min(i+1,self.n_ticks)] / self.scale['price_usd_per_kwh'],
                                  self.capacity / self.scale['pool_kw'])
                                 for i,t in enumerate(self.local)], dtype=np.float32)
        self.arrivals, self.departures = defaultdict(list), defaultdict(list)
        for row in trace.sessions:
            self.arrivals[row.arrival].append(row)
            self.departures[row.deadline].append(row)
        self.events = sorted(self.arrivals.keys() | self.departures.keys())
        self.rules = {action['id']: Rule(action['rule'], action['fraction'] * self.capacity)
                      for action in proto['actions']}
        self.record_sessions = record_sessions
        self.reset()

    def reset(self):
        self.tick, self.edge, self.now = 0, 0, self.trace.start
        self.active = {}
        self.energy_total = CompensatedTotal()
        self.cost_total = CompensatedTotal()
        self.deficit_total = CompensatedTotal()
        self.peak = self.last_mean = 0.0
        self.completed = self.departed = 0
        self.session_log = {}
        self._settle()
        return self.observation()

    def _settle(self):
        if self.edge == len(self.events) or self.events[self.edge] != self.now:
            return 0.0
        deficits = []
        for row in self.departures.get(self.now, ()):
            active, remaining, expense = self.active.pop(row.port)
            if active != row:
                raise RuntimeError('Physical port ownership mismatch')
            self.departed += 1
            deficits.append(remaining)
            tolerance = max(self.proto['evaluation']['completion_absolute_kwh'],
                            row.target * self.proto['evaluation']['completion_relative'])
            self.completed += remaining <= tolerance + self.energy_tol
            if self.record_sessions:
                self.session_log[row.key] = (row.target-remaining, remaining, expense)
        for row in self.arrivals.get(self.now, ()):
            if row.port in self.active:
                raise RuntimeError('Overlapping sessions at one port')
            self.active[row.port] = [row, row.target, 0.0]
        self.edge += 1
        return fsum(deficits)

    @property
    def delivered(self):
        return self.energy_total.value

    @property
    def cost(self):
        return self.cost_total.value

    @property
    def unmet(self):
        return self.deficit_total.value

    @property
    def terminal(self):
        return self.tick == self.n_ticks

    def _laxity(self, row, rem):
        return (row.deadline-self.now)/3600 - rem/self.port_kw

    def observation(self):
        out = np.zeros(self.dimension, dtype=np.float32)
        if self.terminal:
            return out
        out[:6] = self.clock[self.tick]
        out[6] = self.last_mean / self.scale['pool_kw']
        laxities = []
        for port, (row, rem, _) in self.active.items():
            start = 7 + 4*port
            out[start:start+4] = (1, rem/self.scale['energy_kwh_training_p95'],
                                  (row.deadline-self.now)/3600/self.scale['window_hours_training_p95'],
                                  self.port_kw/self.scale['port_kw'])
            if self.urgency:
                laxity = self._laxity(row, rem)
                laxities.append(laxity)
                out[7+4*self.size+port] = laxity/self.scale['window_hours_training_p95']
        if laxities:
            out[-2] = min(laxities)/self.scale['window_hours_training_p95']
            out[-1] = sum(x <= .25 for x in laxities)/len(laxities)
        return out

    def potential(self):
        if self.terminal or not self.active:
            return 0.0
        shape = self.proto['shaping']
        return -fsum(min(1, max(0, (shape['laxity_threshold_hours']-self._laxity(row, rem))
                                   /shape['urgency_ramp_hours'])) *
                     min(1, rem/self.scale['energy_kwh_training_p95'])
                     for row,rem,_ in self.active.values())/self.size

    def step(self, action):
        if action not in self.rules:
            raise ValueError('Invalid action ID')
        reward = self.step_rule(self.rules[action])
        return self.observation(), reward, self.terminal

    def step_rule(self, rule):
        if self.terminal or not 0 <= rule.budget <= self.capacity:
            raise ValueError('Invalid dispatch transition')
        finish = self.trace.start + (self.tick+1)*self.slot
        step_cost = step_unmet = step_delivered = 0.0
        phi = self.potential() if self.shaped else 0.0
        while self.now < finish:
            edge = self.events[self.edge] if self.edge < len(self.events) else finish
            stop = min(finish, edge, self.price.next_change(self.now))
            price = self.price.rate(self.now)
            requests = tuple(Request(row.key, row.port, row.arrival, row.deadline, rem)
                             for row,rem,_ in self.active.values() if rem > self.energy_tol)
            dispatch = allocate(rule, DispatchView(self.now, finish, price, self.port_kw, requests), self.price)
            power = fsum(kw for _,kw in dispatch)
            if power > self.capacity + self.power_tol:
                raise RuntimeError('Pool cap violation')
            for request, kw in dispatch:
                if not 0 < kw <= self.port_kw + self.power_tol:
                    raise RuntimeError('Port power violation')
                stop = min(stop, self.now + request.remaining/kw*3600)
            duration = (stop-self.now)/3600
            if duration <= 0:
                raise RuntimeError('Event clock failed to advance')
            for request, kw in dispatch:
                row, rem, expense = self.active[request.port]
                if self.now < row.arrival or stop > row.deadline:
                    raise RuntimeError('Charging outside connection window')
                energy = min(rem, kw*duration)
                charge = energy*price
                self.active[request.port][1:] = rem-energy, expense+charge
                step_delivered += energy
                step_cost += charge
            self.peak = max(self.peak, power)
            self.now = stop
            step_unmet += self._settle()
        self.tick += 1
        self.energy_total.add(step_delivered)
        self.cost_total.add(step_cost)
        self.deficit_total.add(step_unmet)
        self.last_mean = step_delivered/(self.slot/3600)
        if self.terminal and (self.active or self.departed != len(self.trace.sessions)):
            raise RuntimeError('Terminal settlement incomplete')
        reward = -(step_cost+self.penalty*step_unmet)/self.reward_scale
        return reward + self.gamma*self.potential()-phi if self.shaped else reward

    def metrics(self):
        if not self.terminal:
            raise ValueError('Complete chronological replay required')
        target = fsum(row.target for row in self.trace.sessions)
        count = self.departed
        if abs(fsum((target,-self.delivered,-self.unmet))) > self.energy_tol:
            raise RuntimeError('Episode energy conservation failed')
        out = {'sessions':count, 'target_kwh':target, 'delivered_kwh':self.delivered,
               'unmet_kwh':self.unmet, 'electricity_cost_usd':self.cost,
               'cost_per_delivered_kwh':self.cost/self.delivered if self.delivered else None,
               'target_fulfillment':self.delivered/target if target else None,
               'completion':self.completed/count if count else None,
               'mean_deficit_kwh':self.unmet/count if count else None,
               'peak_kw':self.peak, 'objective_usd':self.cost+self.penalty*self.unmet,
               'hard_violations':0}
        if self.record_sessions:
            infeasible = [r for r in self.trace.sessions if
                          r.target > self.port_kw*(r.deadline-r.arrival)/3600+self.energy_tol]
            delivered = fsum(self.session_log[r.key][0] for r in infeasible)
            attempted = fsum(r.target for r in infeasible)
            out['individually_infeasible'] = {'count':len(infeasible), 'target_kwh':attempted,
                                              'fulfillment':delivered/attempted if attempted else None}
        return out
