"""Generate the aggregate Stage 1 audit; never write session rows or run policies."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd


def tariff(times, spec):
    month, hour = times.month, times.hour
    periods = pd.Series(2, index=times)
    weekday = times.dayofweek < 5
    periods.loc[weekday & (((hour >= 8) & (hour < 12)) | ((hour >= 18) & (hour < 23)))] = 1
    periods.loc[weekday & (hour >= 12) & (hour < 18)] = 0
    return pd.Series(
        [spec['summer_rates' if 6 <= m < 10 else 'winter_rates'][p] for m, p in zip(month, periods)],
        index=times,
    )


def overlap_counts(rows):
    ordered = rows.sort_values(['station_id', 'arrival', 'departure'], kind='stable')
    max_previous = ordered.groupby('station_id').departure.cummax().groupby(ordered.station_id).shift()
    conflicts = ordered.arrival.lt(max_previous)
    return {
        'rows_overlapping_an_earlier_connection': int(conflicts.sum()),
        'outlets_with_overlap': int(ordered.loc[conflicts, 'station_id'].nunique()),
    }


def diagnostic(rows, first, last, p, caps, slot, eta):
    duration = (rows.departure - rows.arrival).dt.total_seconds() / 3600
    need = rows['delivered_energy (kWh)'] / (p * eta)
    slack = duration - need
    immediate_end = rows.arrival + pd.to_timedelta(need, unit='h')
    immediate_end = immediate_end.where(immediate_end < rows.departure, rows.departure)
    calendar = pd.date_range(first, last, freq='D', inclusive='left')
    # Summing simultaneous edges treats [arrival, departure) consistently.
    events = pd.concat([
        pd.Series(1, index=pd.DatetimeIndex(rows.arrival)),
        pd.Series(-1, index=pd.DatetimeIndex(immediate_end)),
        pd.Series(0, index=calendar),
    ])
    concurrent = events.groupby(level=0).sum().sort_index().cumsum()
    assert concurrent.min() >= 0 and concurrent.iloc[-1] == 0
    daily = concurrent.groupby(concurrent.index.date).max().reindex(calendar.date, fill_value=0) * p
    def quantiles(values):
        return {str(q): round(float(values.quantile(q)), 5) for q in (0, .25, .5, .75, .95, 1)}

    return {
        'assumed_port_kw': p,
        'training_sessions': len(rows),
        'energy_kwh_quantiles': quantiles(rows['delivered_energy (kWh)']),
        'duration_hours_quantiles': quantiles(duration),
        'implied_mean_kw_quantiles': quantiles(rows['delivered_energy (kWh)'] / duration),
        'slack_hours_quantiles': quantiles(slack),
        'sessions_with_at_least_one_slot_slack': int(slack.ge(slot / 60).sum()),
        'slack_fraction': float(slack.ge(slot / 60).mean()),
        'individually_infeasible_retained': int(slack.lt(-1e-8).sum()),
        'cross_midnight_sessions_retained': int((rows.arrival.dt.date != rows.departure.dt.date).sum()),
        'denominator_training_calendar_days': len(calendar),
        'modeled_immediate_peak_kw': float(daily.max()),
        'days_above_cap': {str(cap): {'count': int(daily.gt(cap).sum()), 'fraction': float(daily.gt(cap).mean())}
                           for cap in caps},
    }


def audit(root, cfg):
    verified = []
    frames = []
    for entry in cfg['inputs']:
        path = root / entry['path']
        contents = path.read_bytes()
        assert len(contents) == entry['bytes'] and sha256(contents).hexdigest() == entry['sha256'], path
        frames.append(pd.read_csv(path, compression='gzip', dtype={'session_id': 'string', 'station_id': 'string'}))
        verified.append({**entry, 'rows': len(frames[-1]), 'gzip_csv_parse': 'PASS'})
    df = pd.concat(frames, ignore_index=True)
    for key in ('arrival', 'departure'):
        df[key] = pd.to_datetime(df[key], format='mixed', utc=True, errors='coerce').dt.tz_convert(cfg['timezone'])
    # The dataset contract deliberately excludes claimed/requested/estimated-departure fields from replay.
    qty = df['delivered_energy (kWh)']
    valid = df.arrival.notna() & df.departure.gt(df.arrival) & qty.notna() & qty.gt(0) & df.session_id.notna() & df.station_id.notna()
    quality = {
        'raw_rows': len(df), 'missing_core_fields': {
            k: int(df[k].isna().sum()) for k in ('arrival', 'departure', 'session_id', 'station_id', 'delivered_energy (kWh)')
        },
        'nonpositive_duration': int(df.departure.le(df.arrival).sum()), 'nonpositive_energy': int(qty.le(0).sum()),
        'duplicate_session_rows': int(df.session_id.duplicated(keep=False).sum()), 'structurally_invalid': int((~valid).sum())
    }
    assert quality['duplicate_session_rows'] == 0, 'Review duplicate keys before acceptance'
    topology = (root / cfg['topology']['path']).read_bytes()
    assert sha256(topology).hexdigest() == cfg['topology']['sha256']
    outlets = {n.value for n in ast.walk(ast.parse(topology)) if isinstance(n, ast.Constant)
               and isinstance(n.value, str) and re.fullmatch(r'AG-[34]F\d+', n.value)}
    assert len(outlets) == 38
    cohort = df[valid & df.station_id.isin(outlets)].copy()
    ranges = {k: tuple(pd.Timestamp(d, tz=cfg['timezone']) for d in v) for k, v in cfg['splits_local_half_open'].items()}
    a, b = ranges['train']; c, d = ranges['validation']; e, f = ranges['test']
    assert a < b == c < d == e < f
    in_scope = cohort[cohort.arrival.ge(a) & cohort.arrival.lt(f)]
    checks = {**quality, 'valid_outside_outlet_cohort': int(valid.sum()) - len(cohort),
              'valid_cohort_arrivals_outside_full_window': len(cohort) - len(in_scope),
              'mapped_outlets_in_window': int(in_scope.station_id.nunique()),
              'cohort_overlap': overlap_counts(in_scope)}
    parts = {}
    selected = {}
    for name, (start, stop) in ranges.items():
        arrivals = in_scope[in_scope.arrival.ge(start) & in_scope.arrival.lt(stop)]
        # Departure at exact stop is allowed: the occupied interval is half-open.
        use = arrivals[arrivals.departure.le(stop)]
        selected[name] = use
        days = (stop.date() - start.date()).days
        split_dates = sorted(use.arrival.dt.date.unique())
        parts[name] = {'start_inclusive': start.isoformat(), 'end_exclusive': stop.isoformat(),
                       'calendar_days': days, 'arrival_rows': len(arrivals), 'crossing_end_rows': len(arrivals)-len(use),
                       'eligible_rows': len(use), 'active_dates': len(split_dates),
                       'active_dates_by_iso_week': int(use.arrival.dt.strftime('%G-%V').nunique()),
                       'overlap_check': overlap_counts(use)}
        assert len(use) and use.arrival.min() >= start and use.departure.max() <= stop
    assert sum(p['arrival_rows'] for p in parts.values()) == len(in_scope)
    assert not any(set(selected[k].session_id) & set(selected[l].session_id)
                   for k,l in [('train','validation'),('validation','test'),('train','test')])
    slots = pd.date_range(a,f,inclusive='left',freq=f"{cfg['slot_minutes']}min")
    rates = tariff(slots,cfg['tariff'])
    coverage = {name:{'slots':int(((rates.index>=start)&(rates.index<stop)).sum()),
                      'missing_rates':int(rates.loc[(rates.index>=start)&(rates.index<stop)].isna().sum())}
                for name,(start,stop) in ranges.items()}
    dst_day = pd.Timestamp('2019-11-03',tz=cfg['timezone']).date()
    assert len(slots[slots.date==dst_day]) == 100 and slots.is_unique and rates.notna().all()
    assert (rates>0).all() and len(set(rates))==6
    training = {str(p): diagnostic(selected['train'],a,b,p,cfg['capacity_kw']['levels'],cfg['slot_minutes'],cfg['energy']['eta'])
                for p in (cfg['nominal_port_kw'],cfg['low_port_kw'])}
    nominal=training[str(cfg['nominal_port_kw'])]
    pressure=nominal['days_above_cap'][str(cfg['capacity_kw']['nominal'])]['fraction']
    gates={'input_integrity':True,'physical_fields_and_outlet_map':checks['mapped_outlets_in_window']==38,
           'structural_overlap_clear':checks['cohort_overlap']['rows_overlapping_an_earlier_connection']==0,
           'timestamp_tariff_coverage': all(v['slots'] and v['missing_rates']==0 for v in coverage.values()),
           'test_days':parts['test']['active_dates']>=cfg['thresholds']['test_active_days'],
           'training_slack':nominal['slack_fraction']>=cfg['thresholds']['min_slack_fraction'],
           'training_modeled_competition':pressure>=cfg['thresholds']['min_competing_day_fraction']}
    return {'inputs':verified,'structural':checks,'splits':parts,'tariff_coverage':coverage,
            'training_diagnostics':training,'technical_checks':gates,
            'test_disclosure':'Full source files parsed for structural checks only. No test energy/slack/congestion distributions, examples, policy outcomes, or tuning exported.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    root = Path.cwd().resolve()
    out = args.out.resolve()
    if not out.is_relative_to(root / 'results'):
        p.error('--out must be inside the project results directory')
    config_bytes = args.config.read_bytes()
    result = audit(root,json.loads(config_bytes))
    result['config_sha256'] = sha256(config_bytes).hexdigest()
    result['pandas_version'] = pd.__version__
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps({'output':str(out.relative_to(root)), 'technical_checks':result['technical_checks']},indent=2))
