"""eval_protocol_v1 — Task 3: reference scoring + event-bootstrap module.
Pure functions (no I/O, no model). This is the FROZEN evaluation spec: any model
run (Codex or otherwise) must score through these functions. Time convention matches
XY_DATA_CONTRACT: prediction_time = event_ts+1h; forward label window is strictly after.
"""
import numpy as np, pandas as pd

def cluster_events(pos_ts, gap_h=72):
    """pos_ts: 1D array-like of tz-aware onset timestamps (one coin). Returns list of cluster-start ts."""
    ts=pd.DatetimeIndex(pd.Series(pd.to_datetime(list(pos_ts),utc=True)).sort_values())
    if len(ts)==0: return []
    gaps=np.diff(ts.view('i8'))/3.6e12  # ns -> hours
    idx=np.r_[0, 1+np.where(gaps>gap_h)[0]]
    return list(ts[idx])

def lead_time_hours(times, scores, onset_ts, threshold, max_lookback_h=24):
    """First alarm (score>=threshold) within [onset-max_lookback, onset). Returns hours-before-onset
    of the EARLIEST such alarm, else np.nan. Only uses info available before onset (no leak)."""
    times=pd.DatetimeIndex(pd.to_datetime(times,utc=True)); scores=np.asarray(scores,float)
    lo=onset_ts-pd.Timedelta(hours=max_lookback_h)
    m=(times>=lo)&(times<onset_ts)&(scores>=threshold)
    if not m.any(): return np.nan
    first=times[m].min()
    return (onset_ts-first)/pd.Timedelta(hours=1)

def window_hit(times, scores, onset_ts, threshold, lookback_h=24):
    return not np.isnan(lead_time_hours(times,scores,onset_ts,threshold,lookback_h))

def pr_auc(y_true, score):
    """Average-precision (area under precision-recall), ties handled by sorting desc.
    Matches sklearn.average_precision_score on clean inputs; implemented standalone."""
    y=np.asarray(y_true,float); s=np.asarray(score,float)
    m=np.isfinite(s)&np.isfinite(y); y=y[m]; s=s[m]
    P=y.sum()
    if P==0: return np.nan
    order=np.argsort(-s,kind='stable'); y=y[order]
    tp=np.cumsum(y); fp=np.cumsum(1-y)
    precision=tp/(tp+fp); recall=tp/P
    rec_prev=np.r_[0,recall[:-1]]
    return float(np.sum((recall-rec_prev)*precision))

def bootstrap_by_event(event_ids, values, n_boot=2000, seed=0, agg=np.mean):
    """Resample whole EVENTS (not rows) with replacement; returns (point, lo95, hi95).
    event_ids aligns to values; all rows of a resampled event are taken together."""
    rng=np.random.default_rng(seed)
    ev=np.asarray(event_ids); val=np.asarray(values,float)
    uniq=np.unique(ev); point=agg(val)
    boots=np.empty(n_boot)
    groups={e:val[ev==e] for e in uniq}
    for b in range(n_boot):
        pick=rng.choice(uniq,size=len(uniq),replace=True)
        boots[b]=agg(np.concatenate([groups[e] for e in pick]))
    return float(point),float(np.nanpercentile(boots,2.5)),float(np.nanpercentile(boots,97.5))

def purge_embargo_mask(train_times, test_start, test_end, horizon_h=24, embargo_h=24):
    """True = KEEP train row. Drops train rows whose forward label window (t, t+horizon]
    overlaps the test span, plus an embargo band on both sides."""
    t=pd.DatetimeIndex(pd.to_datetime(train_times,utc=True))
    ts=pd.to_datetime(test_start,utc=True); te=pd.to_datetime(test_end,utc=True)
    emb=pd.Timedelta(hours=embargo_h); hz=pd.Timedelta(hours=horizon_h)
    label_end=t+hz
    overlap=(label_end>=ts-emb)&(t<=te+emb)
    return ~overlap

def loeo_folds(events_df, buffer_days=7):
    """Leave-One-Event-Out: for each event row (coin,onset_ts), test window = [onset-buffer, onset+buffer].
    Returns list of (event_id, test_start, test_end)."""
    out=[]
    for i,r in events_df.reset_index(drop=True).iterrows():
        on=pd.Timestamp(r['onset_ts']); b=pd.Timedelta(days=buffer_days)
        out.append((i, on-b, on+b))
    return out

def systemic_clusters(events_df, window_h=72):
    """Group coin-events into cross-coin SYSTEMIC clusters: a new cluster starts when the
    onset gap to the previous event (across ALL coins, sorted by onset) exceeds window_h.
    Returns events_df with a 'cluster_id' column. Single-linkage over time, so report
    alongside coin-event counts (scattered minor events may chain-merge; systemic crises
    collapse multi-coin events into one cluster, e.g. Terra/SVB). Bootstrap for cross-coin
    robustness resamples cluster_id; coin-event resampling is the optimistic bound."""
    df=events_df.copy()
    df['onset_ts']=pd.to_datetime(df['onset_ts'],utc=True)
    df=df.sort_values('onset_ts').reset_index(drop=True)
    if len(df)==0:
        df['cluster_id']=[]; return df
    gaps=np.r_[0.0, np.diff(df['onset_ts'].values).astype('timedelta64[h]').astype(float)]
    df['cluster_id']=np.cumsum(gaps>window_h)
    return df
