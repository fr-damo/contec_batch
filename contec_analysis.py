"""Beat detection and measurement for a decoded Holter recording.

All functions take the decoded 3 x N count array from contec_core and the
module-level FACTOR used for uV conversion, so a caller can build a report from
any recording slice.  Detector: matched filter on lead 1 against a QRS template
averaged from the recording itself, 0.30 s refractory, beat times refined to the
steepest deflection.  Rate per minute is the median R-R of that minute.
"""
from __future__ import annotations

import math

import numpy as np

FS = 250
NOISE_LIMIT = 85          # counts of p90 |dV/dt| above which a minute is unusable


def ma(v, w):
    k = np.cumsum(np.concatenate((np.zeros(1), v)))
    out = (k[w:] - k[:-w]) / w
    return np.concatenate((np.full(w // 2, out[0]), out, np.full(w - w // 2 - 1, out[-1])))


def _envelope(v):
    hp = v - ma(v, 125)
    return np.sqrt(ma(hp * hp, 60)), hp


def _peaks(e, mult, refr):
    n = len(e)
    thr = np.empty(n)
    for i in range(0, n, FS * 10):
        thr[i:i + FS * 10] = np.percentile(e[i:i + FS * 10], 97) * mult
    thr = np.maximum(thr, np.percentile(e, 50))
    cand = np.flatnonzero((e[1:-1] > thr[1:-1]) & (e[1:-1] >= e[:-2]) & (e[1:-1] >= e[2:])) + 1
    out, last = [], -10 ** 9
    for i in cand:
        if i - last < int(refr * FS):
            if out and e[i] > e[out[-1]]:
                out[-1] = i
            continue
        out.append(i)
        last = i
    return np.array(out, dtype=int)


def detect(x, thresh=0.45, refractory=0.30, template_seconds=30):
    """Matched filter on lead 1, template taken from the quietest part of the record.

    The template is the mean of 240 ms windows around envelope peaks in the
    cleanest available stretch, so it adapts to the lead and the patient instead
    of assuming a morphology. Correlation is normalised (Cauchy-Schwarz), which
    keeps a fixed 0.45 threshold meaningful across amplitude changes.
    """
    n = x.shape[1]
    e1, hp = _envelope(x[0])
    mins = n // (FS * 60)
    if mins >= 8:
        q = np.array([np.percentile(np.abs(np.diff(x[0, m * FS * 60:(m + 1) * FS * 60])), 90)
                      for m in range(mins)])
        m0 = int(np.argmin(q))
        span = int(min(template_seconds, 50) * FS)
        s0 = min(max(0, m0 * FS * 60 + FS * 15), max(0, n - span))
        picks = _peaks(e1[s0:s0 + span], 0.4, 0.5)
        segs = [hp[s0 + p - 20:s0 + p + 40] for p in picks if 20 < p < span - 40]
    else:
        picks = _peaks(e1, 0.4, 0.5)
        segs = [hp[p - 20:p + 40] for p in picks[::3] if 20 < p < n - 40]
    if len(segs) < 3:
        return _peaks(e1, 0.6, refractory)

    tpl = np.mean(np.array(segs), axis=0)
    tpl = tpl - tpl.mean()
    tpl /= (np.abs(tpl).max() or 1.0)
    L, te = len(tpl), float((tpl ** 2).sum())

    peaks, step = [], FS * 600
    for a in range(0, n, step):
        lo, hi = max(0, a - 125), min(n, a + step + 125)
        v = hp[lo:hi].astype(np.float64)
        rho = np.correlate(v, tpl, 'same') / (np.sqrt(ma(v * v, 80) * L * te) + 1e-9)
        cand = np.flatnonzero((rho[1:-1] > thresh) & (rho[1:-1] >= rho[:-2]) & (rho[1:-1] >= rho[2:])) + 1
        for i in cand:
            g = lo + i
            if not peaks or g - peaks[-1] > int(refractory * FS):
                peaks.append(g)
            elif rho[i] > rho[peaks[-1] - lo]:
                peaks[-1] = g
    if not peaks:
        return np.array([], dtype=int)
    d = np.abs(np.diff(x.sum(axis=0)))
    ref = []
    for q0 in peaks:
        lo, hi = max(1, q0 - 12), min(n - 2, q0 + 12)
        ref.append(lo + int(np.argmax(d[lo:hi])) if hi > lo else q0)
    return np.array(sorted(set(ref)), dtype=int)


def measure(x, beats, factor):
    """Per-minute HR, quality, R-R statistics, HRV, ST and beat counts."""
    n = x.shape[1]
    mins = n // (FS * 60)
    rr = np.diff(beats) / FS
    per_min = np.clip((beats[1:] // (FS * 60)).astype(int), 0, mins - 1)

    q = np.array([np.percentile(np.abs(np.diff(x[0, m * FS * 60:(m + 1) * FS * 60])), 90)
                  for m in range(mins)])
    clean = q < NOISE_LIMIT
    ok = clean[per_min] if len(per_min) else clean[:0]

    hr = np.full(mins, np.nan)
    for m in range(mins):
        s, e = m * FS * 60, (m + 1) * FS * 60
        sel = (beats >= s) & (beats < e)
        if sel.sum() >= 12:
            r = np.diff(beats[sel]) / FS
            r = r[(r > 0.25) & (r < 3)]
            if len(r) >= 10:
                hr[m] = 60 / np.median(r)

    buckets = max(1, math.ceil(mins / 60))
    bmin = max(1, math.ceil(mins / buckets))       # minutes per row, >=60 for long records
    rows = []
    for h in range(buckets):
        sl = slice(h * bmin, min(mins, (h + 1) * bmin))
        hv = hr[sl][~np.isnan(hr[sl])]
        m0, m1 = h * bmin * 60 * FS, min(n, (h + 1) * bmin * 60 * FS)
        rr_h = rr[(beats[1:] >= m0) & (beats[1:] < m1)]
        rows.append(dict(hour=h, beats=int(((beats >= m0) & (beats < m1)).sum()),
                         usable=float(100 * clean[sl].mean()), usable_min=int(clean[sl].sum()),
                         artefact=float(100 * (1 - clean[sl].mean())),
                         hr_mean=float(hv.mean()) if len(hv) else None,
                         hr_min=float(hv.min()) if len(hv) else None,
                         hr_max=float(hv.max()) if len(hv) else None,
                         rr2=int((rr_h >= 2.0).sum())))

    # HRV on clean intervals away from gaps and away from the local median
    loc = np.array([np.median(rr[max(0, i - 20):i + 21]) for i in range(len(rr))])
    good = ok & (rr > 0.30) & (rr < 1.50) & (rr > 0.75 * loc) & (rr < 1.25 * loc)
    pair = good[:-1] & good[1:]
    dh = np.diff(rr)[pair]

    # ST per hour on a beat stack, referenced to each beat window's own median
    d = np.abs(np.diff(x[1]))
    st = []
    for h in range(buckets):
        sel = beats[(beats >= h * bmin * FS + 800) & (beats < min(n, (h + 1) * bmin * FS) - 800)][:250]
        out = [None, None, None]
        if len(sel) >= 40:
            for c in range(3):
                stack = []
                for q0 in sel:
                    lo, hi = q0 - 20, q0 + 20
                    r = lo + int(np.argmax(d[lo:hi]))
                    stack.append(x[c, r - 60:r + 60])
                if len(stack) >= 30:
                    arr = np.array(stack)
                    vals = np.array([(np.median(row[75:81]) - np.median(row)) * factor[c] / 1000.0
                                     for row in arr])
                    med = np.median(vals)
                    mad = np.median(np.abs(vals - med)) or 1e-9
                    keep = vals[np.abs(vals - med) < 3 * mad]
                    out[c] = float(np.median(keep)) if len(keep) >= 15 else float(med)
        st.append(out)

    hvec = np.array([v if v is not None else np.nan for v in hr])
    if hvec.size and not np.all(np.isnan(hvec)):
        i_lo, i_hi = int(np.nanargmin(hvec)), int(np.nanargmax(hvec))
    else:
        i_lo = i_hi = 0
    prem = (rr < 0.75 * loc) & (np.roll(rr, -1) > 1.10 * loc) & ok

    day_cut = min(n // FS, 44200)
    def seg(a_s, b_s):
        m = (beats[1:] >= a_s * FS) & (beats[1:] < b_s * FS) & ok
        r = rr[m]
        r = r[(r > 0.3) & (r < 1.5)]
        v = [x for x in hr[a_s // 60:b_s // 60] if not np.isnan(x)]
        return ((float(np.mean(v)) if v else None),
                (float(np.std(r) * 1000) if len(r) else None))

    day_mean, day_sdnn = seg(0, day_cut)
    night_mean, night_sdnn = seg(day_cut, min(n // FS, 76600))

    return dict(
        n=n, beats=len(beats), minutes=mins, hours=buckets, bucket_min=bmin, rows=rows, st=st,
        hr=[None if np.isnan(v) else v for v in hr], clean=[bool(v) for v in clean],
        usable_minutes=int(clean.sum()),
        rr_hist=np.histogram(rr[ok & (rr < 2.0)], bins=np.arange(0.2, 2.05, 0.02))[0].tolist(),
        rr_edges=np.arange(0.2, 2.05, 0.02).tolist(),
        poincare=[rr[good][:40000].tolist(), np.roll(rr, -1)[good][:40000].tolist()],
        rr_med=float(np.median(rr[ok])) if ok.any() else None,
        rr_min=float(np.percentile(rr[ok], 0.1)) if ok.any() else None,
        rr_max=float(np.percentile(rr[ok], 99.9)) if ok.any() else None,
        sdnn=float(1000 * np.std(rr[good])) if len(good) else None,
        rmssd=float(1000 * np.sqrt(np.mean(dh ** 2))) if len(dh) else None,
        pnn50=float(100 * (np.abs(dh) > 0.05).mean()) if len(dh) else None,
        pauses=int((rr[ok] >= 2).sum()) if ok.any() else 0,
        premature=int(prem.sum()),
        min_hr=(float(hvec[i_lo]) if hvec.size and not np.all(np.isnan(hvec)) else None),
        min_hr_s=i_lo * 60,
        max_hr=(float(hvec[i_hi]) if hvec.size and not np.all(np.isnan(hvec)) else None),
        max_hr_s=i_hi * 60,
        day_mean=day_mean, day_sdnn=day_sdnn, night_mean=night_mean, night_sdnn=night_sdnn,
        day_cut_s=day_cut,
    )
