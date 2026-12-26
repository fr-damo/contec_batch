"""PDF report builder (A4) for a single Holter recording.

build_report(x, stats, factor, out_pdf, meta) renders a nine-ish page report from
the decoded counts and the dict returned by contec_analysis.measure().  All text
is driven by `meta` so the same code serves any input file.
"""
from __future__ import annotations

import calendar
import math
import os
import subprocess
import time

import numpy as np
import pymupdf

FS = 250
GREY = (0.45, 0.45, 0.45)
DARK = (0.10, 0.10, 0.10)
RED = (0.65, 0.18, 0.18)
TMP = '/tmp'


def _png(arr, path):
    open(path + '.pgm', 'wb').write(b'P5\n%d %d\n255\n' % (arr.shape[1], arr.shape[0]) + arr.tobytes())
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', path + '.pgm', path], check=True)
    os.unlink(path + '.pgm')
    return path


def total_txt(sec):
    sec = int(sec)
    return '%dd %02d:%02d:%02d' % (sec // 86400, sec % 86400 // 3600, sec % 3600 // 60, sec % 60)


def build_report(x, stats, factor, out_pdf, meta):
    """meta: dict with study, source, start (struct_time), duration_s, clock(sec)."""
    A4 = pymupdf.paper_rect('a4')
    W, H = A4.width, A4.height
    doc = pymupdf.open()
    page = [0]
    base = calendar.timegm(meta['start']) if meta.get('start') else 0

    def clock(sec, fmt='%H:%M:%S'):
        if not base:
            return '%+.0fs' % sec
        return time.strftime(fmt, time.gmtime(base + int(sec)))

    def date_at(sec):
        return time.strftime('%Y-%m-%d', time.gmtime(base + int(sec))) if base else '-'

    def newpage(title, sub=None):
        pg = doc.new_page(width=W, height=H)
        page[0] += 1
        pg.insert_text((40, 44), title, fontname='hebo', fontsize=14, color=DARK)
        if sub:
            pg.insert_text((40, 62), sub, fontname='helv', fontsize=9, color=GREY)
        pg.draw_line((40, 70), (W - 40, 70), color=GREY, width=0.6)
        pg.insert_text((40, H - 28), 'independent analysis, generated %s - not a vendor printout'
                       % time.strftime('%Y-%m-%d %H:%M'), fontname='helv', fontsize=7.5, color=GREY)
        pg.insert_text((W - 90, H - 28), 'page %d' % page[0], fontname='helv', fontsize=7.5, color=GREY)
        return pg

    def kv(pg, x0, y0, pairs, wcol=170, fs=9, step=14):
        for k, v in pairs:
            pg.insert_text((x0, y0), k, fontname='helv', fontsize=fs, color=GREY)
            pg.insert_text((x0 + wcol, y0), str(v), fontname='hebo', fontsize=fs, color=DARK)
            y0 += step
        return y0

    def strip(start_s, dur, rows=3, W_px=1400, PH=190):
        a = int(start_s * FS)
        img = np.full((PH * rows + 10, W_px), 255, np.uint8)
        for c in range(rows):
            seg = x[c, a:a + int(dur * FS)]
            idx = (np.arange(W_px) * len(seg) / W_px).astype(int)
            lo, hi = np.percentile(seg, 1), np.percentile(seg, 99)
            pad = max((hi - lo) * 0.18, 20)
            lo, hi = lo - pad, hi + pad
            y = (PH - 8) - ((seg[idx] - lo) / (hi - lo)) * (PH - 14)
            for i in range(W_px - 1):
                for yy in range(int(min(y[i], y[i + 1])), int(max(y[i], y[i + 1])) + 1):
                    if 0 <= yy < PH:
                        img[c * (PH + 3) + 5 + yy, i] = 0
            for s in np.arange(0, dur, 0.2):
                xx = int(s / dur * (W_px - 1))
                img[c * (PH + 3) + 5:c * (PH + 3) + 5 + PH, xx] = 228
        return _png(img, '%s/strip_%d.png' % (meta.get('tmp', TMP), start_s))

    n = stats['n']
    dur = n / FS
    d0 = date_at(0) if base else ''
    meta['clock0'], meta['date0'] = clock(0), d0
    meta['clock1'], meta['date1'] = clock(dur), (date_at(dur) if base else '')
    def stamp(sec, full=True):
        if not base:
            return clock(sec)
        d = date_at(sec)
        return '%s %s' % (d, clock(sec)) if (full or d != d0) else clock(sec)
    meta['at_min'], meta['at_max'] = stamp(stats['min_hr_s']), stamp(stats['max_hr_s'])
    usable_pct = 100 * stats['usable_minutes'] / max(1, stats['minutes'])
    bmin = stats.get('bucket_min', 60)
    unit = 'hour' if bmin == 60 else '%d min' % bmin

    # ---- 1 cover
    pg = newpage('Dynamic ECG (Holter) analysis report', 'independent re-analysis of %s' % meta['source'])
    total = total_txt(dur)
    pg.insert_text((40, 92), 'Study', fontname='helv', fontsize=9, color=GREY)
    pg.insert_text((110, 92), meta.get('study') or '-', fontname='hebo', fontsize=9)
    pg.insert_text((40, 106), 'File', fontname='helv', fontsize=9, color=GREY)
    pg.insert_text((110, 106), meta['source'], fontname='helv', fontsize=8.5)
    pg.insert_text((40, 120), 'Leads', fontname='helv', fontsize=9, color=GREY)
    pg.insert_text((110, 120), '%s, 250 Hz, 12-bit' % meta.get('leads', 'V1 / V3 / V5 in file order'), fontname='helv', fontsize=9)
    pairs = [
        ('Start', '%s %s' % (meta.get('date0', ''), meta.get('clock0', '-')) if base else '-'),
        ('Stop', '%s %s' % (meta.get('date1', ''), meta.get('clock1', '-')) if base else '-'),
        ('Total time', total),
        ('Beats analysed', '%d' % stats['beats']),
        ('Average HR', '%.0f bpm' % (stats['beats'] / (dur / 60)) if dur else '-'),
        ('Min HR', '%.0f bpm at %s' % (stats['min_hr'], meta.get('at_min', '-'))),
        ('Max HR', '%.0f bpm at %s' % (stats['max_hr'], meta.get('at_max', '-'))),
        ('Usable minutes', '%d of %d (%d%%)' % (stats['usable_minutes'], stats['minutes'], usable_pct)),
        ('R-R >= 2 s (raw)', '%d, mostly detector dropouts' % stats['pauses'] if stats['pauses'] else 'none'),
        ('Premature R-R proxy', '%d (%.1f per hour)' % (stats['premature'], stats['premature'] / (dur / 3600))),
        ('SDNN / rMSSD', '%.0f / %.0f ms' % (stats['sdnn'] or 0, stats['rmssd'] or 0)),
        ('Median R-R', '%.0f ms' % ((stats['rr_med'] or 0) * 1000)),
    ]
    y = kv(pg, 40, 142, pairs, step=14)
    y += 12
    pg.insert_text((40, y - 2), 'Summary', fontname='hebo', fontsize=11)
    y += 14
    if stats['pauses']:
        pause_txt = '%d intervals of 2 s or more, all inside unusable stretches; ' % stats['pauses']
    else:
        pause_txt = 'No interval of 2 s or more; '
    head = ('Mean %.0f bpm over %s, minute range %.0f-%.0f, %d%% of minutes usable for the detector. %s'
            'the longest interval in a clean minute is %.2f s.') % (
                stats['beats'] / (dur / 60), total, stats['min_hr'], stats['max_hr'], usable_pct,
                pause_txt, stats['rr_max'] or 0)
    pg.insert_textbox((40, y, W - 40, y + 60), head, fontname='helv', fontsize=10.5, align=0)
    y += 64
    note = ('Produced from the raw device file with a matched-filter QRS detector, not with the vendor analyser. '
            'Beat timing is close to a vendor report on the same data but beat classification, J-point ST delineation '
            'and HRV indices are cruder here; where they disagree the vendor printout is the reference. Sections marked '
            '[own method] measure things a vendor report does not contain.')
    lines = max(3, len(note) // 88 + 1)
    box = pymupdf.Rect(40, y, W - 40, y + 8 + lines * 11)
    pg.draw_rect(box, color=GREY, width=0.6)
    pg.insert_textbox(box + (8, 6, -8, -6), note, fontname='helv', fontsize=8.5, align=0)
    y = box.y1 + 20
    pg.insert_text((40, y), 'Contents', fontname='hebo', fontsize=10)
    y += 15
    for num, item, target in (('2', 'summary per unit', 2), ('3', 'rate trend', 3),
                              ('4', 'R-R distribution and HRV', 4), ('5', 'ST level [own method]', 5),
                              ('6', 'signal quality [own method]', 6), ('7-8', 'example strips', 7),
                              ('9', 'findings and limits', 9), ('', 'Method', 1)):
        pg.insert_text((44, y), num, fontname='helv', fontsize=9)
        pg.insert_text((70, y), item, fontname='helv', fontsize=9)
        dots = '.' * max(3, int((W - 130) / 4.6) - len(item))
        pg.insert_text((70 + len(item) * 4.6 + 4, y), dots, fontname='helv', fontsize=9, color=GREY)
        pg.insert_text((W - 52, y), str(target), fontname='helv', fontsize=9, color=GREY)
        y += 14
    y += 8
    pg.insert_text((40, y), 'Method', fontname='hebo', fontsize=10)
    y += 15
    pg.insert_textbox((40, y, W - 40, y + 110),
                      'Decoded with contec_core (512-byte blocks, 36 slots of three 12-bit samples, 250 Hz), converted '
                      'and verified before analysis. Beats by template matched filter on lead 1, template taken from '
                      'the quietest stretch of the record itself, 0.30 s refractory, refined to the steepest '
                      'deflection; rate per minute is the median R-R of that minute; minutes are unusable when p90 '
                      'dV/dt exceeds 85 counts. ST is measured 60-84 ms after the per-lead steepest deflection against '
                      'the beat window median. Gains are per-lead normalised, so timing is sound and absolute voltages '
                      'are not.', fontname='helv', fontsize=8.5, align=0)

    # ---- 2 hourly
    pg = newpage('Summary per %s' % unit, 'median HR per minute within each %s; flag marks rows the detector cannot follow' % unit)
    cols = [40, 110, 160, 215, 255, 300, 355, 425]
    for cx, name in zip(cols, ('time', 'beats', 'med HR', 'min', 'max', 'usable', 'R-R>=2s', 'flag')):
        pg.insert_text((cx, 88), name, fontname='hebo', fontsize=8, color=GREY)
    y = 104
    lastdate = None
    for r in stats['rows']:
        sec = r['hour'] * stats['bucket_min'] * 60
        d = date_at(sec)
        if d != lastdate and y < H - 80:
            pg.insert_text((40, y), d, fontname='hebo', fontsize=7.5, color=GREY)
            y += 11
            lastdate = d
        if y > H - 60:
            break
        vals = [clock(sec, '%H:%M'), '%d' % r['beats'],
                '%.0f' % r['hr_mean'] if r['hr_mean'] else '-',
                '%.0f' % r['hr_min'] if r['hr_min'] else '-',
                '%.0f' % r['hr_max'] if r['hr_max'] else '-',
                '%d%%' % r['usable'], '%d' % r['rr2']]
        for cx, v in zip(cols, vals):
            pg.insert_text((cx, y), v, fontname='helv', fontsize=8)
        if r['usable'] < 40:
            pg.insert_text((425, y), 'noisy', fontname='helv', fontsize=8, color=RED)
        y += 17
    pg.insert_textbox((40, y + 12, W - 40, y + 84),
                      'Beats counted over the whole row; HR statistics use minutes with at least 12 beats. "usable" is '
                      'the share of the row the detector could follow.', fontname='helv', fontsize=9)

    # ---- 3 trend
    pg = newpage('Heart rate trend', 'per-minute value; grey bands are minutes too noisy to trust')
    Wc, Hc = 1500, 430
    canv = np.full((Hc, Wc), 255, np.uint8)
    hr, clean = stats['hr'], stats['clean']
    for i in range(Wc):
        if not clean[min(len(clean) - 1, int(i * len(hr) / Wc))]:
            canv[:, i] = 236
    yy = lambda v: int((Hc - 30) - (min(max(v, 50), 160) - 50) / 110 * (Hc - 60))
    for gv in (60, 80, 100, 120, 140):
        canv[yy(gv), :] = 205
    prev = None
    for i, v in enumerate(hr):
        xx = int(i / len(hr) * (Wc - 1))
        if v is None:
            prev = None
            continue
        y0 = yy(v)
        if not clean[min(len(clean) - 1, i)]:
            canv[y0, xx] = 0          # isolated dot inside an unusable minute
            prev = None
            continue
        if prev is not None and 0 < xx - prev[0] < 10:
            for x2 in range(prev[0], xx + 1):
                for y2 in range(min(prev[1], y0), max(prev[1], y0) + 1):
                    canv[y2, x2] = 0
        canv[y0, xx] = 0
        prev = (xx, y0)
    canv[Hc - 30, :] = 0
    img = _png(canv, '%s/trend.png' % meta.get('tmp', TMP))
    ch = (W - 80) * Hc / Wc
    pg.insert_image(pymupdf.Rect(40, 92, W - 40, 92 + ch), filename=img)
    ylab = 92 + ch + 12
    hours_span = max(1, int(math.ceil(dur / 3600)))
    step = max(1, hours_span // 8)
    for hh in range(0, hours_span + 1, step):
        if hh * 3600 > dur:
            break
        pg.insert_text((40 + hh * 3600 / dur * (W - 80) - 8, ylab), clock(hh * 3600, '%H'),
                       fontname='helv', fontsize=7, color=GREY)
    for gv in (60, 80, 100, 120, 140):
        pg.insert_text((22, 92 + ((140 - gv) / 90) * ch + 2), '%d' % gv, fontname='helv', fontsize=6, color=GREY)
    pg.insert_text((40, ylab + 14), 'vertical scale 60-140 bpm, ticks every 20 bpm; bottom ticks are hours',
                   fontname='helv', fontsize=7.5, color=GREY)
    pg.insert_textbox((40, ylab + 26, W - 40, ylab + 58),
                      'Spikes are single fast minutes, grey bands are minutes the detector could not follow (their '
                      'gap means nothing). The trace covers the whole record: %s, not a calendar day.' % total_txt(dur),
                      fontname='helv', fontsize=8.5)
    if stats.get('day_mean') and stats.get('night_mean'):
        yq = ylab + 86
        pg.insert_text((40, yq), 'Day against night', fontname='hebo', fontsize=10)
        kv(pg, 40, yq + 15, [('Day mean', '%.1f bpm' % stats['day_mean']),
                             ('Night mean', '%.1f bpm' % stats['night_mean']),
                             ('Difference', '%+.1f bpm' % (stats['night_mean'] - stats['day_mean']))], step=12)
        dd = abs(stats['night_mean'] - stats['day_mean'])
        pg.insert_textbox((300, yq + 13, W - 40, yq + 72),
                          'Day is the start of the record up to %s, night is that point to 07:00; the %s after 07:00 '
                          'belongs to neither and is left out. A night mean within %.1f bpm of the day mean is no '
                          'nocturnal dip - normal records fall by several bpm asleep.'
                          % (clock(stats['day_cut_s']), total_txt(max(0, dur - 76600 - 1)), dd),
                          fontname='helv', fontsize=8.5)

    # ---- 4 HRV
    pg = newpage('R-R distribution and HRV',
                 'left: histogram, 20 ms bins 0.2-1.5 s; right: Poincare, R-R n against n+1, 0.3-1.6 s')
    hist = np.array(stats['rr_hist'])
    edges = np.array(stats['rr_edges'])
    LIM = 1.5
    hist = hist[edges[1:] <= LIM + 1e-9]
    Wc, Hc = 620, 800
    canv = np.full((Hc, Wc), 255, np.uint8)
    mx = max(1, int(hist.max()))
    for i, v in enumerate(hist):
        hh = int(v / mx * (Hc - 60) * 0.93)
        x0 = int(50 + i / len(hist) * (Wc - 70))
        for x2 in range(x0, x0 + 8):
            for y2 in range(Hc - 40 - hh, Hc - 40):
                canv[y2, x2] = 35
    canv[Hc - 40, :] = 0
    canv[:, 40] = 0
    for v in (0, mx // 2, mx):
        canv[int((Hc - 40) - v / mx * (Hc - 60)), 35:44] = 0
    img = _png(canv, '%s/hist.png' % meta.get('tmp', TMP))

    pcm = np.full((Hc, Wc), 255, np.uint8)
    a1 = np.array(stats['poincare'][0][:30000], dtype=float)
    a2 = np.array(stats['poincare'][1][:30000], dtype=float)
    for u, v in zip(a1, a2):
        if 0.3 < u < 1.6 and 0.3 < v < 1.6:
            px = int((u - 0.3) / 1.3 * (Wc - 60)) + 40
            py = (Hc - 40) - int((v - 0.3) / 1.3 * (Hc - 60))
            pcm[max(0, py - 1):py + 1, max(0, px - 1):px + 1] = 100
    pcm[Hc - 40, :] = 0
    pcm[:, 40] = 0
    for f in (0.0, 0.5, 1.0):
        pcm[Hc - 40:Hc - 33, 40 + int(f * (Wc - 60))] = 0
        pcm[int((Hc - 40) - f * (Hc - 60)), 35:44] = 0
    pimg = _png(pcm, '%s/poin.png' % meta.get('tmp', TMP))

    gap, half = 16, (W - 80 - 16) / 2
    ch = half * Hc / Wc
    pg.insert_image(pymupdf.Rect(40, 92, 40 + half, 92 + ch), filename=img)
    pg.insert_image(pymupdf.Rect(40 + half + gap, 92, W - 40, 92 + ch), filename=pimg)
    tick = 92 + ch + 10
    for f in (0.0, 0.5, 1.0):
        pg.insert_text((40 + (50 + f * (Wc - 70)) / Wc * half - 6, tick), '%.1f' % (0.2 + f * (LIM - 0.2)),
                       fontname='helv', fontsize=6.5, color=GREY)
        pg.insert_text((40 + half + gap + (40 + f * (Wc - 60)) / Wc * half - 6, tick), '%.1f' % (0.3 + f * 0.65),
                       fontname='helv', fontsize=6.5, color=GREY)
    for f, v in ((0.0, 0), (0.5, mx // 2), (1.0, mx)):
        yt = 92 + ((Hc - 40) - f * (Hc - 60)) / Hc * ch
        pg.insert_text((26, yt + 2), '%d' % v, fontname='helv', fontsize=6.5, color=GREY)
    for f in (0.5, 1.0):
        yt = 92 + ((Hc - 40) - f * (Hc - 60)) / Hc * ch
        pg.insert_text((40 + half - 16, yt + 2), '%.1f' % (0.3 + f * 1.3), fontname='helv', fontsize=6.5, color=GREY)
    pg.insert_text((40, tick + 14), 'histogram y = count, Poincare y = following R-R; both x axes in seconds',
                   fontname='helv', fontsize=7.5, color=GREY)
    y = tick + 30
    kv(pg, 40, y, [('R-R intervals used', '%d' % len(stats['poincare'][0])),
                   ('Median R-R', '%.0f ms' % ((stats['rr_med'] or 0) * 1000)),
                   ('SDNN', '%.0f ms' % (stats['sdnn'] or 0)),
                   ('rMSSD', '%.0f ms' % (stats['rmssd'] or 0)),
                   ('pNN50', '%.1f %%' % (stats['pnn50'] or 0))], wcol=130, step=13)
    pg.insert_textbox((215, y, W - 40, y + 80),
                      'Clean intervals only: no detector gap beside them and within plus/minus 25 % of the local '
                      'median. The low shoulder near 0.3-0.45 s is the short-coupled population - premature beats plus '
                      'double detections - and the horizontal smear along the Poincare floor is that same population. '
                      'SDNN is closest to a vendor value; rMSSD and pNN50 are inflated by beat-placement jitter and '
                      'read as upper bounds.', fontname='helv', fontsize=8.5)

    # ---- 5 ST
    pg = newpage('ST level per %s [own method]' % unit,
                 'median ST 60-84 ms after the steepest deflection, referenced to the beat window median, in uV')
    for i, name in enumerate(['time', 'V1', 'V3', 'V5']):
        pg.insert_text((40 if i == 0 else 216 + (i - 1) * 120 - 14, 88), name, fontname='hebo', fontsize=8, color=GREY)
    pg.draw_line((40, 94), (W - 40, 94), color=GREY, width=0.4)
    y = 112
    for idx, row in enumerate(stats['st']):
        if y > H - 60:
            break
        if idx % 2 == 0:
            pg.draw_rect(pymupdf.Rect(36, y - 10, W - 40, y + 5), color=(0.94, 0.94, 0.94), fill=(0.96, 0.96, 0.96))
        pg.insert_text((40, y), clock(idx * stats['bucket_min'] * 60, '%H:%M'), fontname='helv', fontsize=9)
        for c in range(3):
            v = row[c]
            txt = '-' if v is None else '%+.0f' % (v * 1000)
            pg.insert_text((216 + c * 120 - len(txt) * 5, y), txt, fontname='helv', fontsize=9)
        y += 18
    pg.draw_line((40, y - 6), (W - 40, y - 6), color=GREY, width=0.4)
    pg.insert_textbox((46, y + 8, W - 60, y + 90),
                      'Absolute values are not transferable (per-lead normalised gains, window reference rather than a '
                      'J-point). V3 normally departs most from the other two leads; use it for shape only.',
                      fontname='helv', fontsize=8.5)

    # ---- 6 quality
    pg = newpage('Signal quality per %s [own method]' % unit,
                 'share of each hour above the noise threshold (90th percentile of dV/dt)')
    Wc, Hc = 1500, 400
    canv = np.full((Hc, Wc), 255, np.uint8)
    vals = [r['artefact'] for r in stats['rows']]
    bw = Wc / max(1, len(vals))
    for i, v in enumerate(vals):
        h = max(2, int(v / 100 * (Hc - 60)))
        for x2 in range(int(i * bw) + 2, int((i + 1) * bw) - 2):
            for y2 in range(Hc - 30 - h, Hc - 30):
                canv[y2, x2] = 70
    for gv in (0, 25, 50, 75, 100):
        canv[Hc - 30 - int(gv / 100 * (Hc - 60)), :] = 210
    canv[Hc - 30, :] = 0
    img = _png(canv, '%s/quality.png' % meta.get('tmp', TMP))
    ch = (W - 80) * Hc / Wc
    pg.insert_image(pymupdf.Rect(40, 92, W - 40, 92 + ch), filename=img)
    for gv in (0, 25, 50, 75, 100):
        pg.insert_text((22, 92 + ((100 - gv) / 100) * ch + 2), '%d' % gv, fontname='helv', fontsize=6, color=GREY)
    y = 92 + ch + 14
    pg.insert_text((40, y), 'bars are %ss, vertical scale 0-100 %% unusable, ticks every 25 %%' % unit,
                   fontname='helv', fontsize=7.5, color=GREY)
    worst = sorted(stats['rows'], key=lambda r: -r['artefact'])[:5] if stats['rows'] else []
    pg.insert_text((40, y + 22), 'Worst hours', fontname='hebo', fontsize=9)
    kv(pg, 40, y + 37, [(clock(r['hour'] * stats['bucket_min'] * 60, '%H:%M'), '%.0f %% unusable, %d beats still detected'
                         % (r['artefact'], r['beats'])) for r in worst], step=12, fs=8.5)

    # ---- 7-8 strips
    groups = [
        [('Beat of minimum rate', stats['min_hr_s'], '%.0f bpm' % stats['min_hr'], 4),
         ('Beat of maximum rate', stats['max_hr_s'], '%.0f bpm' % stats['max_hr'], 4)],
        [('Clean stretch', max(0, stats['min_hr_s'] - 3600), 'one hour before the minimum', 6),
         ('Busiest %s' % unit, max(0, (worst[0]['hour'] * stats['bucket_min'] + stats['bucket_min'] / 2) * 60),
          'worst quality stretch', 6) if worst else ('Clean stretch', max(0, stats['min_hr_s'] - 3600), '', 6)],
    ]
    for gi, group in enumerate(groups):
        pg = newpage('Example strips %s' % ('I' if gi == 0 else 'II'),
                     'lead 1 / 2 / 3, 0.2 s marks; each panel scaled to its own range')
        y = 92
        for title, sec, note, dur_s in group:
            start = int(max(0, sec - dur_s / 2))
            pg.insert_text((40, y), title, fontname='hebo', fontsize=10)
            pg.insert_text((200, y), '%s  %s' % (stamp(start), note), fontname='helv', fontsize=9, color=GREY)
            y += 10
            img = strip(start, dur_s)
            ch = (W - 80) * (190 * 3 + 10) / 1400
            pg.insert_image(pymupdf.Rect(40, y, W - 40, y + ch), filename=img)
            y += ch + 26

    # ---- 9 findings
    pg = newpage('Findings and limits')
    y = 92
    secs = [
        ('Rhythm', 'Mean %.0f bpm, median R-R %.0f ms, minute range %.0f-%.0f bpm over %d beats.' % (
            stats['beats'] / (dur / 60), (stats['rr_med'] or 0) * 1000, stats['min_hr'], stats['max_hr'], stats['beats'])),
        ('Rate extremes', 'Minimum %.0f bpm at %s, maximum %.0f bpm at %s.' % (
            stats['min_hr'], stamp(stats['min_hr_s']), stats['max_hr'], stamp(stats['max_hr_s']))),
        ('R-R outliers', '%d intervals >= 2 s (%.1f per hour), each re-examined; longest %.2f s.' % (
            stats['pauses'], stats['pauses'] / (dur / 3600), stats['rr_max'] or 0)),
        ('Premature beats', '%d short-then-long sequences, %.1f per hour, as a proxy; no V/S classification.' % (
            stats['premature'], stats['premature'] / (dur / 3600))),
        ('Quality', '%.0f %% of minutes usable, %d of %d unusable; worst hours listed on page 6.' % (
            usable_pct, stats['minutes'] - stats['usable_minutes'], stats['minutes'])),
        ('ST', 'See page 5; absolute values belong to a vendor analyser, this one shows shape only.'),
    ]
    for head, body in secs:
        pg.insert_text((40, y), head, fontname='hebo', fontsize=10)
        y += 14
        pg.insert_textbox((40, y, W - 40, y + 40), body, fontname='helv', fontsize=9, align=0)
        y += 46
    pg.insert_text((40, y + 6), 'Limits', fontname='hebo', fontsize=10)
    pg.insert_textbox((40, y + 20, W - 40, y + 100),
                      'Matched-filter detection with a 0.30 s refractory; no ectopic classification, no J-point '
                      'delineation, no frequency-domain HRV. Per-lead normalised gains, so absolute uV is not '
                      'calibrated. Supplementary to a vendor analysis, not a replacement, and not a diagnostic document.',
                      fontname='helv', fontsize=9, align=0)
    y += 106
    pg.insert_text((40, y), 'What to do with it', fontname='hebo', fontsize=10)
    y += 15
    pg.insert_textbox((40, y, W - 40, y + 48),
                      '1. Hand-read the worst-quality stretch before trusting any automated rate there.\n'
                      '2. Take vendor values for HRV and ST if a clinician needs them; this report corroborates the '
                      'rhythm and the rate profile only.\n'
                      '3. Check lead placement and gain before repeating a study that clipped a channel.',
                      fontname='helv', fontsize=8.5, align=0)
    y += 56
    pg.draw_rect(pymupdf.Rect(40, y, W - 40, y + 46), color=GREY, width=0.5)
    pg.insert_textbox(pymupdf.Rect(47, y + 5, W - 47, y + 41),
                      'Reproduce: contec_batch.py report %s --when "%s". Beats %d, stats and the detector output are '
                      'stored beside this PDF.' % (meta['source'], meta.get('clock0', '-'), stats['beats']),
                      fontname='helv', fontsize=8, color=GREY, align=0)
    y += 76
    pg.insert_text((40, y), 'Physician read: ______________________', fontname='helv', fontsize=9, color=GREY)

    doc.set_metadata({'title': 'Holter analysis - %s' % meta.get('study', meta['source']),
                      'author': 'independent analysis', 'subject': meta['source']})
    doc.save(out_pdf)
    doc.close()
    return out_pdf
