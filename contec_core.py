"""Core decoder/writer for Contec 9803-family Holter files (importable, no CLI).

Container (reverse engineered from a TLC9803 dump):
    512-byte block = 4-byte LE block counter (0x01000000 + n) + marker 31 f0 30 00
                     + 36 slots of 14 bytes
    slot           = 3 x 12-bit samples, big endian, right aligned
                     ((b0 << 4) | (b1 >> 4); 0 = bottom rail, ~2048 = resting level)
                     + 8 unused bytes (event flags in the first/last block)
250 Hz, 3 channels. No gain is stored, so values stay in ADC counts unless a
scaled mode is requested.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
import time

FS = 250
BLOCK = 512
HEADER = 8
SLOT = 14
SLOTS = 36
MARKER = b"\x31\xf0\x30\x00"
FLAG = bytes.fromhex("000000000000ffff")
PHYS = 20000.0
DIG = 32767
LSB = PHYS / DIG

try:
    import numpy as np
except ImportError:                                    # pragma: no cover
    np = None
if os.environ.get("CONTEC_NO_NUMPY"):
    np = None                                          # exercise the stdlib path


# ---------------------------------------------------------------- geometry

def blocks_of(path):
    return os.path.getsize(path) // BLOCK


def slots_of(path):
    return blocks_of(path) * SLOTS


def duration_s(path):
    return slots_of(path) / FS


def sample_count(path):
    """Samples per channel, minus the trailer block which holds no waveform."""
    return max(0, (blocks_of(path) - 1) * SLOTS)


def secs(text):
    """'1:02:03', '90', '1h30m' -> float seconds."""
    text = str(text).strip()
    if text.isdigit():
        return float(text)
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) > 3:
            raise argparse.ArgumentTypeError("too many ':' in %r" % text)
        total = 0.0
        for p in parts:
            total = total * 60 + p
        return total
    mult = {"s": 1, "m": 60, "h": 3600}
    if text[-1:].lower() in mult:
        return float(text[:-1]) * mult[text[-1].lower()]
    raise argparse.ArgumentTypeError("bad time %r (use seconds, m:ss, h:mm:ss)" % text)


# ---------------------------------------------------------------- reading

def iter_slots(path, start_s=0.0, dur_s=None, chunk_slots=36000):
    """Yield (first_sample_index, raw_slot_bytes) blocks covering the window."""
    first = int(start_s * FS)
    last = slots_of(path) - SLOTS if dur_s is None else first + int(dur_s * FS)
    last = min(last, slots_of(path))
    if first >= last:
        return
    b0, s0 = divmod(first, SLOTS)
    b1, s1 = divmod(last, SLOTS)
    if s1:
        b1 += 1
    with open(path, "rb") as fh:
        buf = bytearray()
        idx = first
        buf_start = first
        for blk in range(b0, b1):
            fh.seek(blk * BLOCK + HEADER)
            body = fh.read(SLOT * SLOTS)
            if len(body) < SLOT * SLOTS:
                break
            lo = s0 if blk == b0 else 0
            hi = s1 if (blk == b1 - 1 and s1) else SLOTS
            buf += body[lo * SLOT:hi * SLOT]
            n = hi - lo
            idx += n
            if len(buf) >= chunk_slots * SLOT:
                yield buf_start, bytes(buf)
                buf.clear()
                buf_start = idx
        if buf:
            yield buf_start, bytes(buf)


def decode(raw):
    """12-bit big-endian triples -> three integer lists/arrays."""
    if np is not None:
        v = np.frombuffer(raw, dtype=np.uint8).reshape(-1, SLOT)
        h = v[:, 0::2].astype(np.uint16)
        l = v[:, 1::2].astype(np.uint16)
        return [(h[:, i] << 4) | (l[:, i] >> 4) for i in range(3)]
    out = [[], [], []]
    for o in range(0, len(raw), SLOT):
        for c in range(3):
            b0 = raw[o + 2 * c]
            b1 = raw[o + 2 * c + 1]
            out[c].append(((b0 << 4) | (b1 >> 4)) & 0xFFF)
    return out


def stats(path, stride_seconds=7):
    """Stratified median / p0.1 / p99.9 per channel over the waveform."""
    import random
    total = sample_count(path)
    per = FS * stride_seconds
    picks = list(range(0, max(0, total - FS), per))
    if len(picks) > 900:
        picks = random.Random(0).sample(picks, 900)
    cols = [[], [], []]
    for p in picks:
        for idx, raw in iter_slots(path, p / FS, 1.0, chunk_slots=FS):
            ch = decode(raw)
            for c in range(3):
                cols[c].extend(ch[c].tolist() if np is not None else ch[c])
    res = []
    for c in range(3):
        v = sorted(cols[c])
        if not v:
            res.append((2048.0, 2048.0, 2048.0, 0.0, 4095.0))
            continue
        res.append((v[len(v) // 2], v[int(len(v) * 0.001)], v[int(len(v) * 0.999)], v[0], v[-1]))
    return res


def normalise_gain(col_stats):
    """counts -> uV: p0.1/p99.9 peak maps to 10 mV, and the physical range is widened
    (never narrowed) until the observed extremes fit, so nothing clips."""
    gains, phys = [], 20000.0
    for med, lo, hi, vmin, vmax in col_stats:
        span = max(med - lo, hi - med, 1.0)
        g = 10000.0 / span
        gains.append(g)
        phys = max(phys, 1.5 * g * max(med - vmin, vmax - med, 1.0))
    return gains, phys


# ---------------------------------------------------------------- csv

def write_csv(src, path, start_s, dur_s, scale, stats_used):
    fields = "sample,t_seconds,ch1_counts,ch2_counts,ch3_counts"
    conv = None
    if scale == "uv":
        conv = normalise_gain(stats_used)[0]
        fields = "sample,t_seconds,ch1_uv,ch2_uv,ch3_uv"
    out = open(path, "w", newline="\n")
    try:
        out.write(fields + "\n")
        done = 0
        for idx, raw in iter_slots(src, start_s, dur_s):
            ch = decode(raw)
            n = len(ch[0])
            lines = []
            for i in range(n):
                sample = idx + i
                if conv is None:
                    lines.append("%d,%.3f,%d,%d,%d" % (sample, sample / FS, ch[0][i], ch[1][i], ch[2][i]))
                else:
                    lines.append("%d,%.3f,%.2f,%.2f,%.2f" % (
                        sample, sample / FS,
                        (float(ch[0][i]) - stats_used[0][0]) * conv[0],
                        (float(ch[1][i]) - stats_used[1][0]) * conv[1],
                        (float(ch[2][i]) - stats_used[2][0]) * conv[2]))
            out.write("\n".join(lines) + "\n")
            done += n
            progress(done, (dur_s * FS) if dur_s else None)
    finally:
        out.close()


# ---------------------------------------------------------------- edf

SFIELDS = [("label", 16), ("trans", 80), ("dim", 8), ("pmin", 8), ("pmax", 8),
           ("dmin", 8), ("dmax", 8), ("pre", 80), ("spr", 8), ("res", 32)]


def _f(value, width, right=False):
    text = str(value)
    if len(text) > width:
        raise ValueError("%r wider than %d" % (text, width))
    return text.rjust(width) if right else text.ljust(width)


def edf_header(nsig, nrec, labels, date, tm, scale, patient, counts_range, phys):
    h = _f("0", 8) + _f(patient or "X X X", 80) + _f("Startdate Contec 9803", 80)
    h += _f(date, 8) + _f(tm, 8) + _f(256 + nsig * 256, 8, True)
    h += _f("", 44) + _f(nrec, 8, True) + _f(1, 8, True) + _f(nsig, 4, True)
    pmin, pmax = ("0", "4095") if scale == "counts" else ("-" + "%g" % phys, "%g" % phys)
    dim = "counts" if scale == "counts" else "uV"
    for name, width in SFIELDS:                 # EDF stores these column-major
        for lab in labels:
            if name == "label":
                h += _f(lab, width)
            elif name == "trans":
                h += _f("AgAgCl, gain-normalised" if scale != "counts" else "AgAgCl, raw ADC", width)
            elif name == "dim":
                h += _f(dim, width)
            elif name == "pmin":
                h += _f(pmin, width, True)
            elif name == "pmax":
                h += _f(pmax, width, True)
            elif name == "dmin":
                h += _f(0 if scale == "counts" else -DIG, width, True)
            elif name == "dmax":
                h += _f(DIG if scale != "counts" else counts_range, width, True)
            elif name == "pre":
                h += _f("None", width)
            elif name == "spr":
                h += _f(FS, width, True)
            else:
                h += _f("", width)
    assert len(h) == 256 + nsig * 256
    return h.encode("ascii")


def write_edf(src, path, start_s, dur_s, scale, stats_used, patient, when):
    total = int(dur_s * FS) if dur_s is not None else sample_count(src) - int(start_s * FS)
    nrec = max(0, total // FS)
    if not nrec:
        raise SystemExit("nothing to write (0 records)")
    conv, phys = (normalise_gain(stats_used) if scale == "normalise" else (None, PHYS))
    if isinstance(when, str) and when:
        when = time.strptime(when, "%Y-%m-%d %H:%M:%S")[:6]
    if when:
        base = time.mktime(tuple(when) + (0,) * (9 - len(when))) + start_s
        lt = time.localtime(base)
        date, tm = time.strftime("%d.%m.%y", lt), time.strftime("%H.%M.%S", lt)
    else:
        date, tm = "01.01.00", "00.00.00"
    want = nrec * FS
    with open(path, "wb") as out:
        out.write(edf_header(3, nrec, ["ECG1", "ECG2", "ECG3"], date, tm, scale,
                             patient, 4095, phys))
        lsb = phys / DIG
        acc = [[], [], []]
        have = 0
        written = 0
        for _, raw in iter_slots(src, start_s, want / FS):
            ch = decode(raw)
            for c in range(3):
                acc[c].extend(ch[c].tolist() if np is not None else ch[c])
            have += len(ch[0])
            while len(acc[0]) >= FS and written < nrec:
                cols = [acc[c][:FS] for c in range(3)]
                del acc[0][:FS], acc[1][:FS], acc[2][:FS]
                if scale == "counts":
                    vals = cols
                else:
                    vals = [[max(-DIG, min(DIG, int(round((float(v) - stats_used[c][0]) * conv[c] / lsb))))
                             for v in cols[c]] for c in range(3)]
                flat = [v for c in range(3) for v in vals[c]]
                if np is not None:
                    out.write(np.array(flat, dtype="<i2").tobytes())
                else:
                    out.write(struct.pack("<%dh" % len(flat), *flat))
                written += 1
                progress(min(written * FS, want), want)
            if written >= nrec:
                break


# ---------------------------------------------------------------- misc

def progress(done, total, every=1.0):
    if os.environ.get("CONTEC_QUIET"):
        return
    now = time.time()
    if getattr(progress, "last", 0) + every > now:
        return
    progress.last = now
    if total:
        sys.stderr.write("\r  %6.1f%%  %d / %d" % (100.0 * done / total, done, total))
    else:
        sys.stderr.write("\r  %d samples" % done)
    sys.stderr.flush()
    if total and done >= total:
        sys.stderr.write("\n")


def check(path):
    if not os.path.isfile(path):
        sys.exit("no such file: %s" % path)
    size = os.path.getsize(path)
    if size < BLOCK * 2 or size % BLOCK:
        sys.exit("%s is not a 512-byte-blocked Holter file (%d bytes)" % (path, size))
    with open(path, "rb") as fh:
        fh.seek(4)
        if fh.read(4) != MARKER:
            sys.exit("%s: block marker 31 f0 30 00 missing at offset 4" % path)


def parse_when(text):
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d.%m.%y %H.%M.%S"):
        try:
            return time.strptime(text, fmt)[:6]
        except ValueError:
            pass
    raise argparse.ArgumentTypeError("unrecognised --when %r" % text)


# ---------------------------------------------------------------- commands



# ---------------------------------------------------------------- helpers for the batch driver

def make_synthetic(path, seconds=12):
    """Write a small valid file: three leads, 60 bpm, known ramps."""
    with open(path, 'wb') as fh:
        for blk in range(seconds * FS // SLOTS + 1):
            fh.write(struct.pack('<I', 0x01000000 + blk) + MARKER)
            for s in range(SLOTS):
                t = (blk * SLOTS + s) / FS
                beat = 1.0 if (t % 1.0) < 0.08 else 0.0
                body = bytearray()
                for c in range(3):
                    v = (2000 if c == 0 else 1000 + 500 * c) + (300 if beat else 0) + (s % 7)
                    v = min(4095, max(0, v))
                    body += bytes(((v >> 4) & 0xFF, ((v & 0xF) << 4)))
                body += bytes(8)
                fh.write(body)


def describe(path):
    """Human readable summary used by `info`."""
    d = duration_s(path)
    lines = [
        'file            %s' % path,
        'size            %d bytes, %d blocks' % (os.path.getsize(path), blocks_of(path)),
        'rate            %d Hz, 3 channels, %d samples per block' % (FS, SLOTS),
        'duration        %.1f s (%dh %02dm %02ds)' % (d, d // 3600, d % 3600 // 60, d % 60),
        'samples/channel %d' % sample_count(path),
    ]
    with open(path, 'rb') as fh:
        first = fh.read(16)
        fh.seek(-BLOCK, os.SEEK_END)
        tail = fh.read(64)
    lines.append('first block     %s' % first.hex(' '))
    lines.append('trailer ascii   %r' % bytes(c if 32 <= c < 127 else 46 for c in tail))
    for i, (med, lo, hi, vmin, vmax) in enumerate(stats(path), 1):
        lines.append('ch%d (sampled)   median %.0f, p0.1 %.0f, p99.9 %.0f, min %.0f, max %.0f counts'
                     % (i, med, lo, hi, vmin, vmax))
    flags = 0
    with open(path, 'rb') as fh:
        for blk in range(blocks_of(path)):
            body = fh.read(BLOCK)[HEADER:]
            for s in range(SLOTS):
                if body[s * SLOT + 6:s * SLOT + 14] == FLAG:
                    flags += 1
                    lines.append('event flag      block %d slot %d = t %.1f s' % (blk, s, (blk * SLOTS + s) / FS))
    lines.append('event flags     %d' % flags)
    for side in ('PATIENT.BIN', 'LOG.TXT'):
        p = os.path.join(os.path.dirname(os.path.abspath(path)), side)
        lines.append('%-15s %s' % (side, 'present (%d bytes)' % os.path.getsize(p) if os.path.isfile(p) else 'absent'))
    return '\n'.join(lines)


def verify_file(src, out):
    """Re-read a converted file and compare 250 samples at its start. 0 ok, 2 fail."""
    check(src)
    if not os.path.isfile(out):
        return 2
    want = [[int(v) for v in c[:250]] for c in decode(next(iter_slots(src, 0.0, 1.0))[1])]
    if out.endswith('.edf'):
        try:
            import edfio
        except ImportError:
            return 2
        e = edfio.read_edf(out)
        if e.signals[0].physical_dimension == 'counts':
            got = [[float(v) for v in s.data[:250]] for s in e.signals]
            worst = max(abs(g - w) for i in range(3) for g, w in zip(got[i], want[i]))
        else:
            st = stats(src)
            factor, _ = normalise_gain(st)
            got = [[float(v) for v in s.data[:250]] for s in e.signals]
            worst = max(abs(g - (w - st[i][0]) * factor[i]) for i in range(3)
                        for g, w in zip(got[i], want[i]))
    else:
        with open(out) as fh:
            fh.readline()
            row = fh.readline().strip().split(',')
            if len(row) < 5:
                return 2
            n0 = int(row[0])
            worst = 0
            for i in range(250):
                parts = fh.readline().strip().split(',')
                if len(parts) >= 5 and int(parts[0]) == n0 + i:
                    for c in range(3):
                        worst = max(worst, abs(int(parts[2 + c]) - want[c][i]))
    return 0 if worst <= 2.5 else 2
