"""Progress display with an ETA, without extra dependencies.

Two styles:

- ``bar``: one line redrawn in place on a terminal, e.g.
  ``hypotheses  42%|########          | 76/180 [01:12<01:39] 1234 candidates``
- ``log``: a plain line every ``interval`` seconds (and at the end), for log files, ``nohup`` and batch jobs.

``auto`` picks ``bar`` when the stream is a terminal and ``log`` otherwise; ``off`` prints nothing.
Progress goes to stderr, so the results and summaries on stdout stay clean.
"""
import math
import shutil
import sys
import time

MODES = ('auto', 'bar', 'log', 'off')


def fmt_time(s):
    """Seconds as m:ss or h:mm:ss."""
    if s is None or not math.isfinite(s):
        return '?'
    s = round(s)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f'{h}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


def resolve_mode(mode, file=None):
    if mode in (None, False):
        return 'off'
    if mode is True:
        mode = 'auto'
    if mode not in MODES:
        raise ValueError(f'progress mode must be one of {MODES}, got {mode!r}')
    if mode == 'auto':
        f = file or sys.stderr
        return 'bar' if getattr(f, 'isatty', lambda: False)() else 'log'
    return mode


class Progress:
    """Progress of `total` units of work. `update` takes the amount done so far (it may be fractional).

    Args:
        total: amount of work (e.g. number of hypotheses, windows or fit iterations).
        desc: label shown in front.
        mode: 'auto', 'bar', 'log' or 'off' (None/False mean 'off').
        file: stream, default stderr.
        interval: seconds between lines in 'log' mode (bar mode redraws at most 5 times a second).
        unit: shown after the counts in log mode.
    """

    def __init__(self, total, desc='', mode='auto', file=None, interval=30.0, unit=''):
        self.file = file or sys.stderr
        self.mode = resolve_mode(mode, self.file)
        self.total = max(float(total), 1e-12)
        self.ntotal = total
        self.desc = desc
        self.interval = 0.2 if self.mode == 'bar' else float(interval)
        self.unit = unit
        self.t0 = time.time()
        self.last = -1e18
        self.done = 0.0
        self.info = ''
        self.closed = False
        if self.mode == 'log':
            self._emit(f'{desc}: started, {total} {unit}'.rstrip())

    @property
    def enabled(self):
        return self.mode != 'off'

    def eta(self):
        el = time.time() - self.t0
        if self.done <= 0:
            return None
        return el*(self.total - self.done)/self.done

    def update(self, done=None, info=None, force=False):
        """Set the amount done (None keeps it) and the text after the counts; redraw if due."""
        if done is not None:
            self.done = min(float(done), self.total)
        if info is not None:
            self.info = info
        if self.mode == 'off' or self.closed:
            return
        now = time.time()
        if force or now - self.last >= self.interval:
            self.last = now
            self._draw()

    def advance(self, n=1, info=None):
        self.update(self.done + n, info)

    def _counts(self):
        d = self.done
        dn = int(d) if abs(d - round(d)) < 1e-9 or d >= self.total else round(d, 1)
        return f'{dn}/{self.ntotal}'

    def _line(self, final=False):
        el = time.time() - self.t0
        frac = self.done/self.total
        tail = f'[{fmt_time(el)}' + ('' if final else f'<{fmt_time(self.eta())}') + ']'
        info = f' {self.info}' if self.info else ''
        if self.mode == 'bar':
            width = shutil.get_terminal_size((100, 20)).columns
            head = f'{self.desc} {100*frac:3.0f}%|'
            rest = f'| {self._counts()} {tail}{info}'
            nbar = 25 if width >= 80 else 10        # fixed, so the bar does not jump; long info is cut
            fill = frac*nbar
            bar = '#'*int(fill) + ('>' if 0 < fill < nbar and int(fill) < nbar else '')
            line = (head + bar.ljust(nbar) + rest)[:width - 1]
            return line
        eta = '' if final else f', ETA {fmt_time(self.eta())}'
        info = f' | {self.info}' if self.info else ''
        return (f'{self.desc}: {self._counts()} {self.unit}'.rstrip()
                + f' ({100*frac:.0f}%), elapsed {fmt_time(el)}{eta}{info}')

    def _draw(self, final=False):
        line = self._line(final)
        if self.mode == 'bar':
            self.file.write('\r' + line + '\x1b[K' + ('\n' if final else ''))
            self.file.flush()
        else:
            self._emit(line)

    def _emit(self, line):
        self.file.write(line + '\n')
        self.file.flush()

    def write(self, msg):
        """Print a message without garbling the bar."""
        if self.mode == 'bar' and not self.closed:
            self.file.write('\r\x1b[K')
            print(msg, flush=True)
            self._draw()
        else:
            print(msg, flush=True)

    def close(self, info=None):
        """Draw the final state (done = total) once."""
        if self.closed:
            return
        self.done = self.total
        if info is not None:
            self.info = info
        if self.mode != 'off':
            self._draw(final=True)
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        elif self.mode == 'bar' and not self.closed:
            self.file.write('\n')
            self.closed = True
        return False
