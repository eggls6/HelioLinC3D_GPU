/* HelioLinC3D_GPU home-page animation: a simulated LSST field over six nights, linked by HelioLinC3D_GPU.
   Data: docs/assets/linking-animation.json (examples/animation/make_animation_data.py). No dependencies. */
(function () {
  'use strict';

  var C = {
    bg: '#070d1a', grid: 'rgba(196,233,245,0.10)', ccd: 'rgba(196,233,245,0.22)', ccdOn: 'rgba(255,95,5,0.95)',
    star: '#cfd8e6', dot: '#ffffff', fd: 'rgba(255,255,255,0.55)', text: '#ffffff', sub: '#c4e9f5',
    orange: '#ff5f05', blue: '#13294b'
  };
  var SCENES = [                        // name, duration [ms]
    ['intro', 2600], ['survey', 4200], ['blink', 5200], ['nights', 5200], ['sweep', 7600], ['linked', 6500]
  ];
  var TOTAL = SCENES.reduce(function (s, x) { return s + x[1]; }, 0);

  function hue(o) { return 'hsl(' + ((o * 137.508) % 360).toFixed(1) + ',85%,62%)'; }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function ease(x) { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); }
  function mulberry(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

  function Anim(root, data) {
    this.root = root; this.d = data;
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', 'Animation: a simulated LSST field observed on six nights; HelioLinC3D_GPU ' +
      'guesses heliocentric distances and links ' + data.stats.n_linked + ' asteroids with no false links.');
    root.appendChild(this.canvas);
    var bar = document.createElement('div'); bar.className = 'hl-anim__bar';
    this.btn = document.createElement('button'); this.btn.type = 'button'; this.btn.className = 'hl-anim__btn';
    this.scrub = document.createElement('input'); this.scrub.type = 'range'; this.scrub.min = 0; this.scrub.max = TOTAL;
    this.scrub.step = 10; this.scrub.className = 'hl-anim__scrub'; this.scrub.setAttribute('aria-label', 'Animation time');
    bar.appendChild(this.btn); bar.appendChild(this.scrub); root.appendChild(bar);
    var self = this;
    this.btn.addEventListener('click', function () { self.playing ? self.pause() : self.play(); });
    this.scrub.addEventListener('input', function () { self.t = +self.scrub.value; self.pause(); self.draw(); });
    this.prep();
    this.t = 0; this.playing = false;
    window.addEventListener('resize', function () { self.resize(); self.draw(); });
    this.resize();
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduce) { this.t = TOTAL - 1; this.pause(); this.draw(); }
    else if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting && !self.started) { self.started = true; self.play(); } });
      }, { threshold: 0.35 }).observe(this.canvas);
      this.draw();
    } else { this.play(); }
  }

  Anim.prototype.prep = function () {
    var self0 = this;
    var d = this.d, n = d.det.xi.length, i;
    this.ccds = []; for (i = 0; i < d.ccds.length; i += 3) this.ccds.push([d.ccds[i], d.ccds[i + 1], d.ccds[i + 2]]);
    this.stars = []; for (i = 0; i < d.stars.length; i += 3) this.stars.push([d.stars[i], d.stars[i + 1], d.stars[i + 2]]);
    this.byNight = {};
    for (i = 0; i < n; i++) {
      var k = d.det.night[i]; (this.byNight[k] = this.byNight[k] || []).push(i);
    }
    this.nightKeys = Object.keys(this.byNight).map(Number).sort(function (a, b) { return a - b; });
    // blink target: a real object with both visits of night 0 on the focal plane, nearest the centre
    var best = null, bd = 1e9, pairs = {};
    for (i = 0; i < n; i++) if (d.det.night[i] === 0 && d.det.o[i] >= 0) {
      var o = d.det.o[i]; (pairs[o] = pairs[o] || {})[d.det.visit[i]] = i;
    }
    Object.keys(pairs).forEach(function (o) {
      var p = pairs[o]; if (p[0] === undefined || p[1] === undefined) return;
      var r = Math.hypot(d.det.xi[p[0]] - 0.4, d.det.eta[p[0]] - 0.3); if (r < bd) { bd = r; best = p; }
    });
    this.blink = best;
    var cl = d.collapse, seen = {}; this.nArrow = cl.o.length; this.nPile = 0;
    cl.o.forEach(function (o) { if (o >= 0 && !seen[o]) { seen[o] = 1; self0.nPile++; } });
    var rnd = mulberry(11); this.zstars = [];
    for (i = 0; i < 70; i++) this.zstars.push([rnd(), rnd(), Math.pow(rnd(), 3)]);
  };

  Anim.prototype.resize = function () {
    var w = this.root.clientWidth || 800, h = Math.round(w * 9 / 16), dpr = window.devicePixelRatio || 1;
    this.canvas.style.width = w + 'px'; this.canvas.style.height = h + 'px';
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
    this.ctx = this.canvas.getContext('2d'); this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.W = w; this.H = h;
    var s = h * 0.92; this.field = { x: (h - s) / 2, y: (h - s) / 2, s: s, half: 5.6 };
  };

  Anim.prototype.play = function () {
    var self = this; this.playing = true; this.btn.textContent = '❚❚ Pause'; this.last = null;
    var step = function (ts) {
      if (!self.playing) return;
      if (self.last !== null) self.t = (self.t + (ts - self.last)) % TOTAL;
      self.last = ts; self.scrub.value = self.t; self.draw(); requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  Anim.prototype.pause = function () { this.playing = false; this.btn.textContent = '▶ Play'; };

  // sky coordinates -> canvas (xi increases to the left, as on the sky)
  Anim.prototype.sx = function (xi) { var f = this.field; return f.x + f.s * (0.5 - xi / (2 * f.half)); };
  Anim.prototype.sy = function (eta) { var f = this.field; return f.y + f.s * (0.5 - eta / (2 * f.half)); };

  Anim.prototype.drawFrame = function (alpha) {
    var c = this.ctx, f = this.field, self = this;
    c.save(); c.globalAlpha = alpha;
    c.strokeStyle = C.grid; c.lineWidth = 1; c.strokeRect(f.x, f.y, f.s, f.s);
    this.d.tiles.forEach(function (t) { self.drawCamera(t, C.ccd, 0.7); });
    c.restore();
  };
  Anim.prototype.drawCamera = function (t, col, lw) {
    var c = this.ctx, self = this; c.strokeStyle = col; c.lineWidth = lw;
    this.ccds.forEach(function (r) {
      var x0 = self.sx(t[0] + r[0] + r[2]), y0 = self.sy(t[1] + r[1] + r[2]);
      c.strokeRect(x0, y0, self.sx(t[0] + r[0]) - x0, self.sy(t[1] + r[1]) - y0);
    });
  };
  Anim.prototype.dots = function (idx, color, rad, filter) {
    var c = this.ctx, d = this.d.det, i, k; c.fillStyle = color;
    for (k = 0; k < idx.length; k++) {
      i = idx[k]; if (filter && !filter(i)) continue;
      c.beginPath(); c.arc(this.sx(d.xi[i]), this.sy(d.eta[i]), rad, 0, 6.2832); c.fill();
    }
  };
  Anim.prototype.caption = function (title, body, extra) {
    var c = this.ctx, x = this.field.x + this.field.s + this.H * 0.06, w = this.W - x - this.H * 0.05;
    var fs = Math.max(12, Math.round(this.H * 0.045));
    c.fillStyle = C.orange; c.font = '700 ' + fs + 'px Roboto, system-ui, sans-serif';
    var y = this.wrap(title, x, this.H * 0.16, w, fs * 1.25);
    c.fillStyle = C.text; c.font = '400 ' + Math.round(fs * 0.72) + 'px Roboto, system-ui, sans-serif';
    y = this.wrap(body, x, y + fs * 0.6, w, fs * 1.0);
    if (extra) extra(x, y + fs * 0.8, w, fs);
  };
  Anim.prototype.wrap = function (text, x, y, w, lh) {
    var c = this.ctx, words = text.split(' '), line = '';
    for (var n = 0; n < words.length; n++) {
      var test = line ? line + ' ' + words[n] : words[n];
      if (c.measureText(test).width > w && line) { c.fillText(line, x, y); line = words[n]; y += lh; }
      else line = test;
    }
    c.fillText(line, x, y); return y + lh;
  };

  Anim.prototype.draw = function () {
    var c = this.ctx, t = this.t, k = 0, t0 = 0;
    while (k < SCENES.length - 1 && t >= t0 + SCENES[k][1]) { t0 += SCENES[k][1]; k++; }
    var p = (t - t0) / SCENES[k][1];
    c.fillStyle = C.bg; c.fillRect(0, 0, this.W, this.H);
    this['scene_' + SCENES[k][0]](p);
    // global fade at loop boundary
    var edge = Math.min(t, TOTAL - t);
    if (edge < 350) { c.fillStyle = 'rgba(7,13,26,' + (1 - edge / 350) + ')'; c.fillRect(0, 0, this.W, this.H); }
  };

  Anim.prototype.scene_intro = function (p) {
    this.drawFrame(ease(p * 2));
    var s = this.d.stats;
    this.caption('A simulated LSST field',
      'Nine pointings of Rubin’s 3.5° camera, revisited on six nights over twelve days. ' +
      s.n_det.toLocaleString() + ' detections: ' + s.n_obj + ' asteroids hide among ' +
      s.n_false.toLocaleString() + ' false detections.');
  };

  Anim.prototype.scene_survey = function (p) {
    var d = this.d, c = this.ctx, self = this, nt = d.tiles.length, k = Math.min(nt - 1, Math.floor(p * nt));
    this.drawFrame(1);
    // stars in visited tiles
    c.fillStyle = C.star;
    this.stars.forEach(function (s) {
      for (var j = 0; j <= k; j++) {
        var t = d.tiles[j];
        if (Math.abs(s[0] - t[0]) < 1.75 && Math.abs(s[1] - t[1]) < 1.75) {
          c.globalAlpha = 0.25 + 0.6 * s[2]; c.beginPath(); c.arc(self.sx(s[0]), self.sy(s[1]), 0.6 + 1.6 * s[2], 0, 6.2832);
          c.fill(); break;
        }
      }
    });
    c.globalAlpha = 1;
    this.dots(this.byNight[0], C.dot, 1.6, function (i) { return d.det.visit[i] === 0 && d.det.tile[i] <= k; });
    this.drawCamera(d.tiles[k], C.ccdOn, 1.2);
    this.caption('Night 1: the camera sweeps the field',
      'Each 30-second exposure covers 189 CCDs. Difference imaging subtracts a template of the static sky; ' +
      'what is left are things that changed: asteroids, variable stars and artefacts.');
  };

  Anim.prototype.scene_blink = function (p) {
    var c = this.ctx, d = this.d.det, b = this.blink, f = this.field;
    if (!b) return;
    var cx = d.xi[b[0]], cy = d.eta[b[0]], dx = d.xi[b[1]] - cx, dy = d.eta[b[1]] - cy;
    var span = Math.max(0.05, 4.5 * Math.hypot(dx, dy));        // zoom box [deg]
    var mx = cx + dx / 2, my = cy + dy / 2;
    var X = function (xi) { return f.x + f.s * (0.5 - (xi - mx) / span); };
    var Y = function (eta) { return f.y + f.s * (0.5 - (eta - my) / span); };
    c.strokeStyle = C.ccdOn; c.lineWidth = 1.5; c.strokeRect(f.x, f.y, f.s, f.s);
    var vis = Math.floor(p * 10) % 2, diff = p > 0.62;
    if (!diff) {
      c.fillStyle = C.star;
      this.zstars.forEach(function (s) {
        c.globalAlpha = 0.35 + 0.65 * s[2]; c.beginPath();
        c.arc(f.x + f.s * s[0], f.y + f.s * s[1], 1.2 + 5 * s[2], 0, 6.2832); c.fill();
      });
      c.globalAlpha = 1;
    }
    c.fillStyle = C.dot; c.shadowColor = C.orange; c.shadowBlur = 12;
    var i = diff ? null : b[vis];
    if (diff) {
      [0, 1].forEach(function (v) { c.beginPath(); c.arc(X(d.xi[b[v]]), Y(d.eta[b[v]]), 5, 0, 6.2832); c.fill(); });
      c.shadowBlur = 0; c.strokeStyle = C.orange; c.lineWidth = 2.5; c.beginPath();
      c.moveTo(X(d.xi[b[0]]), Y(d.eta[b[0]])); c.lineTo(X(d.xi[b[1]]), Y(d.eta[b[1]])); c.stroke();
    } else { c.beginPath(); c.arc(X(d.xi[i]), Y(d.eta[i]), 5, 0, 6.2832); c.fill(); }
    c.shadowBlur = 0;
    c.fillStyle = C.sub; c.font = '400 ' + Math.round(this.H * 0.03) + 'px Roboto, system-ui, sans-serif';
    c.fillText((span * 60).toFixed(1) + '′ × ' + (span * 60).toFixed(1) + '′, visit ' + (diff ? '1 + 2' : vis + 1),
      f.x + 8, f.y + f.s - 10);
    this.caption(diff ? 'Two detections make a tracklet' : 'Blinking: stars stay, asteroids move',
      diff ? 'Without the stars, the pair of detections from the same night gives a position and a direction of motion: ' +
             'a tracklet. But a tracklet alone is far too short to tell the orbit.'
           : 'Zooming into one CCD and switching between the two visits taken about 30 minutes apart. ' +
             'The asteroid shifts against the fixed stars.');
  };

  Anim.prototype.scene_nights = function (p) {
    var self = this, keys = this.nightKeys, shown = Math.min(keys.length, 1 + Math.floor(p * keys.length * 1.05));
    this.drawFrame(0.6);
    keys.slice(0, shown).forEach(function (n, j) {
      var a = j === shown - 1 ? 1 : 0.55;
      self.ctx.globalAlpha = a; self.dots(self.byNight[n], C.dot, 1.3); self.ctx.globalAlpha = 1;
    });
    var nn = this.d.nights[Math.max(0, shown - 1)];
    this.caption('Night ' + shown + ' of 6  (day ' + nn + ')',
      'Every night adds more dots, and none of them carries a label. Most are noise. Which ones belong ' +
      'to the same asteroid? Trying every combination would take forever.');
  };

  Anim.prototype.scene_sweep = function (p) {
    var c = this.ctx, f = this.field, cl = this.d.collapse, self = this, n = this.nArrow;
    var u = ease((p - 0.12) / 0.55), colour = p > 0.72;
    this.drawFrame(0.45);
    c.save(); c.beginPath(); c.rect(f.x, f.y, f.s, f.s); c.clip();
    c.globalCompositeOperation = 'lighter';
    for (var j = 0; j < n; j++) {
      var o = cl.o[j], x = cl.a[2 * j] + u * (cl.b[2 * j] - cl.a[2 * j]),
          y = cl.a[2 * j + 1] + u * (cl.b[2 * j + 1] - cl.a[2 * j + 1]);
      c.fillStyle = o < 0 ? 'rgba(255,95,5,0.9)' : (colour ? hue(o) : 'rgba(255,255,255,0.55)');
      c.beginPath(); c.arc(self.sx(x), self.sy(y), o < 0 ? 2.2 : 1.7, 0, 6.2832); c.fill();
    }
    c.restore();
    this.caption('Guess the distance, move everything to one moment',
      'Each tracklet is one dot. Assuming the asteroid is r = ' + cl.r.toFixed(1) + ' au from the Sun turns it into a ' +
      '3-D position and velocity, which is moved along its orbit to a common time. The tracklets of one asteroid, six ' +
      'nights apart, land on top of each other. This is repeated for many guesses of distance and radial speed.',
      function (x, y, w, fs) {
        c.fillStyle = C.sub; c.font = '700 ' + Math.round(fs * 0.8) + 'px Roboto, system-ui, sans-serif';
        c.fillText(u < 1 ? 'Tracklets: ' + n.toLocaleString() : 'Pile-ups: ' + self.nPile + ' asteroids', x, y + fs * 0.4);
      });
  };

  Anim.prototype.scene_linked = function (p) {
    var c = this.ctx, d = this.d, self = this, all = [], s = d.stats;
    this.drawFrame(0.6);
    this.nightKeys.forEach(function (n) { all = all.concat(self.byNight[n]); });
    c.globalAlpha = 1 - 0.8 * ease(p * 3);
    this.dots(all, C.dot, 1.2, function (i) { return d.det.o[i] < 0; });
    c.globalAlpha = 1;
    var m = Math.round(ease(p * 1.6) * d.tracks.length);
    d.tracks.slice(0, m).forEach(function (tr) {
      c.strokeStyle = hue(tr.o); c.fillStyle = hue(tr.o); c.lineWidth = 1.6; c.beginPath();
      for (var j = 0; j < tr.p.length; j += 2) {
        var x = self.sx(tr.p[j]), y = self.sy(tr.p[j + 1]); j ? c.lineTo(x, y) : c.moveTo(x, y);
      }
      c.stroke();
      for (var q = 0; q < tr.p.length; q += 2) { c.beginPath(); c.arc(self.sx(tr.p[q]), self.sy(tr.p[q + 1]), 1.8, 0, 6.2832); c.fill(); }
    });
    this.caption('Linked: ' + m + ' asteroids',
      'Each pile-up becomes a candidate. A full orbit fit to its detections keeps the real ones. Result: ' +
      s.n_linked + ' asteroids linked across six nights, ' + s.n_impure + ' false links, and ' +
      s.n_false.toLocaleString() + ' false detections left out. LSST does this every night, for the whole sky.');
  };

  function boot() {
    var els = document.querySelectorAll('.hl-anim[data-src]');
    Array.prototype.forEach.call(els, function (el) {
      if (el.dataset.ready) return; el.dataset.ready = '1';
      fetch(el.dataset.src).then(function (r) { return r.json(); })
        .then(function (data) { new Anim(el, data); })
        .catch(function () { el.textContent = 'Animation data could not be loaded.'; });
    });
  }
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(boot);
  else if (document.readyState !== 'loading') boot(); else document.addEventListener('DOMContentLoaded', boot);
})();
