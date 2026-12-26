// Compass-stable overview and a director camera. World units are metres.
// Every frame can be drawn in isolation, including after a seek or a branch.
function createTrackRenderer(canvas, track, gates) {
  const ctx = canvas.getContext("2d", {alpha: false});
  const reduced = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)");
  const pi = Math.PI, tau = 2 * pi;
  const mint = "#49f6c1", amber = "#ffbe59", ink = "#071623";
  const colours = [amber, "#ff7995", "#82b4ff", mint];
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const nodes = track.map(([d, x, z, w]) => ({d, x, y: -z, r: w / 2}));
  const first = nodes[0], last = nodes[nodes.length - 1];
  const closure = last.d + Math.hypot(first.x - last.x, first.y - last.y);
  // The final projected chord omits the vertical component of Lighthouse.
  const lap = Math.abs(closure - 879.782) < .01 ? 879.855896 : closure;
  const wrap = d => (d % lap + lap) % lap;
  const cos = Math.cos, sin = Math.sin;
  const bearing = (a, b) => Math.atan2(b.y - a.y, b.x - a.x);
  const offset = (p, s) => ({x: p.x - p.ty * s, y: p.y + p.tx * s});

  // Cubic Hermite interpolation through the measured centreline. Use a
  // common unit tangent at each joint even when node spacing varies.
  nodes.forEach((p, i) => {
    const a = nodes[(i + nodes.length - 1) % nodes.length];
    const b = nodes[(i + 1) % nodes.length];
    const prev = bearing(a, p), next = bearing(p, b);
    const angle = Math.atan2(sin(prev) + sin(next), cos(prev) + cos(next));
    p.tx = cos(angle);
    p.ty = sin(angle);
  });
  function point(d) {
    d = wrap(d);
    let lo = 0, hi = nodes.length;
    while (hi > lo + 1) {
      const mid = (lo + hi) >> 1;
      if (nodes[mid].d <= d) lo = mid;
      else hi = mid;
    }
    const a = nodes[lo], b = nodes[hi] || first;
    const len = (b.d || lap) - a.d, t = (d - a.d) / len, u = 1 - t;
    const t2 = t * t, u2 = u * u;
    const p = t2 * (3 - 2 * t), q = t * u2 * len, r = -t2 * u * len;
    const dp = 6 * t * u / len, dq = u * (1 - 3 * t), dr = t * (3 * t - 2);
    const dx = b.x - a.x, dy = b.y - a.y;
    const vx = dp * dx + dq * a.tx + dr * b.tx;
    const vy = dp * dy + dq * a.ty + dr * b.ty;
    const norm = Math.hypot(vx, vy) || 1;
    return {
      x: a.x + dx * p + q * a.tx + r * b.tx,
      y: a.y + dy * p + q * a.ty + r * b.ty,
      tx: vx / norm, ty: vy / norm, r: a.r + (b.r - a.r) * t, d
    };
  }
  const count = Math.ceil(lap), step = lap / count;
  const line = Array.from({length: count}, (_, i) => point(step * i));
  // Position comes directly from motion. Use the centreline tangent as
  // a fallback heading for stationary karts and discontinuous samples.
  function nearest(x, y) {
    let best = Infinity, closest;
    for (const p of line) {
      const dx = x - p.x, dy = y - p.y, dist = dx * dx + dy * dy;
      if (dist < best) {
        closest = p;
        best = dist;
      }
    }
    // Refine continuously so that changing sample indices in tight bends
    // doesn't cause visible steps in the camera rotation.
    let p = closest;
    for (let i = 0; i < 4; i++)
      p = point(p.d + (x - p.x) * p.tx + (y - p.y) * p.ty);
    return p;
  }

  function box(x, y, w, h, colour, radius = 0) {
    ctx.fillStyle = colour;
    if (radius) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, radius);
      ctx.fill();
    } else ctx.fillRect(x, y, w, h);
  }
  function circle(x, y, r, colour) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, tau);
    ctx.fill();
  }
  function polygon(colour, ...points) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    for (let i = 0; i < points.length; i += 2) ctx.lineTo(points[i], points[i + 1]);
    ctx.closePath();
    ctx.fill();
  }
  function text(value, x, y, size, colour) {
    ctx.fillStyle = colour;
    ctx.font = '800 ' + size + 'px system-ui,"Noto Sans CJK SC",sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(value, x, y);
  }
  function local(p, rotation) {
    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.rotate(rotation);
  }

  // The shoreline, plants and lighthouse are decorative. Seed the scenery
  // once and keep each feature fixed in the world throughout the lap.
  let randomState = 71;
  function rand() {
    randomState = (Math.imul(1664525, randomState) + 1013904223) >>> 0;
    return randomState / 4294967296;
  }
  const shore = d => {
    const a = d / lap * tau;
    return 9.8 - 1.8 * cos(11 * a) + 1.1 * sin(15 * a) + .52 * sin(49 * a);
  };
  const layers = [];
  function layer(colour) {
    const path = new Path2D();
    layers.push({path, colour});
    return path;
  }
  function loop(path, edge, reverse = false, points = line) {
    for (let i = 0; i < count; i++) {
      const p = points[reverse ? count - 1 - i : i], q = offset(p, edge(p));
      if (i) path.lineTo(q.x, q.y);
      else path.moveTo(q.x, q.y);
    }
    path.closePath();
  }
  function ribbon(colour, edge) {
    const path = layer(colour);
    loop(path, edge);
    loop(path, p => -edge(p), true);
  }
  const glints = new Path2D();
  const xs = nodes.map(p => p.x), ys = nodes.map(p => p.y);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.min(...ys), yMax = Math.max(...ys);
  const tile = 21;
  for (let y = 0; y < tile; y += .84) {
    for (let x = 4 * rand(); x < tile; x += 2 + rand() * 5) {
      const w = .36 + rand() * 1.36, h = .03 + rand() * .11;
      glints.moveTo(x - w, y);
      glints.lineTo(x, y - h);
      glints.lineTo(x + w, y);
      glints.lineTo(x, y + h);
      glints.closePath();
    }
  }
  // Use a longer chord for the distant waterline so that the shore does
  // not fold into the sand on the inside of short hairpins.
  const coast = line.map(p => {
    const a = bearing(point(p.d - 12), point(p.d + 12));
    return {...p, tx: cos(a), ty: sin(a)};
  });
  for (const [extra, colour] of [
    [6, "#27869a"], [3.8, "#32a5ad"], [2.5, "#5fcbc4"], [2.05, "#c6f4df"],
    [1.8, "#d2ad79"], [1.34, "#ebce96"], [.28, "#526d52"], [0, "#39815f"]
  ]) {
    loop(layer(colour), p => shore(p.d) + extra + extra * .09 * sin(p.d * 1.2), false, coast);
  }
  const trees = [], grasses = [];
  let grass;
  for (let d = 0; d < lap; d += .66) {
    const p = point(d);
    if (!grass || d - grass.d > 12) {
      grass = {...point(d + 6), d, blades: new Path2D(), shade: new Path2D()};
      grasses.push(grass);
    }
    for (const side of [-1, 1]) {
      const wide = side < 0 ? 21 : shore(d) - 1.2;
      if (wide < 7.1) continue;
      const q = offset(p, side * (6.8 + rand() * (wide - 6.8)));
      const patch = rand() < .6 ? grass.blades : grass.shade;
      const dir = rand() * pi, dx = .53 * cos(dir), dy = .53 * sin(dir);
      patch.moveTo(q.x + dx, q.y + dy);
      patch.quadraticCurveTo(q.x - dy * .62, q.y + dx * .62, q.x - dx, q.y - dy);
      patch.quadraticCurveTo(q.x + dy * .62, q.y - dx * .62, q.x + dx, q.y + dy);
      patch.closePath();
      if (rand() < .45 && wide > 8.5) {
        const pos = offset(p, side * (8.5 + rand() * (wide - 8.5)));
        const road = nearest(pos.x, pos.y);
        const radius = .65 + rand() * 1.35;
        if (Math.hypot(road.x - pos.x, road.y - pos.y) > radius + 6.8)
          trees.push({...pos, radius, angle: rand() * tau, dark: rand() > .5});
      }
    }
  }
  // The two kerbs follow their own arc lengths at tight turns.
  ribbon("#183b3e", p => p.r + 1.02);
  ribbon("#233341", p => p.r + .83);
  ribbon("#dadfd8", p => p.r + .65);
  ribbon("#cf5e55", p => p.r + .55);
  const blocks = layer("#f3e9d8");
  for (const side of [-1, 1]) {
    let previous = offset(first, side * (first.r + .3));
    let span = 0;
    for (let d = .4; d <= lap; d += .4) {
      const p = point(d), q = offset(p, side * (p.r + .3));
      span += Math.hypot(previous.x - q.x, previous.y - q.y);
      if (span > 1.55) {
        span -= 1.55;
        const a = point(d - .8), b = point(d);
        const v = offset(a, side * (a.r + .56)), w = offset(b, side * (b.r + .56));
        blocks.moveTo(v.x, v.y);
        blocks.lineTo(w.x, w.y);
        blocks.lineTo(b.x, b.y);
        blocks.lineTo(a.x, a.y);
        blocks.closePath();
      }
      previous = q;
    }
  }
  ribbon("#1f3040", p => p.r + .04);
  ribbon("#c6d8d7", p => p.r - .11);
  ribbon("#354655", p => p.r - .23);
  ribbon("#3b4d5e", p => p.r - .71);
  ribbon("#405263", p => p.r * .74);
  ribbon("#3b4d5e", p => p.r * .61);
  ribbon("#405263", p => p.r * .39);
  ribbon("#3b4d5e", p => p.r * .26);
  const dashes = layer("#b1c8d052");
  for (let d = 6; d < lap - 10; d += 5) {
    const a = point(d), b = point(d + 1.8);
    const p = offset(a, -.06), q = offset(b, -.06);
    const r = offset(b, .06), s = offset(a, .06);
    dashes.moveTo(p.x, p.y);
    dashes.lineTo(q.x, q.y);
    dashes.lineTo(r.x, r.y);
    dashes.lineTo(s.x, s.y);
    dashes.closePath();
  }

  // Reuse local vector silhouettes for both foliage palettes.
  const branches = new Path2D(), highlights = new Path2D();
  for (let i = 0; i < 7; i++) {
    const c = cos(tau * i / 7), s = sin(tau * i / 7);
    function leaf(path, points) {
      const [x0, y0] = points[0];
      path.moveTo(c * x0 - s * y0, c * y0 + s * x0);
      for (const [x, y] of points.slice(1)) path.lineTo(c * x - s * y, c * y + s * x);
      path.closePath();
    }
    leaf(branches, [[-.43, -.55], [-.08, -1.03], [.32, -.72], [.19, 0], [-.25, .14]]);
    leaf(highlights, [[-.43, -.55], [-.08, -1.03], [-.17, -.54], [0, -.13]]);
  }
  function tree(p) {
    local(p, p.angle);
    ctx.scale(p.radius, p.radius);
    circle(.18, .2, 1.03, "#08272559");
    circle(0, 0, 1, "#185849");
    ctx.fillStyle = p.dark ? "#247557" : "#4a9258";
    ctx.fill(branches);
    const tips = p.dark ? "#39976d" : "#71ae68";
    ctx.fillStyle = tips;
    ctx.fill(highlights);
    circle(-.03, -.04, .42, tips);
    circle(.05, -.13, .27, p.dark ? "#60ac79" : "#91c979");
    ctx.restore();
  }

  const lighthouse = offset(first, 14.7);
  function beacon(angle) {
    local(lighthouse, -angle);
    circle(0, 0, 3.4, "#c1fcf57d");
    circle(0, 0, 3.23, "#244354");
    for (let i = 0; i < 13; i++) {
      ctx.rotate(tau / 13);
      const r = 2.64 + .17 * cos(i * 2);
      circle(0, -r, .72, "#365464");
      circle(.07, -r, .6, i % 3 ? "#729296" : "#9fb5af");
    }
    circle(0, 0, 2.55, "#233e4e");
    circle(0, 0, 2.42, "#9da99c");
    circle(.18, .37, 2.05, "#233b4b90");
    circle(0, 0, 2.01, "#193443");
    for (let i = 0; i <= 28; i++) {
      const radius = 1.83 - i * .024;
      circle(0, -.081 * i, radius, (i >> 3) % 2 ? "#cc5149" : "#eae6d7");
      circle(-.27, -.081 * i, radius - .29, (i >> 3) % 2 ? "#ea6a53" : "#fff9e6");
    }
    circle(0, -2.31, 1.52, "#122d40");
    circle(0, -2.31, 1.38, "#58717d");
    circle(0, -2.31, 1.16, "#182e43");
    circle(0, -2.85, .98, "#ffcc76");
    box(-.69, -3.48, .16, 1.38, ink);
    box(.53, -3.48, .16, 1.38, ink);
    box(-.09, -3.48, .18, 1.54, ink);
    circle(0, -3.5, 1.21, "#902f37");
    circle(-.04, -3.62, 1.13, "#ec5b48");
    polygon("#ff8862", -1.13, -3.68, -.76, -4.46, .12, -4.72, 0, -3.8);
    circle(0, -3.85, .26, "#ffe9bd");
    ctx.restore();
  }

  function finish() {
    local(first, bearing(first, point(1)) + pi / 2);
    const w = first.r * 2 - .46, tile = w / 24;
    box(-w / 2, -tile, w, tile * 2, "#162531");
    for (let i = 0; i < 24; i++)
      box(-w / 2 + i * tile, (i % 2 - 1) * tile, tile, tile, "#f3f4e8");
    for (const [x, y] of [[-.75, 2.2], [2.25, 3.7], [-2.25, 5.2], [.75, 6.7]]) {
      const paint = "#c1d2dc77";
      box(x - 1, y - 1, 2, .1, paint);
      for (const s of [-1, 1]) box(x + s - .05, y - 1, .1, .61, paint);
    }
    for (const s of [-1, 1]) {
      box(s * (first.r + .5) - .69, -1, 1.38, 2, ink, .23);
      for (let i = -1; i <= 1; i++) circle(s * (first.r + .5), i * .53, .21, mint);
    }
    ctx.restore();
  }

  const markers = gates.map(g => point(g.m));
  function marker(p, index, active, angle, scale) {
    const tone = active ? amber : "#78a29e";
    const rot = Math.atan2(p.ty, p.tx) + pi / 2;
    local(p, rot);
    const w = p.r * 2;
    if (active) {
      const band = ctx.createLinearGradient(0, 0, 0, 3.6);
      band.addColorStop(0, "#ffba505c");
      band.addColorStop(1, "#ffba5000");
      box(-p.r, 0, w, 3.6, band);
      for (let j = -3; j <= 3; j++) {
        const x = j * 1.42;
        polygon("#ffda9499", x - .49, 1, x, .57, x + .49, 1, x + .49, 1.26, x, .83, x - .49, 1.26);
      }
    }
    box(-p.r, -.1, w, .2, tone);
    for (const side of [-1, 1]) {
      const x = (p.r + .71) * side;
      box(x - .67, -1.45, 1.34, 2.9, ink, .22);
      for (const dy of [-1.08, 1.08]) box(x - .5, dy - .13, 1, .26, tone, .06);
      local({x, y: 0}, -angle - rot);
      const r = Math.max(9 / scale, .8);
      circle(0, 0, r + .15, ink);
      circle(0, 0, r, tone);
      ctx.scale(1 / scale, 1 / scale);
      text(index + 1, 0, 0, r * 1.3 * scale, ink);
      ctx.restore();
    }
    ctx.restore();
  }

  // Illustrative racing karts. Front wheel, brake and nitro effects use
  // only the selected driver's recorded controls.
  function kart(p, i, scale, frame) {
    const me = i === 3, colour = colours[i], flags = me ? frame[5] : 0;
    const unit = me ? Math.max(scale / 10, .99) : Math.max(scale / 12.2, .84);
    local(p, p.facing);
    ctx.scale(unit, unit);
    if (me) {
      const halo = ctx.createRadialGradient(0, 0, 5, 0, 0, 22);
      halo.addColorStop(0, "#49f6c18a");
      halo.addColorStop(1, "#49f6c100");
      circle(0, 0, 22, halo);
    }
    for (const s of [-1, 1]) {
      const x = s * 4.2;
      if (flags & 1) {
        const flare = 24 + 3.4 * sin(frame[0] * 53 + s);
        polygon("#4be7ffbf", x - 2, 10, x + 2, 10, x + 1.7, 18, x, flare, x - 1.7, 18);
        polygon("#ddfff4", x - 1.4, 10, x + 1.4, 10, x, flare - 5);
      }
    }
    box(-8.7, -10, 18.5, 25.1, "#02132090", 4.5);
    box(-6.4, -11, 12.8, 23, ink, 3.5);
    for (const s of [-1, 1]) {
      const x = s * 7.5;
      for (const front of [true, false]) {
        local({x, y: front ? -6.9 : 7.1}, front && me ? .42 * frame[15] : 0);
        box(-2.3, -4.3, 4.6, 8.6, "#07131e", 1.25);
        box(-1.5, -3.65, 3, 7.3, "#253140", .68);
        box(-1.28, -2.9, 2.56, .72, "#687582");
        ctx.restore();
      }
      box(x - 1.98, -2.6, 3.96, 5.8, colour, .9);
      box(x - 1.98, 1.7, 3.96, 1.5, "#0c233f7a", .8);
    }
    box(-8.25, -13.2, 16.5, 4, ink, 1.1);
    box(-7.65, -12.6, 15.3, 2.5, colour, .82);
    polygon(colour, -5.44, -5, -2.75, -12, 2.75, -12, 5.44, -5, 4, 9, -4, 9);
    polygon("#f9fff4", -1.13, -12.6, 1.13, -12.6, 1.65, -5, -1.65, -5);
    box(-8.8, 8.8, 17.6, 4.5, ink, 1);
    box(-8.15, 9.45, 16.3, 2.7, colour, .68);
    box(-6.5, 9.6, 13, .69, "#ffffffaa");
    if (flags & 8) {
      for (const s of [-1, 1]) box(s * 5.5 - 2, 11, 4, 2.2, "#ff4c45", .8);
    }
    circle(0, 1.18, 6.24, ink);
    circle(0, .96, 5.36, colour);
    circle(-.3, .78, 4.85, "#ffffff59");
    if (me) {
      box(-4.78, -3, 9.56, 3.38, "#143143", 1.5);
      box(-3.1, -2.56, 6.16, .8, "#a1ffeb", .35);
      circle(-1.52, 2.04, 1.39, "#ffffffa8");
    } else {
      local({x: 0, y: 1}, -p.facing);
      text("ABC"[i], 0, 0, 8.9, ink);
      ctx.restore();
    }
    ctx.restore();
  }

  function driverTag(cars, english, scale) {
    const p = cars[3], r = clamp(scale / 20, .85, 1.1);
    const gap = Math.max(19, scale * 1.6);
    // Prefer the trailing side but keep the label off close rivals.
    let penalty = Infinity, x, y;
    for (const [dx, dy] of [[-.6, 1], [0, 1], [0, -1], [-1.3, 0], [1.3, 0]]) {
      const xx = p.x + dx * (gap + 17 * r), yy = p.y + dy * (gap + 15 * r);
      let overlap = 0;
      for (const car of cars) {
        const w = Math.max(0, 24 * r + gap - Math.abs(car.x - xx));
        const h = Math.max(0, 11 * r + gap - Math.abs(car.y - yy));
        overlap += w * h;
      }
      if (overlap < penalty) {
        x = xx; y = yy; penalty = overlap;
      }
    }
    local({x, y}, 0);
    ctx.scale(r, r);
    local({x: 0, y: 0}, Math.atan2(p.y - y, p.x - x) - pi / 2);
    const base = y === p.y ? 23 : 11;
    polygon(mint, -6, base - 4, 6, base - 4, 0, base + 9);
    ctx.restore();
    box(-23, -11, 46, 22, mint, 5);
    text(english ? "YOU" : "我方", 0, -.4, 13, ink);
    ctx.restore();
  }

  function overview(cars, d, gate, english, width, height) {
    const size = clamp(Math.min(width * .22, height * .33), 68, 148);
    const pad = clamp(size * .1, 7, 14), bar = clamp(size * .24, 24, 31);
    const sx = (size - 2 * pad) / Math.max(xMax - xMin, yMax - yMin);
    const next = gate < gates.length;
    const target = next ? gates[gate].m : lap;
    // The simulator resets distance on the tick that crosses the finish.
    const distance = !next && d < lap / 2 ? lap : clamp(d, 0, lap);
    local({x: pad, y: pad}, 0);
    box(0, 0, size, size + bar, "#061420e6", 10);
    box(0, size - .5, size, 1, "#caddeb35");
    local({x: size / 2, y: size / 2}, 0);
    ctx.scale(sx, sx);
    ctx.translate(-(xMax + xMin) / 2, -(yMax + yMin) / 2);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    function section(from, to, tone) {
      const a = point(from), b = point(to);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      for (let i = Math.ceil(from / step); i < count && i * step < to; i += 3)
        ctx.lineTo(line[i].x, line[i].y);
      ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = tone;
      ctx.lineWidth = clamp(size * .022, 1.75, 3.3) / sx;
      ctx.stroke();
    }
    section(0, lap, "#617d93");
    section(0, distance, "#4ec5ae");
    if (target > distance) section(distance, target, amber);
    for (const p of markers) circle(p.x, p.y, (size * .01 + 1) / sx, "#d9e9ef");
    const m = markers[gate] || first;
    const radius = clamp(size * .034, 3, 5.2) / sx;
    circle(m.x, m.y, radius * 1.45, ink);
    circle(m.x, m.y, radius * 1.13, amber);
    circle(m.x, m.y, radius * .56, ink);
    cars.forEach((car, i) => {
      const x = car.worldX, y = car.worldY;
      circle(x, y, radius * (i === 3 ? 1.42 : 1), ink);
      circle(x, y, radius * (i === 3 ? 1.08 : .78), colours[i]);
    });
    ctx.restore();
    const y = size + bar / 2;
    const name = next ? (english ? "G" + (gate + 1) : (gate + 1) + "号门") : (english ? "FIN" : "终点");
    const font = clamp(size * .13, 10, 14);
    text(name, size * .23, y, font, amber);
    text(Math.round(Math.max(0, target - distance)) + " m", size * .69, y, font, "#f3f9fc");
    ctx.restore();
  }

  return function draw(frame, gate, english) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height || !frame) return;
    const dpr = Math.min(globalThis.devicePixelRatio || 1, 2);
    const w = Math.round(width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
    box(0, 0, width, height, "#18657b");
    const cars = colours.map((_, i) => {
      const worldX = frame[7 + 2 * i], worldY = -frame[8 + 2 * i];
      return {worldX, worldY, path: nearest(worldX, worldY)};
    });
    const me = cars[3], p = me.path;
    const fixed = reduced?.matches;
    const heading = bearing(point(p.d - 14), point(p.d + 18));
    const angle = fixed ? 0 : -pi / 3 - heading;
    const scale = Math.min(width / 35, height / 25);
    const ax = width * (fixed ? .54 : .4), ay = height * (fixed ? .51 : .63);
    const cx = me.worldX + clamp((p.x - me.worldX) * .45, -2, 2);
    const cy = me.worldY + clamp((p.y - me.worldY) * .45, -2, 2);
    const view = Math.hypot(width * .61, height * .64) / scale + 3;
    const u = cos(angle) * scale, v = sin(angle) * scale;
    function visible(p, radius) {
      const x = ax + (p.x - cx) * u - (p.y - cy) * v;
      const y = ay + (p.x - cx) * v + (p.y - cy) * u;
      const pad = scale * radius;
      return x >= -pad && x <= width + pad && y >= -pad && y <= height + pad;
    }
    local({x: ax, y: ay}, angle);
    ctx.scale(scale, scale);
    ctx.translate(-cx, -cy);
    ctx.fillStyle = "#268198";
    for (let x = Math.floor((cx - view) / tile) * tile; x < cx + view; x += tile) {
      for (let y = Math.floor((cy - view) / tile) * tile; y < cy + view; y += tile) {
        if (!visible({x: x + tile / 2, y: y + tile / 2}, tile * .8)) continue;
        ctx.save();
        ctx.translate(x, y);
        ctx.fill(glints);
        ctx.restore();
      }
    }
    for (const layer of layers) {
      ctx.fillStyle = layer.colour;
      ctx.fill(layer.path);
    }
    for (const field of grasses) {
      if (Math.hypot(field.x - cx, field.y - cy) > view + 22) continue;
      ctx.fillStyle = "#4c9370";
      ctx.fill(field.blades);
      ctx.fillStyle = "#276b56";
      ctx.fill(field.shade);
    }
    for (const p of trees) if (visible(p, p.radius * 1.4)) tree(p);
    if (visible(lighthouse, 5)) beacon(angle);
    if (visible(first, 10)) finish();
    markers.forEach((p, i) => {
      if (visible(p, 9)) marker(p, i, i === gate, angle, scale);
    });
    ctx.restore();
    cars.forEach((car, i) => {
      const x = car.worldX - cx, y = car.worldY - cy;
      car.x = ax + x * u - y * v;
      car.y = ay + x * v + y * u;
      if (!visible({x: car.worldX, y: car.worldY}, 4)) return;
      // Motion vectors refer to adjacent recorded samples in the current
      // branch. They describe travel direction, not simulator body yaw.
      const dx = frame.travel?.[2 * i], dy = -frame.travel?.[2 * i + 1];
      const dist = Math.hypot(dx, dy);
      const direction = dist > .15 && dist < 8
        ? Math.atan2(dy, dx) : Math.atan2(car.path.ty, car.path.tx);
      car.facing = angle + direction + pi / 2;
      kart(car, i, scale, frame);
    });
    driverTag(cars, english, scale);
    overview(cars, frame[3], gate, english, width, height);
  };
}
