// Interactive 60fps 3D cab-view & side-mirror renderer + FastAPI player client.

const $ = (id) => document.getElementById(id);

const REAR = -11.4;
const CAB_NOSE = 4.65;
const TRAILER_AXLE = 8.75;
const CENTER = 16.0;
const ENTRANCE = 38.0;
const TARGET = 56.0;
const NEAR = 0.25;

const SUN = (() => {
  const v = [-0.45, -0.35, 0.82];
  const m = Math.hypot(...v);
  return v.map((x) => x / m);
})();

function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ];
}

function shade(hex, normal, ambient = 0.62, diffuse = 0.38) {
  const rgb = hexToRgb(hex);
  const ndotl = Math.max(0, normal[0] * SUN[0] + normal[1] * SUN[1] + normal[2] * SUN[2]);
  const f = ambient + diffuse * ndotl;
  const r = Math.min(255, Math.round(rgb[0] * f));
  const g = Math.min(255, Math.round(rgb[1] * f));
  const b = Math.min(255, Math.round(rgb[2] * f));
  return `rgb(${r},${g},${b})`;
}

function flatQuad(x0, y0, x1, y1, z, color) {
  return {
    pts: [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
    n: [0, 0, 1],
    fill: color,
    outline: null,
  };
}

function boxQuads(x0, y0, z0, x1, y1, z1, color, opts = {}) {
  const topColor = opts.topColor || color;
  const faces = opts.faces || ["x-", "x+", "y-", "y+", "z+"];
  const outline = opts.outline || null;
  const defs = {
    "x-": { pts: [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], n: [-1, 0, 0], c: color },
    "x+": { pts: [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], n: [1, 0, 0], c: color },
    "y-": { pts: [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], n: [0, -1, 0], c: color },
    "y+": { pts: [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], n: [0, 1, 0], c: color },
    "z+": { pts: [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], n: [0, 0, 1], c: topColor },
  };
  return faces.map((k) => ({
    pts: defs[k].pts,
    n: defs[k].n,
    fill: shade(defs[k].c, defs[k].n),
    outline,
  }));
}

function orientedBox(pose, angle, u0, u1, v0, v1, z0, z1, color, opts = {}) {
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);
  const wp = (u, v, z) => [pose.x + u * ca - v * sa, pose.y + u * sa + v * ca, z];
  const fwd = [ca, sa, 0];
  const left = [-sa, ca, 0];
  const up = [0, 0, 1];
  const topColor = opts.topColor || color;
  const backColor = opts.backColor || color;
  const outline = opts.outline || null;
  const specs = [
    { pts: [wp(u0, v0, z0), wp(u0, v1, z0), wp(u0, v1, z1), wp(u0, v0, z1)], n: [-fwd[0], -fwd[1], 0], c: backColor },
    { pts: [wp(u1, v1, z0), wp(u1, v0, z0), wp(u1, v0, z1), wp(u1, v1, z1)], n: fwd, c: color },
    { pts: [wp(u1, v0, z0), wp(u0, v0, z0), wp(u0, v0, z1), wp(u1, v0, z1)], n: [-left[0], -left[1], 0], c: color },
    { pts: [wp(u0, v1, z0), wp(u1, v1, z0), wp(u1, v1, z1), wp(u0, v1, z1)], n: left, c: color },
    { pts: [wp(u0, v0, z1), wp(u1, v0, z1), wp(u1, v1, z1), wp(u0, v1, z1)], n: up, c: topColor },
  ];
  return specs.map((s) => ({
    pts: s.pts,
    n: s.n,
    fill: shade(s.c, s.n),
    outline,
  }));
}

function buildStaticScene() {
  const ground = [];
  for (let x0 = 0; x0 < 58; x0 += 12) {
    const x1 = Math.min(58, x0 + 12);
    for (let y0 = 0; y0 < 32; y0 += 8) {
      const y1 = Math.min(32, y0 + 8);
      const c = ((x0 / 12 + y0 / 8) % 2 === 0) ? "#cdd2ca" : "#c8cec6";
      ground.push(flatQuad(x0, y0, x1, y1, 0, c));
    }
  }
  for (let x = 6; x < 38; x += 6) ground.push(flatQuad(x - 0.05, 0, x + 0.05, 32, 0.005, "#b3bab2"));
  for (let y = 6; y < 32; y += 6) ground.push(flatQuad(0, y - 0.05, 38, y + 0.05, 0.005, "#b3bab2"));
  ground.push(flatQuad(0.2, 0.25, 37.8, 0.50, 0.01, "#eef0e6"));
  ground.push(flatQuad(0.2, 31.50, 37.8, 31.75, 0.01, "#eef0e6"));
  ground.push(flatQuad(0.25, 0.25, 0.50, 31.75, 0.01, "#eef0e6"));

  // Green receiving bay floor & markings.
  ground.push(flatQuad(ENTRANCE, 13.9, 57, 18.1, 0.012, "#9bc092"));
  ground.push(flatQuad(38.4, 14.02, 56.75, 14.18, 0.018, "#3e7643"));
  ground.push(flatQuad(38.4, 17.82, 56.75, 17.98, 0.018, "#3e7643"));
  for (let x = 28; x < 55.6; x += 1.4) {
    ground.push(flatQuad(x, CENTER - 0.09, x + 0.72, CENTER + 0.09, 0.02, "#f4f5e2"));
  }
  ground.push(flatQuad(TARGET - 0.22, 14.1, TARGET + 0.22, 17.9, 0.022, "#2f6b36"));
  ground.push(flatQuad(TARGET - 0.08, 14.1, TARGET + 0.08, 17.9, 0.025, "#eef7e6"));

  const solids = [];
  solids.push(...boxQuads(ENTRANCE, 18.1, 0, 58, 32, 6.2, "#8f9b93", { topColor: "#a1aba4", faces: ["x-", "z+"], outline: "#536159" }));
  solids.push(...boxQuads(ENTRANCE, 0, 0, 58, 13.9, 6.2, "#8f9b93", { topColor: "#a1aba4", faces: ["x-", "z+"], outline: "#536159" }));
  for (let x0 = ENTRANCE; x0 < 58; x0 += 4) {
    const x1 = Math.min(58, x0 + 4);
    solids.push(...boxQuads(x0, 18.1, 0, x1, 32, 6.2, "#839088", { faces: ["y-"], outline: "#5c6a62" }));
    solids.push(...boxQuads(x0, 0, 0, x1, 13.9, 6.2, "#839088", { faces: ["y+"], outline: "#5c6a62" }));
  }
  solids.push(...boxQuads(ENTRANCE, 13.9, 4.5, 58, 18.1, 6.2, "#627269", { topColor: "#89958d", faces: ["x-", "z+"], outline: "#3c4942" }));
  solids.push(...boxQuads(ENTRANCE - 0.05, 14.4, 4.85, ENTRANCE + 0.02, 17.6, 5.75, "#3f7a46", { faces: ["x-"], outline: "#254d2a" }));
  solids.push(...boxQuads(57, 13.9, 0, 58, 18.1, 4.5, "#596760", { faces: ["x-"], outline: "#333e38" }));
  solids.push(...boxQuads(56.92, 14.6, 1.1, 57, 17.4, 4.1, "#7e8b84", { faces: ["x-"], outline: "#45504a" }));
  for (const by of [14.45, 17.25]) {
    solids.push(...boxQuads(56.85, by, 0.85, 57, by + 0.30, 1.55, "#242c29", { faces: ["x-", "y-", "y+", "z+"] }));
  }
  for (const [yWall, faceIn] of [[18.1, "y-"], [13.9, "y+"]]) {
    const yOff = yWall > CENTER ? -0.04 : 0.04;
    for (let idx = 0; idx < 5; idx++) {
      const z0 = idx * 0.48;
      const col = idx % 2 === 0 ? "#ebb93c" : "#2a332f";
      const yLo = yWall > CENTER ? yWall : yWall - 0.55;
      const yHi = yWall > CENTER ? yWall + 0.55 : yWall;
      solids.push(...boxQuads(ENTRANCE - 0.06, yLo, z0, ENTRANCE + 0.02, yHi, z0 + 0.48, col, { faces: ["x-"] }));
      solids.push(...boxQuads(ENTRANCE, Math.min(yWall, yWall + yOff), z0, ENTRANCE + 1.2, Math.max(yWall, yWall + yOff), z0 + 0.48, col, { faces: [faceIn] }));
    }
    const yIn0 = Math.min(yWall, yWall + yOff * 2);
    const yIn1 = Math.max(yWall, yWall + yOff * 2);
    solids.push(...boxQuads(TARGET - 0.28, yIn0, 0, TARGET + 0.28, yIn1, 4.1, "#2f853a", { faces: [faceIn] }));
    solids.push(...boxQuads(TARGET - 0.10, yIn0, 0, TARGET + 0.10, yIn1, 4.1, "#f2faea", { faces: [faceIn] }));
  }
  // Parked trailer obstacle.
  solids.push(...boxQuads(3, 3, 1.05, 15, 5.55, 3.85, "#9ea8a3", { topColor: "#b8c0bc", outline: "#5a6560" }));
  solids.push(...boxQuads(4, 3.15, 0, 6.2, 5.4, 1.05, "#2f3835", { faces: ["x-", "x+", "y-", "y+"] }));
  solids.push(...boxQuads(12.8, 3.25, 0, 13.4, 5.3, 1.05, "#3d4743", { faces: ["x-", "x+", "y-", "y+"] }));
  // Perimeter curbs & fence posts.
  solids.push(...boxQuads(-0.35, 0, 0, 0, 32, 0.75, "#78837c", { faces: ["x+", "z+"] }));
  solids.push(...boxQuads(0, -0.35, 0, 38, 0, 0.75, "#78837c", { faces: ["y+", "z+"] }));
  solids.push(...boxQuads(0, 32, 0, 38, 32.35, 0.75, "#78837c", { faces: ["y-", "z+"] }));
  for (let y = 2; y < 32; y += 6) solids.push(...boxQuads(-0.25, y - 0.12, 0.75, -0.05, y + 0.12, 2.3, "#5a665f", { faces: ["x+", "y-", "y+"] }));
  for (let x = 4; x < 38; x += 6) {
    solids.push(...boxQuads(x - 0.12, -0.25, 0.75, x + 0.12, -0.05, 2.3, "#5a665f", { faces: ["x-", "x+", "y+"] }));
    solids.push(...boxQuads(x - 0.12, 32.05, 0.75, x + 0.12, 32.25, 2.3, "#5a665f", { faces: ["x-", "x+", "y-"] }));
  }
  // Distant skyline.
  solids.push(...boxQuads(-34, 2, 0, -24, 14, 6.5, "#a2b2bc", { faces: ["x+", "y-", "y+", "z+"] }));
  solids.push(...boxQuads(-32, 17, 0, -22, 29, 5.2, "#aebcc4", { faces: ["x+", "y-", "y+", "z+"] }));
  solids.push(...boxQuads(-26, -14, 0, -12, -6, 5.5, "#a6b5be", { faces: ["x+", "y+", "z+"] }));
  solids.push(...boxQuads(-20, 38, 0, 6, 48, 6.8, "#a2b1ba", { faces: ["x+", "y-", "z+"] }));
  return { ground, solids };
}

const STATIC = buildStaticScene();

function buildVehicle(pose, { includeHood, includeTrailer }) {
  const quads = [];
  if (includeTrailer) {
    quads.push(...orientedBox(pose, pose.trailer, REAR, 0.85, -1.25, 1.25, 1.15, 3.95, "#e7ebe2", {
      topColor: "#f5f7f0", backColor: "#cfd5cb", outline: "#3c4d47",
    }));
    quads.push(...orientedBox(pose, pose.trailer, -TRAILER_AXLE - 1.35, -TRAILER_AXLE + 1.35, -1.22, 1.22, 0.02, 1.12, "#28322f", {
      outline: "#19201e",
    }));
    const ca = Math.cos(pose.trailer);
    const sa = Math.sin(pose.trailer);
    const twp = (u, v, z) => [pose.x + u * ca - v * sa, pose.y + u * sa + v * ca, z];
    for (const side of [-1, 1]) {
      const v = side * 1.265;
      const n = side > 0 ? [-sa, ca, 0] : [sa, -ca, 0];
      const mkQuad = (uA, uB, zA, zB, fill) => ({
        pts: side > 0
          ? [twp(uA, v, zA), twp(uB, v, zA), twp(uB, v, zB), twp(uA, v, zB)]
          : [twp(uB, v, zA), twp(uA, v, zA), twp(uA, v, zB), twp(uB, v, zB)],
        n, fill, outline: null,
      });
      quads.push(mkQuad(REAR + 0.05, REAR + 1.45, 1.22, 1.46, "rgb(234,160,56)"));
      quads.push(mkQuad(REAR + 0.05, REAR + 0.45, 3.68, 3.88, "rgb(214,62,52)"));
      for (const u of [-9.2, -6.8, -4.4, -2.0]) {
        quads.push(mkQuad(u, u + 0.14, 1.25, 3.88, "rgb(194,201,191)"));
      }
    }
    quads.push(...orientedBox(pose, pose.cab, -0.75, 1.2, -0.92, 0.92, 0.35, 1.05, "#33403c"));
    quads.push(...orientedBox(pose, pose.cab, 1.05, 2.35, -1.16, 1.16, 1.05, 2.95, "#e2752f", { outline: "#6e3c1b" }));
  }
  if (includeHood) {
    quads.push(...orientedBox(pose, pose.cab, 3.05, CAB_NOSE, -0.92, 0.92, 1.15, 1.88, "#e97b34", {
      topColor: "#f3944c", outline: "#6b3e1e",
    }));
    for (const side of [-1, 1]) {
      const [v0, v1] = side > 0 ? [0.88, 1.16] : [-1.16, -0.88];
      quads.push(...orientedBox(pose, pose.cab, 3.25, CAB_NOSE - 0.15, v0, v1, 1.05, 1.62, "#d66a27", {
        topColor: "#e97b34", outline: "#6b3e1e",
      }));
    }
  }
  return quads;
}

function clipNear(pts) {
  const out = [];
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const aIn = a[2] >= NEAR;
    const bIn = b[2] >= NEAR;
    if (aIn && bIn) out.push(b);
    else if (aIn && !bIn) {
      const t = (NEAR - a[2]) / (b[2] - a[2]);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), NEAR]);
    } else if (!aIn && bIn) {
      const t = (NEAR - a[2]) / (b[2] - a[2]);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), NEAR]);
      out.push(b);
    }
  }
  return out;
}

function renderViewport(g, rect, eye, yaw, pitch, fovDeg, groundQuads, solidQuads, mirrorX = false) {
  const [vx, vy, vw, vh] = rect;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const fwd = [cy * cp, sy * cp, sp];
  const right = [sy, -cy, 0];
  const up = [
    right[1] * fwd[2] - right[2] * fwd[1],
    right[2] * fwd[0] - right[0] * fwd[2],
    right[0] * fwd[1] - right[1] * fwd[0],
  ];
  const um = Math.hypot(...up);
  up[0] /= um; up[1] /= um; up[2] /= um;

  const focal = (vw * 0.5) / Math.tan((fovDeg * Math.PI) / 360);
  const cx0 = vw * 0.5;
  const cy0 = vh * 0.5;

  g.save();
  g.beginPath();
  g.rect(vx, vy, vw, vh);
  g.clip();

  // Sky & horizon backdrop.
  const hFwd = cy * fwd[0] + sy * fwd[1];
  const hUp = cy * up[0] + sy * up[1];
  const hy = Math.max(0, Math.min(vh, cy0 - focal * (hUp / Math.max(hFwd, 1e-4))));
  const skyGrad = g.createLinearGradient(0, vy, 0, vy + hy);
  skyGrad.addColorStop(0, "#76a6d4");
  skyGrad.addColorStop(1, "#d4e4ee");
  g.fillStyle = skyGrad;
  g.fillRect(vx, vy, vw, hy + 1);

  const gGrad = g.createLinearGradient(0, vy + hy, 0, vy + vh);
  gGrad.addColorStop(0, "#afb8ae");
  gGrad.addColorStop(1, "#969e96");
  g.fillStyle = gGrad;
  g.fillRect(vx, vy + hy, vw, vh - hy + 1);

  const drawGroup = (quads, sortDepth, cullBack) => {
    const items = [];
    for (let i = 0; i < quads.length; i++) {
      const q = quads[i];
      if (cullBack) {
        let cx = 0, cyw = 0, cz = 0;
        for (const p of q.pts) { cx += p[0]; cyw += p[1]; cz += p[2]; }
        cx /= 4; cyw /= 4; cz /= 4;
        const dot = q.n[0] * (eye[0] - cx) + q.n[1] * (eye[1] - cyw) + q.n[2] * (eye[2] - cz);
        if (dot <= 0) continue;
        const dx = cx - eye[0], dy = cyw - eye[1], dz = cz - eye[2];
        items.push({ q, d2: dx * dx + dy * dy + dz * dz });
      } else {
        items.push({ q, d2: 0 });
      }
    }
    if (sortDepth) items.sort((a, b) => b.d2 - a.d2);

    for (const { q } of items) {
      let maxZ = -1e9;
      let minZ = 1e9;
      const cpts = [];
      for (const p of q.pts) {
        const rx = p[0] - eye[0], ry = p[1] - eye[1], rz = p[2] - eye[2];
        const cz = rx * fwd[0] + ry * fwd[1] + rz * fwd[2];
        if (cz > maxZ) maxZ = cz;
        if (cz < minZ) minZ = cz;
        cpts.push([
          rx * right[0] + ry * right[1] + rz * right[2],
          rx * up[0] + ry * up[1] + rz * up[2],
          cz,
        ]);
      }
      if (maxZ <= NEAR) continue;
      const poly3 = minZ < NEAR ? clipNear(cpts) : cpts;
      if (poly3.length < 3) continue;

      g.beginPath();
      for (let k = 0; k < poly3.length; k++) {
        const invZ = focal / poly3[k][2];
        let sx = cx0 + poly3[k][0] * invZ;
        if (mirrorX) sx = vw - sx;
        const syScreen = cy0 - poly3[k][1] * invZ;
        if (k === 0) g.moveTo(vx + sx, vy + syScreen);
        else g.lineTo(vx + sx, vy + syScreen);
      }
      g.closePath();
      g.fillStyle = q.fill;
      g.fill();
      if (q.outline) {
        g.strokeStyle = q.outline;
        g.lineWidth = 1;
        g.stroke();
      }
    }
  };

  drawGroup(groundQuads, false, false);
  drawGroup(solidQuads, true, true);
  g.restore();
}

function drawCabScene(canvas, pose, glanceRad = 0) {
  const g = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const sx = W / 640;
  const sy = H / 360;
  const ca = Math.cos(pose.cab);
  const sa = Math.sin(pose.cab);
  const cabPt = (u, v, z) => [pose.x + u * ca - v * sa, pose.y + u * sa + v * ca, z];

  // 1. Forward windshield view.
  const fwdSolids = STATIC.solids.concat(buildVehicle(pose, { includeHood: true, includeTrailer: false }));
  renderViewport(g, [0, 0, W, H], cabPt(2.35, 0.52, 2.58), pose.cab + glanceRad, -7.5 * Math.PI / 180, 74, STATIC.ground, fwdSolids, false);

  // 2. Cab interior frame, pillars, dashboard, gauges, steering wheel.
  g.fillStyle = "#1c2226";
  g.beginPath();
  g.moveTo(0, 0); g.lineTo(W, 0); g.lineTo(W, 32 * sy);
  g.lineTo(W - 20 * sx, 26 * sy); g.lineTo(20 * sx, 26 * sy); g.lineTo(0, 32 * sy);
  g.closePath(); g.fill();

  g.fillStyle = "#181e22";
  g.beginPath();
  g.moveTo(0, 0); g.lineTo(165 * sx, 0); g.lineTo(154 * sx, 28 * sy); g.lineTo(144 * sx, 285 * sy); g.lineTo(0, 285 * sy);
  g.closePath(); g.fill();

  g.beginPath();
  g.moveTo(W, 0); g.lineTo(W - 165 * sx, 0); g.lineTo(W - 154 * sx, 28 * sy); g.lineTo(W - 144 * sx, 285 * sy); g.lineTo(W, 285 * sy);
  g.closePath(); g.fill();

  g.strokeStyle = "#39444c";
  g.lineWidth = 3 * sx;
  g.beginPath();
  g.moveTo(154 * sx, 26 * sy); g.lineTo(144 * sx, 285 * sy);
  g.moveTo(W - 154 * sx, 26 * sy); g.lineTo(W - 144 * sx, 285 * sy);
  g.stroke();

  // Dashboard.
  g.fillStyle = "#1e2429";
  g.beginPath();
  g.moveTo(0, 282 * sy); g.lineTo(144 * sx, 276 * sy); g.lineTo(W - 144 * sx, 276 * sy);
  g.lineTo(W, 282 * sy); g.lineTo(W, H); g.lineTo(0, H);
  g.closePath(); g.fill();
  g.strokeStyle = "#3d4952";
  g.lineWidth = 2;
  g.stroke();

  // Instrument cluster.
  const bx = 278 * sx, by = 286 * sy, bw = 200 * sx, bh = 66 * sy;
  g.fillStyle = "#11161a";
  g.strokeStyle = "#344049";
  g.lineWidth = 2;
  g.beginPath();
  g.roundRect(bx, by, bw, bh, 10 * sx);
  g.fill(); g.stroke();

  const gear = pose.speed < -0.05 ? "R" : pose.speed > 0.05 ? "D" : "N";
  g.fillStyle = gear === "R" ? "#f3a748" : gear === "D" ? "#7de09b" : "#c9d4dc";
  g.font = `700 ${Math.round(24 * sy)}px -apple-system, sans-serif`;
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(gear, 298 * sx, 319 * sy);

  g.strokeStyle = "#273139"; g.lineWidth = 1;
  g.beginPath();
  g.moveTo(318 * sx, 294 * sy); g.lineTo(318 * sx, 344 * sy);
  g.moveTo(416 * sx, 294 * sy); g.lineTo(416 * sx, 344 * sy);
  g.stroke();

  g.fillStyle = "#dde6ec";
  g.font = `600 ${Math.round(12 * sy)}px ui-monospace, monospace`;
  g.fillText(`${pose.speed >= 0 ? "+" : ""}${pose.speed.toFixed(1)} m/s`, 366 * sx, 305 * sy);
  g.fillStyle = "#a8b7c2";
  g.font = `500 ${Math.round(11 * sy)}px ui-monospace, monospace`;
  g.fillText(`STEER ${pose.steer >= 0 ? "+" : ""}${Math.round(pose.steer)}°`, 366 * sx, 331 * sy);
  g.fillStyle = "#7b8d99";
  g.font = `700 ${Math.round(9 * sy)}px -apple-system, sans-serif`;
  g.fillText("TIME", 447 * sx, 305 * sy);
  g.fillStyle = "#dde6ec";
  g.font = `600 ${Math.round(13 * sy)}px ui-monospace, monospace`;
  g.fillText(`${pose.elapsed.toFixed(1)}s`, 447 * sx, 329 * sy);

  // Steering wheel.
  const wx = 208 * sx, wy = 366 * sy, wr = 62 * sx;
  const wheelRad = (pose.steer * 5 * Math.PI) / 180;
  g.strokeStyle = "#2c353d"; g.lineWidth = 10 * sx;
  g.beginPath(); g.arc(wx, wy, wr, 0, Math.PI * 2); g.stroke();
  g.lineWidth = 7 * sx;
  for (const base of [0, Math.PI, 1.5 * Math.PI]) {
    const ang = base - wheelRad;
    g.beginPath();
    g.moveTo(wx, wy);
    g.lineTo(wx + (wr - 7 * sx) * Math.cos(ang), wy + (wr - 7 * sx) * Math.sin(ang));
    g.stroke();
  }
  g.fillStyle = "#1c2329"; g.strokeStyle = "#4a5863"; g.lineWidth = 2;
  g.beginPath(); g.arc(wx, wy, 14 * sx, 0, Math.PI * 2); g.fill(); g.stroke();

  // 3. Rear-facing mirrored West-Coast + convex spotter mirrors.
  const rearSolids = STATIC.solids.concat(buildVehicle(pose, { includeHood: false, includeTrailer: true }));
  const rearYaw = pose.cab + Math.PI;
  const mirrors = [
    { rect: [12 * sx, 34 * sy, 138 * sx, 184 * sy], eye: cabPt(2.85, 1.46, 2.52), yaw: rearYaw - 4.5 * Math.PI / 180, pitch: -6 * Math.PI / 180, fov: 38, label: "L MIRROR", left: true },
    { rect: [12 * sx, 224 * sy, 138 * sx, 72 * sy], eye: cabPt(2.85, 1.48, 2.15), yaw: rearYaw - 15 * Math.PI / 180, pitch: -11 * Math.PI / 180, fov: 76, label: "WIDE L", left: true },
    { rect: [490 * sx, 34 * sy, 138 * sx, 184 * sy], eye: cabPt(2.85, -1.46, 2.52), yaw: rearYaw + 4.5 * Math.PI / 180, pitch: -6 * Math.PI / 180, fov: 38, label: "R MIRROR", left: false },
    { rect: [490 * sx, 224 * sy, 138 * sx, 72 * sy], eye: cabPt(2.85, -1.48, 2.15), yaw: rearYaw + 15 * Math.PI / 180, pitch: -11 * Math.PI / 180, fov: 76, label: "WIDE R", left: false },
  ];

  for (const m of mirrors) {
    const [mx, my, mw, mh] = m.rect;
    // Mounting arm.
    g.strokeStyle = "#4a555e"; g.lineWidth = 5 * sx;
    g.beginPath();
    if (m.left) { g.moveTo(mx + mw, my + mh / 2); g.lineTo(mx + mw + 16 * sx, my + mh / 2); }
    else { g.moveTo(mx - 16 * sx, my + mh / 2); g.lineTo(mx, my + mh / 2); }
    g.stroke();

    // Bezel.
    const pad = 4 * sx;
    g.fillStyle = "#273038"; g.strokeStyle = "#687682"; g.lineWidth = 2;
    g.beginPath(); g.roundRect(mx - pad, my - pad, mw + 2 * pad, mh + 2 * pad, 6 * sx);
    g.fill(); g.stroke();

    renderViewport(g, m.rect, m.eye, m.yaw, m.pitch, m.fov, STATIC.ground, rearSolids, true);

    g.strokeStyle = "#94a3ae"; g.lineWidth = 1;
    g.strokeRect(mx, my, mw, mh);

    // Label pill.
    g.fillStyle = "rgba(20, 26, 30, 0.88)";
    g.fillRect(mx + 4 * sx, my + 4 * sy, 66 * sx, 15 * sy);
    g.fillStyle = "#d7e2e8";
    g.font = `700 ${Math.round(9 * sy)}px -apple-system, sans-serif`;
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(m.label, mx + 37 * sx, my + 11.5 * sy);
  }
}

// --- Episode state & UI wiring ---
const state = {
  id: null,
  calls: 0,
  done: false,
  busy: false,
  playing: false,
  replay: null,
  replayIndex: 0,
  pose: null,
  glance: 0,
  showObs: false,
  animCancel: null,
};

function syncUi() {
  const locked = !state.id || state.busy || state.playing || state.done;
  for (const id of ["steer", "speed", "duration", "brake", "send"]) $(id).disabled = locked;
  $("case").disabled = state.busy || state.playing;
  $("seed").disabled = state.busy || state.playing;
  $("reset").disabled = $("retry").disabled = state.busy;
  $("play").disabled = !state.replay || state.done || (state.busy && !state.playing);
  $("play").textContent = state.playing ? "Ⅱ Pause" : "▶ Play reference";
  $("view-toggle").textContent = state.showObs ? "View: Gym Obs" : "View: 3D Live";
  $("cab-canvas").hidden = state.showObs;
  $("obs-frame").hidden = !state.showObs;
}

function showValues() {
  const st = Number($("steer").value);
  const sp = Number($("speed").value);
  $("steer-out").value = `${st > 0 ? "+" : ""}${st}°`;
  $("speed-out").value = `${sp.toFixed(1)} m/s`;
}

function renderCurrent() {
  if (state.pose) drawCabScene($("cab-canvas"), state.pose, state.glance);
}

function animateTrace(trace) {
  if (state.animCancel) state.animCancel();
  return new Promise((resolve) => {
    if (!trace || trace.length <= 1 || state.showObs) {
      if (trace && trace.length) state.pose = trace[trace.length - 1];
      renderCurrent();
      resolve();
      return;
    }
    let cancelled = false;
    state.animCancel = () => { cancelled = true; };
    const start = performance.now();
    const totalMs = Math.min(900, Math.max(180, (trace.length - 1) * 24));
    const tick = (now) => {
      if (cancelled) { resolve(); return; }
      const frac = Math.min(1, (now - start) / totalMs);
      const idx = Math.min(trace.length - 1, Math.floor(frac * (trace.length - 1)));
      state.pose = trace[idx];
      renderCurrent();
      if (frac < 1) requestAnimationFrame(tick);
      else {
        state.pose = trace[trace.length - 1];
        renderCurrent();
        state.animCancel = null;
        resolve();
      }
    };
    requestAnimationFrame(tick);
  });
}

async function api(url, body) {
  const init = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(url, init);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(typeof err.detail === "string" ? err.detail : `Request failed (${res.status})`);
  }
  return res.json();
}

function applyPacket(data) {
  state.calls = data.calls;
  state.done = data.reason !== "driving";
  $("obs-frame").src = data.image;
  $("clock").textContent = `${data.elapsed.toFixed(1)} s`;
  $("count").textContent = String(data.calls);
  const contact = data.reason.startsWith("contact: ");
  const label = contact ? "Crashed" : data.success ? "Parked" : state.done ? "Ended" : "Live";
  $("status").textContent = label;
  $("status").dataset.state = state.done && !data.success ? "failed" : "live";
  $("score").textContent = state.done ? (data.success ? "1 / 1" : "0 / 1") : "—";
  $("outcome").hidden = !state.done;
  $("outcome").dataset.success = String(Boolean(data.success));
  if (state.done) {
    $("verdict").textContent = contact
      ? `Crashed into ${data.reason.slice("contact: ".length)}.`
      : data.success
        ? "Parked safely in Receiving Bay 01."
        : `Run ended — ${data.reason}.`;
  }
}

function appendHistory(action, data) {
  if (data.calls === 1) $("history").replaceChildren();
  const row = document.createElement("div");
  row.className = "history-item";
  row.innerHTML = `<span>#${data.calls} · steer ${action.steer_deg.toFixed(0)}°, ${action.speed_mps.toFixed(1)} m/s, ${action.seconds.toFixed(2)} s</span><span>${data.reason}</span>`;
  $("history").prepend(row);
}

async function resetEpisode() {
  state.playing = false;
  if (state.animCancel) state.animCancel();
  state.busy = true;
  state.glance = 0;
  $("note").textContent = "";
  $("status").textContent = "Loading";
  $("history").innerHTML = '<p class="empty">No drive calls yet.</p>';
  syncUi();
  const caseName = $("case").value;
  const seed = Math.max(0, Number($("seed").value) || 0);
  try {
    const [ep, rep] = await Promise.all([
      api("./api/episodes", { case: caseName, seed }),
      api(`./api/replays/${caseName}/${seed}`),
    ]);
    state.id = ep.id;
    state.replay = rep.reference;
    state.replayIndex = 0;
    state.pose = ep.pose;
    applyPacket(ep);
    renderCurrent();
  } catch (err) {
    $("note").textContent = err.message;
  } finally {
    state.busy = false;
    syncUi();
  }
}

async function sendDrive(action) {
  state.busy = true;
  $("note").textContent = "";
  syncUi();
  try {
    const res = await api(`./api/episodes/${state.id}/drive`, { ...action, revision: state.calls });
    await animateTrace(res.trace);
    applyPacket(res);
    appendHistory(action, res);
    return res;
  } catch (err) {
    state.playing = false;
    $("note").textContent = err.message;
    return null;
  } finally {
    state.busy = false;
    syncUi();
  }
}

async function playReference() {
  if (state.playing) {
    state.playing = false;
    syncUi();
    return;
  }
  if (!state.replay || state.done) return;
  if (state.calls > 0 && state.replayIndex === 0) {
    await resetEpisode();
    if (!state.id || !state.replay) return;
  }
  state.playing = true;
  syncUi();
  while (state.playing && !state.done && state.replayIndex < state.replay.actions.length) {
    const act = state.replay.actions[state.replayIndex++];
    $("steer").value = Math.round(act.steer_deg);
    $("speed").value = Number(act.speed_mps.toFixed(1));
    showValues();
    const res = await sendDrive(act);
    if (!res) break;
  }
  state.playing = false;
  syncUi();
}

$("steer").addEventListener("input", showValues);
$("speed").addEventListener("input", showValues);
$("brake").addEventListener("click", () => { $("speed").value = "0"; showValues(); });
$("send").addEventListener("click", () => {
  state.replayIndex = 0;
  sendDrive({
    steer_deg: Number($("steer").value),
    speed_mps: Number($("speed").value),
    seconds: Number($("duration").value),
  });
});
$("play").addEventListener("click", playReference);
$("reset").addEventListener("click", resetEpisode);
$("retry").addEventListener("click", resetEpisode);
$("case").addEventListener("change", resetEpisode);
$("seed").addEventListener("change", resetEpisode);
$("view-toggle").addEventListener("click", () => {
  state.showObs = !state.showObs;
  syncUi();
  renderCurrent();
});

// Mouse drag on windshield to glance left/right inside the cab.
let dragging = false;
let dragStartX = 0;
let dragBaseGlance = 0;
$("cab-canvas").addEventListener("pointerdown", (e) => {
  dragging = true;
  dragStartX = e.clientX;
  dragBaseGlance = state.glance;
});
window.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  state.glance = Math.max(-0.38, Math.min(0.38, dragBaseGlance - (e.clientX - dragStartX) * 0.002));
  renderCurrent();
});
window.addEventListener("pointerup", () => { dragging = false; });

// Keyboard controls.
window.addEventListener("keydown", (e) => {
  if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
    $("steer").value = String(Math.min(32, Number($("steer").value) + 4));
    showValues(); e.preventDefault();
  } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
    $("steer").value = String(Math.max(-32, Number($("steer").value) - 4));
    showValues(); e.preventDefault();
  } else if (e.key === "ArrowUp" || e.key === "w" || e.key === "W") {
    $("speed").value = String(Math.min(2, +(Number($("speed").value) + 0.5).toFixed(1)));
    showValues(); e.preventDefault();
  } else if (e.key === "ArrowDown" || e.key === "s" || e.key === "S") {
    $("speed").value = String(Math.max(-2, +(Number($("speed").value) - 0.5).toFixed(1)));
    showValues(); e.preventDefault();
  } else if (e.key === " ") {
    $("speed").value = "0"; showValues(); e.preventDefault();
  } else if (e.key === "Enter" && !$("send").disabled) {
    $("send").click(); e.preventDefault();
  } else if (e.key === "q" || e.key === "Q") {
    state.glance = Math.min(0.38, state.glance + 0.12); renderCurrent();
  } else if (e.key === "e" || e.key === "E") {
    state.glance = Math.max(-0.38, state.glance - 0.12); renderCurrent();
  } else if (e.key === "r" || e.key === "R") {
    state.glance = 0; renderCurrent();
  }
});

showValues();
resetEpisode();
