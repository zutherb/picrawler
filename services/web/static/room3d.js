"use strict";

// A simple 3D model of a map (map/room, map/world or map/local): floor tiles for free cells, short walls for
// obstacle cells the camera saw no height for, and columns of voxels from the camera's depth
// points (sensor/vision/points, heights above the floor). Drawn with the canvas 2D API, no WebGL: rotate by dragging.
// Coordinates in cm: x right, y ahead (up on the 2D map), z up; origin = the map's centre: where
// exploring started, or the crawler itself on the live map and the scan.

const Room3D = (() => {
  const WALL_CM = 20;                  // obstacle cells without a measured height
  const LOW = [122, 74, 10], HIGH = [255, 197, 85];

  function model(room) {
    const n = room.grid.length, cell = room.cell_cm, vc = room.voxel_cm || 10;
    const at = (c, r) => [(c - n / 2) * cell, (n / 2 - r - 1) * cell];   // cell's lower-left corner
    const floor = [], boxes = [];
    const columns = new Map();
    for (const [c, r, level] of room.voxels || []) {
      const key = c + "," + r;
      if (!columns.has(key)) columns.set(key, []);
      columns.get(key).push(level);
    }
    let top = WALL_CM;
    for (const levels of columns.values()) top = Math.max(top, (Math.max(...levels) + 1) * vc);
    room.grid.forEach((row, r) => {
      for (let c = 0; c < row.length; c++) {
        const [x, y] = at(c, r);
        if (row[c] !== "?") floor.push([x, y]);
        const levels = columns.get(c + "," + r);
        if (levels) {
          levels.sort((a, b) => a - b);
          let start = levels[0];
          for (let i = 1; i <= levels.length; i++) {
            if (i === levels.length || levels[i] !== levels[i - 1] + 1) {   // one box per run of levels
              const z1 = (levels[i - 1] + 1) * vc;
              boxes.push({ x, y, z0: start * vc, z1, kind: "voxel", t: Math.min(1, z1 / top) });
              if (i < levels.length) start = levels[i];
            }
          }
        } else if (row[c] === "#") {
          boxes.push({ x, y, z0: 0, z1: WALL_CM, kind: "wall" });
        }
      }
    });
    return { cell, floor, boxes, top, heading: (room.heading_deg || 0) * Math.PI / 180 };
  }

  const mix = (t) => LOW.map((v, i) => Math.round(v + (HIGH[i] - v) * t));
  const rgb = (c, k) => `rgb(${c.map((v) => Math.round(v * k)).join(",")})`;

  function draw(canvas, m, view) {
    const ctx = canvas.getContext("2d");
    const k = canvas.pixelScale || 1;           // as in PC.drawMap
    const size = canvas.width / k;
    ctx.setTransform(k, 0, 0, k, 0, 0);
    const css = getComputedStyle(document.documentElement);
    ctx.fillStyle = css.getPropertyValue("--bg-deep-2");
    ctx.fillRect(0, 0, size, size);
    if (!m.floor.length && !m.boxes.length) return;
    const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
    const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    // centre on the room, sized so that it stays inside the canvas at any angle
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of m.floor.concat(m.boxes.map((b) => [b.x, b.y]))) {
      x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x + m.cell); y1 = Math.max(y1, y + m.cell);
    }
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    const scale = size * 0.44 / Math.max(50, Math.hypot(x1 - x0, y1 - y0) / 2);
    const rot = (x, y) => [(x - mx) * cy - (y - my) * sy, (x - mx) * sy + (y - my) * cy];
    const P = (x, y, z) => {
      const [xr, yr] = rot(x, y);
      return [size / 2 + xr * scale, size / 2 - (yr * sp + z * cp) * scale];
    };
    const quad = (pts, fill) => {
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };
    const s = m.cell;
    ctx.lineJoin = "round";
    for (const [x, y] of m.floor) {
      quad([P(x, y, 0), P(x + s, y, 0), P(x + s, y + s, 0), P(x, y + s, 0)], "rgba(179, 182, 194, 0.22)");
    }
    const warn = css.getPropertyValue("--warn").trim();
    const wall = /^#[0-9a-f]{6}$/i.test(warn)
      ? [1, 3, 5].map((i) => parseInt(warn.slice(i, i + 2), 16)) : [217, 115, 26];
    const sides = [                    // outward normal (x, y) and the face's corner offsets
      { n: [0, -1], a: [0, 0], b: [s, 0] }, { n: [1, 0], a: [s, 0], b: [s, s] },
      { n: [0, 1], a: [s, s], b: [0, s] }, { n: [-1, 0], a: [0, s], b: [0, 0] },
    ].filter((f) => f.n[0] * sy + f.n[1] * cy < 0);           // facing the viewer
    const order = m.boxes.map((b) => ({ b, d: rot(b.x + s / 2, b.y + s / 2)[1] }));
    order.sort((p, q) => q.d - p.d || p.b.z0 - q.b.z0);       // far first, low first
    for (const { b } of order) {
      const base = b.kind === "wall" ? wall : mix(b.t);
      for (const f of sides) {
        const light = 0.55 + 0.25 * Math.abs(f.n[0] * cy - f.n[1] * sy);
        quad([P(b.x + f.a[0], b.y + f.a[1], b.z0), P(b.x + f.b[0], b.y + f.b[1], b.z0),
              P(b.x + f.b[0], b.y + f.b[1], b.z1), P(b.x + f.a[0], b.y + f.a[1], b.z1)], rgb(base, light));
      }
      quad([P(b.x, b.y, b.z1), P(b.x + s, b.y, b.z1), P(b.x + s, b.y + s, b.z1), P(b.x, b.y + s, b.z1)],
           rgb(base, 1));
    }
    // start point and "ahead" arrow
    const o = P(0, 0, 0), a = P(-40 * Math.sin(m.heading), 40 * Math.cos(m.heading), 0);
    ctx.strokeStyle = css.getPropertyValue("--fg-on-deep");
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(o[0], o[1]);
    ctx.lineTo(a[0], a[1]);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(o[0], o[1], 4, 0, 2 * Math.PI);
    ctx.fillStyle = css.getPropertyValue("--fg-on-deep");
    ctx.fill();
  }

  // Wavefront OBJ, metres, y up (x right, -z ahead) as most viewers expect.
  function obj(m) {
    const v = [], f = [];
    const vert = (x, y, z) => {
      v.push(`v ${(x / 100).toFixed(3)} ${(z / 100).toFixed(3)} ${(-y / 100).toFixed(3)}`);
      return v.length;
    };
    const face = (...ids) => f.push("f " + ids.join(" "));
    const s = m.cell;
    f.push("o floor");
    for (const [x, y] of m.floor) {
      face(vert(x, y, 0), vert(x + s, y, 0), vert(x + s, y + s, 0), vert(x, y + s, 0));
    }
    f.push("o obstacles");
    for (const b of m.boxes) {
      const c = [[0, 0], [s, 0], [s, s], [0, s]];
      const lo = c.map(([dx, dy]) => vert(b.x + dx, b.y + dy, b.z0));
      const hi = c.map(([dx, dy]) => vert(b.x + dx, b.y + dy, b.z1));
      face(...hi);
      face(lo[3], lo[2], lo[1], lo[0]);
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) % 4;
        face(lo[i], lo[j], hi[j], hi[i]);
      }
    }
    return "# PiCrawler room model (map/room), metres, y up\n" + v.join("\n") + "\n" + f.join("\n") + "\n";
  }

  // Drag to turn (left/right) and tilt (up/down).
  function bind(canvas, redraw, view) {
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, yaw: view.yaw, pitch: view.pitch };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      view.yaw = drag.yaw + (e.clientX - drag.x) * 0.01;
      view.pitch = Math.max(0.25, Math.min(1.5, drag.pitch + (e.clientY - drag.y) * 0.01));
      redraw();
    });
    const end = () => { drag = null; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  return { model, draw, obj, bind };
})();
