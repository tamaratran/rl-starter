import * as T from 'three';
import { block, disc, label, solid, tabletop, type Stage } from './stage';

function piece(scene: T.Scene, type: string, white: boolean) {
  const group = new T.Group();
  scene.add(group);
  const color = white ? '#fff0cf' : '#262437';
  const height: Record<string, number> = { p: 0.48, r: 0.64, n: 0.6, b: 0.84, q: 1, k: 1.06 };
  const h = height[type];
  const profile = [
    [0, 0],
    [0.29, 0],
    [0.32, 0.035],
    [0.32, 0.09],
    [0.28, 0.12],
    [0.27, 0.16],
    [0.3, 0.18],
    [0.28, 0.215],
    [0.22, 0.225],
    [0.16, 0.27],
    [0.12, h - 0.12],
    [0.15, h - 0.07],
    [0.24, h - 0.04],
    [0.24, h],
    [0.16, h + 0.045],
    [0, h + 0.045],
  ];
  solid(
    group,
    new T.LatheGeometry(
      profile.map(([r, y]) => new T.Vector2(r, y)),
      32,
    ),
    color,
  );
  const ball = (y: number, r: number) => solid(group, new T.SphereGeometry(r, 24, 16), color, 0, y, 0);
  disc(group, white ? '#b87933' : '#c99559', 0, 0.12, 0, 0.285, 0.023);
  if (type === 'p') ball(h + 0.175, 0.188);
  if (type === 'b') {
    ball(h + 0.21, 0.176).scale.y = 1.35;
    ball(h + 0.46, 0.053);
  }
  if (type === 'q' || type === 'k') {
    solid(group, new T.CylinderGeometry(0.215, 0.118, 0.25, 24), color, 0, h + 0.13);
    if (type === 'k') {
      block(group, color, 0, h + 0.38, 0, 0.078, 0.34, 0.08, 0.016);
      block(group, color, 0, h + 0.4, 0, 0.26, 0.08, 0.08, 0.015);
    } else {
      ball(h + 0.26, 0.116);
      for (let i = 0; i < 8; i++)
        ball(h + 0.273, 0.04).position.set(
          0.19 * Math.cos((i * Math.PI) / 4),
          h + 0.273,
          0.19 * Math.sin((i * Math.PI) / 4),
        );
    }
  }
  if (type === 'r') {
    disc(group, color, 0, h + 0.08, 0, 0.255, 0.16);
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3;
      block(group, color, 0.19 * Math.sin(a), h + 0.2, 0.19 * Math.cos(a), 0.125, 0.1, 0.11).rotation.y = a;
    }
  }
  if (type === 'n') {
    const shape = new T.Shape();
    shape.moveTo(-0.21, 0);
    shape.bezierCurveTo(-0.24, 0.4, -0.1, 0.58, 0.06, 0.63);
    shape.lineTo(0.045, 0.74);
    shape.lineTo(0.34, 0.41);
    shape.lineTo(0.3, 0.28);
    shape.lineTo(0.09, 0.35);
    shape.lineTo(0.2, 0);
    shape.closePath();
    const head = solid(
      group,
      new T.ExtrudeGeometry(shape, { depth: 0.16, bevelThickness: 0.035, bevelSize: 0.03, bevelSegments: 3 }),
      color,
      0,
      h,
      0,
    );
    head.geometry.translate(0, 0, -0.08);
    head.rotation.y = white ? 1.15 : -1.15;
  }
  return group;
}

export function chess(stage: Stage, answer: string) {
  const { scene } = stage;
  tabletop(stage, 4.3, 12.6, 11.7);
  block(scene, '#603525', 0, -0.24, 0, 8.86, 0.42, 8.86, 0.11);
  block(scene, '#d39e5a', 0, -0.15, 0, 8.9, 0.04, 8.9, 0.012);
  const pieces = new Map<string, T.Group>();
  const files = 'abcdefgh';
  for (let file = 0; file < 8; file++) {
    label(scene, files[file], file - 3.5, -0.02, 4.21, 0.32, '#ffe4b7');
    label(scene, String(file + 1), -4.21, -0.02, 3.5 - file, 0.32, '#ffe4b7');
    for (let rank = 0; rank < 8; rank++) {
      const x = file - 3.5,
        z = 3.5 - rank;
      block(scene, (file + rank) % 2 ? '#e9c89b' : '#86533e', x, -0.015, z, 0.998, 0.03, 0.998);
      if (rank >= 2 && rank <= 5) continue;
      const token = piece(scene, rank === 1 || rank === 6 ? 'p' : 'rnbqkbnr'[file], rank < 2);
      token.position.set(x, 0, z);
      pieces.set(files[file] + (rank + 1), token);
    }
  }
  // The featured opening is seven plies, with no captures or special moves.
  const moves = [];
  for (const uci of answer.split(' ')) {
    const from = uci.slice(0, 2),
      to = uci.slice(2);
    const token = pieces.get(from);
    if (!token || !/^[a-h][1-8][a-h][1-8]$/.test(uci) || pieces.has(to)) break;
    const start = new T.Vector3(files.indexOf(from[0]) - 3.5, 0, 4.5 - Number(from[1]));
    const end = new T.Vector3(files.indexOf(to[0]) - 3.5, 0, 4.5 - Number(to[1]));
    moves.push({ token, start, end, uci });
    pieces.delete(from);
    pieces.set(to, token);
  }
  const tiles = ['#de973e', '#53d5ad'].map((color) => block(scene, color, 0, 0.005, 0, 0.985, 0.01, 0.985));
  return {
    duration: moves.length,
    draw(t: number) {
      tiles.forEach((tile) => (tile.visible = moves.length > 0));
      if (!moves.length) return answer;
      for (const { token, start } of moves.slice().reverse()) token.position.copy(start);
      const index = Math.min(Math.floor(t), moves.length - 1);
      for (let i = 0; i <= index; i++) {
        const { token, start, end } = moves[i];
        const p = T.MathUtils.smoothstep(t - i, 0.06, 0.82);
        token.position.lerpVectors(start, end, p);
        token.position.y = 0.015 + Math.sin(p * Math.PI) * 0.62;
      }
      const { start, end, uci } = moves[index];
      tiles[0].position.set(start.x, 0.006, start.z);
      tiles[1].position.set(end.x, 0.006, end.z);
      return (
        index +
        1 +
        ' / ' +
        moves.length +
        '  ·  ' +
        (index % 2 ? 'Black' : 'White') +
        '  ' +
        uci.slice(0, 2) +
        ' → ' +
        uci.slice(2)
      );
    },
  };
}
