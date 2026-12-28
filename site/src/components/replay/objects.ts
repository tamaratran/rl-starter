import * as T from 'three';
import { block, disc, label, solid, tabletop, type Stage } from './stage';

export function keyboard(stage: Stage, word: string, leftOnly: boolean, correct: string) {
  const { scene } = stage;
  tabletop(stage, 1.4, 9.7, 11);
  block(scene, '#232935', 0, -0.16, 0, 11.4, 0.58, 4.9, 0.19);
  block(scene, '#0a101c', 0, 0.12, 0, 11, 0.09, 4.54, 0.1);
  const keys = new Map<
    string,
    { cap: T.Group; body: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>; color: string }
  >();
  for (const [row, letters] of ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'].entries()) {
    for (const [i, letter] of letters.split('').entries()) {
      const cap = new T.Group();
      const color = leftOnly && i < 5 ? '#9acfc5' : '#efe4d0';
      cap.position.set(i - 4.5 + row * 0.42, 0, row - 1.52);
      const body = block(cap, color, 0, 0.34, 0, 0.93, 0.34, 0.93, 0.09);
      label(cap, letter.toUpperCase(), 0, 0.516, 0, 0.52);
      scene.add(cap);
      keys.set(letter, { cap, body, color });
    }
  }
  block(scene, '#829398', 0, 0.34, 1.51, 5.3, 0.34, 0.89, 0.09);
  for (const side of [-1, 1])
    for (let i = 0; i < 2; i++)
      block(scene, '#556675', side * (3.4 + i * 1.3), 0.34, 1.51, 1.22, 0.34, 0.89, 0.09);
  const seconds = 0.48;
  return {
    duration: word.length * seconds,
    draw(t: number) {
      const index = Math.min(word.length - 1, Math.floor(t / seconds));
      for (const [letter, key] of keys) {
        const active = letter === word[index];
        key.cap.position.y = active ? -0.13 : 0;
        key.body.material.color.set(
          active ? (leftOnly || correct[index] === letter ? '#13bc93' : '#fb6845') : key.color,
        );
      }
      return word.slice(0, index + 1) + (leftOnly ? '' : '  ·  target ' + correct.slice(0, index + 1));
    },
  };
}

export function sudoku(stage: Stage, answer: string, correct: string) {
  const { scene } = stage;
  tabletop(stage, 1, 6.6, 6.5);
  const numbers = answer === '(empty reply)' ? [] : answer.split(' ');
  const expected = correct.split(' ');
  for (const x of [-1.72, 1.72]) block(scene, '#172732', x, -0.22, 0, 3.26, 0.45, 3.28, 0.13);
  // A–R are given in row order across the two sets of three columns.
  const tiles = expected.map((value, i) => {
    const col = i % 6;
    const x = col - 2.5 + (col < 3 ? -0.22 : 0.22);
    const z = Math.floor(i / 6) - 1;
    const name = String.fromCharCode(65 + i);
    const blank = block(scene, '#6e4740', x, 0.07, z, 0.94, 0.16, 0.94, 0.045);
    const letter = label(scene, name, x, 0.155, z, 0.38, '#ffe7bd');
    const tile = new T.Group();
    scene.add(tile);
    const right = numbers[i] === value;
    block(tile, right ? '#fcead2' : '#fa8159', x, 0.16, z, 0.946, 0.34, 0.946, 0.065);
    label(tile, numbers[i] ?? '', x, 0.335, z + 0.054, 0.47);
    label(tile, name, x - 0.3, 0.335, z - 0.28, 0.19, '#736651');
    return { tile, blank, letter };
  });
  const interval = 0.35;
  return {
    duration: numbers.length * interval,
    draw(t: number) {
      const count = Math.min(numbers.length, Math.floor(t / interval) + 1);
      tiles.forEach(({ tile, blank, letter }, i) => {
        tile.visible = i < count;
        blank.visible = letter.visible = !tile.visible;
        tile.position.y = 1 - T.MathUtils.smoothstep(t - i * interval, 0, interval);
      });
      return count + ' / ' + expected.length + ' cells filled';
    },
  };
}

export function vinyl(stage: Stage, answer: string) {
  const { scene } = stage;
  tabletop(stage, 1.4, 9.6, 6.5);
  block(scene, '#974b2d', 0, -0.07, 0, 8.3, 0.76, 6.02, 0.15);
  block(scene, '#e4c99e', 0, 0.32, 0, 8.18, 0.05, 5.9, 0.025);
  const record = new T.Group();
  record.position.x = -0.95;
  scene.add(record);
  disc(record, '#595d65', 0, 0.43, 0, 2.78, 0.18);
  disc(record, '#101322', 0, 0.55, 0, 2.68, 0.08);
  for (let i = 0; i < 38; i++) {
    const ring = solid(record, new T.TorusGeometry(1 + i * 0.043, 0.008, 4, 100), '#323444', 0, 0.59, 0);
    ring.rotation.x = Math.PI / 2;
  }
  disc(record, '#eb5336', 0, 0.61, 0, 0.9, 0.04);
  disc(record, '#efbc54', 0, 0.64, 0, 0.57, 0.025);
  disc(record, '#bfcad2', 0, 0.74, 0, 0.085, 0.22);
  label(record, '45', 0, 0.66, 0.31, 0.29);
  disc(scene, '#36343d', 3, 0.57, -1.87, 0.51, 0.42);
  const arm = new T.Group();
  arm.position.set(3, 0.91, -1.87);
  scene.add(arm);
  disc(arm, '#bfcad2', 0, 0, 0, 0.31, 0.38);
  block(arm, '#55596a', 0, 0, -0.53, 0.44, 0.42, 0.63, 0.07);
  block(arm, '#aab8c0', 0, 0, 1.41, 0.15, 0.16, 2.86, 0.07);
  block(arm, '#242c37', 0, -0.05, 2.82, 0.42, 0.27, 0.6, 0.06);
  block(arm, '#ff5938', 0, -0.21, 3, 0.35, 0.08, 0.22);
  for (let i = 0; i < 2; i++) disc(scene, '#282638', 3, 0.45, 1.16 + i * 0.95, 0.34, 0.23);
  const notes = answer.split(' ');
  const period = 60 / 45;
  const index = (t: number) => Math.min(notes.length - 1, Math.floor(t / period));
  return {
    duration: notes.length * period,
    draw(t: number) {
      record.rotation.y = (-2 * Math.PI * t) / period;
      arm.rotation.y = -0.61 - t * 0.032;
      return notes.map((n, i) => (index(t) === i ? '[' + n + ']' : n)).join('  ');
    },
    note(t: number) {
      const [pitch, octave] = notes[index(t)];
      const offset = [0, 2, 4, 5, 7, 9, 11]['CDEFGAB'.indexOf(pitch)] + 12 * (Number(octave) - 4) - 9;
      return 440 * 2 ** (offset / 12);
    },
  };
}

type HubCall = { pictures: string[]; answer: { call: { tool: string } } };
export function alarm(stage: Stage, calls: HubCall[], invalidate: () => void) {
  const { scene } = stage;
  tabletop(stage, 2, 5.2, 11);
  block(scene, '#2a303c', 0, -0.25, 0, 5.7, 0.4, 2.5, 0.17);
  const hub = new T.Group();
  hub.position.y = 1.96;
  hub.rotation.x = -0.26;
  scene.add(hub);
  block(hub, '#f3eadb', 0, 0, 0, 7.62, 4.94, 0.66, 0.26);
  block(hub, '#202737', 0, 0, 0.31, 7.48, 4.8, 0.12, 0.06);
  stage.camera.lookAt(0, 2, 0);
  const loader = new T.TextureLoader();
  const screens = calls.map(({ pictures }) => {
    const map = loader.load('/rl/calls/pictures/' + pictures[0], invalidate);
    map.colorSpace = T.SRGBColorSpace;
    const screen = new T.Mesh(new T.PlaneGeometry(7.1, 4.4375), new T.MeshBasicMaterial({ map }));
    screen.position.z = 0.38;
    hub.add(screen);
    return screen;
  });
  const interval = 2.5;
  return {
    duration: interval * calls.length,
    draw(t: number) {
      const i = Math.min(calls.length - 1, Math.floor(t / interval));
      screens.forEach((screen, n) => (screen.visible = i === n));
      return 'Screen ' + (i + 1) + ' / ' + calls.length + '  ·  ' + calls[i].answer.call.tool + '()';
    },
  };
}
