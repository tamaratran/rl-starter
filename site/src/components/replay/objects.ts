import * as T from 'three';
import { block, label, tabletop, type Stage } from './stage';

export function keyboard(stage: Stage, word: string) {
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
      const color = i < 5 ? '#9acfc5' : '#efe4d0';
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
        key.body.material.color.set(active ? '#13bc93' : key.color);
      }
      return word.slice(0, index + 1);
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
