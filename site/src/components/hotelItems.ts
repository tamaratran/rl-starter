// The things a guest packs in the Hotel Room, each drawn as one model in place of the
// environment's boxes and rods. A model stands on its foot at the origin (y up, +z into the
// room) and stays inside the size the environment gives its kind, so a take still lands on it.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

type Look = {
  flat: (paint: string, skin?: string) => THREE.Material;
  striped: (base: string, pale: string) => THREE.Material;
};

const INK = '#26282d';
const PALE = '#f4f1e8';
const STEEL = '#b9bec4';
const HANGS: Record<string, number> = { jacket: 170, shirt: 140, bathrobe: 200, 'tote bag': 130 };

const shade = (paint: string, by: number) => '#' + new THREE.Color(paint).multiplyScalar(by).getHexString();

const printed = new Map<string, THREE.Material>();
// A printed face: a cover, a screen or a keyboard, drawn once on a canvas.
const print = (key: string, width: number, height: number, draw: (pen: CanvasRenderingContext2D, w: number, h: number) => void, glow = 0) => {
  if (!printed.has(key)) {
    const canvas = document.createElement('canvas');
    canvas.width = width * 4;
    canvas.height = height * 4;
    const pen = canvas.getContext('2d')!;
    pen.scale(4, 4);
    draw(pen, width, height);
    const picture = new THREE.CanvasTexture(canvas);
    picture.colorSpace = THREE.SRGBColorSpace;
    picture.anisotropy = 8;
    printed.set(
      key,
      new THREE.MeshStandardMaterial({ map: picture, roughness: 0.6, envMapIntensity: glow ? 0.25 : 1, emissiveMap: glow ? picture : null, emissive: glow ? '#fff' : '#000', emissiveIntensity: glow }),
    );
  }
  return printed.get(key)!;
};

// The environment draws its things large enough to click; the page brings the bulkiest nearer to life size.
const SIZES: Record<string, number> = { 'hair dryer': 0.62, kettle: 0.75, headphones: 0.75, umbrella: 0.8, hat: 0.8, shoes: 0.8, laptop: 0.8, backpack: 0.85, mug: 0.85, sunglasses: 0.85 };

export const size = (kind: string) => SIZES[kind] ?? 1;
export const hangs = (kind: string) => (HANGS[kind] ?? 0) * size(kind);

export function thing(kind: string, paint: string, striped: boolean, look: Look) {
  const group = new THREE.Group();
  const dark = shade(paint, 0.62);
  const skin = (color: string, kind = 'plastic') => look.flat(color, kind);
  const put = (geometry: THREE.BufferGeometry, material: THREE.Material, at: number[] = [0, 0, 0], turn: number[] = [0, 0, 0]): THREE.Mesh => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(at[0], at[1], at[2]);
    mesh.rotation.set(turn[0], turn[1], turn[2]);
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  };
  const block = (w: number, h: number, d: number, round = 2) => new RoundedBoxGeometry(w, h, d, 3, Math.min(round, w / 2, h / 2, d / 2));
  const turned = (profile: number[][]) => new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), 40);
  const pipe = (path: number[][], radius: number) =>
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path.map(([x, y, z]) => new THREE.Vector3(x, y, z ?? 0))), 40, radius, 10);
  const cut = (outline: number[][], deep: number, bevel = 2) => {
    const shape = new THREE.Shape(outline.map(([x, y]) => new THREE.Vector2(x, y)));
    const solid = new THREE.ExtrudeGeometry(shape, { depth: deep, bevelEnabled: bevel > 0, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 3, curveSegments: 16 });
    solid.translate(0, 0, -deep / 2);
    return solid;
  };
  const disc = (radius: number, thick: number) => new THREE.CylinderGeometry(radius, radius, thick, 32);
  // Pale bands across a fabric, measured in the thing's own space so they run on over its parts.
  const bands = (mesh: THREE.Mesh, axis: 'x' | 'y', gap: number) => {
    if (!striped) return mesh;
    const point = new THREE.Vector3();
    const { position, uv } = mesh.geometry.attributes;
    mesh.updateMatrix();
    for (let i = 0; i < uv.count; i++) {
      point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrix);
      uv.setXY(i, point[axis] / (2 * gap), 0.5);
    }
    mesh.material = look.striped(paint, paint === '#f1f0ea' ? '#8d8f96' : '#f6f1e4');
    return mesh;
  };
  const face = (w: number, h: number) => new THREE.PlaneGeometry(w, h);
  const rounded = (pen: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) => {
    pen.beginPath();
    if (pen.roundRect) pen.roundRect(x, y, w, h, r);
    else pen.rect(x, y, w, h); // Safari 15
    pen.fill();
  };

  if (kind === 'toothbrush') {
    put(turned([[0, 0], [11, 0], [13, 34], [12, 34], [10.2, 2], [0, 2]]), skin('#dfe7ea', 'glass'));
    put(pipe([[-4, 4, 0], [1, 30, 0], [6, 50, 0], [7, 60, 0]], 2), skin(paint), [0, 0, 0]);
    put(block(4.4, 13, 3.4, 1.4), skin(paint), [6.4, 55, 0], [0, 0, -0.12]);
    put(block(4.2, 11, 4.6, 0.6), skin(PALE, 'fabric'), [3.6, 55.3, 0], [0, 0, -0.12]);
  } else if (kind === 'bottle') {
    put(turned([[0, 0], [12.5, 0], [14, 2], [14, 44], [12, 51], [6, 57], [5.2, 60], [0, 60]]), skin(paint));
    put(turned([[14.3, 14], [14.3, 36]]), print('bottle label', 90, 22, (pen, w, h) => {
      pen.fillStyle = PALE;
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = '#6d7480';
      for (const x of [8, 53]) {
        pen.fillRect(x, 5, 28, 3.4);
        pen.fillRect(x + 4, 11, 20, 1.6);
        pen.fillRect(x + 6, 15, 16, 1.6);
      }
    }));
    put(turned([[0, 59], [6.4, 59], [6.4, 69], [5.4, 70], [0, 70]]), skin('#e4e4e2'));
  } else if (kind === 'mug') {
    put(turned([[0, 0], [15, 0], [16.5, 2], [17, 40], [15.2, 40], [14.6, 4], [0, 4]]), skin(paint, 'china'), [-5, 0, 0]);
    put(disc(14.8, 0.6), skin('#4a2f1e'), [-5, 35, 0]);
    put(new THREE.TorusGeometry(10, 2.8, 12, 28, Math.PI), skin(paint, 'china'), [11, 20, 0], [0, 0, -Math.PI / 2]);
  } else if (kind === 'phone') {
    const lean = -0.16;
    const stand = (y: number, z: number) => [0, 30 + (y - 30) * Math.cos(lean) - z * Math.sin(lean), 5 + z * Math.cos(lean) + (y - 30) * Math.sin(lean)];
    put(block(34, 60, 4.2, 2), skin(paint), stand(30, 0), [lean, 0, 0]);
    put(face(30.5, 56.5), print('phone screen', 30, 56, (pen, w, h) => {
      const sky = pen.createLinearGradient(0, 0, 0, h);
      sky.addColorStop(0, '#28406e');
      sky.addColorStop(1, '#0f1626');
      pen.fillStyle = sky;
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = '#f4f6fa';
      pen.font = '600 9px sans-serif';
      pen.textAlign = 'center';
      pen.fillText('9:41', w / 2, 16);
      const tiles = ['#5fc66d', '#f2b63c', '#e9574c', '#4f9df0', '#b06ce0', '#f4f6fa', '#3fc1c9', '#f08a4b'];
      tiles.forEach((tile, k) => {
        pen.fillStyle = tile;
        rounded(pen, 3.2 + (k % 4) * 6.4, 26 + Math.floor(k / 4) * 7.4, 4.6, 4.6, 1.2);
      });
      pen.fillStyle = '#ffffff55';
      rounded(pen, 4, 47, 22, 5.6, 2.4);
    }, 0.1), stand(30, 2.2), [lean, 0, 0]);
  } else if (kind === 'sunglasses') {
    for (const x of [-17, 17]) {
      put(new THREE.TorusGeometry(11.6, 2.3, 12, 36), skin(paint), [x, 13, 0]).scale.set(1.12, 0.92, 1);
      put(disc(11.4, 1.2), skin('#20262c', 'screen'), [x, 13, 0], [Math.PI / 2, 0, 0]).scale.set(1.12, 1, 0.92);
      put(pipe([[x * 1.75, 17, -1], [x * 1.82, 17, -24], [x * 1.8, 9, -38]], 1.7), skin(paint));
    }
    put(pipe([[-5.5, 17, 0], [0, 19.5, 0.5], [5.5, 17, 0]], 2), skin(paint));
  } else if (kind === 'passport') {
    const lean = -0.14;
    put(block(40, 52, 3.4, 1.6), skin(paint, 'fabric'), [0, 26, 2], [lean, 0, 0]);
    put(block(38.6, 50.6, 2.2, 0.4), skin(PALE, 'paper'), [0.9, 26, 2], [lean, 0, 0]);
    put(face(40, 52), print(`passport ${paint}`, 40, 52, (pen, w, h) => {
      pen.fillStyle = paint;
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = pen.strokeStyle = '#ecd58a';
      pen.font = '700 5.4px serif';
      pen.textAlign = 'center';
      pen.fillText('PASSPORT', w / 2, 11);
      pen.lineWidth = 1.1;
      pen.beginPath();
      pen.arc(w / 2, 27, 8.6, 0, Math.PI * 2);
      pen.moveTo(w / 2 - 8.6, 27);
      pen.lineTo(w / 2 + 8.6, 27);
      pen.moveTo(w / 2, 18.4);
      pen.lineTo(w / 2, 35.6);
      pen.ellipse(w / 2, 27, 4.2, 8.6, 0, 0, Math.PI * 2);
      pen.stroke();
      rounded(pen, w / 2 - 6, 43, 12, 4, 0.8);
    }), [0, 26 + 0.25, 2 + 1.76], [lean, 0, 0]);
  } else if (kind === 'charger') {
    put(block(24, 24, 18, 4), skin(paint), [-17, 12, 0]);
    for (const z of [-4.5, 4.5]) put(block(1.6, 12, 5.4, 0.5), skin(STEEL, 'steel'), [-17, 29, z]);
    put(pipe([[-5, 7, 0], [4, 3, -5], [14, 2.6, 7], [22, 2.6, -6], [12, 2.6, -10], [3, 2.6, 6], [14, 2.6, 12], [24, 2.6, 4]], 1.7), skin(paint));
    put(block(9, 4.4, 6.4, 1.2), skin(STEEL, 'steel'), [27, 2.6, 2], [0, 0.5, 0]);
  } else if (kind === 'notepad') {
    const lean = -0.5;
    const up = (y: number, z = 0) => [-7, 3 + y * Math.cos(lean) - z * Math.sin(lean), 12 + y * Math.sin(lean) + z * Math.cos(lean)];
    put(block(40, 34, 3.6, 0.8), skin(PALE, 'paper'), up(17), [lean, 0, 0]);
    put(block(40.6, 34.6, 1, 0.4), skin(paint, 'paper'), up(17, -2.2), [lean, 0, 0]);
    put(face(39, 33), print(`notepad ${paint}`, 39, 33, (pen, w, h) => {
      pen.fillStyle = '#fbfaf4';
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = paint;
      pen.fillRect(0, 0, w, 6);
      pen.fillStyle = '#9aa6b8';
      for (let y = 11; y < h - 2; y += 4.4) pen.fillRect(4, y, w - 8, 0.6);
      pen.strokeStyle = '#3b4250';
      pen.lineWidth = 0.9;
      pen.beginPath();
      pen.moveTo(5, 13.5);
      pen.bezierCurveTo(10, 9.5, 14, 16.5, 20, 13);
      pen.moveTo(5, 18);
      pen.bezierCurveTo(12, 15, 18, 20, 28, 17.4);
      pen.stroke();
    }), up(17, 1.86), [lean, 0, 0]);
    for (let x = -16; x <= 16; x += 4) put(new THREE.TorusGeometry(2.2, 0.5, 6, 14), skin(STEEL, 'steel'), [x + up(34)[0], up(34)[1], up(34)[2]], [0, Math.PI / 2, 0]);
    put(pipe([[19, 2.4, 14], [24, 2.4, -8]], 2.2), skin(paint));
    put(new THREE.ConeGeometry(2.2, 6, 14), skin(INK), [18.3, 2.4, 17], [Math.PI / 2, 0, 0.22]);
  } else if (kind === 'remote') {
    const lean = -0.18;
    put(block(22, 62, 7, 3.4), skin(paint), [0, 31, 6], [lean, 0, 0]);
    put(face(18, 57), print(`remote ${paint}`, 18, 57, (pen, w) => {
      const light = new THREE.Color(paint).getHSL({ h: 0, s: 0, l: 0 }).l > 0.5;
      pen.fillStyle = paint;
      pen.fillRect(0, 0, w, 57);
      pen.fillStyle = '#d0342c';
      pen.beginPath();
      pen.arc(w / 2, 6, 2.8, 0, Math.PI * 2);
      pen.fill();
      pen.fillStyle = light ? '#3a3f47' : '#e8e8e8';
      pen.beginPath();
      pen.arc(w / 2, 20, 6.6, 0, Math.PI * 2);
      pen.fill();
      pen.fillStyle = paint;
      pen.beginPath();
      pen.arc(w / 2, 20, 2.6, 0, Math.PI * 2);
      pen.fill();
      pen.fillStyle = light ? '#3a3f47' : '#e8e8e8';
      for (let row = 0; row < 4; row++) for (let col = 0; col < 3; col++) rounded(pen, 2.2 + col * 5, 31 + row * 6, 3.6, 3.6, 1.2);
    }), [0, 31 + 0.65, 6 + 3.6], [lean, 0, 0]);
  } else if (kind === 'book') {
    const lean = -0.2;
    const cover = paint === PALE ? '#2f5d8a' : paint;
    put(block(50, 36, 11, 0.8), skin(PALE, 'paper'), [1.5, 18, 4], [lean, 0, 0]);
    put(block(52, 37.4, 1.4, 0.5), skin(cover, 'paper'), [0, 18 + 1.25, 4 + 6], [lean, 0, 0]);
    put(block(52, 37.4, 1.4, 0.5), skin(cover, 'paper'), [0, 18 - 1.25, 4 - 6], [lean, 0, 0]);
    put(block(1.6, 37.4, 13.4, 0.6), skin(cover, 'paper'), [-25.4, 18, 4], [lean, 0, 0]);
    put(face(50, 36), print(`book ${cover}`, 50, 36, (pen, w, h) => {
      pen.fillStyle = cover;
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = PALE;
      pen.fillRect(4, 0, 1, h);
      pen.font = '700 6.6px serif';
      pen.textAlign = 'center';
      pen.fillText('TRAVEL', w / 2 + 2, 14);
      pen.font = '4px serif';
      pen.fillText('a novel', w / 2 + 2, 21);
      pen.fillRect(w / 2 - 8, 26, 20, 0.8);
    }), [0, 18 + 1.4, 4 + 6.74], [lean, 0, 0]);
  } else if (kind === 'wallet') {
    const lean = -0.16;
    put(block(48, 30, 9, 3), skin(paint, 'fabric'), [0, 15, 4], [lean, 0, 0]);
    put(block(30, 8, 1.2, 0.5), skin('#e8eef6', 'paper'), [-4, 31, 0], [lean, 0, 0]);
    put(block(14, 9, 2.4, 1), skin(dark, 'fabric'), [18, 15.6, 9], [lean, 0, 0]);
    put(disc(2.6, 1.6), skin('#d9b24a', 'steel'), [13.6, 15.9, 10.4], [Math.PI / 2 + lean, 0, 0]);
    put(block(48.4, 0.9, 9.2, 0.4), skin(dark, 'fabric'), [0, 15, 4], [lean, 0, 0]);
  } else if (kind === 'towel') {
    for (let layer = 0; layer < 3; layer++) {
      const y = layer * 16.4 + 8;
      bands(put(block(108 - layer * 3, 15.4, 62, 7.4), skin(paint, 'fabric'), [0, y, 0]), 'x', 11);
    }
  } else if (kind === 'laptop') {
    const open = -0.22;
    put(block(120, 5, 78, 2.4), skin(paint, 'steel'), [0, 2.5, 0]);
    put(face(104, 44), print('laptop keys', 104, 44, (pen, w, h) => {
      pen.fillStyle = '#2b3038';
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = '#151820';
      for (let row = 0; row < 5; row++) for (let col = 0; col < 14; col++) rounded(pen, 1.2 + col * 7.3, 1.2 + row * 8.4, 6.2, 7.2, 1.2);
    }), [0, 5.06, -12], [-Math.PI / 2, 0, 0]);
    put(face(36, 20), skin(shade(paint, 0.86), 'steel'), [0, 5.06, 25], [-Math.PI / 2, 0, 0]);
    const lid = (y: number, z: number) => [0, 5 + y * Math.cos(open) - z * Math.sin(open), -30 + y * Math.sin(open) + z * Math.cos(open)];
    put(block(120, 72, 3.6, 2), skin(paint, 'steel'), lid(36, 0), [open, 0, 0]);
    put(face(112, 64), print('laptop screen', 112, 64, (pen, w, h) => {
      const sky = pen.createLinearGradient(0, 0, w, h);
      sky.addColorStop(0, '#7fb2e8');
      sky.addColorStop(1, '#31579a');
      pen.fillStyle = sky;
      pen.fillRect(0, 0, w, h);
      pen.fillStyle = '#f6f8fb';
      rounded(pen, 12, 9, 58, 38, 2);
      pen.fillStyle = '#d9dee6';
      pen.fillRect(12, 9, 58, 6);
      pen.fillStyle = '#8f9bb0';
      for (let y = 20; y < 44; y += 5) pen.fillRect(17, y, y % 2 ? 40 : 46, 1.6);
      pen.fillStyle = '#ffffffaa';
      rounded(pen, 30, 54, 52, 7, 3);
    }, 0.12), lid(36, 1.9), [open, 0, 0]);
  } else if (kind === 'backpack') {
    put(block(86, 104, 38, 17), skin(paint, 'fabric'), [0, 52, 0]);
    put(block(64, 46, 12, 6), skin(dark, 'fabric'), [0, 30, 20]);
    put(pipe([[-28, 44, 26.4], [0, 46, 26.6], [28, 44, 26.4]], 1.1), skin(STEEL, 'steel'));
    put(pipe([[-36, 76, 16], [-20, 90, 19.6], [0, 93, 20], [20, 90, 19.6], [36, 76, 16]], 1.2), skin(STEEL, 'steel'));
    put(pipe([[-11, 102, 0], [-9, 114, 0], [9, 114, 0], [11, 102, 0]], 3), skin(INK, 'fabric'));
    for (const x of [-46, 46]) put(block(8, 40, 22, 4), skin(dark, 'fabric'), [x * 0.96, 26, 2]);
    for (const x of [-26, 26]) put(block(11, 84, 5, 2), skin(dark, 'fabric'), [x, 50, -20]);
  } else if (kind === 'shoes') {
    const side = [[-27, 4], [27, 4], [28, 9], [24, 15], [10, 19], [0, 28], [-6, 35], [-25, 36], [-27, 30]];
    for (const [x, z, turn] of [[-22, -10, 0.34], [20, 12, 0.22]]) {
      const shoe = new THREE.Group();
      const add = (geometry: THREE.BufferGeometry, material: THREE.Material, at: number[], spin: number[] = [0, 0, 0]) => {
        const mesh = new THREE.Mesh(geometry, material);
        mesh.position.set(at[0], at[1], at[2]);
        mesh.rotation.set(spin[0], spin[1], spin[2]);
        mesh.castShadow = mesh.receiveShadow = true;
        shoe.add(mesh);
      };
      add(cut(side, 15, 4), skin(paint, 'fabric'), [0, 0, 0]);
      add(block(60, 6, 24, 2.6), skin(PALE), [0.5, 3, 0]);
      add(block(13, 3, 20, 1.4), skin(PALE), [24, 9.4, 0], [0, 0, -0.3]);
      add(block(15, 2.4, 15, 1), skin(INK, 'fabric'), [-15, 37, 0]);
      for (let lace = 0; lace < 4; lace++) add(block(2.2, 1.6, 17, 0.7), skin(PALE, 'fabric'), [9.4 - lace * 4.6, 21.4 + lace * 4.7, 0], [0, 0, -0.8]);
      shoe.position.set(x, 0, z);
      shoe.rotation.y = turn;
      group.add(shoe);
    }
  } else if (kind === 'hat') {
    put(turned([[0, 3], [27, 3], [38, 2.2], [50, 0.4], [51.4, 1.6], [50, 3.4], [38, 5.2], [28, 6], [0, 6]]), skin(dark, 'fabric'));
    bands(put(turned([[27.4, 5], [28, 16], [26.6, 34], [23, 44], [16, 48.6], [7, 49.6], [0, 49.6]]), skin(paint, 'fabric')), 'y', 9);
    put(turned([[28.6, 6], [28.9, 14], [28, 14.4], [27.8, 6]]), skin(INK, 'fabric'));
  } else if (kind === 'kettle') {
    put(turned([[0, 0], [33, 0], [33, 6], [0, 6]]), skin(INK));
    put(turned([[0, 6], [31, 6], [31.6, 12], [29, 46], [24, 68], [0, 68]]), skin(paint, 'steel'));
    put(turned([[0, 67], [23.4, 67], [20, 73], [8, 76], [0, 76]]), skin(INK));
    put(new THREE.SphereGeometry(5.4, 20, 14), skin(INK), [0, 79.6, 0]);
    put(new THREE.CylinderGeometry(3.6, 7.4, 26, 20), skin(paint, 'steel'), [-32, 56, 0], [0, 0, 0.78]);
    put(pipe([[20, 68, 0], [35, 65, 0], [39, 48, 0], [37, 26, 0], [29, 14, 0]], 4.2), skin(INK));
    put(block(1.4, 20, 8, 0.6), skin('#9ad0ee', 'glass'), [-29.4, 30, 0], [0, 0, 0.05]);
  } else if (kind === 'hair dryer') {
    // The barrel points right, with the grille behind it and the grip dropping to a cord.
    put(turned([[0, 0], [15, 0], [18.6, 5], [19.4, 20], [17.4, 34], [13.6, 46], [0, 46]]), skin(paint), [-24, 56, 0], [0, 0, -Math.PI / 2]);
    put(turned([[12.4, 0], [14, 0], [11.4, 18], [9.6, 18]]), skin(INK), [21, 56, 0], [0, 0, -Math.PI / 2]);
    put(disc(15.4, 1.4), skin(INK), [-24.6, 56, 0], [0, 0, Math.PI / 2]);
    for (const ring of [4, 8, 12]) put(new THREE.TorusGeometry(ring, 0.8, 6, 24), skin(STEEL, 'steel'), [-25.6, 56, 0], [0, Math.PI / 2, 0]);
    put(block(17, 42, 13, 5.6), skin(paint), [-11, 22, 0], [0, 0, 0.2]);
    put(block(4, 9, 4.4, 1), skin(INK), [-2.4, 28, 0], [0, 0, 0.2]);
    put(turned([[0, 0], [6, 0], [4.6, 5], [0, 5]]), skin(INK), [-7, 0, 0]);
    put(pipe([[-7, 2, 0], [-6, 1.6, 12], [8, 1.6, 20], [26, 1.6, 12], [38, 1.6, 20]], 1.5), skin(INK));
  } else if (kind === 'headphones') {
    const arc = Array.from({ length: 13 }, (_, k) => {
      const a = (k / 12) * Math.PI;
      return [33 * Math.cos(a), 40 + 34 * Math.sin(a), 0];
    });
    put(pipe(arc, 3.2), skin(INK));
    put(pipe(arc.slice(3, 10), 5), skin(dark, 'fabric'));
    for (const x of [-33, 33]) {
      put(pipe([[x, 40, 0], [x, 28, 0]], 2.4), skin(STEEL, 'steel'));
      put(turned([[0, 0], [17, 0], [18.4, 3], [18.4, 9], [15, 12], [0, 12]]), skin(paint), [x + Math.sign(x) * 8, 22, 0], [0, 0, Math.sign(x) * Math.PI / 2]);
      put(new THREE.TorusGeometry(12.6, 5, 12, 30), skin(INK, 'fabric'), [x - Math.sign(x) * 5, 22, 0], [0, Math.PI / 2, 0]);
    }
  } else if (kind === 'umbrella') {
    // Folded and lying down: the wrapped canopy, its strap, a steel tip and a crook handle.
    const canopy = turned([[0, 0], [5, 0], [11.4, 8], [13.6, 34], [13.8, 62], [11, 78], [5.4, 84], [0, 84]]);
    const { position } = canopy.attributes;
    for (let i = 0; i < position.count; i++) {
      const fold = 1 + 0.07 * Math.cos(8 * Math.atan2(position.getZ(i), position.getX(i)));
      position.setXYZ(i, position.getX(i) * fold, position.getY(i), position.getZ(i) * fold);
    }
    canopy.computeVertexNormals();
    bands(put(canopy, skin(paint, 'fabric'), [-34, 15, 0], [0, 0, -Math.PI / 2]), 'x', 12);
    put(turned([[14.6, 0], [14.6, 6]]), skin(dark, 'fabric'), [4, 15, 0], [0, 0, -Math.PI / 2]);
    put(pipe([[49, 15, 0], [64, 15, 0]], 1.8), skin(STEEL, 'steel'));
    put(pipe([[-34, 15, 0], [-44, 15, 0], [-52, 15.4, 0], [-58, 18, 0], [-61, 24, 0], [-58.6, 30, 0], [-52.6, 31.4, 0], [-48.6, 27.4, 0]], 3.6), skin(INK, 'wood'));
  } else if (kind === 'slippers') {
    const sole = [[-13, -30], [13, -30], [16, -8], [15, 20], [8, 32], [-8, 32], [-15, 20], [-16, -8]];
    // Turned a little, so the open heel and the pale sole show beside the toe.
    for (const [x, z, turn] of [[-24, 2, 0.7], [22, -2, 0.5]]) {
      const slipper = new THREE.Group();
      const add = (mesh: THREE.Mesh) => {
        slipper.add(mesh);
        return mesh;
      };
      add(put(cut(sole, 3, 1.6), skin('#e9e2d0', 'fabric'), [0, 3, 0], [Math.PI / 2, 0, 0]));
      const cap = new THREE.SphereGeometry(1, 28, 16, 0, Math.PI * 2, 0, Math.PI / 2);
      add(put(cap, skin(paint, 'fabric'), [0, 4.6, 12])).scale.set(15.6, 11, 19);
      add(put(new THREE.TorusGeometry(14, 2.4, 8, 24, Math.PI), skin(PALE, 'fabric'), [0, 5, -6], [-0.5, 0, 0]));
      slipper.position.set(x, 0, z);
      slipper.rotation.y = turn;
      group.add(slipper);
    }
  } else if (kind === 'tote bag') {
    const high = HANGS[kind];
    bands(put(cut([[-40, 0], [40, 0], [45, high - 52], [-45, high - 52]], 15, 3.4), skin(paint, 'fabric')), 'y', 16);
    for (const z of [-7, 8]) {
      const strap = Array.from({ length: 11 }, (_, k) => {
        const a = (k / 10) * Math.PI;
        return [24 * Math.cos(a), high - 56 + 48 * Math.sin(a), z];
      });
      put(pipe(strap, 2.6), skin(z > 0 ? INK : '#3a3d44', 'fabric'));
    }
    put(block(30, 22, 1, 0.4), skin(dark, 'fabric'), [0, 34, 10.6]);
  } else if (HANGS[kind]) {
    const high = HANGS[kind];
    const wide = { jacket: 42, shirt: 38, bathrobe: 45 }[kind]!;
    const top = high - 14;
    const reach = { jacket: 0.55, shirt: 0.36, bathrobe: 0.6 }[kind]! * high;
    const right = [[wide + (kind === 'bathrobe' ? 5 : 0), 0], [wide, top - 38], [wide + 7, top - reach], [wide + 20, top - reach + 5], [wide + 4, top - 7], [10, top]];
    const outline = [...right, [0, top - (kind === 'shirt' ? 5 : 13)], ...right.map(([x, y]) => [-x, y]).reverse()];
    bands(put(cut(outline, 13, 3.4), skin(paint, 'fabric')), 'y', 16);
    put(pipe([[-wide - 2, top - 5, 0], [-12, top + 1, 0], [0, top + 3, 0], [12, top + 1, 0], [wide + 2, top - 5, 0]], 2.6), skin('#8a6a44', 'wood'));
    put(pipe([[0, top + 3, 0], [0, high - 5, 0], [3.4, high - 1.4, 0], [6.6, high - 4.6, 0]], 1.3), skin(STEEL, 'steel'));
    const front = 10.2;
    const lapel = (inner: number[][], color: string) => {
      for (const side of [-1, 1]) put(cut(inner.map(([x, y]) => [side * x, y]), 1.6, 0.5), skin(color, 'fabric'), [0, 0, front]);
    };
    if (kind === 'shirt') {
      lapel([[1, top - 5], [11, top + 1], [15, top - 9], [3, top - 17]], PALE);
      put(block(4.4, top - 18, 1.2, 0.4), skin(PALE, 'fabric'), [0, (top - 18) / 2, front]);
      for (let y = top - 28; y > 8; y -= 20) put(disc(1.7, 1), skin('#d8d2c2'), [0, y, front + 1], [Math.PI / 2, 0, 0]);
      put(block(15, 17, 1.2, 0.4), skin(dark, 'fabric'), [20, top - 46, front]);
    } else if (kind === 'jacket') {
      lapel([[1, top - 60], [9, top - 1], [22, top - 16], [13, top - 34]], dark);
      put(block(2.4, top - 60, 1.4, 0.4), skin(STEEL, 'steel'), [0, (top - 60) / 2, front]);
      for (const x of [-21, 21]) put(block(21, 5, 1.6, 0.6), skin(dark, 'fabric'), [x, 40, front]);
      for (const side of [-1, 1]) put(block(15, 6, 14, 2), skin(dark, 'fabric'), [side * (wide + 13.6), top - reach + 4.6, 0], [0, 0, side * 0.36]);
    } else {
      lapel([[1, top - 84], [10, top - 1], [21, top - 8], [16, top - 50], [8, top - 84]], PALE);
      put(block(wide * 2 + 5, 9, 16.4, 2), skin(dark, 'fabric'), [0, high * 0.5, 0]);
      for (const x of [-7, 9]) put(block(7, 40, 2, 0.8), skin(dark, 'fabric'), [x, high * 0.5 - 22, front + 0.6], [0, 0, x * 0.012]);
      for (const x of [-25, 25]) put(block(18, 20, 1.4, 0.5), skin(dark, 'fabric'), [x, high * 0.28, front]);
    }
  }
  return group;
}
