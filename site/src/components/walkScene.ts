import * as THREE from 'three';
import { hangs, size, thing } from './hotelItems';
import type { Dance } from '../observations/cameraman';
import type { Outfit, Spot } from './concert';
import { addDeck, type Board } from './labyrinth';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { hotelLights } from './hotelMotion';
import { carpet, officeLights } from './officeMotion';

type Paint = string | { pattern: string; color: string; size: number };
type Stripes = { direction: number[]; start: number; gap: number; pale: string };
type Solid =
  | { kind: 'box'; low: number[]; high: number[]; color: Paint; skin?: string; added?: boolean; picture?: string; bevel?: number } // `picture` is painted on its top
  | { kind: 'sheet'; origin: number[]; across: number[]; down: number[]; picture: string; flip: boolean; clear: boolean; soft: boolean } // a flat painted surface
  | { kind: 'rod'; a: number[]; b: number[]; radius: number; color: Paint; skin?: string }
  | { kind: 'egg'; middle: number[]; radii: number[]; color: Paint; skin?: string }
  | { kind: 'can'; x: number; z: number; foot: number; top: number; wide: number; narrow: number; color: Paint };
export type Scene = {
  details?: boolean; // Some worlds build their full geometry per round.
  lights?: 'hotel' | 'office' | 'bedroom'; // The hotel room's window, sconces and lamps, the office's, or the bedroom's window, instead of ceiling panels.
  // The office's loose things: where each is every 0.1 s of the shaking (moved x, y, z, turn about `axis`, spin about the upright).
  poses?: Record<string, { pivot: number[]; axis: number[]; samples: number[][] }>;
  floor: number;
  wall: number; // how far ahead of the eye the far wall is
  half: number; // half the room's depth
  across?: number; // half its width, where it is not square
  pace: number; // how far from the middle a visitor may walk, front to back
  ceiling?: number;
  fov?: number;
  start?: number[]; // x and z, from the middle, where the visitor first stands
  aisle?: { halfWidth: number; front: number }; // limits in the scene's x-right, z-ahead coordinates
  look?: [number, number]; // starting yaw and pitch in radians
  lens?: { width: number; height: number; focal: number; middle: [number, number] };
  // no room to walk: the visitor circles this point from this far. `sky` puts it in space, with
  // the sun's direction, the stars' directions and a picture of the Earth below (three.js axes).
  turn?: { about: number[]; far: number; look?: number[]; sky?: { earth: string; stars: number[]; sun: number[] }; open?: string; span?: number[]; keep?: number[] };
  // `open` is out of doors: no photographed room behind, only this colour where nothing is painted
  // a dark hall: no ceiling lamps, only these coloured lights (from, to, colour) and one white light from the stage
  night?: {
    lamps: [number[], number[], string][];
    stage: number[];
    count: number;
    crowd: { outfits: Outfit[]; spots: Spot[] };
    unit: number;
    body: number;
    stride: number;
    pardon: number;
  };
  cracks?: [number, number, number, number, number, number][][]; // rows of x, y, end x, end y, depth, radius
  dance?: Dance;
  eye?: number[]; // the tripod's lens the dancers were filmed from
  board?: Board;
  marblePath?: number[][]; // x,y,z and the two board slopes every 100 ms
  solids: (Solid & { seared?: boolean; stripes?: Stripes; standIn?: boolean; motion?: string; item?: string; anchor?: number[]; paint?: string; striped?: boolean; facing?: number })[];
};

const HIGH = -440; // where the page puts a ceiling when the environment's walls have no top
export const MATERIALS = '/rl/scenes/materials';

// The environment measures x right, y down and z ahead of the eye; three.js has y up and z behind.
export const at = (p: number[]) => new THREE.Vector3(p[0], -p[1], -p[2]);

const SCALE = 119; // the environment's units in one metre, taking the cook's eye as 1.6 m up
const PHOTOS = { floor: 1.7, tile: 2.4, plaster: 2, wood: 1 }; // metres each photograph covers

// Photographed materials (Poly Haven, CC0), kept in a folder beside the scene.
export const photographs = (folder: string, renderer: THREE.WebGLRenderer) => {
  const loader = new THREE.TextureLoader();
  const sharp = renderer.capabilities.getMaxAnisotropy();
  const made = new Map<string, THREE.MeshStandardMaterial>();
  const sheet = (name: string, colour: boolean) => {
    const texture = loader.load(`${folder}/${name}.jpg`);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.anisotropy = sharp;
    if (colour) texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  };
  const photo = (kind: keyof typeof PHOTOS, tint: string, gloss = 1) => {
    const key = `${kind} ${tint} ${gloss}`;
    if (!made.has(key))
      made.set(
        key,
        new THREE.MeshStandardMaterial({
          map: sheet(`${kind}-color`, true),
          normalMap: sheet(`${kind}-normal`, false),
          roughnessMap: kind === 'floor' ? null : sheet(`${kind}-rough`, false),
          roughness: kind === 'floor' ? 0.72 : gloss,
          color: tint,
          envMapIntensity: kind === 'floor' ? 0.35 : 1,
        }),
      );
    return made.get(key)!;
  };
  const flat = (paint: string, skin?: string) => {
    const key = `${skin} ${paint}`;
    if (made.has(key)) return made.get(key)!;
    const color = new THREE.Color(paint);
    const hsl = { h: 0, s: 0, l: 0 };
    color.getHSL(hsl);
    const steel = skin ? skin === 'steel' : hsl.s < 0.16 && hsl.l > 0.42 && hsl.l < 0.84;
    const material =
      skin === 'carpet'
        ? carpet(paint)
        : skin === 'glow'
        ? new THREE.MeshStandardMaterial({ color: '#000', emissive: color, emissiveIntensity: 2.4 })
        : skin === 'mirror'
        ? new THREE.MeshStandardMaterial({ color, metalness: 1, roughness: 0.11, envMapIntensity: 2.5 })
        : skin === 'lamp'
        ? new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 1.6 })
        : skin === 'pane'
        ? new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.55, roughness: 0.15 })
        : skin === 'screen'
        ? new THREE.MeshStandardMaterial({ color, roughness: 0.08, envMapIntensity: 1.6, emissive: color, emissiveIntensity: 0.18 })
        : skin === 'glass'
        ? new THREE.MeshStandardMaterial({ color, roughness: 0.05, transparent: true, opacity: 0.55, envMapIntensity: 2 })
        : skin === 'fabric' || skin === 'leaf' || skin === 'paper'
        ? new THREE.MeshStandardMaterial({ color, roughness: skin === 'leaf' ? 0.6 : 0.95, envMapIntensity: 0.3 })
        : skin === 'plastic'
        ? new THREE.MeshStandardMaterial({ color, roughness: 0.42, envMapIntensity: 0.7 })
        : new THREE.MeshStandardMaterial({
            color,
            metalness: steel ? 0.9 : 0,
            roughness: steel ? 0.3 : hsl.l < 0.2 ? 0.25 : hsl.l > 0.84 ? 0.35 : 0.55,
          });
    made.set(key, material);
    return material;
  };
  const striped = (base: string, pale: string) => {
    const key = `stripes ${base} ${pale}`;
    if (!made.has(key)) {
      const pixels = [base, pale].flatMap(hex => [
        parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16), 255,
      ]);
      const stripes = new THREE.DataTexture(new Uint8Array(pixels), 2, 1);
      stripes.colorSpace = THREE.SRGBColorSpace;
      stripes.wrapS = THREE.RepeatWrapping;
      stripes.needsUpdate = true;
      made.set(key, new THREE.MeshStandardMaterial({ map: stripes }));
    }
    return made.get(key)!;
  };
  return { photo, flat, striped };
};

// Lay a photograph over a box at its real size instead of stretching it once across each face.
const spread = (geometry: THREE.BoxGeometry, size: number[], metres: number) => {
  const uv = geometry.attributes.uv;
  const faces = [[2, 1], [2, 1], [0, 2], [0, 2], [0, 1], [0, 1]];
  for (let k = 0; k < uv.count; k++) {
    const [across, along] = faces[k >> 2];
    uv.setXY(k, (uv.getX(k) * size[across]) / (metres * SCALE), (uv.getY(k) * size[along]) / (metres * SCALE));
  }
};

const batch = (room: THREE.Group) => {
  // Batch each moving section separately. Emissive signs and phone screens don't cast shadows.
  const same = new Map<THREE.Material, THREE.Mesh[]>();
  for (const child of room.children) {
    if (!(child instanceof THREE.Mesh) || Array.isArray(child.material) || !child.castShadow) continue;
    const meshes = same.get(child.material);
    if (meshes) meshes.push(child);
    else same.set(child.material, [child]);
  }
  for (const [material, meshes] of same) {
    if (meshes.length < 2) continue;
    const parts = meshes.map((mesh) => {
      mesh.updateMatrix();
      const part = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry;
      part.applyMatrix4(mesh.matrix);
      if (part !== mesh.geometry) mesh.geometry.dispose();
      room.remove(mesh);
      return part;
    });
    const all = new THREE.Mesh(mergeGeometries(parts), material);
    parts.forEach((part) => part.dispose());
    all.castShadow = all.receiveShadow = true;
    room.add(all);
  }
};

export const build = (data: Scene, look: ReturnType<typeof photographs>) => {
  const CEILING = data.ceiling ?? HIGH;
  const room = new THREE.Group();
  const painted = new Map<string, THREE.Texture>();
  const crowd = data.solids.length > 600;
  const movers = new Map<string, THREE.Group>();
  const drawn = new Set<string>();
  for (const each of data.solids) {
    let parent = room;
    // A hotel guest's thing is drawn once, as a model, where its first solid says it stands.
    if (each.item && each.anchor && each.paint) {
      const key = each.anchor.join(' ');
      if (!drawn.has(key)) {
        drawn.add(key);
        const model = thing(each.item, each.paint, !!each.striped, look);
        model.position.copy(at(each.anchor));
        model.position.y -= hangs(each.item);
        model.scale.setScalar(size(each.item));
        model.rotation.y = (-(each.facing ?? 0) * Math.PI) / 2;
        room.add(model);
      }
      continue;
    }
    if (each.motion) {
      let group = movers.get(each.motion);
      if (!group) {
        group = new THREE.Group();
        group.name = each.motion;
        movers.set(each.motion, group);
        room.add(group);
      }
      parent = group;
    }
    let mesh: THREE.Mesh;
    if (each.kind === 'sheet') {
      const [o, a, d] = [each.origin, each.across, each.down].map(at);
      const corners = [o, o.clone().add(a), o.clone().add(d), o.clone().add(a).add(d)];
      const flat = new THREE.BufferGeometry();
      flat.setAttribute('position', new THREE.Float32BufferAttribute(corners.flatMap((p) => p.toArray()), 3));
      flat.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0].map((v, k) => (each.flip && k % 2 === 0 ? 1 - v : v)), 2));
      flat.setIndex([0, 2, 1, 1, 2, 3]);
      flat.computeVertexNormals(); // The ambient occlusion pass also draws unlit signs.
      if (!painted.has(each.picture)) {
        const picture = new THREE.TextureLoader().load(each.picture);
        picture.colorSpace = THREE.SRGBColorSpace;
        picture.anisotropy = 8;
        painted.set(each.picture, picture);
      }
      const paint = new THREE.MeshBasicMaterial({ map: painted.get(each.picture), side: THREE.DoubleSide, toneMapped: false });
      if (each.soft) Object.assign(paint, { transparent: true, depthWrite: false });
      else if (each.clear) paint.alphaTest = 0.5;
      parent.add(new THREE.Mesh(flat, paint));
      continue;
    }
    if (each.kind === 'box') {
      const low = [...each.low];
      low[1] = Math.max(low[1], CEILING);
      const size = each.high.map((v, k) => Math.max(v - low[k], 0.5));
      const sorted = [...size].sort((a, b) => a - b);
      const area = sorted[1] * sorted[2];
      const level = size[1] === sorted[0];
      const geometry = each.bevel
        ? new RoundedBoxGeometry(size[0], size[1], size[2], 2, each.bevel)
        : new THREE.BoxGeometry(size[0], size[1], size[2]);
      let kind: keyof typeof PHOTOS | null = null;
      let tint = '#fff';
      let worktop = each.skin === 'stone';
      const carpeted = typeof each.color !== 'string' && each.color.pattern === 'carpet';
      if (typeof each.color !== 'string' && carpeted) {
        spread(geometry, size, 1);
      } else if (typeof each.color !== 'string') {
        kind = each.color.pattern === 'planks' ? 'floor' : 'tile';
      } else if (each.skin === 'wood' || each.skin === 'stone') {
        kind = each.skin === 'wood' ? 'wood' : 'plaster';
        tint = each.color;
      } else if (!each.skin && area > 400000) {
        kind = 'plaster'; // a bare wall
        tint = each.color;
      } else if (!each.skin && level && size[1] <= 16 && area > 50000) {
        const hsl = { h: 0, s: 0, l: 0 };
        new THREE.Color(each.color).getHSL(hsl);
        kind = hsl.s > 0.25 && hsl.l < 0.6 ? 'wood' : 'plaster'; // a wooden shelf or a cast worktop
        tint = each.color;
        if (kind === 'plaster') worktop = true;
      }
      if (kind) spread(geometry, size, PHOTOS[kind]);
      const gloss = worktop ? 0.4 : kind === 'tile' ? 0.6 : 1;
      mesh = new THREE.Mesh(geometry, kind ? look.photo(kind, tint, gloss) : typeof each.color !== 'string' ? look.flat(each.color.color, 'carpet') : look.flat(each.color, each.skin));
      mesh.position.copy(at(low.map((v, k) => v + size[k] / 2)));
      if (each.picture) {
        const painted = new THREE.TextureLoader().load(each.picture);
        painted.colorSpace = THREE.SRGBColorSpace;
        painted.anisotropy = 8;
        const side = look.flat(each.color as string, each.skin);
        mesh.material = [side, side, new THREE.MeshStandardMaterial({ map: painted, roughness: 0.6 }), side, side, side];
      }
      if (each.skin === 'glow' || each.skin === 'lamp' || each.skin === 'pane') {
        mesh.castShadow = false;
        parent.add(mesh);
        continue;
      }
    } else if (each.kind === 'rod') {
      const a = at(each.a);
      const b = at(each.b);
      mesh = new THREE.Mesh(new THREE.CapsuleGeometry(each.radius, a.distanceTo(b), ...(crowd ? [3, 8] : [8, 20])), look.flat(each.color as string, each.skin));
      mesh.position.copy(a).add(b).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    } else if (each.kind === 'egg') {
      // in a crowd the small parts of a person are drawn with fewer faces
      const big = Math.max(...each.radii);
      const round = !crowd ? [40, 28] : big < 5 ? [8, 6] : big < 16 ? [18, 12] : [24, 16];
      mesh = new THREE.Mesh(new THREE.SphereGeometry(1, round[0], round[1]), look.flat(each.color as string, each.skin));
      mesh.scale.set(each.radii[0], each.radii[1], each.radii[2]);
      mesh.position.copy(at(each.middle));
    } else {
      const tall = Math.abs(each.foot - each.top);
      mesh = new THREE.Mesh(new THREE.CylinderGeometry(each.narrow, each.wide, tall, 48), look.flat(each.color as string));
      mesh.position.set(each.x, -(each.foot + each.top) / 2, -each.z);
    }
    if (each.standIn) mesh.userData.standIn = true;
    if (each.seared) {
      const { position, uv } = mesh.geometry.attributes;
      for (let i = 0; i < uv.count; i++) uv.setX(i, (position.getX(i) - position.getZ(i)) / 18);
      mesh.material = look.striped('#8a4f22', '#3d2412');
    } else if (each.stripes && typeof each.color === 'string') {
      const { direction, start, gap, pale } = each.stripes;
      const axis = at(direction);
      const point = new THREE.Vector3();
      const { position, uv } = mesh.geometry.attributes;
      mesh.updateMatrix();
      for (let i = 0; i < uv.count; i++) {
        point.fromBufferAttribute(position, i).applyMatrix4(mesh.matrix);
        uv.setX(i, (point.dot(axis) - start) / (2 * gap));
      }
      mesh.material = look.striped(each.color, pale);
    }
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
  }
  if (data.board) {
    const board = movers.get('board')!;
    addDeck(board, data.board);
    board.add(movers.get('marble')!);
  }
  if (crowd) {
    batch(room);
    movers.forEach(batch);
  }
  const middle = -(data.wall - data.half);
  if (data.night) {
    const stage = at(data.night.stage);
    const front = new THREE.SpotLight('#ffe9d8', 2.4, 0, 1.25, 0.8, 0); // the stage lights everyone from the front
    front.position.copy(stage);
    front.target.position.set(0, -data.floor, middle - data.half * 0.2);
    room.add(front, front.target);
    for (const [from, to, color] of data.night.lamps) {
      const beam = new THREE.SpotLight(color, 5, 0, 0.5, 0.7, 0);
      beam.name = 'beam';
      beam.position.copy(at(from));
      beam.target.position.copy(at(to));
      room.add(beam, beam.target);
    }
    const rim = new THREE.DirectionalLight('#ff7bc0', 2.2);
    rim.position.set(1, 1, 1);
    const side = new THREE.DirectionalLight('#75bfff', 1.7);
    side.position.set(-1, 0.7, 0.2);
    room.add(rim, side, new THREE.HemisphereLight('#cabdfc', '#694973', 1.35));
    return { room, middle, movers };
  }
  if (data.turn?.sky) {
    const { earth, stars, sun } = data.turn.sky;
    const about = at(data.turn.about);
    const away = 20000;
    const lamp = new THREE.DirectionalLight('#fffaf0', 3.4);
    lamp.position.copy(about).add(new THREE.Vector3(...sun).multiplyScalar(1300));
    lamp.target.position.copy(about);
    lamp.castShadow = true;
    lamp.shadow.mapSize.set(2048, 2048);
    lamp.shadow.bias = -0.0006;
    lamp.shadow.radius = 3;
    Object.assign(lamp.shadow.camera, { left: -520, right: 520, top: 520, bottom: -520, near: 100, far: 2600 });
    room.add(lamp, lamp.target, new THREE.HemisphereLight('#20242c', '#5f8fd0', 0.55)); // earthshine from below
    // the Earth fills every direction within 66 degrees of straight down: a bowl far below, painted from above
    const bowl = new THREE.SphereGeometry(away, 96, 48, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2);
    const spot = bowl.attributes.position;
    for (let k = 0; k < spot.count; k++) bowl.attributes.uv.setXY(k, 0.5 + spot.getX(k) / (2 * away), 0.5 - spot.getZ(k) / (2 * away));
    const picture = new THREE.TextureLoader().load(earth);
    picture.colorSpace = THREE.SRGBColorSpace;
    const ground = new THREE.Mesh(bowl, new THREE.MeshBasicMaterial({ map: picture, side: THREE.BackSide, toneMapped: false }));
    ground.position.copy(about);
    const dots = new THREE.BufferGeometry();
    dots.setAttribute('position', new THREE.Float32BufferAttribute(stars.map((v) => v * away * 0.98), 3));
    const night = new THREE.Points(dots, new THREE.PointsMaterial({ color: '#dfe6ff', size: 1.6, sizeAttenuation: false, toneMapped: false }));
    night.position.copy(about);
    ground.name = 'earth';
    room.add(ground, night);
    return { room, middle, movers };
  }
  if (data.turn) {
    // a thing on a table, not a room: one lamp above and to the side, and the photographed room all round
    const lamp = new THREE.DirectionalLight('#fff4e4', 2.2);
    const about = at(data.turn.about);
    lamp.position.copy(about).add(new THREE.Vector3(-260, 520, 300));
    lamp.target.position.copy(about);
    lamp.castShadow = true;
    lamp.shadow.mapSize.set(2048, 2048);
    lamp.shadow.bias = -0.0004;
    lamp.shadow.radius = 6;
    Object.assign(lamp.shadow.camera, { left: -420, right: 420, top: 420, bottom: -420, near: 50, far: 1400 });
    room.add(lamp, lamp.target, new THREE.HemisphereLight('#fff8ee', '#b99870', 0.4));
    return { room, middle, movers };
  }
  const across = data.across ?? data.half;
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(across * 2, data.half * 2), look.photo('plaster', '#f6f3ec').clone());
  (ceiling.material as THREE.MeshStandardMaterial).emissive.set('#8a857c'); // light bounced up off the room
  ceiling.geometry.attributes.uv.array.forEach((v, k, all) => (all[k] = (v * (k % 2 ? data.half : across) * 2) / (PHOTOS.plaster * SCALE)));
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.set(0, -CEILING, middle);
  room.add(ceiling);
  if (data.lights === 'hotel') {
    hotelLights(room);
    return { room, middle, movers };
  }
  if (data.lights === 'office') {
    officeLights(room, data, middle, CEILING);
    return { room, middle, movers };
  }
  if (data.lights === 'bedroom') {
    // Last Alarm: overcast daylight through the one window, as worlds/alarm/build.py lights it
    const day = new THREE.SpotLight('#d6e6ff', 5, 0, 1.2, 0.9, 0);
    day.position.set(60, 24, 345);
    day.target.position.set(24, -131, -60);
    day.castShadow = true;
    day.shadow.mapSize.set(2048, 2048);
    day.shadow.bias = -0.0004;
    day.shadow.radius = 8;
    day.shadow.camera.near = 30;
    day.shadow.camera.far = 1200;
    const fill = new THREE.PointLight('#fff0dc', 0.9, 0, 0);
    fill.position.set(24, 107, -119);
    room.add(day, day.target, fill, new THREE.HemisphereLight('#e8eef8', '#8c8478', 0.45));
    return { room, middle, movers };
  }
  const spread2 = data.half * 0.38;
  const spread3 = across * 0.38;
  for (const [x, z] of [[-spread3, -spread2], [spread3, -spread2], [-spread3, spread2], [spread3, spread2]]) {
    const panel = new THREE.Mesh(
      new THREE.BoxGeometry(data.half * 0.23, 6, data.half * 0.08),
      new THREE.MeshStandardMaterial({ color: '#fff', emissive: '#fff4e0', emissiveIntensity: 2.2 }),
    );
    panel.position.set(x, -CEILING - 4, middle + z);
    room.add(panel);
    const lamp = new THREE.SpotLight('#fff1dc', 2.6, 0, 1.15, 0.9, 0);
    lamp.position.set(x, -CEILING - 12, middle + z);
    lamp.target.position.set(x * 1.25, -data.floor, middle + z * 1.25);
    lamp.castShadow = true;
    lamp.shadow.mapSize.set(2048, 2048);
    lamp.shadow.bias = -0.0004;
    lamp.shadow.radius = 8;
    lamp.shadow.camera.near = 40;
    lamp.shadow.camera.far = 2400;
    room.add(lamp, lamp.target);
  }
  // daylight through the page's added window, if the scene has one
  const pane = data.solids.find((each) => each.kind === 'box' && each.skin === 'glow');
  if (pane && pane.kind === 'box') {
    const from = at(pane.low.map((v, k) => (v + pane.high[k]) / 2));
    const sun = new THREE.SpotLight('#dfeaff', 1.8, 0, 1.2, 1, 0);
    sun.position.copy(from).add(new THREE.Vector3(-Math.sign(from.x) * 30, 0, 0));
    sun.target.position.set(0, -data.floor, middle);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0004;
    sun.shadow.radius = 10;
    sun.shadow.camera.near = 40;
    sun.shadow.camera.far = 4000;
    room.add(sun, sun.target);
  }
  room.add(new THREE.HemisphereLight('#fff8ee', '#b99870', 0.35));
  const fill = new THREE.PointLight('#fff3e2', 1.5, 0, 0); // the lamps point down; this lights the walls above them
  fill.position.set(0, -CEILING - 120, middle);
  room.add(fill);
  return { room, middle, movers };
};

export const configure = (renderer: THREE.WebGLRenderer) => {
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
};

export const compose = (renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera, plain = false) => {
  // soft contact shadows where things meet, drawn over the lit picture; `plain` leaves them out to save memory
  const film = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: plain ? 0 : 4 }));
  film.addPass(new RenderPass(scene, camera));
  if (plain) {
    film.addPass(new OutputPass());
    return film;
  }
  const contact = new GTAOPass(scene, camera, 1, 1);
  contact.updateGtaoMaterial({ radius: 60, distanceExponent: 1.4, thickness: 2, scale: 1.1, samples: 16 });
  contact.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 });
  film.addPass(contact);
  film.addPass(new OutputPass());
  return film;
};

export function attachDetails(built: ReturnType<typeof build>, details: THREE.Group) {
  details.traverse((part) => {
    // A skinned mesh's cached first-frame bounds don't follow its bones.
    if (part instanceof THREE.SkinnedMesh && part.skeleton.bones[0]?.name.startsWith('figure')) part.frustumCulled = false;
    if (part instanceof THREE.Mesh) part.castShadow = part.receiveShadow = true;
  });
  built.room.traverse((part) => {
    if (part.userData.standIn) part.visible = false;
  });
  // The detailed cab and suit travel with their underlying solids.
  for (const [name, group] of built.movers) {
    const part = details.getObjectByName(name);
    if (part) group.add(part);
  }
  built.room.add(details);
}
