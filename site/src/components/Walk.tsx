import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

type Paint = string | { pattern: string; color: string; size: number };
type Solid =
  | { kind: 'box'; low: number[]; high: number[]; color: Paint; skin?: string; added?: boolean; picture?: string } // `picture` is painted on its top
  | { kind: 'sheet'; origin: number[]; across: number[]; down: number[]; picture: string; flip: boolean; clear: boolean; soft: boolean } // a flat painted surface
  | { kind: 'rod'; a: number[]; b: number[]; radius: number; color: Paint; skin?: string }
  | { kind: 'egg'; middle: number[]; radii: number[]; color: Paint; skin?: string }
  | { kind: 'can'; x: number; z: number; foot: number; top: number; wide: number; narrow: number; color: Paint };
type Scene = {
  floor: number;
  wall: number; // how far ahead of the eye the far wall is
  half: number; // half the room's depth
  across?: number; // half its width, where it is not square
  pace: number; // how far from the middle a visitor may walk, front to back
  ceiling?: number;
  start?: number[]; // x and z, from the middle, where the visitor first stands
  // no room to walk: the visitor circles this point from this far. `sky` puts it in space, with
  // the sun's direction, the stars' directions and a picture of the Earth below (three.js axes).
  turn?: { about: number[]; far: number; look?: number[]; sky?: { earth: string; stars: number[]; sun: number[] }; open?: string; span?: number[]; keep?: number[] };
  // `open` is out of doors: no photographed room behind, only this colour where nothing is painted
  // a dark hall: no ceiling lamps, only these coloured lights (from, to, colour) and one white light from the stage
  night?: { lamps: [number[], number[], string][]; stage: number[] };
  solids: Solid[];
};

const HIGH = -440; // where the page puts a ceiling when the environment's walls have no top
const MATERIALS = '/rl/scenes/materials';

// The environment measures x right, y down and z ahead of the eye; three.js has y up and z behind.
const at = (p: number[]) => new THREE.Vector3(p[0], -p[1], -p[2]);

const SCALE = 119; // the environment's units in one metre, taking the cook's eye as 1.6 m up
const PHOTOS = { floor: 1.7, tile: 2.4, plaster: 2, wood: 1 }; // metres each photograph covers

// Photographed materials (Poly Haven, CC0), kept in a folder beside the scene.
const photographs = (folder: string, renderer: THREE.WebGLRenderer) => {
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
      skin === 'glow'
        ? new THREE.MeshStandardMaterial({ color: '#000', emissive: color, emissiveIntensity: 2.4 })
        : skin === 'mirror'
        ? new THREE.MeshStandardMaterial({ color, metalness: 1, roughness: 0.22, envMapIntensity: 3.2 })
        : skin === 'lamp'
        ? new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 1.6 })
        : skin === 'pane'
        ? new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.55, roughness: 0.15 })
        : new THREE.MeshStandardMaterial({
            color,
            metalness: steel ? 0.9 : 0,
            roughness: steel ? 0.3 : hsl.l < 0.2 ? 0.25 : hsl.l > 0.84 ? 0.35 : 0.55,
          });
    made.set(key, material);
    return material;
  };
  return { photo, flat };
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

const build = (data: Scene, look: ReturnType<typeof photographs>) => {
  const CEILING = data.ceiling ?? HIGH;
  const room = new THREE.Group();
  const painted = new Map<string, THREE.Texture>();
  const crowd = data.solids.length > 600;
  for (const each of data.solids) {
    let mesh: THREE.Mesh;
    if (each.kind === 'sheet') {
      const [o, a, d] = [each.origin, each.across, each.down].map(at);
      const corners = [o, o.clone().add(a), o.clone().add(d), o.clone().add(a).add(d)];
      const flat = new THREE.BufferGeometry();
      flat.setAttribute('position', new THREE.Float32BufferAttribute(corners.flatMap((p) => p.toArray()), 3));
      flat.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0].map((v, k) => (each.flip && k % 2 === 0 ? 1 - v : v)), 2));
      flat.setIndex([0, 2, 1, 1, 2, 3]);
      if (!painted.has(each.picture)) {
        const picture = new THREE.TextureLoader().load(each.picture);
        picture.colorSpace = THREE.SRGBColorSpace;
        picture.anisotropy = 8;
        painted.set(each.picture, picture);
      }
      const paint = new THREE.MeshBasicMaterial({ map: painted.get(each.picture), side: THREE.DoubleSide, toneMapped: false });
      if (each.soft) Object.assign(paint, { transparent: true, depthWrite: false });
      else if (each.clear) paint.alphaTest = 0.5;
      room.add(new THREE.Mesh(flat, paint));
      continue;
    }
    if (each.kind === 'box') {
      const low = [...each.low];
      low[1] = Math.max(low[1], CEILING);
      const size = each.high.map((v, k) => Math.max(v - low[k], 0.5));
      const sorted = [...size].sort((a, b) => a - b);
      const area = sorted[1] * sorted[2];
      const level = size[1] === sorted[0];
      const geometry = new THREE.BoxGeometry(size[0], size[1], size[2]);
      let kind: keyof typeof PHOTOS | null = null;
      let tint = '#fff';
      let worktop = each.skin === 'stone';
      if (typeof each.color !== 'string') {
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
      mesh = new THREE.Mesh(geometry, kind ? look.photo(kind, tint, gloss) : look.flat(each.color as string, each.skin));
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
        room.add(mesh);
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
    mesh.castShadow = mesh.receiveShadow = true;
    room.add(mesh);
  }
  if (crowd) {
    // a crowd: everything that shares a material becomes one mesh, so a few hundred people cost a few dozen draws
    const same = new Map<THREE.Material, THREE.Mesh[]>();
    for (const child of [...room.children])
      if (child instanceof THREE.Mesh && !Array.isArray(child.material) && child.castShadow) same.set(child.material, [...(same.get(child.material) ?? []), child]);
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
  }
  const middle = -(data.wall - data.half);
  if (data.night) {
    const stage = at(data.night.stage);
    const front = new THREE.SpotLight('#ffe9d8', 2.4, 0, 1.25, 0.8, 0); // the stage lights everyone from the front
    front.position.copy(stage);
    front.target.position.set(0, -data.floor, middle - data.half * 0.2);
    front.castShadow = true;
    front.shadow.mapSize.set(2048, 2048);
    front.shadow.bias = -0.0004;
    front.shadow.radius = 6;
    front.shadow.camera.near = 40;
    front.shadow.camera.far = 4000;
    room.add(front, front.target);
    for (const [from, to, color] of data.night.lamps) {
      const beam = new THREE.SpotLight(color, 5, 0, 0.5, 0.7, 0);
      beam.position.copy(at(from));
      beam.target.position.copy(at(to));
      room.add(beam, beam.target);
    }
    room.add(new THREE.HemisphereLight('#8a7cc0', '#3a3340', 0.9));
    return { room, middle };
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
    room.add(ground, night);
    return { room, middle };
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
    return { room, middle };
  }
  const across = data.across ?? data.half;
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(across * 2, data.half * 2), look.photo('plaster', '#f6f3ec').clone());
  (ceiling.material as THREE.MeshStandardMaterial).emissive.set('#8a857c'); // light bounced up off the room
  ceiling.geometry.attributes.uv.array.forEach((v, k, all) => (all[k] = (v * (k % 2 ? data.half : across) * 2) / (PHOTOS.plaster * SCALE)));
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.set(0, -CEILING, middle);
  room.add(ceiling);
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
  return { room, middle };
};

// A walk-through of one world, rebuilt for the page from the environment's own solids.
// `onFail` is called when the browser cannot draw it (no WebGL), so the page can show its pictures instead.
const Walk = ({ src, name, note, onFail }: { src: string; name: string; note: string; onFail?: () => void }) => {
  const holder = useRef<HTMLDivElement>(null);
  const [touched, setTouched] = useState(false);
  const [turning, setTurning] = useState(false);
  const steps = useRef({ ahead: 0, right: 0 });
  const failed = useRef(onFail);
  failed.current = onFail;

  useEffect(() => {
    const box = holder.current;
    if (!box) return;
    let stopped = false;
    let frame = 0;
    const renderer = (() => {
      try {
        return new THREE.WebGLRenderer({ antialias: true });
      } catch {
        return null;
      }
    })();
    if (!renderer) {
      failed.current?.();
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.domElement.className = 'block h-full w-full';
    box.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#111');
    const lit = new THREE.PMREMGenerator(renderer);
    new RGBELoader().load(`${MATERIALS}/light.hdr`, (sky) => {
      if (!stopped) scene.environment = lit.fromEquirectangular(sky).texture;
      if (!stopped && turn && !turn.sky && !turn.open) backdrop();
      sky.dispose();
    });
    scene.environmentIntensity = 0.55;
    const look3 = photographs(MATERIALS, renderer);
    const camera = new THREE.PerspectiveCamera(62, 16 / 9, 5, 6000);
    camera.rotation.order = 'YXZ';
    const keys = new Set<string>();
    let reach = 0;
    let turn: Scene['turn'];
    let far = 0;
    // round a turned thing, the photographed room that lights it is also what stands behind it
    const backdrop = () => {
      if (!scene.environment) return;
      scene.background = scene.environment;
      scene.backgroundBlurriness = 0.35;
      scene.environmentIntensity = 1;
    };
    let wide = 0;
    let middle = 0;
    let look = { yaw: 0, pitch: -0.12 };
    let grab: { x: number; y: number; yaw: number; pitch: number } | null = null;

    // soft contact shadows where things meet, drawn over the lit picture
    const film = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }));
    film.addPass(new RenderPass(scene, camera));
    const contact = new GTAOPass(scene, camera, 1, 1);
    contact.updateGtaoMaterial({ radius: 60, distanceExponent: 1.4, thickness: 2, scale: 1.1, samples: 16 });
    contact.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 });
    film.addPass(contact);
    film.addPass(new OutputPass());
    const size = () => {
      renderer.setSize(box.clientWidth, box.clientHeight, false);
      film.setPixelRatio(renderer.getPixelRatio());
      film.setSize(box.clientWidth, box.clientHeight);
      camera.aspect = box.clientWidth / box.clientHeight;
      camera.updateProjectionMatrix();
    };
    const watch = new ResizeObserver(size);
    watch.observe(box);

    fetch(src)
      .then((reply) => reply.json())
      .then((data: Scene) => {
        if (stopped) return;
        const built = build(data, look3);
        if (data.night) scene.environmentIntensity = 0.06;
        scene.add(built.room);
        middle = built.middle;
        reach = data.pace * 1.1;
        wide = (data.across ?? data.half) - (data.half - reach);
        camera.position.set(data.start?.[0] ?? 0, 0, middle + (data.start?.[1] ?? 0));
        turn = data.turn;
        if (turn) {
          far = turn.far;
          look = { yaw: turn.look?.[0] ?? 0.65, pitch: turn.look?.[1] ?? -0.5 };
          camera.fov = 34;
          if (turn.open) {
            scene.background = new THREE.Color(turn.open);
            camera.near = 10;
            camera.far = 9000;
          } else if (turn.sky) {
            scene.background = new THREE.Color('#040404');
            scene.environmentIntensity = 0.04;
            camera.near = 20;
            camera.far = 50000;
          } else backdrop();
          setTurning(true);
        }
        // ?walk=x,z,yaw,pitch opens the view somewhere else, for checking a spot
        const spot = new URLSearchParams(window.location.search).get('walk')?.split(',').map(Number);
        if (spot?.length === 4 && spot.every(Number.isFinite)) {
          camera.position.set(spot[0], 0, middle + spot[1]);
          look = { yaw: spot[2], pitch: spot[3] };
        }
        size();
        let last = performance.now();
        const tick = (now: number) => {
          const passed = Math.min((now - last) / 1000, 0.05);
          last = now;
          const ahead = steps.current.ahead + (keys.has('w') || keys.has('arrowup') ? 1 : 0) - (keys.has('s') || keys.has('arrowdown') ? 1 : 0);
          const right = steps.current.right + (keys.has('d') ? 1 : 0) - (keys.has('a') ? 1 : 0);
          if (turn) {
            look.yaw += (right + (keys.has('arrowright') ? 1 : 0) - (keys.has('arrowleft') ? 1 : 0)) * passed * 1.6;
            far = THREE.MathUtils.clamp(far * (1 - ahead * passed * 0.9), turn.far * (turn.span?.[0] ?? 0.55), turn.far * (turn.span?.[1] ?? 1.7));
            look.pitch = THREE.MathUtils.clamp(look.pitch, -1.35, -0.06); // never under the table
            camera.rotation.set(look.pitch, look.yaw, 0);
            const from = at(turn.about);
            const back = camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(-far);
            camera.position.copy(from).add(back);
            if (turn.keep) {
              // a building in the way: the eye stops at its front (x and z between these, three.js axes) and climbs it, as far off as before
              const [x0, x1, z0, z1] = turn.keep;
              const spot = camera.position;
              spot.x = THREE.MathUtils.clamp(spot.x, x0, x1);
              spot.z = THREE.MathUtils.clamp(spot.z, z0, z1);
              const flat = (spot.x - from.x) ** 2 + (spot.z - from.z) ** 2;
              spot.y = Math.max(spot.y, from.y + Math.sqrt(Math.max(far * far - flat, 0)));
              camera.lookAt(from);
            }
            film.render();
            frame = requestAnimationFrame(tick);
            return;
          }
          look.yaw += ((keys.has('arrowleft') ? 1 : 0) - (keys.has('arrowright') ? 1 : 0)) * passed * 1.6;
          const speed = 520 * passed;
          camera.position.x += (-Math.sin(look.yaw) * ahead + Math.cos(look.yaw) * right) * speed;
          camera.position.z += (-Math.cos(look.yaw) * ahead - Math.sin(look.yaw) * right) * speed;
          camera.position.x = THREE.MathUtils.clamp(camera.position.x, -wide, wide);
          camera.position.z = THREE.MathUtils.clamp(camera.position.z, middle - reach, middle + reach);
          camera.rotation.set(look.pitch, look.yaw, 0);
          film.render();
          frame = requestAnimationFrame(tick);
        };
        frame = requestAnimationFrame(tick);
      });

    const down = (event: PointerEvent) => {
      box.setPointerCapture(event.pointerId);
      grab = { x: event.clientX, y: event.clientY, ...look };
      setTouched(true);
    };
    const move = (event: PointerEvent) => {
      if (!grab) return;
      const way = turn ? -1 : 1; // a turned thing follows the hand; a room slides against it
      look = {
        yaw: grab.yaw + way * ((event.clientX - grab.x) / box.clientWidth) * (turn ? 4 : 2.4),
        pitch: THREE.MathUtils.clamp(grab.pitch + way * ((event.clientY - grab.y) / box.clientHeight) * 1.6, -1.35, 1.1),
      };
    };
    const up = () => (grab = null);
    const press = (event: KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if (!['w', 'a', 's', 'd', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(key)) return;
      event.preventDefault();
      keys.add(key);
      setTouched(true);
    };
    const release = (event: KeyboardEvent) => keys.delete(event.key.toLowerCase());
    const blur = () => keys.clear();
    box.addEventListener('pointerdown', down);
    box.addEventListener('pointermove', move);
    box.addEventListener('pointerup', up);
    box.addEventListener('pointercancel', up);
    box.addEventListener('keydown', press);
    box.addEventListener('keyup', release);
    box.addEventListener('blur', blur);

    return () => {
      stopped = true;
      cancelAnimationFrame(frame);
      watch.disconnect();
      box.removeEventListener('pointerdown', down);
      box.removeEventListener('pointermove', move);
      box.removeEventListener('pointerup', up);
      box.removeEventListener('pointercancel', up);
      box.removeEventListener('keydown', press);
      box.removeEventListener('keyup', release);
      box.removeEventListener('blur', blur);
      scene.traverse((thing) => {
        if (thing instanceof THREE.Mesh || thing instanceof THREE.Points) {
          thing.geometry.dispose();
          for (const material of [thing.material].flat() as THREE.MeshStandardMaterial[]) {
            for (const sheet of [material.map, material.normalMap, material.roughnessMap]) sheet?.dispose();
            material.dispose();
          }
        }
      });
      scene.environment?.dispose();
      film.dispose();
      lit.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [src]);

  const pad = (label: string, ahead: number, right: number, place: string) => (
    <button
      type="button"
      aria-label={label}
      onPointerDown={(event) => {
        event.stopPropagation();
        steps.current = { ahead, right };
        setTouched(true);
      }}
      onPointerUp={() => (steps.current = { ahead: 0, right: 0 })}
      onPointerLeave={() => (steps.current = { ahead: 0, right: 0 })}
      onPointerCancel={() => (steps.current = { ahead: 0, right: 0 })}
      className={`absolute flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-[15px] text-white hover:bg-black/80 ${place}`}
    >
      {ahead > 0 ? '↑' : ahead < 0 ? '↓' : right > 0 ? '→' : '←'}
    </button>
  );

  return (
    <>
      <div
        ref={holder}
        role="application"
        tabIndex={0}
        aria-label={turning ? `${name}: drag to turn it, W and S or the arrow buttons to come closer` : `${name}: drag to look, W A S D or the arrow buttons to walk`}
        className="relative w-full cursor-grab touch-none select-none overflow-hidden rounded-[14px] bg-[#111] active:cursor-grabbing"
        style={{ aspectRatio: 16 / 9 }}
      >
        {!touched && (
          <span className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-black/70 px-3 py-1 text-[12px] font-semibold text-white">
            {turning ? 'Drag to turn, W S to come closer' : 'Drag to look, W A S D to walk'}
          </span>
        )}
        <div className="absolute bottom-3 right-3 h-[84px] w-[124px]">
          {pad(turning ? 'Come closer' : 'Walk forward', 1, 0, 'left-[44px] top-0')}
          {pad(turning ? 'Go round to the left' : 'Step left', 0, -1, 'bottom-0 left-0')}
          {pad(turning ? 'Move away' : 'Walk back', -1, 0, 'bottom-0 left-[44px]')}
          {pad(turning ? 'Go round to the right' : 'Step right', 0, 1, 'bottom-0 right-0')}
        </div>
      </div>
      <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">{note}</p>
    </>
  );
};

export default Walk;
