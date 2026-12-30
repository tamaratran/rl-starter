import * as THREE from 'three';
import type { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Scene } from './walkScene';

type Hall = NonNullable<Scene['night']>;
type Fan = { actor: THREE.Object3D; spot: THREE.Vector3; facing: THREE.Quaternion };
type Contact = { fan: Fan; from: THREE.Vector3; visitor: THREE.Vector3; elapsed: number; animate: boolean };

export type Spot = [number, number];
export type Outfit = { origin: Spot; turn: number; scale: number; hair: string; hat: string; top: string };

// The hall holds more people than the cast has actors: each person is a copy of one actor
// in their own height, hair and colours.
export function dress(actors: THREE.Object3D[], outfits: Outfit[], fabric: THREE.MeshStandardMaterial) {
  return outfits.map(({ origin: [x, y], turn, scale, hair, hat, top }) => {
    const source = actors.find(({ position: p }) => Math.hypot(p.x - x, p.z + y) < 0.01);
    if (!source) throw new Error('Missing fan in the concert cast');
    const actor = source.clone();
    actor.scale.multiplyScalar(scale);
    actor.rotateY(turn);
    actor.traverse(mesh => {
      if (!(mesh instanceof THREE.Mesh) || !mesh.parent) return;
      const part = mesh.parent;
      if (part.userData.tint) {
        part.userData.tint = mesh.material.name.startsWith('top') ? top : hair;
      }
      // The crown, brim and band are the large props around the head.
      if (part.position.y > 1.2 && (part.name.startsWith('ball') || part.name.startsWith('rod')) && part.scale.x > 0.09) {
        mesh.material = fabric;
        part.userData.tint = hat;
      }
    });
    return actor;
  });
}

// The interactive walkthrough and the replay use the same pose during the penalty.
export function reaction({ actor, spot, facing }: Fan, from: THREE.Vector3, visitor: THREE.Vector3, t: number) {
  const local = visitor.clone().sub(spot).applyQuaternion(facing.clone().invert());
  const step = THREE.MathUtils.smootherstep(t, 0, 0.34);
  const glance = THREE.MathUtils.smoothstep(t, 0.04, 0.35) - THREE.MathUtils.smoothstep(t, 0.66, 1);
  actor.position.lerpVectors(from, spot, step);
  actor.position.y = Math.sin(step * Math.PI) * 0.045;
  actor.quaternion.copy(facing);
  actor.rotateY(Math.atan2(local.x, local.z) * glance);
  actor.rotateX(-0.11 * Math.sin(Math.PI * step));
}

// Coordinates here are metres in the glTF. The environment's +y points towards the stage (Three's -z).
function stepAside(fan: Fan, fans: Fan[], visitor: THREE.Vector3, width: number, front: number, body: number) {
  const away = fan.spot.clone().sub(visitor).normalize();
  for (const degrees of [0, 45, -45, 90, -90]) {
    const direction = away.clone().applyAxisAngle(THREE.Object3D.DEFAULT_UP, THREE.MathUtils.degToRad(degrees));
    const next = fan.spot.clone().addScaledVector(direction, 0.4);
    if (next.x < body || next.x > width - body || next.z > -2 || next.z < -front) continue;
    if (fans.some(other => other !== fan && other.spot.distanceToSquared(next) <= 0.25)) continue;
    fan.spot.copy(next);
    return true;
  }
  return false;
}

export function concertMotion(data: Scene, fans: Fan[], onBump: (message: string) => void) {
  const { unit, body, stride, pardon, stage } = data.night!;
  const width = data.across! * 2 / unit;
  const front = (data.half + stage[2]) / unit;
  const center = new THREE.Vector3(width / 2, 0, -data.half / unit);
  let contact: Contact | null = null;

  function react(dt: number, playing: boolean) {
    const hit = contact!;
    hit.elapsed += dt;
    // Finish the pose immediately on pause. Resuming must not rewind a completed step.
    hit.animate &&= playing;
    const t = hit.animate ? Math.min(hit.elapsed / pardon, 1) : 1;
    reaction(hit.fan, hit.from, hit.visitor, t);
    if (hit.elapsed >= pardon) {
      contact = null;
      onBump('');
    }
  }

  return (eye: THREE.Vector3, dx: number, dz: number, dt: number, playing: boolean) => {
    if (contact) {
      react(dt, playing);
      return true;
    }
    const length = Math.hypot(dx, dz);
    if (!length) return false;
    const visitor = eye.clone().multiplyScalar(1 / unit).add(center);
    const direction = new THREE.Vector3(dx, 0, dz).normalize();
    const distance = Math.min(length, data.pace * dt) / unit;
    // Bound each substep by Concert3D.step's stride, including on slower devices.
    for (let walked = 0; walked < distance; walked += stride) {
      const next = visitor.clone().addScaledVector(direction, Math.min(stride, distance - walked));
      next.x = THREE.MathUtils.clamp(next.x, body, width - body);
      next.z = THREE.MathUtils.clamp(next.z, -front, -body);
      let nearest = (2 * body) ** 2;
      let hit: Fan | undefined;
      for (const fan of fans) {
        const gap = fan.spot.distanceToSquared(next);
        if (gap < nearest) {
          hit = fan;
          nearest = gap;
        }
      }
      if (hit) {
        const from = hit.spot.clone();
        const moved = stepAside(hit, fans, visitor, width, front, body);
        contact = { fan: hit, from, visitor: visitor.clone(), elapsed: 0, animate: playing };
        if (!playing) hit.actor.position.copy(hit.spot);
        onBump(`${moved ? 'Stepped aside' : 'No room to move'} · ${pardon} s lost`);
        break;
      }
      visitor.copy(next);
    }
    eye.copy(visitor.sub(center)).multiplyScalar(unit);
    return true;
  };
}

// Keep a transform for every fan but share the geometry and draw calls by pose and outfit.
export function batchFans(model: THREE.Group, actors: THREE.Object3D[]) {
  const fans = actors.map(actor => ({ actor, spot: actor.position.clone(), facing: actor.quaternion.clone() }));
  type Part = { actor: THREE.Object3D; local: THREE.Matrix4; color: THREE.Color };
  const batches = new Map<string, { geometry: THREE.BufferGeometry; material: THREE.Material; parts: Part[] }>();
  for (const { actor } of fans) {
    actor.updateMatrixWorld(true);
    const inverse = actor.matrixWorld.clone().invert();
    actor.traverse(mesh => {
      if (!(mesh instanceof THREE.Mesh)) return;
      const { geometry, material } = mesh;
      // The loader shares geometry across materials, including the phone body and its lit screen.
      const key = `${geometry.id}:${material.id}`;
      if (!batches.has(key)) batches.set(key, { geometry, material, parts: [] });
      const local = inverse.clone().multiply(mesh.matrixWorld);
      const color = new THREE.Color(mesh.parent?.userData.tint ?? '#ffffff');
      batches.get(key)!.parts.push({ actor, local, color });
    });
    actor.clear();
  }
  const draws = Array.from(batches.values(), ({ geometry, material, parts }) => {
    const mesh = new THREE.InstancedMesh(geometry, material, parts.length);
    mesh.frustumCulled = false; // cull by person below
    model.add(mesh);
    return { mesh, parts };
  });
  const frustum = new THREE.Frustum();
  const shade = document.createElement('canvas');
  shade.width = shade.height = 64;
  const ctx = shade.getContext('2d')!;
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, 'rgba(0,0,0,0.82)');
  gradient.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 64, 64);
  const shadows = new THREE.InstancedMesh(
    new THREE.PlaneGeometry(0.88, 0.54).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(shade), transparent: true, depthWrite: false }),
    fans.length,
  );
  shadows.frustumCulled = false;
  model.add(shadows);
  const bounds = new THREE.Sphere(new THREE.Vector3(), 1.35);
  const matrix = new THREE.Matrix4();
  // Everyone hears the same 120 beats a minute but moves to it in their own way.
  const grooves = fans.map(({ actor }) => {
    const chance = (salt: number) => {
      const x = Math.sin(actor.userData.castIndex * 127.1 + salt * 311.7) * 43758.5453;
      return x - Math.floor(x);
    };
    const keen = chance(1) ** 1.3; // most fans groove on the spot, a few go all out
    return {
      late: 0.07 * (chance(2) - 0.5), // seconds off the beat
      side: chance(3) < 0.5 ? 1 : -1,
      sway: 0.03 + 0.06 * chance(4),
      dip: 0.02 + 0.05 * keen, // the baked poses cannot push off, so nobody leaves the floor
      twist: 0.03 + 0.07 * chance(5),
      nod: 0.015 + 0.03 * chance(6),
      mood: [0.19 + 0.2 * chance(7), 6.3 * chance(8)],
    };
  });
  const groove = new THREE.Matrix4();
  const turn = new THREE.Euler();
  function update(camera: THREE.Camera, elapsed: number) {
    const cycle = 2 * Math.PI;
    camera.updateMatrixWorld();
    model.updateWorldMatrix(true, false);
    matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(model.matrixWorld);
    frustum.setFromProjectionMatrix(matrix);
    shadows.count = 0;
    for (const [index, { actor }] of fans.entries()) {
      bounds.center.copy(actor.position);
      bounds.center.y = 1.05;
      actor.visible = frustum.intersectsSphere(bounds);
      if (actor.visible) {
        actor.updateMatrix();
        const { late, side, sway, dip, twist, nod, mood } = grooves[index];
        const beat = 2 * (elapsed + late);
        // Energy comes and goes over several bars.
        const lively = 0.55 + 0.45 * Math.sin(mood[0] * elapsed + mood[1]);
        const step = side * Math.sin(cycle * beat / 2); // weight on one foot per beat
        const down = 0.5 - 0.5 * Math.cos(cycle * beat); // knees give between beats
        turn.set(nod * lively * down, twist * lively * Math.sin(cycle * beat / 4), -0.5 * sway * lively * step);
        groove.makeRotationFromEuler(turn);
        // The origin of each actor is at their feet: the hips shift over the standing foot.
        groove.multiply(matrix.makeShear(0, 0, 0.5 * sway * lively * step, 0, 0, 0));
        groove.elements[5] *= 1 - dip * lively * down;
        actor.matrix.multiply(groove);
        shadows.setMatrixAt(shadows.count++, matrix.makeTranslation(actor.position.x, 0.006, actor.position.z));
      }
    }
    shadows.instanceMatrix.needsUpdate = true;
    for (const { mesh, parts } of draws) {
      mesh.count = 0;
      for (const part of parts) {
        if (!part.actor.visible) continue;
        mesh.setMatrixAt(mesh.count, matrix.multiplyMatrices(part.actor.matrix, part.local));
        mesh.setColorAt(mesh.count, part.color);
        mesh.count++;
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  function dispose() {
    // The hall owns the shared GLB geometry and materials across rounds.
    for (const { mesh } of draws) {
      mesh.removeFromParent();
      mesh.dispose();
    }
    shadows.removeFromParent();
    shadows.dispose();
    shadows.geometry.dispose();
    shadows.material.map?.dispose();
    shadows.material.dispose();
  }
  return { fans, update, dispose };
}

export async function loadHall(data: Scene, loader: GLTFLoader, url: string) {
  const { unit, count }: Hall = data.night!;
  const { scene: model } = await loader.loadAsync(url);
  const actors: THREE.Object3D[] = [];
  model.traverse(node => {
    if (node.userData.fan) {
      // Clones retain their original beat even when outfits arrive in simulator order.
      node.userData.castIndex = actors.length;
      actors.push(node);
    }
    if (node instanceof THREE.Mesh && node.material.transparent) {
      node.material.transparent = false;
      node.material.alphaTest = 0.1;
    }
    if (node instanceof THREE.Mesh && node.material.metalness > 0.3) {
      node.material.roughness = 0.62;
    }
  });
  if (actors.length !== count) throw new Error('Incomplete concert crowd');
  for (const actor of actors) actor.removeFromParent();
  model.traverse(node => {
    if (node instanceof THREE.Mesh && node.parent?.userData.tint) {
      node.material = node.material.clone();
      node.material.color.set(node.parent.userData.tint);
    }
  });
  model.scale.setScalar(unit);
  model.position.set(-data.across!, -data.floor, data.half);
  return { model, actors };
}

export async function loadConcert(data: Scene, loader: GLTFLoader, url: string, onBump: (message: string) => void) {
  const { model, actors } = await loadHall(data, loader, url);
  const { outfits, spots } = data.night!.crowd;
  const fabric = new THREE.MeshStandardMaterial({ roughness: 0.52, side: THREE.DoubleSide });
  const people = dress(actors, outfits, fabric);
  spots.forEach(([x, y], index) => people[index].position.set(x, 0, -y));
  const { fans, update } = batchFans(model, people);
  return { model, update, move: concertMotion(data, fans, onBump) };
}
