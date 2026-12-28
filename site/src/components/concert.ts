import * as THREE from 'three';
import type { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Scene } from './walkScene';

type Hall = NonNullable<Scene['night']>;
type Fan = { actor: THREE.Object3D; spot: THREE.Vector3; facing: THREE.Quaternion };
type Contact = { fan: Fan; from: THREE.Vector3; turn: number; elapsed: number; animate: boolean };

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
    const { actor, spot, facing } = hit.fan;
    const step = THREE.MathUtils.smootherstep(t, 0, 0.34);
    const glance = THREE.MathUtils.smoothstep(t, 0.04, 0.35) - THREE.MathUtils.smoothstep(t, 0.66, 1);
    actor.position.lerpVectors(hit.from, spot, step);
    actor.position.y = Math.sin(step * Math.PI) * 0.045;
    actor.quaternion.copy(facing);
    actor.rotateY(hit.turn * glance);
    actor.rotateX(-0.11 * Math.sin(Math.PI * step));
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
        const local = visitor.clone().sub(hit.spot).applyQuaternion(hit.facing.clone().invert());
        contact = { fan: hit, from, turn: Math.atan2(local.x, local.z), elapsed: 0, animate: playing };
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
function batchFans(model: THREE.Group, fans: Fan[]) {
  type Part = { actor: THREE.Object3D; local: THREE.Matrix4; color: THREE.Color };
  const batches = new Map<string, { geometry: THREE.BufferGeometry; material: THREE.Material; parts: Part[] }>();
  for (const { actor } of fans) {
    actor.removeFromParent();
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
  const sway = Array.from({ length: 3 }, () => new THREE.Matrix4());
  return (camera: THREE.Camera, elapsed: number) => {
    // Stagger the beat across three groups. The origin of each actor is at their feet.
    const cycle = 2 * Math.PI;
    sway.forEach((transform, index) => {
      const offset = index * cycle / sway.length;
      const lean = 0.058 * Math.sin(cycle * elapsed + offset);
      const bob = 0.024 * (1 - Math.cos(2 * cycle * elapsed + offset * 0.3));
      transform.makeShear(0, 0, lean, 0, 0, 0);
      transform.elements[5] = 1 + bob;
    });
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
        actor.matrix.multiply(sway[index % sway.length]);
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
  };
}

export async function loadConcert(data: Scene, loader: GLTFLoader, url: string, onBump: (message: string) => void,
  dress?: (actors: THREE.Object3D[]) => THREE.Object3D[]) {
  const { unit, count }: Hall = data.night!;
  const { scene: model } = await loader.loadAsync(url);
  const fans: Fan[] = [];
  model.traverse(node => {
    if (node.userData.fan) {
      fans.push({ actor: node, spot: node.position.clone(), facing: node.quaternion.clone() });
    }
    if (node instanceof THREE.Mesh && node.material.transparent) {
      node.material.transparent = false;
      node.material.alphaTest = 0.1;
    }
    if (node instanceof THREE.Mesh && node.material.metalness > 0.3) {
      node.material.roughness = 0.62;
    }
  });
  if (fans.length !== count) throw new Error('Incomplete concert crowd');
  if (dress) {
    const actors = dress(fans.map(fan => fan.actor));
    for (const { actor } of fans) actor.removeFromParent();
    fans.length = 0;
    for (const actor of actors) {
      fans.push({ actor, spot: actor.position.clone(), facing: actor.quaternion.clone() });
    }
  }
  const update = batchFans(model, fans);
  model.traverse(node => {
    if (node instanceof THREE.Mesh && node.parent?.userData.tint) {
      node.material = node.material.clone();
      node.material.color.set(node.parent.userData.tint);
    }
  });
  model.scale.setScalar(unit);
  model.position.set(-data.across!, -data.floor, data.half);
  return { model, update, fans, move: concertMotion(data, fans, onBump) };
}
