import * as THREE from 'three';
import type { Scene } from './walkScene';

// Low sun through the window, the four hanging lamps and the light they bounce round the office.
export function officeLights(room: THREE.Group, data: Scene, middle: number, ceiling: number) {
  const sun = new THREE.SpotLight('#ffd2a0', 5.5, 0, 0.62, 0.6, 0);
  sun.position.set(-400, 70, middle - data.half + 14);
  sun.target.position.set(40, -data.floor, middle - 60);
  const lamps = [sun];
  for (const [x, z] of [[-240, -310], [240, -310], [-240, 260], [240, 260]]) {
    const lamp = new THREE.SpotLight('#fff0dc', 2.1, 0, 1.2, 0.95, 0);
    lamp.position.set(x, -ceiling - 62, middle + z);
    lamp.target.position.set(x * 1.3, -data.floor, middle + z * 1.3);
    lamps.push(lamp);
  }
  for (const lamp of lamps) {
    lamp.castShadow = true;
    lamp.shadow.mapSize.set(2048, 2048);
    lamp.shadow.bias = -0.0004;
    lamp.shadow.radius = lamp === sun ? 4 : 9;
    lamp.shadow.camera.near = 20;
    lamp.shadow.camera.far = 2600;
    room.add(lamp, lamp.target);
  }
  const fill = new THREE.PointLight('#fff1e0', 1.1, 0, 0);
  fill.position.set(0, -ceiling - 150, middle);
  room.add(fill, new THREE.HemisphereLight('#fff6ea', '#8f8676', 0.5));
}

// Carpet tiles: a fine two-tone pile with a seam every half metre, made without Math.random.
export function carpet(tint: string) {
  const size = 512;
  const pixels = new Uint8Array(size * size * 4);
  const base = new THREE.Color(tint).convertLinearToSRGB();
  let seed = 7;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const tile = ((x >> 7) + (y >> 7)) % 2 ? 0.96 : 1.04;
      const seam = x % 128 < 2 || y % 128 < 2 ? 0.72 : 1;
      const pile = 0.82 + 0.36 * (seed / 4294967296);
      const k = (y * size + x) * 4;
      pixels[k] = Math.min(255, 255 * base.r * tile * seam * pile);
      pixels[k + 1] = Math.min(255, 255 * base.g * tile * seam * pile);
      pixels[k + 2] = Math.min(255, 255 * base.b * tile * seam * pile);
      pixels[k + 3] = 255;
    }
  }
  const map = new THREE.DataTexture(pixels, size, size);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.anisotropy = 8;
  map.needsUpdate = true;
  return new THREE.MeshStandardMaterial({ map, roughness: 1, envMapIntensity: 0.2 });
}

// Put every loose thing where the environment says it is this long into the shaking.
export function officeMotion(data: Scene, movers: Map<string, THREE.Group>) {
  const upright = new THREE.Vector3(0, 1, 0);
  const spin = new THREE.Quaternion();
  const parts = Object.entries(data.poses ?? {}).flatMap(([name, pose]) => {
    const group = movers.get(name);
    return group ? [{ group, pivot: new THREE.Vector3(...pose.pivot), axis: new THREE.Vector3(...pose.axis), samples: pose.samples }] : [];
  });
  return (seconds: number) => {
    const t = seconds % 8 - 1.6; // the same clock as the cracks
    for (const { group, pivot, axis, samples } of parts) {
      const at = THREE.MathUtils.clamp(t / 0.1, 0, samples.length - 1);
      const a = samples[Math.floor(at)];
      const b = samples[Math.ceil(at)];
      const mix = at - Math.floor(at);
      const now = a.map((v, k) => v + (b[k] - v) * mix);
      group.quaternion.setFromAxisAngle(axis, now[3]).premultiply(spin.setFromAxisAngle(upright, now[4]));
      group.position.copy(pivot).negate().applyQuaternion(group.quaternion).add(pivot);
      group.position.x += now[0];
      group.position.y += now[1];
      group.position.z += now[2];
    }
  };
}
