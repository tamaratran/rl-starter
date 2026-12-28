import * as THREE from 'three';
import type { Scene } from './walkScene';

// Window daylight, two sconces, desk lamp and pendant in the seed 0 room.
export function hotelLights(room: THREE.Group) {
  const sun = new THREE.SpotLight('#fff0d8', 4.2, 0, 1.24, 0.75, 0);
  sun.position.set(-385, 90, -605);
  sun.target.position.set(380, -145, 80);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 30;
  sun.shadow.camera.far = 2000;
  sun.shadow.bias = -0.0003;
  room.add(sun, sun.target);
  for (const [x, y, z, reach] of [[546, 30, 370, 220], [546, 30, -370, 220], [-20, -25, -547, 200], [-140, 95, -390, 360]]) {
    const lamp = new THREE.PointLight('#ffbf81', 3.4, reach, 0);
    lamp.position.set(x, y, z);
    room.add(lamp);
  }
  const fill = new THREE.PointLight('#fff0e1', 1.65, 0, 0);
  fill.position.set(-120, 170, 140);
  room.add(fill, new THREE.HemisphereLight('#fff1db', '#e4c8a8', 0.7));
}

// Reveal each row of the exported cracks together on all four walls.
function wallCracks(room: THREE.Group, cracks: NonNullable<Scene['cracks']>, wall: number) {
  const material = new THREE.MeshBasicMaterial({ color: '#302822', transparent: true });
  const count = cracks.reduce((total, row) => total + row.length, 0);
  const lines = new THREE.InstancedMesh(new THREE.PlaneGeometry(), material, count * 4);
  const segment = new THREE.Object3D();
  const ends = [0];
  let index = 0;
  for (const row of cracks) {
    for (let side = 0; side < 4; side++) {
      const rotation = new THREE.Matrix4().makeRotationY(side * Math.PI / 2);
      for (const [x, y, nx, ny, depth, radius] of row) {
        // Only the desk wall has wood panelling in front of the plaster.
        segment.position.set((x + nx) / 2, -(y + ny) / 2, side === 0 ? -depth : 1 - wall);
        segment.rotation.z = Math.atan2(y - ny, nx - x);
        segment.scale.set(Math.hypot(nx - x, ny - y) + radius, 2 * radius, 1);
        segment.updateMatrix();
        lines.setMatrixAt(index++, segment.matrix.premultiply(rotation));
      }
    }
    ends.push(index);
  }
  lines.count = 0;
  lines.frustumCulled = false;
  room.add(lines);
  return (progress: number, opacity: number) => {
    lines.count = ends[Math.floor(progress * cracks.length)];
    material.opacity = opacity;
  };
}

// The eight-second loop matches the lamp and picture clip in the room's detail model.
export function hotelMotion(room: THREE.Group, data: Scene, cracks: NonNullable<Scene['cracks']>) {
  const reveal = wallCracks(room, cracks, data.wall);
  const count = 240;
  const plaster = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(1),
    new THREE.MeshStandardMaterial({ color: '#f4ead9', flatShading: true }),
    count,
  );
  plaster.frustumCulled = false;
  plaster.count = 0;
  room.add(plaster);
  const chip = new THREE.Object3D();
  const ceiling = -(data.ceiling ?? 0);
  // Keep the debris inside the furniture perimeter and off the camera's starting point.
  const pieces = Array.from({ length: count }, (_, i) => {
    const angle = i * 2.39996; // golden angle
    const distance = 175 + (i * 83 % 185);
    const x = Math.cos(angle) * distance * 0.75;
    const z = Math.sin(angle) * distance * 1.17;
    return {
      x, z,
      floor: -data.floor + (x >= -225 && z >= -240 && z <= 251 ? 3 : 0),
      size: 1 + (i * 47 % 52) / 10,
      start: 4 * i / count,
    };
  });
  return (seconds: number) => {
    const t = seconds % 8 - 1.6;
    const fade = 1 - THREE.MathUtils.smoothstep(t, 5.8, 6.4);
    reveal(THREE.MathUtils.smoothstep(t, 0, 3.6), fade);
    plaster.count = 0;
    for (const piece of pieces) {
      const age = t - piece.start;
      if (age < 0) break;
      const fall = Math.min(1, age / 1.2);
      const size = piece.size * fade;
      const ground = piece.floor + 0.33 * size;
      chip.position.set(piece.x, THREE.MathUtils.lerp(ceiling, ground, fall * fall), piece.z);
      chip.rotation.set(5 * (1 - fall), piece.start * 11, 3 * (1 - fall));
      chip.scale.set(size, size * 0.35, size * 0.8);
      chip.updateMatrix();
      plaster.setMatrixAt(plaster.count++, chip.matrix);
    }
    plaster.instanceMatrix.needsUpdate = true;
  };
}
