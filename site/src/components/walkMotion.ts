import * as THREE from 'three';
import { at, type build, type Scene } from './walkScene';

type Update = (seconds: number) => void;
const cycle = 2 * Math.PI;

// Page-only motion. Each update uses elapsed playback time, independent of camera controls.
export function walkMotion(data: Scene, { room, movers }: ReturnType<typeof build>) {
  const updates: Update[] = [];
  const truck = movers.get('truck');
  if (truck) {
    // Reverse into the bay and pull forward, in the yard's 20 units per metre.
    updates.push((t) => {
      truck.position.x = 40 * (1 - Math.cos(cycle * t / 9));
    });
  }

  const astronaut = movers.get('astronaut');
  const tether = movers.get('tether')?.children[0];
  const line = data.solids.find((part) => part.motion === 'tether');
  if (astronaut && tether && line?.kind === 'rod') {
    const hip = at(line.a);
    const anchor = at(line.b);
    const length = hip.distanceTo(anchor);
    const up = new THREE.Vector3(0, 1, 0);
    const delta = new THREE.Vector3();
    updates.push((t) => {
      astronaut.position.set(24 * Math.sin(0.67 * t), 13 * Math.sin(0.94 * t), -6 * Math.sin(0.4 * t));
      delta.copy(hip).add(astronaut.position).sub(anchor);
      tether.position.copy(anchor).addScaledVector(delta, 0.5);
      tether.scale.y = delta.length() / length;
      tether.quaternion.setFromUnitVectors(up, delta.normalize());
    });
  }
  const earth = room.getObjectByName('earth');
  if (earth) updates.push((t) => { earth.rotation.y = 0.035 * t; });

  const top = movers.get('top');
  if (top) {
    // Hold at both ends of a quarter turn so the scrambled layers are easy to inspect.
    updates.push((t) => {
      const phase = Math.min(t % 8, 8 - t % 8);
      top.rotation.y = Math.PI / 2 * THREE.MathUtils.smoothstep(phase, 1.2, 2.8);
    });
  }

  const marble = movers.get('marble')?.children[0];
  if (marble && data.marblePath && data.marblePath.length > 1) {
    const path = data.marblePath.map(at);
    const end = path.length - 1;
    updates.push((t) => {
      const step = (t * 10) % (2 * end);
      const sample = Math.min(step, 2 * end - step);
      const index = Math.min(Math.floor(sample), end - 1);
      marble.position.lerpVectors(path[index], path[index + 1], sample - index);
    });
  }

  if (data.night) {
    // Sway from the floor in staggered batches, keeping feet planted and phones in hands.
    for (const [name, group] of movers) {
      if (!name.startsWith('crowd')) continue;
      const offset = Number(name.slice('crowd'.length)) * cycle / 3;
      group.matrixAutoUpdate = false;
      updates.push((t) => {
        const lean = 0.058 * Math.sin(cycle * t + offset);
        const bob = 0.024 * (1 - Math.cos(2 * cycle * t + offset * 0.3));
        group.matrix.set(
          1, lean, 0, lean * data.floor,
          0, 1 + bob, 0, bob * data.floor,
          0, 0, 1, 0,
          0, 0, 0, 1,
        );
        group.matrixWorldNeedsUpdate = true;
      });
    }
    // Same sweep as concert3d.scene.lamps, relative to the exported first frame.
    room.children.filter((child) => child.name === 'beam').forEach((beam, i) => {
      if (!(beam instanceof THREE.SpotLight)) return;
      const start = beam.target.position.clone();
      const radius = 3 * 119;
      updates.push((t) => {
        beam.target.position.x = start.x + radius * (Math.sin(0.5 * t + i * 1.3) - Math.sin(i * 1.3));
        beam.target.position.z = start.z - radius * (Math.sin(0.37 * t + i * 2.1) - Math.sin(i * 2.1));
      });
    });
  }
  return (seconds: number) => {
    for (const update of updates) update(seconds);
  };
}
