import * as THREE from 'three';
import { tiltBoard } from './labyrinth';
import { hotelMotion } from './hotelMotion';
import { officeMotion } from './officeMotion';
import { at, type build, type Scene } from './walkScene';

type Update = (seconds: number) => void;
const cycle = 2 * Math.PI;

// Page-only motion. Each update uses elapsed playback time, independent of camera controls.
export function walkMotion(data: Scene, { room, movers }: ReturnType<typeof build>) {
  const updates: Update[] = [];
  if (data.cracks) updates.push(hotelMotion(room, data, data.cracks));
  if (data.poses) updates.push(officeMotion(data, movers));
  const cab = movers.get('cab');
  const trailer = movers.get('trailer');
  if (cab && trailer) {
    // Reverse into the bay and pull forward, in the yard's 20 units per metre.
    updates.push((t) => {
      const distance = 40 * (1 - Math.cos(cycle * t / 9));
      cab.position.x = distance;
      trailer.position.x = distance;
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
  const board = movers.get('board');
  const samples = data.marblePath;
  if (board && marble && samples && samples.length > 1) {
    const path = samples.map(at);
    const end = path.length - 1;
    updates.push((t) => {
      // Hold briefly at the end, then replay forward from the start.
      const sample = Math.min((t * 10) % (end + 10), end);
      const index = Math.min(Math.floor(sample), end - 1);
      const fraction = sample - index;
      marble.position.lerpVectors(path[index], path[index + 1], fraction);
      const right = THREE.MathUtils.lerp(samples[index][3], samples[index + 1][3], fraction);
      const toward = THREE.MathUtils.lerp(samples[index][4], samples[index + 1][4], fraction);
      tiltBoard(board, right, toward);
    });
  }

  if (data.night) {
    const radius = 3 * data.night.unit;
    // Same sweep as concert3d.scene.lamps, relative to the exported first frame.
    room.children.filter((child) => child.name === 'beam').forEach((beam, i) => {
      if (!(beam instanceof THREE.SpotLight)) return;
      const start = beam.target.position.clone();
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
