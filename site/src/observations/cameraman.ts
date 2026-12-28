import * as THREE from 'three';
import type { Frame, View } from '../observation';

export type Dance = {
  fps: number;
  length: number;
  tracks: { start: number; frames: number[][][] }[];
};

type Shot = { frame: number; tilt: number; shift: number };

// Fit the tracked plane in front of the furniture and above the carpet.
// A point can slide along its camera ray without changing its graded pixel.
function stage(points: number[][], floor: number, eye: THREE.Vector3, shot: Shot) {
  const away = -points[0][2];
  const rays = points.map(([x, y]) => new THREE.Vector3(
    (x - eye.x) / away, (y + shot.tilt) / away - shot.shift, -1,
  ));
  const hips = rays[7].clone().lerp(rays[8], 0.5);
  const neck = rays[1].clone().lerp(rays[2], 0.5);
  // Shoes extend 1.1 bind units below the tracked ankles.
  const down = -Math.min(rays[11].y, rays[12].y) + 1.1 * hips.distanceTo(neck) / 5.3;
  const depth = Math.min(650, down > 0 ? (floor + eye.y) / down : Infinity);
  return rays.map(ray => ray.multiplyScalar(depth).add(eye));
}

function pose(details: THREE.Group, index: number, joints: THREE.Vector3[], eye: THREE.Vector3) {
  const bones = Array.from({ length: 13 }, (_, i) => details.getObjectByName('figure' + index + '_' + i)!);
  const [nose, ls, rs, le, re, lw, rw, lh, rh, lk, rk, la, ra] = joints;
  const hips = lh.clone().lerp(rh, 0.5);
  const neck = ls.clone().lerp(rs, 0.5);
  const scale = neck.distanceTo(hips) / 5.3;

  // Each MakeHuman bone is an independent skin matrix. Keep the cross-section
  // at torso scale and stretch only along the bind axis to hit both pivots.
  function aim(id: number, start: THREE.Vector3, end: THREE.Vector3, from: number[], to: number[], bend = false) {
    const bone = bones[id];
    const origin = new THREE.Vector3(...from);
    const axis = new THREE.Vector3(...to).sub(origin);
    const length = axis.length();
    axis.normalize();
    if (bend) {
      // Short projected limbs can extend towards the viewer. Move the joint
      // along its own ray, so the next bone starts at exactly the same point.
      const ray = eye.clone().sub(end).normalize();
      const along = start.clone().sub(end).dot(ray);
      const acrossSquared = start.distanceToSquared(end) - along ** 2;
      const reach = Math.sqrt(Math.max(0, (length * scale) ** 2 - acrossSquared));
      end.addScaledVector(ray, Math.max(0, along + reach));
    }
    const direction = end.clone().sub(start);
    const rotation = new THREE.Quaternion().setFromUnitVectors(axis, direction.clone().normalize());
    const stretch = direction.length() / length - scale;
    const transform = (v: THREE.Vector3) => {
      const along = v.dot(axis);
      return v.multiplyScalar(scale).addScaledVector(axis, stretch * along).applyQuaternion(rotation);
    };
    bone.matrixAutoUpdate = false;
    bone.matrix.makeBasis(
      transform(new THREE.Vector3(1, 0, 0)),
      transform(new THREE.Vector3(0, 1, 0)),
      transform(new THREE.Vector3(0, 0, 1)),
    );
    bone.matrix.setPosition(start.clone().sub(transform(origin)));
    bone.matrixWorldNeedsUpdate = true;
  }

  aim(0, rh, lh, [-0.85, 0, 0], [0.85, 0, 0]);
  aim(1, hips, neck, [0, 0, 0], [0, 5.3, 0]);
  nose.lerp(eye, 1.6 * scale / -nose.z);
  aim(2, neck, nose, [0, 5.3, 0], [0, 7, 1.6]);
  for (const [side, arm, shoulder, elbow, wrist, hip, knee, ankle] of [
    [1, 3, ls, le, lw, lh, lk, la], [-1, 8, rs, re, rw, rh, rk, ra],
  ] as const) {
    const bend = [3 * side, 3.4, 0];
    aim(arm, shoulder, elbow, [1.5 * side, 5.3, 0], bend, true);
    aim(arm + 1, elbow, wrist, bend, [4.1 * side, 2.4, 1.6], true);
    const kneePivot = [1.65 * side, -3.8, 0];
    const foot = [2.2 * side, -7.3, 0];
    aim(arm + 2, hip, knee, [0.85 * side, 0, 0], kneePivot, true);
    aim(arm + 3, knee, ankle, kneePivot, foot);
    bones[arm + 4].scale.setScalar(scale);
    bones[arm + 4].quaternion.identity();
    bones[arm + 4].position.copy(ankle).addScaledVector(new THREE.Vector3(...foot), -scale);
  }
}

function applyFrame(details: THREE.Group, dance: Dance, floor: number, shot: Shot, camera?: THREE.Vector3) {
  dance.tracks.forEach(({ start, frames }, index) => {
    const sample = (shot.frame - start) % frames.length;
    const points = frames[(sample + frames.length) % frames.length];
    // In free walk, stage each dancer around their tracked hips, independent of the visitor.
    const eye = camera ?? new THREE.Vector3((points[7][0] + points[8][0]) / 2, 0, 0);
    pose(details, index, stage(points, floor, eye, shot), eye);
  });
}

export function playback(details: THREE.Group, dance: Dance, floor: number) {
  let previous = -1;
  return (seconds: number) => {
    const frame = Math.floor(seconds * dance.fps) % dance.length;
    if (previous === frame) return;
    previous = frame;
    applyFrame(details, dance, floor, { frame, tilt: 0, shift: 0 });
  };
}

export default function dance({ details, data, camera }: View, { state }: Frame) {
  applyFrame(details!, data.dance!, data.floor, state as Shot, camera.position);
}
