import * as THREE from 'three';
import type { Frame, View } from '../observation';

// Bind-space pivots in the MakeHuman mesh. Each limb has independent skin
// matrices, so the elbow and knee must start where the previous bone ends.
function pose(details: THREE.Group, index: number, joints: number[][]) {
  const bones = Array.from({ length: 13 }, (_, i) => details.getObjectByName('figure' + index + '_' + i)!);
  const [nose, ls, rs, le, re, lw, rw, lh, rh, lk, rk, la, ra] = joints.map(p => new THREE.Vector3(...p));
  const hips = lh.clone().lerp(rh, 0.5);
  const neck = ls.clone().lerp(rs, 0.5);
  const scale = THREE.MathUtils.clamp(neck.distanceTo(hips) / 5.3, 3, 17);

  function aim(id: number, start: THREE.Vector3, end: THREE.Vector3, from: number[], to: number[]) {
    const bone = bones[id];
    const origin = new THREE.Vector3(...from);
    const axis = new THREE.Vector3(...to).sub(origin);
    const direction = end.clone().sub(start);
    const length = axis.length();
    // Foreshortened limbs point toward the lens.
    direction.z = Math.sqrt(Math.max(0, (length * scale) ** 2 - direction.lengthSq()));
    bone.quaternion.setFromUnitVectors(axis.normalize(), direction.normalize());
    bone.scale.setScalar(scale);
    bone.position.copy(start).sub(origin.multiplyScalar(scale).applyQuaternion(bone.quaternion));
    return start.clone().addScaledVector(direction, length * scale);
  }

  bones[0].position.copy(hips);
  bones[0].quaternion.identity();
  bones[0].scale.setScalar(scale);
  const chest = aim(1, hips, neck, [0, 0, 0], [0, 5.3, 0]);
  aim(2, chest, nose, [0, 5.3, 0], [0, 7.2, 0.8]);
  for (const [side, arm, elbow, wrist, knee, ankle] of [
    [1, 3, le, lw, lk, la], [-1, 8, re, rw, rk, ra],
  ] as const) {
    const shoulder = chest.clone().add(new THREE.Vector3(1.5 * side * scale, 0, 0).applyQuaternion(bones[1].quaternion));
    const bend = [3 * side, 3.4, 0];
    const joint = aim(arm, shoulder, elbow, [1.5 * side, 5.3, 0], bend);
    aim(arm + 1, joint, wrist, bend, [4.7 * side, 1.4, 0]);
    const hip = hips.clone().add(new THREE.Vector3(0.85 * side * scale, 0, 0));
    const kneePivot = [1.65 * side, -3.8, 0];
    const leg = aim(arm + 2, hip, knee, [0.85 * side, 0, 0], kneePivot);
    const foot = aim(arm + 3, leg, ankle, kneePivot, [2.2 * side, -7.3, 0]);
    aim(arm + 4, foot, foot.clone().add(new THREE.Vector3(0, 0, scale)), [2.2 * side, -7.3, 0], [2.2 * side, -7.3, 1]);
  }
}

export default function dance({ details }: View, { state }: Frame) {
  (state as number[][][]).forEach((joints, index) => pose(details!, index, joints));
}
