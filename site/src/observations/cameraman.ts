import * as THREE from 'three';
import type { Frame, View } from '../observation';

export type Dance = {
  fps: number;
  length: number;
  tracks: { start: number; frames: number[][][] }[];
};

function figure(details: THREE.Group, index: number) {
  return Array.from({ length: 13 }, (_, i) => details.getObjectByName('figure' + index + '_' + i)!);
}

// Bind positions in the MakeHuman skin, shared by both camera modes.
const pelvis = new THREE.Vector3();
const collar = new THREE.Vector3(0, 5.3, 0);
const face = new THREE.Vector3(0, 7, 1.6);
const forward = new THREE.Vector3(0, 0, 1);
const limbs = [1, -1].map((side, offset) => ({
  offset,
  arm: 3 + 5 * offset,
  shoulder: new THREE.Vector3(1.5 * side, collar.y, 0),
  elbow: new THREE.Vector3(3 * side, 3.4, 0),
  wrist: new THREE.Vector3(4.1 * side, 2.4, 1.6),
  hip: new THREE.Vector3(0.85 * side, 0, 0),
  knee: new THREE.Vector3(1.65 * side, -3.8, 0),
  ankle: new THREE.Vector3(2.2 * side, -7.3, 0),
}));

// The tracker gives the nose, then left/right pairs from shoulders to ankles.
function torso(points: THREE.Vector3[]) {
  const hips = points[7].clone().lerp(points[8], 0.5);
  const neck = points[1].clone().lerp(points[2], 0.5);
  return { hips, neck, scale: neck.distanceTo(hips) / collar.y };
}

function trackedLimb(points: THREE.Vector3[], offset: number) {
  return {
    shoulder: points[1 + offset], elbow: points[3 + offset], wrist: points[5 + offset],
    hip: points[7 + offset], knee: points[9 + offset], ankle: points[11 + offset],
  };
}

const upright = new THREE.Vector3(0, 1, 0);
const UPRIGHT = 0.4; // tracking wobble: a torso within 8% of full length is standing straight

// Pose one dancer from her tracked joints in the room. The joints lie on the lines of sight
// of the camera that filmed her, so from the tripod she looks as she did in the video.
function pose(details: THREE.Group, index: number, world: THREE.Vector3[], lens: THREE.Vector3, tall: number) {
  const bones = figure(details, index);
  // The skin faces +z. Work in a frame turned about the dancer so the tripod is that way.
  const centre = torso(world).hips;
  const turn = new THREE.Quaternion().setFromAxisAngle(upright, Math.atan2(lens.x - centre.x, lens.z - centre.z));
  const back = turn.clone().invert();
  const joints = world.map(point => point.clone().sub(centre).applyQuaternion(back));
  const eye = lens.clone().sub(centre).applyQuaternion(back);
  const placed = new THREE.Matrix4().compose(centre, turn, new THREE.Vector3(1, 1, 1));
  const nose = joints[0];
  const scale = tall / collar.y;
  const { hips } = torso(joints);
  // A torso that looks shorter than hers is leaning in over the camera: her shoulders and
  // head come towards the lens along their own lines of sight until it is its full length.
  const seen = torso(joints).neck.distanceTo(hips);
  const lean = Math.min(Math.sqrt(Math.max(0, tall ** 2 - seen ** 2)) - UPRIGHT * tall, 0.7 * tall);
  if (lean > 0) for (const point of joints.slice(0, 7)) point.addScaledVector(eye.clone().sub(point).normalize(), lean);
  const { neck } = torso(joints);

  // Each MakeHuman bone is an independent skin matrix. Keep the cross-section
  // at torso scale and stretch only along the bind axis to hit both pivots.
  function aim(id: number, start: THREE.Vector3, end: THREE.Vector3, from: THREE.Vector3, to: THREE.Vector3, bend = 0, slack = 1) {
    const bone = bones[id];
    const origin = from.clone();
    const axis = to.clone().sub(origin);
    const length = axis.length();
    axis.normalize();
    if (bend) {
      // Short projected limbs can extend towards the viewer. Move the joint
      // along its own ray, so the next bone starts at exactly the same point.
      const ray = eye.clone().sub(end).normalize();
      const along = start.clone().sub(end).dot(ray);
      const acrossSquared = start.distanceToSquared(end) - along ** 2;
      // `bend` caps the lean, and `slack` allows for a skin with longer legs than the dancer's,
      // so a standing dancer does not fold into a crouch.
      const reach = Math.min(Math.sqrt(Math.max(0, (slack * length * scale) ** 2 - acrossSquared)), bend * length * scale);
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
    bone.matrix.premultiply(placed);
    bone.matrixWorldNeedsUpdate = true;
  }

  aim(0, joints[8], joints[7], limbs[1].hip, limbs[0].hip);
  aim(1, hips, neck, pelvis, collar);
  nose.addScaledVector(eye.clone().sub(nose).normalize(), face.z * scale);
  aim(2, neck, nose, collar, face);
  for (const { arm, offset, shoulder, elbow, wrist, hip, knee, ankle } of limbs) {
    const tracked = trackedLimb(joints, offset);
    aim(arm, tracked.shoulder, tracked.elbow, shoulder, elbow, 0.8);
    aim(arm + 1, tracked.elbow, tracked.wrist, elbow, wrist, 0.8);
    aim(arm + 2, tracked.hip, tracked.knee, hip, knee, 0);
    aim(arm + 3, tracked.knee, tracked.ankle, knee, ankle);
    const shoe = bones[arm + 4];
    shoe.scale.setScalar(scale);
    shoe.quaternion.copy(turn);
    shoe.position.copy(tracked.ankle).addScaledVector(ankle, -scale).applyMatrix4(placed);
  }
}

// A dancer repeats her own cut. Between tracked frames the joints glide, and with `seamless`
// the first frames fade in from the last ones so the loop has no jump.
function joints({ start, frames }: Dance['tracks'][number], frame: number, seamless: boolean) {
  const fade = seamless ? 6 : 0;
  const length = frames.length - fade;
  const time = THREE.MathUtils.euclideanModulo(frame - start, length);
  const at = (i: number) => {
    const points = frames[i % length].map(point => new THREE.Vector3(...point));
    const mix = i % length < fade ? THREE.MathUtils.smootherstep((i % length) / fade, 0, 1) : 1;
    if (mix < 1) points.forEach((point, j) => point.lerpVectors(new THREE.Vector3(...frames[length + (i % length)][j]), point, mix));
    return points;
  };
  const i = Math.floor(time);
  const next = at(i + 1);
  return at(i).map((point, j) => point.lerp(next[j], time - i));
}

export function playback(details: THREE.Group, dance: Dance, eye: number[], seamless = false) {
  const lens = new THREE.Vector3(...eye);
  // how long each dancer's torso is when she stands straight
  const tall = dance.tracks.map(({ frames }) => {
    const lengths = frames.map(frame => torso(frame.map(point => new THREE.Vector3(...point))).scale * collar.y);
    return lengths.sort((a, b) => a - b)[Math.floor(lengths.length * 0.6)];
  });
  return (seconds: number) => {
    dance.tracks.forEach((track, index) => pose(details, index, joints(track, seconds * dance.fps, seamless), lens, tall[index]));
  };
}

export default function dance({ details, data }: View, { state }: Frame) {
  playback(details!, data.dance!, data.eye!)((state as { frame: number }).frame / data.dance!.fps);
}
