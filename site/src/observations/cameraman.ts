import * as THREE from 'three';
import type { Frame, View } from '../observation';

export type Dance = {
  fps: number;
  length: number;
  tracks: { start: number; frames: number[][][] }[];
};

// Full-body dance clips for the walkthrough: clips[dancer][frame][joint] in bind units.
export type Moves = { fps: number; clips: number[][][][] };

type Shot = { frame: number; tilt: number; shift: number; replay?: boolean };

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

// Fit the tracked plane in front of the furniture and above the carpet.
// A point can slide along its camera ray without changing its graded pixel.
function stage(points: number[][], floor: number, eye: THREE.Vector3, shot: Shot) {
  const away = -points[0][2];
  const rays = points.map(([x, y]) => new THREE.Vector3(
    (x - eye.x) / away, (y + shot.tilt) / away - shot.shift, -1,
  ));
  const { hips, neck } = torso(rays);
  // Shoes extend 1.1 bind units below the tracked ankles.
  const down = -Math.min(rays[11].y, rays[12].y) + 1.1 * hips.distanceTo(neck) / collar.y;
  const depth = Math.min(650, down > 0 ? (floor + eye.y) / down : Infinity);
  return rays.map(ray => ray.multiplyScalar(depth).add(eye));
}

function pose(details: THREE.Group, index: number, joints: THREE.Vector3[], eye: THREE.Vector3) {
  const bones = figure(details, index);
  const nose = joints[0];
  const { hips, neck, scale } = torso(joints);

  // Each MakeHuman bone is an independent skin matrix. Keep the cross-section
  // at torso scale and stretch only along the bind axis to hit both pivots.
  function aim(id: number, start: THREE.Vector3, end: THREE.Vector3, from: THREE.Vector3, to: THREE.Vector3, bend = false) {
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

  aim(0, joints[8], joints[7], limbs[1].hip, limbs[0].hip);
  aim(1, hips, neck, pelvis, collar);
  nose.lerp(eye, face.z * scale / -nose.z);
  aim(2, neck, nose, collar, face);
  for (const { arm, offset, shoulder, elbow, wrist, hip, knee, ankle } of limbs) {
    const tracked = trackedLimb(joints, offset);
    aim(arm, tracked.shoulder, tracked.elbow, shoulder, elbow, true);
    aim(arm + 1, tracked.elbow, tracked.wrist, elbow, wrist, true);
    aim(arm + 2, tracked.hip, tracked.knee, hip, knee, true);
    aim(arm + 3, tracked.knee, tracked.ankle, knee, ankle);
    bones[arm + 4].scale.setScalar(scale);
    bones[arm + 4].quaternion.identity();
    bones[arm + 4].position.copy(tracked.ankle).addScaledVector(ankle, -scale);
  }
}

// The walkthrough has a stationary stage. Use the middle of each track for
// body size and depth so zoom and noisy ankle estimates cannot resize a rig.
function median(values: number[]) {
  values.sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}

// The skin uses independent transforms. Rotate a rigid segment around its
// bind pivot and return its tip as the next segment's pivot. With a `parent`
// rotation the segment swings from there, so it turns with the body and only
// flips when it folds straight back, which a joint cannot do.
function linker(bones: THREE.Object3D[], scale: number) {
  return (id: number, pivot: THREE.Vector3, from: THREE.Vector3, to: THREE.Vector3, direction: THREE.Vector3, parent?: THREE.Quaternion) => {
    const bone = bones[id];
    const origin = from.clone();
    const axis = to.clone().sub(origin);
    const rest = axis.clone().normalize();
    if (parent) rest.applyQuaternion(parent);
    bone.quaternion.setFromUnitVectors(rest, direction.normalize());
    if (parent) bone.quaternion.multiply(parent);
    bone.position.copy(pivot).addScaledVector(origin.applyQuaternion(bone.quaternion), -scale);
    return pivot.clone().addScaledVector(axis.applyQuaternion(bone.quaternion), scale);
  };
}

// A looping Catmull-Rom spline passes through every pose, so the moves keep their snap.
function between(samples: THREE.Vector3[][], frame: number) {
  const time = THREE.MathUtils.euclideanModulo(frame, samples.length);
  const i = Math.floor(time);
  const t = time - i;
  const at = (step: number) => samples[(i + step + samples.length) % samples.length];
  const [before, after, later] = [at(-1), at(1), at(2)];
  return samples[i].map((point, j) => point.clone()
    .multiplyScalar(1 - 2.5 * t * t + 1.5 * t ** 3)
    .addScaledVector(before[j], -0.5 * t + t * t - 0.5 * t ** 3)
    .addScaledVector(after[j], 0.5 * t + 2 * t * t - 1.5 * t ** 3)
    .addScaledVector(later[j], -0.5 * t * t + 0.5 * t ** 3));
}

function dancer(details: THREE.Group, index: number, { frames, start }: Dance['tracks'][number], floor: number, seamless: boolean) {
  const bones = figure(details, index);
  const raw = frames.map(frame => frame.map(point => new THREE.Vector3(...point)));
  const depth = median(raw.map(points => points[0].z));
  const scale = median(raw.map(points => torso(points).scale));
  for (const bone of bones) {
    bone.matrixAutoUpdate = true;
    bone.scale.setScalar(scale);
  }

  // Drop one-frame tracking spikes with a median of three, which leaves fast moves at full size.
  const middle = (a: number, b: number, c: number) => Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
  const clean = raw.map((points, i) => points.map((point, j) => {
    const before = raw[Math.max(i - 1, 0)][j];
    const after = raw[Math.min(i + 1, raw.length - 1)][j];
    return new THREE.Vector3(
      middle(before.x, point.x, after.x), middle(before.y, point.y, after.y), middle(before.z, point.z, after.z),
    );
  }));
  // The track ends in a different pose from its start. The walkthrough fades the start in
  // from the frames that follow the end, so the loop has no jump. Replays keep every frame
  // in place for the recorded camera.
  const fade = seamless ? 6 : 0;
  const samples = clean.slice(0, clean.length - fade).map((points, i) => {
    const mix = THREE.MathUtils.smootherstep(i / fade, 0, 1);
    return mix < 1 ? points.map((point, j) => clean[clean.length - fade + i][j].clone().lerp(point, mix)) : points;
  });

  const link = linker(bones, scale);

  return (frame: number) => {
    // Loop the individual tracks even when the original camera would cut away.
    const points = between(samples, frame - start);
    const { hips, neck: shoulders } = torso(points);
    const root = new THREE.Vector3(hips.x, 0, depth);
    bones[0].position.copy(root);
    // Tip the pelvis with the tracked hip line.
    const hipLine = points[7].clone().sub(points[8]);
    const tip = Math.sign(hipLine.x || 1) * Math.atan2(hipLine.y, Math.abs(hipLine.x));
    bones[0].quaternion.setFromAxisAngle(forward, THREE.MathUtils.clamp(tip, -0.35, 0.35));
    const neck = link(1, root, pelvis, collar, shoulders.clone().sub(hips));
    const gaze = points[0].clone().sub(shoulders);
    gaze.z = face.z * scale;
    link(2, neck, collar, face, gaze);

    let low = Infinity;
    const lowerAnkle = Math.min(points[11].y, points[12].y);
    for (const { arm, offset, shoulder, elbow, wrist, hip, knee, ankle } of limbs) {
      // The tracked joints lie in one plane. Bend arms forward and let
      // the knee of a raised foot come forward as the shin folds back.
      const tracked = trackedLimb(points, offset);
      const upper = tracked.elbow.clone().sub(tracked.shoulder);
      const lower = tracked.wrist.clone().sub(tracked.elbow);
      upper.z = 0.45 * scale;
      lower.z = wrist.z * scale;
      const shoulderPivot = shoulder.clone().sub(collar).applyQuaternion(bones[1].quaternion)
        .multiplyScalar(scale).add(neck);
      const elbowPivot = link(arm, shoulderPivot, shoulder, elbow, upper);
      link(arm + 1, elbowPivot, elbow, wrist, lower);

      const thigh = tracked.knee.clone().sub(tracked.hip);
      const shin = tracked.ankle.clone().sub(tracked.knee);
      thigh.z = Math.min(tracked.ankle.y - lowerAnkle, 2 * scale);
      shin.z = -thigh.z;
      const hipPivot = root.clone().addScaledVector(hip.clone().applyQuaternion(bones[0].quaternion), scale);
      const kneePivot = link(arm + 2, hipPivot, hip, knee, thigh);
      const anklePivot = link(arm + 3, kneePivot, knee, ankle, shin);
      const shoe = bones[arm + 4];
      shoe.quaternion.identity();
      shoe.position.copy(anklePivot).addScaledVector(ankle, -scale);
      // The flat soles sit 0.98 bind units below the ankle.
      low = Math.min(low, anklePivot.y - 0.98 * scale);
    }
    for (const bone of bones) bone.position.y -= floor + low;
  };
}

export function playback(details: THREE.Group, dance: Dance, floor: number, seamless = false) {
  const dancers = dance.tracks.map((track, index) => dancer(details, index, track, floor, seamless));
  return (seconds: number) => {
    for (const update of dancers) update(seconds * dance.fps);
  };
}

const up = new THREE.Vector3(0, 1, 0);
const across = new THREE.Vector3(1, 0, 0);
// How far the captured dancer's foot points down from ankle to toes while it stands on the floor.
const flat = -0.27;
const basis = new THREE.Matrix4();

// Turn a segment so its bind x axis follows `across` and its y axis stays close to `along`.
function facing(across: THREE.Vector3, along: THREE.Vector3) {
  const y = along.clone().normalize();
  const x = across.clone().addScaledVector(y, -across.dot(y)).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(basis.makeBasis(x, y, x.clone().cross(y)));
}

// The walkthrough is a free look around the office, so each dancer keeps their spot from
// the real video and loops a full-body motion-capture clip there.
export function groove(details: THREE.Group, dance: Dance, moves: Moves, floor: number) {
  const dancers = dance.tracks.map(({ frames }, index) => {
    const bones = figure(details, index);
    const raw = frames.map(frame => frame.map(point => new THREE.Vector3(...point)));
    const scale = median(raw.map(points => torso(points).scale));
    const spot = new THREE.Vector3(median(raw.map(points => torso(points).hips.x)), 0, median(raw.map(points => points[0].z)));
    for (const bone of bones) {
      bone.matrixAutoUpdate = true;
      bone.scale.setScalar(scale);
    }
    const clip = moves.clips[index % moves.clips.length]
      .map(frame => frame.map(point => new THREE.Vector3(...point).multiplyScalar(scale)));
    const link = linker(bones, scale);
    const slope = (points: THREE.Vector3[], foot: number) => {
      const toes = points[13 + foot].clone().sub(points[11 + foot]);
      return Math.atan2(toes.y, Math.hypot(toes.x, toes.z));
    };

    return (seconds: number) => {
      const points = between(clip, seconds * moves.fps);
      const { hips, neck: shoulders } = torso(points);
      const root = hips.clone().add(spot);
      const hipLine = points[7].clone().sub(points[8]);
      const spine = shoulders.clone().sub(hips);
      bones[0].position.copy(root);
      bones[0].quaternion.copy(facing(hipLine, spine.clone().normalize().lerp(up, 0.5)));
      bones[1].position.copy(root);
      bones[1].quaternion.copy(facing(points[1].clone().sub(points[2]), spine));
      const neck = root.clone().addScaledVector(collar.clone().applyQuaternion(bones[1].quaternion), scale);
      link(2, neck, collar, face, points[0].clone().sub(shoulders), bones[1].quaternion);
      // An arm hanging at rest would flip when raised overhead. Start it from pointing out to the side.
      const out = [1, -1].map(side => bones[1].quaternion.clone().multiply(
        new THREE.Quaternion().setFromAxisAngle(forward, side * 0.9)));

      const ahead = Math.atan2(-hipLine.z, hipLine.x);
      let low = Infinity;
      const ankles: THREE.Vector3[] = [];
      for (const { arm, offset, shoulder, elbow, wrist, hip, knee, ankle } of limbs) {
        const tracked = trackedLimb(points, offset);
        const shoulderPivot = shoulder.clone().sub(collar).applyQuaternion(bones[1].quaternion)
          .multiplyScalar(scale).add(neck);
        const elbowPivot = link(arm, shoulderPivot, shoulder, elbow, tracked.elbow.clone().sub(tracked.shoulder), out[offset]);
        link(arm + 1, elbowPivot, elbow, wrist, tracked.wrist.clone().sub(tracked.elbow), bones[arm].quaternion);
        const hipPivot = root.clone().addScaledVector(hip.clone().applyQuaternion(bones[0].quaternion), scale);
        const kneePivot = link(arm + 2, hipPivot, hip, knee, tracked.knee.clone().sub(tracked.hip), bones[0].quaternion);
        const anklePivot = link(arm + 3, kneePivot, knee, ankle, tracked.ankle.clone().sub(tracked.knee), bones[arm + 2].quaternion);
        ankles.push(anklePivot);
        low = Math.min(low, anklePivot.y - 0.98 * scale);
      }
      // The skin's legs differ in length from the captured dancer's. Put the lower sole
      // at the captured height, so steps and hops leave the floor and nothing sinks.
      const lift = Math.max(0, Math.min(points[11].y, points[12].y));
      for (const { arm, offset, ankle } of limbs) {
        const shoe = bones[arm + 4];
        // Point each shoe along the captured foot. A foot pointing steeply down has no clear
        // heading, so lean on the way the hips face and keep the turnout within what an ankle allows.
        const toes = points[13 + offset].clone().sub(points[11 + offset]);
        const steep = (toes.y / toes.length()) ** 2;
        const heading = toes.clone().setY(0).divideScalar(toes.length())
          .add(new THREE.Vector3(Math.sin(ahead), 0, Math.cos(ahead)).multiplyScalar(steep));
        const turnout = Math.atan2(Math.sin(Math.atan2(heading.x, heading.z) - ahead), Math.cos(Math.atan2(heading.x, heading.z) - ahead));
        // Toes reach 1.9 ahead of the ankle and the heel 0.8 behind. Tip the shoe only as far
        // as its own height above the floor leaves room for either end.
        const height = Math.max(0, ankles[offset].y - 0.98 * scale - low + lift) / scale;
        const tip = THREE.MathUtils.clamp(slope(points, offset) - flat,
          -Math.min(Math.asin(Math.min(1, height / 1.9)), 0.9), Math.min(Math.asin(Math.min(1, height / 0.8)), 0.5));
        shoe.quaternion.setFromAxisAngle(up, ahead + THREE.MathUtils.clamp(turnout, -1, 1))
          .multiply(new THREE.Quaternion().setFromAxisAngle(across, -tip));
        shoe.position.copy(ankles[offset]).addScaledVector(ankle.clone().applyQuaternion(shoe.quaternion), -scale);
      }
      for (const bone of bones) bone.position.y -= floor + low - lift;
    };
  });
  return (seconds: number) => {
    for (const update of dancers) update(seconds);
  };
}

// The offscreen renderer reuses the same office for consecutive requests.
const replays = new WeakMap<THREE.Group, ReturnType<typeof playback>>();

export default function dance({ details, data, camera }: View, { state }: Frame) {
  const shot = state as Shot;
  const track = data.dance!;
  if (shot.replay) {
    let animate = replays.get(details!);
    if (!animate) {
      animate = playback(details!, track, data.floor);
      replays.set(details!, animate);
    }
    animate(shot.frame / track.fps);
    return;
  }
  // VM observations write the bone matrices directly. Reinitialize the
  // rigid transforms if the next request is another site replay.
  replays.delete(details!);
  track.tracks.forEach(({ start, frames }, index) => {
    const sample = THREE.MathUtils.euclideanModulo(shot.frame - start, frames.length);
    pose(details!, index, stage(frames[sample], data.floor, camera.position, shot), camera.position);
  });
}
