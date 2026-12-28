import * as THREE from 'three';
import { loadConcert } from '../components/concert';
import { walkMotion } from '../components/walkMotion';
import type { Frame, View } from '../observation';

type Outfit = { origin: [number, number]; scale: number; hair: string; hat: string; top: string };
type Crowd = { outfits: Outfit[]; spots: [number, number][] };

function dress(actors: THREE.Object3D[], outfits: Outfit[]) {
  return outfits.map(({ origin: [x, y], scale, hair, hat, top }) => {
    const source = actors.find(({ position: p }) => Math.hypot(p.x - x, p.z + y) < 0.01);
    if (!source) throw new Error('Missing fan in the concert cast');
    const actor = source.clone();
    actor.scale.multiplyScalar(scale);
    actor.traverse(mesh => {
      if (!(mesh instanceof THREE.Mesh) || !mesh.parent) return;
      const part = mesh.parent;
      if (part.userData.tint) {
        part.userData.tint = mesh.material.name.startsWith('top') ? top : hair;
      }
      // The crown, brim and band are the large props around the head.
      if (part.position.y > 1.2 && (part.name.startsWith('ball') || part.name.startsWith('rod')) && part.scale.x > 0.09) {
        mesh.material = mesh.material.clone();
        mesh.material.color.setScalar(1);
        part.userData.tint = hat;
      }
    });
    return actor;
  });
}

async function stage(view: View, outfits: Outfit[]) {
  const hall = await loadConcert(view.data, view.loader, view.detailPath, () => {}, actors => dress(actors, outfits));
  view.room.add(hall.model);
  const lights = walkMotion(view.data, view);
  return (spots: Crowd['spots'], clock: number) => {
    spots.forEach(([x, y], index) => {
      const actor = hall.fans[index].actor;
      actor.position.set(x, 0, -y);
      actor.rotation.set(0, Math.PI + 0.52 * Math.atan2(x - 12, 20 - y), 0);
    });
    lights(clock);
    hall.update(view.camera, clock);
  };
}

const halls = new WeakMap<View, Awaited<ReturnType<typeof stage>>>();
export default async function concert(view: View, frame: Frame) {
  const { outfits, spots } = frame.state as Crowd;
  if (!halls.has(view)) halls.set(view, await stage(view, outfits));
  halls.get(view)!(spots, frame.time ?? 0);
}
