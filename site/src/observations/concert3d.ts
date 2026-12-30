import * as THREE from 'three';
import { batchFans, dress, loadHall, reaction, type Outfit, type Spot } from '../components/concert';
import { walkMotion } from '../components/walkMotion';
import type { Frame, View } from '../observation';

type Crowd = {
  outfits: Outfit[];
  spots: Spot[];
  contact?: { index: number; start: number; from: Spot; visitor: Spot };
};

async function stage(view: View) {
  const hall = await loadHall(view.data, view.loader, view.detailPath);
  view.room.add(hall.model);
  const lights = walkMotion(view.data, view);
  const fabric = new THREE.MeshStandardMaterial({ roughness: 0.52, side: THREE.DoubleSide });
  let previous: string;
  let crowd: ReturnType<typeof batchFans>;
  return ({ outfits, spots, contact }: Crowd, clock: number) => {
    // A renderer can serve multiple rounds. Bumps move fans without changing the cast.
    const key = JSON.stringify(outfits);
    if (previous !== key) {
      const actors = dress(hall.actors, outfits, fabric);
      crowd?.dispose();
      crowd = batchFans(hall.model, actors);
      previous = key;
    }
    spots.forEach(([x, y], index) => {
      const { actor, spot, facing } = crowd.fans[index];
      spot.set(x, 0, -y);
      actor.position.copy(spot);
      actor.quaternion.copy(facing);
    });
    if (contact) {
      const position = ([x, y]: Spot) => new THREE.Vector3(x, 0, -y);
      const t = (clock - contact.start) / view.data.night!.pardon;
      reaction(crowd.fans[contact.index], position(contact.from), position(contact.visitor), t);
    }
    lights(clock);
    crowd.update(view.camera, clock);
  };
}

const halls = new WeakMap<View, Awaited<ReturnType<typeof stage>>>();
export default async function concert(view: View, frame: Frame) {
  if (!halls.has(view)) halls.set(view, await stage(view));
  halls.get(view)!(frame.state as Crowd, frame.time ?? 0);
}
