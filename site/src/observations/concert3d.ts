import * as THREE from 'three';
import { batchFans, loadHall, reaction } from '../components/concert';
import { walkMotion } from '../components/walkMotion';
import type { Frame, View } from '../observation';

type Spot = [number, number];
type Outfit = { origin: Spot; turn: number; scale: number; hair: string; hat: string; top: string };
type Crowd = {
  outfits: Outfit[];
  spots: Spot[];
  contact?: { index: number; start: number; from: Spot; visitor: Spot };
};

function dress(actors: THREE.Object3D[], outfits: Outfit[], fabric: THREE.MeshStandardMaterial) {
  return outfits.map(({ origin: [x, y], turn, scale, hair, hat, top }) => {
    const source = actors.find(({ position: p }) => Math.hypot(p.x - x, p.z + y) < 0.01);
    if (!source) throw new Error('Missing fan in the concert cast');
    const actor = source.clone();
    actor.scale.multiplyScalar(scale);
    actor.rotateY(turn);
    actor.traverse(mesh => {
      if (!(mesh instanceof THREE.Mesh) || !mesh.parent) return;
      const part = mesh.parent;
      if (part.userData.tint) {
        part.userData.tint = mesh.material.name.startsWith('top') ? top : hair;
      }
      // The crown, brim and band are the large props around the head.
      if (part.position.y > 1.2 && (part.name.startsWith('ball') || part.name.startsWith('rod')) && part.scale.x > 0.09) {
        mesh.material = fabric;
        part.userData.tint = hat;
      }
    });
    return actor;
  });
}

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
