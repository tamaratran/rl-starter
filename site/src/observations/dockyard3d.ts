import * as THREE from 'three';
import type { Frame, View } from '../observation';

// The exported truck is facing west. The cab and trailer share a hitch,
// but the GLB batches their parts by material rather than by axle.
const pivot = new THREE.Vector3(24.453838 * 20, 0, -320);

function separate(truck: THREE.Group) {
  const cab = new THREE.Group();
  const trailer = new THREE.Group();
  // The exterior truck is a single rigid mesh, including the mirrors.
  // Keep the painted sides, reflectors and shadow on their own hinges.
  const sheets = truck.children.filter((part): part is THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> =>
    part instanceof THREE.Mesh && part.material instanceof THREE.MeshBasicMaterial && !!part.material.map);
  for (const sheet of sheets) {
    sheet.position.sub(pivot);
    const url = sheet.material.map!.image.src as string;
    const group = url.endsWith('/paint.webp') ? cab : trailer;
    group.add(sheet);
  }
  truck.clear();
  truck.add(cab, trailer);
  return { cab, trailer };
}

const vehicles = new WeakMap<View, ReturnType<typeof separate>>();
export default function drive(view: View, { state }: Frame) {
  if (!vehicles.has(view)) vehicles.set(view, separate(view.movers.get('truck')!));
  const { cab, trailer } = vehicles.get(view)!;
  const [x, y, heading, angle, mirror] = state as number[];
  cab.position.set(x * 20, 0, -y * 20);
  cab.rotation.y = heading - Math.PI;
  cab.visible = Boolean(mirror);
  trailer.position.copy(cab.position);
  trailer.rotation.y = angle - Math.PI;
}
