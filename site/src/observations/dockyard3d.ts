import type { Frame, View } from '../observation';

const unitsPerMetre = 20;

function articulate(view: View) {
  const cab = view.movers.get('cab')!;
  const trailer = view.movers.get('trailer')!;
  // Both the GLB and the textured surfaces start in yard coordinates.
  // Rebase each assembly once around the exported rear axle.
  const hitch = cab.getObjectByName('hitch')!.position;
  for (const assembly of [cab, trailer]) {
    for (const part of assembly.children) part.position.sub(hitch);
  }
  // Mirror cameras look out from the glass. The cab overlay supplies the frames.
  cab.getObjectByName('mirrors')!.visible = false;
  return { cab, trailer };
}

const vehicles = new WeakMap<View, ReturnType<typeof articulate>>();
export default function drive(view: View, { state }: Frame) {
  if (!vehicles.has(view)) vehicles.set(view, articulate(view));
  const { cab, trailer } = vehicles.get(view)!;
  const [x, y, heading, angle, mirror] = state as number[];
  cab.position.set(x * unitsPerMetre, 0, -y * unitsPerMetre);
  // The exported truck faces west. Hide the exterior shell for the inside eye.
  cab.rotation.y = heading - Math.PI;
  cab.visible = Boolean(mirror);
  trailer.position.copy(cab.position);
  trailer.rotation.y = angle - Math.PI;
}
