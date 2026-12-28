import type { Frame, View } from '../observation';

// Match the shear used by the board's lens, including the marble and goal.
export default function tilt({ room }: View, { state }: Frame) {
  const [right, toward] = state as number[];
  room.matrixAutoUpdate = false;
  room.matrix.makeShear(-right, 0, 0, 0, 0, -toward);
  room.matrixWorldNeedsUpdate = true;
}
