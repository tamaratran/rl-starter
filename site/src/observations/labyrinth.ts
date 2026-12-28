import type { Frame, View } from '../observation';
import { tiltBoard } from '../components/labyrinth';

export default function tilt({ movers }: View, { state }: Frame) {
  const [right, toward] = state as number[];
  tiltBoard(movers.get('board')!, right, toward);
}
