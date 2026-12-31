import { useEffect, useMemo, useState } from 'react';

const glyphs: Record<string, string> = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };
const files = 'abcdefgh';
const beat = 900;
const rest = 4500;

type Piece = { id: string; letter: string; square: string };

// square name -> piece letter, from the placement field of a FEN
function squares(board: string) {
  const placed = new Map<string, string>();
  board.split('/').forEach((row, index) => {
    let file = 0;
    for (const letter of row) {
      if (/\d/.test(letter)) file += Number(letter);
      else placed.set(`${files[file++]}${8 - index}`, letter);
    }
  });
  return placed;
}

// The pieces after each move, each keeping its id so it can slide from square to square.
function follow(boards: string[], moves: string[]) {
  let pieces: Piece[] = [...squares(boards[0])].map(([square, letter]) => ({ id: square, letter, square }));
  const steps = [pieces];
  moves.forEach((move, index) => {
    const from = move.slice(0, 2);
    const to = move.slice(2, 4);
    const after = squares(boards[index + 1]);
    const mover = pieces.find((piece) => piece.square === from);
    // A castling rook is the other piece of that colour that left its square.
    const rook = pieces.find(
      (piece) => piece !== mover && mover?.letter.toLowerCase() === 'k' && Math.abs(files.indexOf(from[0]) - files.indexOf(to[0])) === 2 && !after.has(piece.square) && piece.letter.toLowerCase() === 'r' && piece.square[1] === from[1],
    );
    pieces = pieces
      .filter((piece) => piece === mover || piece === rook || after.get(piece.square) === piece.letter)
      .map((piece) => {
        if (piece === mover) return { ...piece, square: to, letter: after.get(to) ?? piece.letter };
        if (piece === rook) return { ...piece, square: `${files[(files.indexOf(from[0]) + files.indexOf(to[0])) / 2]}${from[1]}` };
        return piece;
      });
    steps.push(pieces);
  });
  return steps;
}

// Drawn as the camera saw it: White on the left, a1 in the top-left corner.
const spot = (square: string) => ({ x: Number(square[1]) - 1, y: files.indexOf(square[0]) });

// Plays the moves in a loop, resting on the position they reach; picking a move stops it there.
const ChessBoard = ({ boards, moves, real, label, note }: { boards: string[]; moves: string[]; real?: string; label: string; note?: string }) => {
  const steps = useMemo(() => follow(boards, moves), [boards, moves]);
  const last = moves.length;
  const [step, setStep] = useState(last);
  const [playing, setPlaying] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => setStep(step === last ? 0 : step + 1), step === last ? rest : beat);
    return () => window.clearTimeout(timer);
  }, [playing, step, last]);

  const target = useMemo(() => squares(real ?? boards[last]), [real, boards, last]);
  const move = step > 0 ? moves[step - 1] : undefined;
  const reached = useMemo(() => squares(boards[last]), [boards, last]);
  const differs = [...files].flatMap((file) => Array.from({ length: 8 }, (_, rank) => `${file}${rank + 1}`)).filter((name) => reached.get(name) !== target.get(name));

  return (
    <>
      <svg viewBox="-0.6 -0.15 8.75 8.75" role="img" aria-label={differs.length ? `${label}. The position reached differs from the real board on ${differs.join(', ')}` : label} className="block w-full bg-white">
        {[...files].flatMap((file, row) =>
          Array.from({ length: 8 }, (_, rank) => {
            const name = `${file}${rank + 1}`;
            const moved = move !== undefined && (move.startsWith(name) || move.slice(2, 4) === name);
            const light = (row + rank) % 2 === 1;
            return <rect key={name} x={rank} y={row} width={1} height={1} fill={moved ? (light ? '#f6ec7e' : '#d9c24a') : light ? '#f0d9b5' : '#b58863'} />;
          }),
        )}
        {steps[step].map((piece) => {
          const { x, y } = spot(piece.square);
          const white = piece.letter === piece.letter.toUpperCase();
          return (
            <text
              key={piece.id}
              x={0.5}
              y={0.8}
              fontSize={0.84}
              textAnchor="middle"
              fill={white ? '#fff' : '#1b1b1b'}
              stroke={white ? '#1b1b1b' : '#fff'}
              strokeWidth={white ? 0.045 : 0.02}
              paintOrder="stroke"
              style={{
                transform: `translate(${x}px, ${y}px)`,
                transition: step === 0 ? 'none' : 'transform 450ms ease-in-out',
                fontFamily: '"Noto Sans Symbols 2", "Segoe UI Symbol", "Apple Symbols", "DejaVu Sans", sans-serif',
              }}
            >
              {glyphs[piece.letter.toLowerCase()]}&#xFE0E;
            </text>
          );
        })}
        {step === last &&
          differs.map((name) => {
            const { x, y } = spot(name);
            return <rect key={name} x={x + 0.06} y={y + 0.06} width={0.88} height={0.88} fill="none" stroke="#e0242b" strokeWidth={0.12} />;
          })}
        {[...files].map((file, row) => (
          <text key={file} x={-0.3} y={row + 0.62} fontSize={0.34} textAnchor="middle" fill="#777" fontFamily="monospace">{file}</text>
        ))}
        {Array.from({ length: 8 }, (_, rank) => (
          <text key={rank} x={rank + 0.5} y={8.42} fontSize={0.34} textAnchor="middle" fill="#777" fontFamily="monospace">{rank + 1}</text>
        ))}
      </svg>
      <div className="px-2.5 py-2 font-mono text-[13px] leading-[1.35]">
        <div className="flex flex-wrap items-center gap-x-1 gap-y-1">
          <button
            type="button"
            onClick={() => setPlaying(!playing)}
            aria-label={playing ? 'Pause the moves' : 'Play the moves'}
            className="mr-1 rounded border border-current px-1.5 text-[11px] leading-[1.5]"
          >
            {playing ? 'Pause' : 'Play'}
          </button>
          {moves.map((each, index) => (
            <button
              key={index}
              type="button"
              onClick={() => {
                setPlaying(false);
                setStep(index + 1);
              }}
              aria-label={`Move ${index + 1}: ${each}`}
              aria-current={step === index + 1 ? 'step' : undefined}
              className={`rounded px-1 ${step === index + 1 ? 'bg-current' : ''}`}
            >
              <span className={step === index + 1 ? 'text-white' : ''}>{each}</span>
            </button>
          ))}
        </div>
        {note && <span className="mt-1 block font-sans text-[12px] text-[#888]">{note}</span>}
      </div>
    </>
  );
};

export default ChessBoard;
