const glyphs: Record<string, string> = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };
const files = 'abcdefgh';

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

// Drawn as the camera saw it: White on the left, a1 in the top-left corner.
const ChessBoard = ({ board, real, label }: { board: string; real?: string; label: string }) => {
  const placed = squares(board);
  const target = real ? squares(real) : placed;
  return (
    <svg viewBox="-0.6 -0.15 8.75 8.75" role="img" aria-label={label} className="block w-full bg-white">
      {[...files].flatMap((file, row) =>
        Array.from({ length: 8 }, (_, rank) => {
          const name = `${file}${rank + 1}`;
          const piece = placed.get(name);
          const wrong = piece !== target.get(name);
          const white = piece !== undefined && piece === piece.toUpperCase();
          return (
            <g key={name}>
              <rect x={rank} y={row} width={1} height={1} fill={(row + rank) % 2 ? '#f0d9b5' : '#b58863'} />
              {piece && (
                <text
                  x={rank + 0.5}
                  y={row + 0.8}
                  fontSize={0.84}
                  textAnchor="middle"
                  fill={white ? '#fff' : '#1b1b1b'}
                  stroke={white ? '#1b1b1b' : '#fff'}
                  strokeWidth={white ? 0.045 : 0.02}
                  paintOrder="stroke"
                  style={{ fontFamily: '"Noto Sans Symbols 2", "Segoe UI Symbol", "Apple Symbols", "DejaVu Sans", sans-serif' }}
                >
                  {glyphs[piece.toLowerCase()]}&#xFE0E;
                </text>
              )}
              {wrong && <rect x={rank + 0.06} y={row + 0.06} width={0.88} height={0.88} fill="none" stroke="#e0242b" strokeWidth={0.12} />}
            </g>
          );
        }),
      )}
      {[...files].map((file, row) => (
        <text key={file} x={-0.3} y={row + 0.62} fontSize={0.34} textAnchor="middle" fill="#777" fontFamily="monospace">{file}</text>
      ))}
      {Array.from({ length: 8 }, (_, rank) => (
        <text key={rank} x={rank + 0.5} y={8.42} fontSize={0.34} textAnchor="middle" fill="#777" fontFamily="monospace">{rank + 1}</text>
      ))}
    </svg>
  );
};

export default ChessBoard;
