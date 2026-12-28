import { type KeyboardEvent, type PointerEvent, useEffect, useMemo, useRef, useState } from 'react';
import boardUrl from '../data/sudoku1000.bin?url';

const size = 1000;
const height = 25;
const width = 40;

type Point = { row: number; col: number };

function puzzleAreas(prompt: string) {
  const letters = new Map<number, string>();
  const rows = new Set<number>();
  const columns = new Set<number>();
  const boxes = new Map<number, Point>();
  for (const [, name, r, c] of prompt.matchAll(/^Cell ([A-Z]+) is at row (\d+), column (\d+),/gm)) {
    const row = Number(r) - 1;
    const col = Number(c) - 1;
    letters.set(row * size + col, name);
    rows.add(row);
    columns.add(col);
    const top = row - row % height;
    const left = col - col % width;
    boxes.set(top * size + left, { row: top, col: left });
  }
  return { letters, rows, columns, boxes };
}

// Draw one pixel per cell of the masked board, independently of the magnifier.
function drawBoard(ctx: CanvasRenderingContext2D, board: DataView, areas: ReturnType<typeof puzzleAreas>) {
  const image = ctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const value = board.getUint16(i * 2, true);
    const shade = value ? 32 + value * 0.08 : 0;
    image.data[i * 4] = shade;
    image.data[i * 4 + 1] = shade + 9;
    image.data[i * 4 + 2] = shade + 20;
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  ctx.fillStyle = '#152031';
  for (let x = width; x < size; x += width) ctx.fillRect(x - 1, 0, 2, size);
  for (let y = height; y < size; y += height) ctx.fillRect(0, y - 1, size, 2);
  ctx.fillStyle = '#fbbf60';
  for (const row of areas.rows) ctx.fillRect(0, row, size, 1);
  for (const col of areas.columns) ctx.fillRect(col, 0, 1, size);
  for (const { row, col } of areas.boxes.values()) ctx.fillRect(col, row, width, height);
}

const clamp = (value: number, max: number) => Math.max(0, Math.min(max, value));
const percent = (cells: number) => `${cells * 100 / size}%`;
const zoomButton = 'h-8 w-8 rounded-full bg-[#eee] text-lg disabled:opacity-40 enabled:hover:bg-[#ddd]';

const SudokuGrid = ({ prompt }: { prompt: string }) => {
  const areas = useMemo(() => puzzleAreas(prompt), [prompt]);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [board, setBoard] = useState<DataView | null>(null);
  const [failed, setFailed] = useState(false);
  const [center, setCenter] = useState<Point | null>(null);
  const [capacity, setCapacity] = useState(20);
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    const controller = new AbortController();
    fetch(boardUrl, { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('Could not fetch Sudoku board');
        return response.arrayBuffer();
      })
      .then(buffer => {
        if (buffer.byteLength !== size * size * 2) throw new Error('Invalid Sudoku board');
        setBoard(new DataView(buffer));
      })
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (ctx && board) drawBoard(ctx, board, areas);
  }, [board, areas]);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      // Reserve space for four digits in each cell and a row header.
      setCapacity(Math.max(6, Math.min(20, Math.floor(entry.contentRect.width / 26) - 1)));
    });
    observer.observe(canvas.current);
    return () => observer.disconnect();
  }, []);

  const count = Math.floor(capacity / zoom);
  const half = Math.floor(count / 2);
  const first = areas.letters.keys().next().value ?? 0;
  const focus = center ?? { row: Math.floor(first / size), col: first % size };
  const top = clamp(focus.row - half, size - count);
  const left = clamp(focus.col - half, size - count);

  function locate(event: PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    setCenter({
      row: clamp(Math.floor((event.clientY - rect.top) * size / rect.height), size - 1),
      col: clamp(Math.floor((event.clientX - rect.left) * size / rect.width), size - 1),
    });
  }

  function pan(event: KeyboardEvent<HTMLCanvasElement>) {
    const step = event.shiftKey ? count : 1;
    const next = { row: top + half, col: left + half };
    switch (event.key) {
      case 'ArrowUp': next.row -= step; break;
      case 'ArrowDown': next.row += step; break;
      case 'ArrowLeft': next.col -= step; break;
      case 'ArrowRight': next.col += step; break;
      default: return;
    }
    event.preventDefault();
    setCenter({ row: clamp(next.row, size - 1), col: clamp(next.col, size - 1) });
  }

  const indices = Array.from({ length: count }, (_, i) => i);
  return (
    <section aria-label="Sudoku 1000 grid" className="mb-6">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div>
          <div className="mb-2 flex h-8 items-center justify-between gap-2 text-[13px]">
            <strong>1,000 × 1,000</strong>
            <span>Tap or drag to magnify</span>
          </div>
          <div className="relative">
            <canvas
              ref={canvas}
              width={size}
              height={size}
              tabIndex={0}
              aria-label="Full Sudoku grid. Use arrow keys to move the magnifier."
              className="block aspect-square w-full cursor-crosshair touch-none rounded-lg bg-slate-700"
              onKeyDown={pan}
              onPointerDown={event => {
                event.currentTarget.setPointerCapture(event.pointerId);
                locate(event);
              }}
              onPointerMove={event => {
                if (event.currentTarget.hasPointerCapture(event.pointerId)) locate(event);
              }}
            />
            {board && (
              <div
                className="pointer-events-none absolute shadow-[0_0_0_2px_white,0_0_0_4px_#111]"
                style={{ top: percent(top), left: percent(left), width: percent(count), height: percent(count) }}
              />
            )}
          </div>
        </div>
        <div>
          <div className="mb-2 flex h-8 items-center justify-between gap-1 text-[12px] tabular-nums sm:text-[13px]">
            <span>Rows {top + 1}–{top + count} · Columns {left + 1}–{left + count}</span>
            <div className="flex gap-1">
              <button type="button" className={zoomButton} aria-label="Zoom out" disabled={zoom === 1} onClick={() => setZoom(zoom / 2)}>−</button>
              <button type="button" className={zoomButton} aria-label="Zoom in" disabled={zoom === 4} onClick={() => setZoom(zoom * 2)}>+</button>
            </div>
          </div>
          <div className="aspect-square overflow-hidden rounded-lg border border-[#ddd]">
            {board ? (
              <table
                className="h-full w-full table-fixed border-separate border-spacing-0 text-center tabular-nums leading-none"
                style={{ fontSize: zoom === 1 ? 11 : zoom === 2 ? 16 : 24 }}
              >
                <caption className="sr-only">Magnified Sudoku cells</caption>
                <thead className="bg-[#f4f4f4] text-[#555]" style={{ height: `${100 / (count + 1)}%` }}>
                  <tr>
                    <th />
                    {indices.map(x => <th key={x} scope="col">{left + x + 1}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {indices.map(y => (
                    <tr key={y}>
                      <th scope="row" className="bg-[#f4f4f4] text-[#555]">{top + y + 1}</th>
                      {indices.map(x => {
                        const row = top + y;
                        const col = left + x;
                        const offset = row * size + col;
                        const letter = areas.letters.get(offset);
                        const value = letter ?? (board.getUint16(offset * 2, true) || '');
                        return (
                          <td
                            key={x}
                            className={`border-b border-r border-[#e6e6e6] ${letter ? 'bg-[#fbbf60] font-bold text-[#592500]' : ''}`}
                            style={{
                              borderBottomColor: (row + 1) % height === 0 ? '#555' : undefined,
                              borderRightColor: (col + 1) % width === 0 ? '#555' : undefined,
                            }}
                          >
                            {value}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p role="status" className="grid h-full place-items-center">{failed ? 'Could not load the grid.' : 'Loading grid…'}</p>
            )}
          </div>
        </div>
      </div>
      <p className="mt-2 text-[13px] text-[#666]">
        <span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm bg-[#fbbf60]" /> The models received the highlighted boxes, rows and columns as text.
      </p>
    </section>
  );
};

export default SudokuGrid;
