import { useEffect, useMemo, useRef, useState } from 'react';
import boardUrl from '../data/sudoku1000.bin?url';

const size = 1000;
const height = 25;
const width = 40;

// Render the two boxes straight from the model's text. The remaining boxes are
// viewer-only and need the full board exported by scripts/sudoku_grid.py.
function promptBoxes(prompt: string) {
  const boxes: { top: number; left: number; cells: string[][] }[] = [];
  for (const section of prompt.trim().split(/\n\n+/)) {
    const [title, ...rows] = section.split('\n');
    const match = title.match(/^The box of rows (\d+)-\d+, columns (\d+)-/);
    if (!match) continue;
    const cells = rows.map(row => row.trim().split(/\s+/));
    if (cells.length !== height || cells.some(row => row.length !== width)) return [];
    boxes.push({ top: Number(match[1]) - 1, left: Number(match[2]) - 1, cells });
  }
  return boxes.sort((a, b) => a.left - b.left);
}

const RangeSelect = ({ label, step, value, onChange }: {
  label: string;
  step: number;
  value: number;
  onChange: (start: number) => void;
}) => (
  <label className="flex flex-col gap-1 text-[#666] sm:flex-row sm:items-center">
    {label}
    <select
      className="rounded-md border border-[#ddd] bg-white px-1 py-1.5 tabular-nums text-[#363636]"
      value={value}
      onChange={event => onChange(Number(event.target.value))}
    >
      {Array.from({ length: size / step }, (_, i) => (
        <option key={i} value={i * step}>{i * step + 1}–{(i + 1) * step}</option>
      ))}
    </select>
  </label>
);

const SudokuGrid = ({ prompt }: { prompt: string }) => {
  const boxes = useMemo(() => promptBoxes(prompt), [prompt]);
  const [top, setTop] = useState(boxes[0]?.top ?? 0);
  const [left, setLeft] = useState(boxes[0]?.left ?? 0);
  const current = boxes.find(box => box.top === top && box.left === left);
  const [board, setBoard] = useState<DataView | null>(null);
  const [failed, setFailed] = useState(false);
  const viewport = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!boxes.length || current || board) return;
    const controller = new AbortController();
    setFailed(false);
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
  }, [board, boxes, current]);

  useEffect(() => {
    const container = viewport.current;
    if (!container) return;
    container.scrollTop = 0;
    const first = container.querySelector<HTMLTableCellElement>('td[data-target]');
    if (!first) {
      container.scrollLeft = 0;
      return;
    }
    const observer = new ResizeObserver(() => {
      container.scrollLeft = first.offsetLeft - container.clientWidth / 2;
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [top, left]);

  if (!boxes.length) return <pre className="max-h-96 overflow-auto text-xs">{prompt}</pre>;

  return (
    <section className="mb-5" aria-label="Sudoku 1000 grid">
      <div className="mb-3 flex flex-col items-center gap-3 text-[13px] sm:flex-row sm:justify-between">
        <div className="flex gap-2">
          {boxes.map((box, index) => (
            <button
              type="button"
              key={box.left}
              className="rounded-full bg-[#f0f0f0] px-4 py-1.5 font-medium aria-pressed:bg-[#363636] aria-pressed:text-white"
              aria-pressed={current === box}
              onClick={() => {
                setTop(box.top);
                setLeft(box.left);
              }}
            >
              Puzzle box {index + 1}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap gap-3">
          <RangeSelect label="Rows" step={height} value={top} onChange={setTop} />
          <RangeSelect label="Columns" step={width} value={left} onChange={setLeft} />
        </div>
      </div>
      <div ref={viewport} tabIndex={0} className="relative max-h-[480px] overflow-auto rounded-lg border border-[#ddd] bg-white lg:max-h-none">
        {current || board ? (
          <table className="w-full min-w-[1100px] table-fixed border-separate border-spacing-0 text-center text-[11px] tabular-nums leading-[22px]">
            <caption className="sr-only">Rows {top + 1}–{top + height}, columns {left + 1}–{left + width}</caption>
            <thead className="sticky top-0 z-10 bg-[#f4f4f4] text-[#555]">
              <tr>
                <th className="sticky left-0 w-9 bg-[#f4f4f4]" />
                {Array.from({ length: width }, (_, x) => <th key={x} scope="col">{left + x + 1}</th>)}
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: height }, (_, y) => (
                <tr key={y} className="hover:bg-[#f6f6f6]">
                  <th scope="row" className="sticky left-0 bg-[#f4f4f4] text-[#555]">{top + y + 1}</th>
                  {Array.from({ length: width }, (_, x) => {
                    const offset = (top + y) * size + left + x;
                    const value = current ? current.cells[y][x] : String(board.getUint16(offset * 2, true) || '_');
                    const target = /^[A-Z]+$/.test(value);
                    return (
                      <td
                        key={x}
                        data-target={target || undefined}
                        className={`border-b border-r border-[#e6e6e6] ${target ? 'bg-[#ffdb9b] text-[14px] font-bold text-[#792d00]' : ''}`}
                      >
                        {value === '_' ? '' : value}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p role="status" className="py-20 text-center">{failed ? 'Could not load this box. Select a puzzle box to return.' : 'Loading grid…'}</p>
        )}
      </div>
      <p className="mt-2 text-[13px] text-[#666]">
        The models received both puzzle boxes as text, plus the rows and columns through each letter.
      </p>
    </section>
  );
};

export default SudokuGrid;
