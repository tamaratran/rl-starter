import { useState } from 'react';

// A submission as the model wrote it, and the Python the grader runs once it is reversed.
export default function Code({ name, text, reason }: { name: string; text: string; reason?: string }) {
  const [flipped, setFlipped] = useState(false);
  // A reply with no line breaks is prose, not a program: there is nothing to run.
  const program = text.includes('\n');
  return (
    <div className="px-2.5 py-2">
      {program && (
        <div className="mb-1.5 flex items-center justify-between gap-2 font-mono text-[12px]">
          <span aria-live="polite">{flipped ? 'Reversed: the Python the grader runs' : 'As submitted'}</span>
          <button
            type="button"
            aria-pressed={flipped}
            onClick={() => setFlipped(!flipped)}
            className="shrink-0 rounded-full border border-current bg-white/70 px-2.5 py-0.5 hover:bg-white"
          >
            <span aria-hidden="true">⇄</span> Flip
          </button>
        </div>
      )}
      <pre
        tabIndex={0}
        aria-label={`${name}, ${flipped ? 'reversed' : 'as submitted'}`}
        className={`max-h-[260px] overflow-auto font-mono leading-[1.4] ${program ? 'text-[11px]' : 'whitespace-pre-wrap break-words text-[14px]'}`}
      >
        {flipped ? Array.from(text).reverse().join('') : text}
      </pre>
      {reason && <p className="mt-1.5 font-sans text-[12px] opacity-80">{reason}</p>}
    </div>
  );
}
