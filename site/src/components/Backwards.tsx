import { useState } from 'react';
import inputs from '../data/envInputs.json';

const input = inputs.backwards;

// Trailing spaces become Python indentation when the submission is reversed.
const example = input.correct.text.split('\n')[0];

export function Example() {
  const [flipped, setFlipped] = useState(false);
  const letters = Array.from(example);
  // Center the visible characters while preserving the spaces in the code.
  const visibleLength = example.trimEnd().length;
  const offset = flipped ? letters.length - visibleLength : 0;
  if (flipped) letters.reverse();
  return (
    <div className="flex flex-col items-center pb-9 pt-3.5">
      <span className="text-[13px] text-[#666]">
        {flipped ? 'Python the grader runs' : 'Example submission'}
      </span>
      <code
        className="mb-2.5 mt-1 grid whitespace-pre text-[23px] leading-normal"
        style={{ width: `${visibleLength}ch` }}
        aria-live="polite"
        aria-atomic="true"
      >
        {/* Keep each character's identity as it moves, with DOM order matching the visible code. */}
        {letters.map((letter, i) => (
          <span
            key={flipped ? letters.length - 1 - i : i}
            className="col-start-1 row-start-1 w-[1ch] motion-safe:transition-transform motion-safe:duration-500"
            style={{ transform: `translateX(${(i - offset) * 100}%)` }}
          >
            {letter}
          </span>
        ))}
      </code>
      <button
        type="button"
        aria-pressed={flipped}
        onClick={() => setFlipped(!flipped)}
        className="flex items-center gap-2 rounded-full border border-[#ddd] px-3.5 py-1.5 text-sm hover:border-[#bbb] hover:text-[#111]"
      >
        <span aria-hidden="true">⇄</span> Flip code
      </button>
    </div>
  );
}

export function Program({ name, text }: { name: string; text: string }) {
  const [flipped, setFlipped] = useState(false);
  return (
    <>
      <div className="mb-3 flex gap-4 text-sm">
        {[false, true].map(afterReversal => (
          <button
            type="button"
            key={String(afterReversal)}
            aria-pressed={flipped === afterReversal}
            onClick={() => setFlipped(afterReversal)}
            className="border-b-2 border-transparent py-1.5 text-[#666] aria-pressed:border-[#363636] aria-pressed:text-[#222]"
          >
            {afterReversal ? 'After reversal' : 'As submitted'}
          </button>
        ))}
      </div>
      <pre tabIndex={0} aria-label={name} className="max-h-[60vh] overflow-auto bg-[#f7f7f7] p-4 text-sm leading-relaxed">
        <code>{flipped ? Array.from(text).reverse().join('') : text}</code>
      </pre>
    </>
  );
}
