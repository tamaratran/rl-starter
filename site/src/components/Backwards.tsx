import { useState } from 'react';
import { Link } from 'react-router-dom';
import inputs from '../data/envInputs.json';
import { envRuns, models, worldPath, type WorldItem } from '../data/worlds';

const input = inputs.backwards;
const runs = envRuns.backwards;
const ranked = [...models].sort((a, b) => (runs[b.slug]?.score ?? -1) - (runs[a.slug]?.score ?? -1));
// Trailing spaces become Python indentation when the submission is reversed.
const example = input.correct.text.split('\n')[0];
const summary = 'flex cursor-pointer list-none items-center justify-between gap-3 py-3.5 font-medium hover:text-teal-800 [&::-webkit-details-marker]:hidden';

function Chevron() {
  return <span aria-hidden="true" className="mb-1 mr-1 h-2 w-2 shrink-0 rotate-45 border-b-2 border-r-2 border-current group-open:rotate-[225deg] group-open:mb-0" />;
}

function Example() {
  const [flipped, setFlipped] = useState(false);
  const letters = Array.from(example);
  if (flipped) letters.reverse();
  return (
    <div className="flex flex-col items-center bg-[#ecf6f2] px-2 py-6 text-teal-950 sm:py-8">
      <span className="text-sm font-medium text-teal-800">
        {flipped ? 'Python the grader runs' : 'Example submission'}
      </span>
      <code
        className="my-3 grid whitespace-pre text-[clamp(22px,6.6vw,38px)] leading-tight"
        style={{ width: `${letters.length}ch` }}
        aria-live="polite"
        aria-atomic="true"
      >
        {/* Keep each character's identity as it moves, with DOM order matching the visible code. */}
        {letters.map((letter, i) => (
          <span
            key={flipped ? letters.length - 1 - i : i}
            className="col-start-1 row-start-1 w-[1ch] motion-safe:transition-transform motion-safe:duration-500"
            style={{ transform: `translateX(${i * 100}%)` }}
          >
            {letter}
          </span>
        ))}
      </code>
      <button
        type="button"
        aria-pressed={flipped}
        onClick={() => setFlipped(!flipped)}
        className="mt-1 flex items-center gap-2 rounded-full bg-teal-950 px-5 py-2 text-sm font-medium text-white hover:bg-teal-800"
      >
        <span aria-hidden="true" className="text-lg leading-6">⇄</span> Flip code
      </button>
    </div>
  );
}

function Scores() {
  return (
    <section className="my-8">
      <h2 className="mb-4 text-2xl font-semibold tracking-tight">Overall results</h2>
      <ul className="space-y-4">
        {ranked.map(({ slug, name }) => {
          const { score, wins, attempts } = runs[slug] ?? {};
          const percent = Math.round(score * 100);
          return (
            <li key={slug} className="grid grid-cols-[1fr_auto_auto] items-baseline gap-x-4 gap-y-1.5 tabular-nums sm:grid-cols-[10rem_1fr_4rem_3rem] sm:items-center">
              <span className="font-medium">{name}</span>
              {score == null ? <span className="col-span-2 text-sm">No score</span> : (
                <>
                  <div aria-hidden="true" className="order-last col-span-3 h-2 overflow-hidden bg-[#e7eeeb] sm:order-none sm:col-span-1">
                    <div className="h-full bg-teal-700" style={{ width: `${score * 100}%` }} />
                  </div>
                  <span className="text-right text-sm text-[#555e5b]">
                    {wins != null && attempts != null && `${wins} / ${attempts}`}
                  </span>
                  <span className="text-right text-lg font-semibold">{percent}%</span>
                </>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function Program({ name, text, won, reason }: { name: string; text: string; won?: boolean; reason?: string }) {
  const [flipped, setFlipped] = useState(false);
  return (
    <details className="group border-b">
      <summary className={summary}>
        {name}
        {won != null && (
          <span className={`ml-auto text-sm ${won ? 'text-teal-700' : 'text-red-700'}`}>
            {won ? 'Passed' : 'Failed'}
          </span>
        )}
        <Chevron />
      </summary>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-sm">
        <div className="flex gap-4">
          {[false, true].map(afterReversal => (
            <button
              type="button"
              key={String(afterReversal)}
              aria-pressed={flipped === afterReversal}
              onClick={() => setFlipped(afterReversal)}
              className="border-b-2 border-transparent py-1.5 text-[#555e5b] aria-pressed:border-teal-700 aria-pressed:text-teal-800"
            >
              {afterReversal ? 'After reversal' : 'As submitted'}
            </button>
          ))}
        </div>
        {reason && <span className="text-[#555e5b]">{reason}</span>}
      </div>
      <pre tabIndex={0} aria-label={name} className="mb-5 max-h-[60vh] overflow-auto bg-[#f6f8f7] p-4 text-sm leading-relaxed">
        <code>{flipped ? Array.from(text).reverse().join('') : text}</code>
      </pre>
    </details>
  );
}

interface Props {
  previous: WorldItem;
  next: WorldItem;
  codeHref: string;
}

export default function Backwards({ previous, next, codeHref }: Props) {
  return (
    <div className="min-h-screen bg-white px-5 font-sans text-[#202624]">
      <nav className="mx-auto flex max-w-3xl items-center justify-between border-b py-4">
        <Link to="/" className="text-xl font-semibold tracking-tight">Whimsical Bench</Link>
        <div className="flex text-lg font-medium min-[400px]:text-sm">
          <Link to={worldPath(previous)} aria-label={`Previous: ${previous.name}`} className="p-2 hover:text-teal-700">
            ←<span className="hidden min-[400px]:inline"> Previous</span>
          </Link>
          <Link to={worldPath(next)} aria-label={`Next: ${next.name}`} className="p-2 hover:text-teal-700">
            <span className="hidden min-[400px]:inline">Next </span>→
          </Link>
        </div>
      </nav>
      <main className="mx-auto max-w-3xl pb-12">
        <h1 className="mt-7 text-4xl font-semibold tracking-[-0.045em] sm:mt-10 sm:text-5xl">Backwards</h1>
        <p className="mb-6 mt-2 text-[#555e5b] sm:text-lg">Write a Python program. Submit it last character first.</p>
        <Example />
        <details className="group border-b">
          <summary className={summary}>Full prompt<Chevron /></summary>
          <p className="mb-4 whitespace-pre-wrap break-words leading-relaxed">{input.prompt}</p>
          <a className="mb-5 inline-block text-sm text-teal-800 underline" href={input.images[0]} target="_blank" rel="noopener noreferrer">
            View original prompt image ↗
          </a>
        </details>
        <Program name="Reference answer" text={input.correct.text} />
        <Scores />
        <section>
          <h2 className="border-b pb-3 text-2xl font-semibold tracking-tight">Stack machine example</h2>
          {ranked.map(({ slug, name }) => {
            const answer = input.answers[slug];
            return answer && <Program key={slug} name={name} {...answer} />;
          })}
        </section>
        <a href={codeHref} className="mt-6 inline-block text-sm text-[#555e5b] hover:underline" target="_blank" rel="noopener noreferrer">View code ↗</a>
      </main>
    </div>
  );
}
