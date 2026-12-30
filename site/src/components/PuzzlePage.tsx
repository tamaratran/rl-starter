import type { ReactNode } from 'react';
import inputs from '../data/envInputs.json';
import specs from '../data/envSpecs.json';
import { envRuns, models, type ModelEnvRun } from '../data/worlds';
import { Example, Program } from './Backwards';
import SudokuGrid from './SudokuGrid';
import { resultColors } from './resultColors';
import VerdictBox, { VerdictMark } from './VerdictBox';

type Puzzle = 'backwards' | 'sudoku1000' | 'longword' | 'timedreply';

export function Fold({ label, run, passed, reference, children }: {
  label: ReactNode;
  run?: ModelEnvRun;
  passed?: boolean;
  reference?: boolean;
  children: ReactNode;
}) {
  const positive = reference || passed;
  const { edge, fill } = resultColors(positive);
  const border = positive === undefined ? 'border-b' : `mt-1.5 border-[3px] px-2.5 ${edge} ${fill}`;
  return (
    <details className={`group ${border}`}>
      <summary className="flex cursor-pointer list-none items-center gap-2.5 py-3.5 text-[15px] hover:text-black [&::-webkit-details-marker]:hidden">
        {/* The custom reply-time label includes its own verdict. */}
        {positive !== undefined && typeof label === 'string' && (
          <VerdictMark passed={positive} label={reference ? 'Reference answer' : undefined} />
        )}
        <span className="min-w-0 flex-1">{label}</span>
        {run?.wins != null && run.attempts != null && (
          <span className="whitespace-nowrap text-[13px] tabular-nums text-[#666]">
            {run.wins} / {run.attempts}
          </span>
        )}
        {run?.score != null && (
          <span className="w-10 text-right text-[17px] font-medium tabular-nums">{Math.round(run.score * 100)}%</span>
        )}
        <span aria-hidden="true" className="mb-1 mr-1 h-2 w-2 shrink-0 rotate-45 border-b-2 border-r-2 border-current group-open:mb-0 group-open:rotate-[225deg]" />
      </summary>
      <div className="pb-5 text-[15px]">{children}</div>
    </details>
  );
}

const cellNames = Array.from(inputs.sudoku1000.prompt.matchAll(/^Cell ([A-Z]+) is at /gm), match => match[1]);

function SudokuAnswer({ text }: { text: string }) {
  const numbers = text.split(/\s+/);
  if (numbers.length !== cellNames.length) return <p>{text}</p>;
  return (
    <dl className="grid grid-cols-6 gap-y-2 text-center tabular-nums sm:grid-cols-9">
      {numbers.map((number, i) => (
        <div key={cellNames[i]}>
          <dt className="text-xs font-medium text-[#924500]">{cellNames[i]}</dt>
          <dd>{number}</dd>
        </div>
      ))}
    </dl>
  );
}

function TextAnswer({ id, name, text }: { id: Puzzle; name: string; text: string }) {
  if (id === 'backwards') return <Program name={name} text={text} />;
  if (id === 'sudoku1000') return <SudokuAnswer text={text} />;
  if (id === 'longword') return <p className="break-words font-mono text-lg">{text}</p>;
  return <p className="max-h-60 overflow-auto whitespace-pre-wrap break-words">{text}</p>;
}

function AcceptedWords() {
  const { columns, rounds } = specs.longword.accepted;
  return (
    <Fold label={`Accepted words for all ${rounds.length} rounds`}>
      <div tabIndex={0} className="max-h-[50vh] overflow-auto">
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-white text-[#666]">
            <tr>
              {columns.map(column => <th key={column} className="pb-2 pr-2 font-medium">{column}</th>)}
            </tr>
          </thead>
          <tbody>
            {rounds.map(([rule, keys, words]) => (
              <tr key={rule + keys} className="border-t align-top">
                <td className="py-2 pr-2">{rule}</td>
                <td className="py-2 pr-2 font-mono text-xs text-[#666]">{keys}</td>
                <td className="py-2">{words}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Fold>
  );
}

const exampleNames = {
  backwards: 'Stack machine example',
  sudoku1000: 'Shown puzzle',
  longword: 'Left hand example',
  timedreply: 'First reply',
};

const target = 25;
const distance = (seconds: number) => Math.abs(seconds - target);

function ReplyTime({ seconds, attempt }: { seconds: number; attempt?: number }) {
  const difference = seconds === target
    ? 'Exact target'
    : `${distance(seconds).toFixed(2)} s ${seconds < target ? 'early' : 'late'}`;
  return (
    <VerdictBox
      passed={distance(seconds) <= 1}
      className={attempt ? 'flex-col gap-1 py-2 text-center' : 'w-[126px] justify-center gap-2 py-1.5 text-right'}
    >
      <span className="whitespace-nowrap">
        {attempt && <span className="block text-xs">Reply {attempt}</span>}
        <span className={`font-['Google_Sans',sans-serif] font-medium ${attempt ? 'text-base' : 'text-xl'}`}>
          {seconds.toFixed(2)} s
        </span>
        {!attempt && <span className="block text-xs">{difference}</span>}
      </span>
    </VerdictBox>
  );
}

function closestReply(times: number[] = []) {
  if (!times.length) return undefined;
  return times.reduce((best, time) => distance(time) < distance(best) ? time : best);
}

function ReplySummary({ name, run, closest }: { name: string; run: ModelEnvRun; closest: number }) {
  return (
    <span className="flex items-center justify-between gap-2 tabular-nums">
      <span>
        {name}
        {run?.wins != null && run.attempts != null && (
          <span className="block text-[13px] text-[#666]">{run.wins} of {run.attempts} on time</span>
        )}
      </span>
      <ReplyTime seconds={closest} />
    </span>
  );
}

function Results({ id }: { id: Puzzle }) {
  const timed = id === 'timedreply';
  const rows = models.map(({ slug, name }) => {
    const run = envRuns[id][slug];
    return { slug, name, run, closest: closestReply(run?.seconds) };
  });
  if (timed) rows.sort((a, b) => distance(a.closest ?? Infinity) - distance(b.closest ?? Infinity));
  return (
    <section className={timed ? 'my-4' : 'mt-7'}>
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b pb-2">
        <h2 className="text-[21px] font-medium tracking-tight text-[#282828]">{timed ? 'Closest replies' : 'Results'}</h2>
        {timed && <span className="text-[13px] text-[#666]">Target {target} s</span>}
        {id === 'sudoku1000' && <span className="text-xs text-[#666]">Rounds solved · Cell accuracy</span>}
      </div>
      {rows.map(({ slug, name, run, closest }) => {
        const answer = inputs[id].answers[slug];
        const timing = timed && closest != null;
        const label = timing ? <ReplySummary name={name} run={run} closest={closest} /> : name;
        return (
          <Fold key={slug} label={label} run={timing ? undefined : run} passed={timing ? distance(closest) <= 1 : answer?.won}>
            {run?.seconds && (
              <ol className="mb-4 grid grid-cols-3 gap-2 tabular-nums sm:grid-cols-6">
                {run.seconds.map((seconds, index) => (
                  <li key={index}>
                    <ReplyTime seconds={seconds} attempt={index + 1} />
                  </li>
                ))}
              </ol>
            )}
            {answer ? (
              <div className={timed ? `rounded-xl p-3 ${resultColors(answer.won).fill}` : undefined}>
                <p className="mb-2 text-sm">
                  {exampleNames[id]} · {answer.won ? 'Passed' : 'Failed'}
                  {answer.reason && <span className="text-[#666]"> · {answer.reason}</span>}
                </p>
                <TextAnswer id={id} name={name} text={answer.text} />
              </div>
            ) : <p>No saved answer</p>}
            {timed && run?.video && (
              <video controls playsInline preload="none" className="mt-4 w-full" src={run.video} aria-label={`${name} reply times`} />
            )}
          </Fold>
        );
      })}
    </section>
  );
}

export default function PuzzlePage({ id }: { id: Puzzle }) {
  const input = inputs[id];
  return (
    <main className="px-5">
      {id === 'sudoku1000' && (
        <div className="mx-auto max-w-[1120px] pt-3">
          <SudokuGrid prompt={input.prompt} />
        </div>
      )}
      <div className="mx-auto max-w-[632px]">
        {id === 'backwards' && <Example />}
        {id === 'timedreply' && <Results id={id} />}
        {id === 'longword' && (
          <a href={input.images[0]} target="_blank" rel="noopener noreferrer" className="mb-6 block">
            <img src={input.images[0]} className="w-full rounded-lg" alt="QWERTY keyboard. Use only the shaded left-hand keys QWERT, ASDFG and ZXCVB." />
          </a>
        )}
        <div className="border-t">
          <Fold label="Full prompt">
            <p className="max-h-[50vh] overflow-auto whitespace-pre-wrap break-words">{input.prompt}</p>
            {input.images[0] && id !== 'longword' && (
              <a className="mt-4 inline-block text-sm underline underline-offset-4" href={input.images[0]} target="_blank" rel="noopener noreferrer">
                View original prompt image ↗
              </a>
            )}
          </Fold>
          <Fold reference label={id === 'timedreply' ? 'On-time example' : 'Reference answer'}>
            {'video' in input.correct ? (
              <video controls playsInline preload="none" className="w-full" src={input.correct.video} aria-label={input.correct.label} />
            ) : (
              <TextAnswer id={id} name="Reference answer" text={input.correct.text} />
            )}
          </Fold>
          {id === 'longword' && <AcceptedWords />}
        </div>
        {id !== 'timedreply' && <Results id={id} />}
      </div>
    </main>
  );
}
