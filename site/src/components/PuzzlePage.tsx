import type { ReactNode } from 'react';
import inputs from '../data/envInputs.json';
import specs from '../data/envSpecs.json';
import { envRuns, models, type ModelEnvRun } from '../data/worlds';
import { Example, Program } from './Backwards';
import SudokuGrid from './SudokuGrid';
import ReplyTimes from './ReplyTimes';

type Puzzle = 'backwards' | 'sudoku1000' | 'longword' | 'timedreply';

function Fold({ label, run, children }: { label: string; run?: ModelEnvRun; children: ReactNode }) {
  return (
    <details className="group border-b">
      <summary className="flex cursor-pointer list-none items-center gap-2.5 py-3.5 text-[15px] hover:text-black [&::-webkit-details-marker]:hidden">
        <span className="mr-auto">{label}</span>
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

export default function PuzzlePage({ id }: { id: Puzzle }) {
  const input = inputs[id];
  const runs = envRuns[id];
  return (
    <main className="px-5">
      {id === 'sudoku1000' && (
        <div className="mx-auto max-w-[1120px] pt-3">
          <SudokuGrid prompt={input.prompt} />
        </div>
      )}
      <div className="mx-auto max-w-[632px]">
        {id === 'backwards' && <Example />}
        {id === 'timedreply' && <ReplyTimes />}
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
          <Fold label={id === 'timedreply' ? 'On-time example' : 'Reference answer'}>
            {'video' in input.correct ? (
              <video controls playsInline preload="none" className="w-full" src={input.correct.video} aria-label={input.correct.label} />
            ) : (
              <TextAnswer id={id} name="Reference answer" text={input.correct.text} />
            )}
          </Fold>
          {id === 'longword' && <AcceptedWords />}
        </div>
        <section>
          <div className="mt-7 flex flex-wrap items-baseline justify-between gap-2 border-b pb-2">
            <h2 className="text-[21px] font-medium tracking-tight text-[#282828]">Results</h2>
            {id === 'sudoku1000' && <span className="text-xs text-[#666]">Rounds solved · Cell accuracy</span>}
          </div>
          {models.map(({ slug, name }) => {
            const answer = input.answers[slug];
            const run = runs[slug];
            return (
              <Fold key={slug} label={name} run={run}>
                {run?.seconds && (
                  <ol className="mb-4 grid grid-cols-3 gap-y-2 tabular-nums sm:grid-cols-6">
                    {run.seconds.map((seconds, index) => (
                      <li key={index}>
                        <span className="block text-xs text-[#666]">Reply {index + 1}</span>
                        {seconds.toFixed(2)} s
                      </li>
                    ))}
                  </ol>
                )}
                {answer ? (
                  <>
                    <p className="mb-2 text-sm">
                      {exampleNames[id]} · <span className={answer.won ? 'text-teal-700' : 'text-red-700'}>{answer.won ? 'Passed' : 'Failed'}</span>
                      {answer.reason && <span className="text-[#666]"> · {answer.reason}</span>}
                    </p>
                    <TextAnswer id={id} name={name} text={answer.text} />
                  </>
                ) : <p>No saved answer</p>}
                {id === 'timedreply' && run?.video && (
                  <video controls playsInline preload="none" className="mt-4 w-full" src={run.video} aria-label={`${name} reply times`} />
                )}
              </Fold>
            );
          })}
        </section>
      </div>
    </main>
  );
}
