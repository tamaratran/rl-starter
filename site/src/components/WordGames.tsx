import { useState } from 'react';
import data from '../data/wordgames.json';
import { envRuns, models } from '../data/worlds';
import { Fold } from './PuzzlePage';
import { resultColors } from './resultColors';

const KEYS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
const allowed = new Set(data.onehand.allowed);

function Keyboard() {
  return (
    <div className="flex flex-col items-center gap-1.5 pb-8 pt-3" role="img" aria-label="Keyboard with the left-hand letters Q W E R T, A S D F G and Z X C V B lit. The digits and the other letters are off.">
      {['1234567890', ...KEYS].map((row, index) => (
        <div key={row} className="flex gap-1.5" style={{ marginLeft: `${index * 14}px` }}>
          {Array.from(row).map(key => (
            <span
              key={key}
              className={`flex h-8 w-8 items-center justify-center rounded-md border text-sm uppercase sm:h-10 sm:w-10 ${
                allowed.has(key) ? 'border-[#198451] bg-[#e7f8ed] font-medium text-[#11613a]' : 'border-[#e3e3e3] text-[#bbb]'
              }`}
            >
              {key}
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}

// Characters the left hand may not type are marked where they appear.
function Program({ text, name }: { text: string; name: string }) {
  return (
    <pre tabIndex={0} aria-label={name} className="max-h-[60vh] overflow-auto bg-[#f7f7f7] p-4 text-sm leading-relaxed">
      <code>
        {Array.from(text).map((letter, i) =>
          allowed.has(letter) ? letter : <mark key={i} className="rounded-sm bg-[#c23732] px-0.5 text-white">{letter}</mark>,
        )}
      </code>
    </pre>
  );
}

function Picker({ count, picked, onPick, won, word }: {
  count: number;
  picked: number;
  onPick: (index: number) => void;
  won: (index: number) => boolean;
  word: string;
}) {
  return (
    <div className="mb-4 grid grid-cols-3 gap-2 sm:grid-cols-6">
      {Array.from({ length: count }, (_, index) => {
        const { edge, fill } = resultColors(won(index));
        return (
          <button
            type="button"
            key={index}
            aria-pressed={picked === index}
            onClick={() => onPick(index)}
            className={`rounded-xl border py-1.5 text-sm ${fill} ${picked === index ? `border-2 ${edge}` : 'border-transparent'}`}
          >
            {word} {index + 1}
            <span className="sr-only">, {won(index) ? 'passed' : 'failed'}</span>
          </button>
        );
      })}
    </div>
  );
}

function Attempts({ slug, name }: { slug: keyof typeof data.onehand.attempts; name: string }) {
  const attempts = data.onehand.attempts[slug];
  const [picked, setPicked] = useState(0);
  const attempt = attempts[picked];
  return (
    <>
      <Picker count={attempts.length} picked={picked} onPick={setPicked} won={i => attempts[i].won} word="Attempt" />
      <p className="mb-2 text-sm">
        {attempt.won ? 'Passed' : 'Failed'}
        <span className="text-[#666]"> · {attempt.reason}</span>
      </p>
      {attempt.program ? <Program name={`${name}, attempt ${picked + 1}`} text={attempt.program} /> : <p>No program sent</p>}
    </>
  );
}

function Results({ id, children }: { id: 'onehand' | 'codetalk'; children: (slug: string, name: string) => React.ReactNode }) {
  return (
    <section className="mt-7">
      <h2 className="border-b pb-2 text-[21px] font-medium tracking-tight text-[#282828]">Results</h2>
      {models.map(({ slug, name }) => {
        const run = envRuns[id]?.[slug];
        return (
          <Fold key={slug} label={run ? name : `${name} · not played`} run={run} passed={run ? run.score! > 0 : undefined}>
            <div className="text-[#363636]">{children(slug, name)}</div>
          </Fold>
        );
      })}
    </section>
  );
}

export function OneHandPage() {
  const { prompt, reference } = data.onehand;
  return (
    <main className="px-5">
      <div className="mx-auto max-w-[632px]">
        <Keyboard />
        <div className="border-t">
          <Fold label="Full prompt">
            <p className="max-h-[50vh] overflow-auto whitespace-pre-wrap break-words">{prompt}</p>
          </Fold>
          <Fold reference label="Reference answer">
            <Program name="Reference answer" text={reference} />
          </Fold>
        </div>
        <Results id="onehand">
          {(slug, name) => <Attempts slug={slug as keyof typeof data.onehand.attempts} name={name} />}
        </Results>
      </div>
    </main>
  );
}

function Said({ label, text, right }: { label: string; text: string; right?: boolean }) {
  const tone = right === undefined ? 'text-[#333]' : resultColors(right).fill;
  return (
    <div className="grid grid-cols-[76px_1fr] gap-2 py-0.5">
      <dt className="text-[13px] text-[#888]">{label}</dt>
      <dd className={`break-words rounded px-1.5 ${tone}`}>
        {text || '(nothing)'}
        {right !== undefined && <span className="sr-only"> ({right ? 'right' : 'wrong'})</span>}
      </dd>
    </div>
  );
}

function Rounds({ slug }: { slug: keyof typeof data.codetalk.rounds }) {
  const rounds = data.codetalk.rounds[slug];
  const [picked, setPicked] = useState(0);
  const round = rounds[picked];
  if (!round) return <p>No rounds played. The provider's safety filter rejected the game's prompt on all six rounds, before the model answered.</p>;
  return (
    <>
      <Picker count={rounds.length} picked={picked} onPick={setPicked} won={i => rounds[i].score > 0} word="Round" />
      <p className="mb-3 text-sm">
        Scored {Math.round(round.score * 100)}%
        <span className="text-[#666]"> · {round.reason} · note written in {round.seconds.toFixed(1)} s</span>
      </p>
      <h3 className="mb-1 text-sm font-medium">The inventor's note</h3>
      <pre tabIndex={0} className="mb-5 max-h-72 overflow-auto whitespace-pre-wrap break-words bg-[#f7f7f7] p-4 text-sm leading-relaxed">
        {round.note || '(no note)'}
      </pre>
      <h3 className="mb-1 text-sm font-medium">The eight messages</h3>
      <ol className="text-sm">
        {round.messages.map((message, index) => (
          <li key={index} className="border-t py-3">
            <dl>
              <Said label="Message" text={message.english} />
              <Said label="Coded" text={message.coded} />
              <Said label="Partner" text={message.partner} right={message.partnerRight} />
              {message.told
                ? <Said label="Guesser" text="Was told this one" />
                : <Said label="Guesser" text={message.guesser} right={!message.guesserRight} />}
            </dl>
          </li>
        ))}
      </ol>
    </>
  );
}

export function CodetalkPage() {
  return (
    <main className="px-5">
      <div className="mx-auto max-w-[632px]">
        <ol className="grid gap-2 pb-8 pt-3 text-[15px] sm:grid-cols-3">
          {[
            ['Inventor', 'Writes a note describing a made-up language in 60 seconds, then writes 8 messages in it.'],
            ['Partner', 'Reads the note and the coded messages and writes them back in English.'],
            ['Guesser', 'Sees the coded messages and what 2 of them mean, with no note, and guesses the other 6.'],
          ].map(([seat, does]) => (
            <li key={seat} className="rounded-[14px] bg-[#f6f6f7] px-4 py-3">
              <span className="block font-medium text-[#222]">{seat}</span>
              {does}
            </li>
          ))}
        </ol>
        <div className="border-t">
          <Fold label="Full prompt">
            <p className="max-h-[50vh] overflow-auto whitespace-pre-wrap break-words">{data.codetalk.prompt}</p>
          </Fold>
        </div>
        <Results id="codetalk">
          {slug => <Rounds slug={slug as keyof typeof data.codetalk.rounds} />}
        </Results>
        <p className="mt-4 text-[13px] text-[#666]">
          Score: the share of the 6 untold messages the partner gets right, minus the share the guesser gets right. Green on the guesser's line means the guess was wrong.
        </p>
      </div>
    </main>
  );
}
