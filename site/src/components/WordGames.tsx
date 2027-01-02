import { useState } from 'react';
import data from '../data/wordgames.json';
import { envRuns, models } from '../data/worlds';
import { VerdictMark } from './VerdictBox';
import { resultColors } from './resultColors';

const panel = 'flex min-w-0 flex-col border-[3px]';
const panelTitle = 'flex items-center justify-between gap-2 px-2.5 py-1.5 font-mono text-[14px] font-semibold text-white';
const footer = 'mt-auto border-t border-black/10 px-2.5 py-1.5 font-mono text-[12.5px] leading-[1.6]';
const specTitle = 'mb-2 text-[12px] font-semibold uppercase tracking-[0.08em] text-[#888]';
const reference = resultColors(true);

const KEYS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
const allowed = new Set(data.onehand.allowed);

function Keyboard() {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-1.5 bg-white px-2 py-6" role="img" aria-label="Keyboard with the left-hand letters Q W E R T, A S D F G and Z X C V B lit. The digits and the other letters are off.">
      {['1234567890', ...KEYS].map((row, index) => (
        <div key={row} className="flex gap-1.5" style={{ marginLeft: `${index * 10}px` }}>
          {Array.from(row).map(key => (
            <span
              key={key}
              className={`flex h-6 w-6 items-center justify-center rounded-md border text-xs uppercase min-[400px]:h-7 min-[400px]:w-7 sm:h-9 sm:w-9 sm:text-sm ${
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
    <pre tabIndex={0} aria-label={name} className="max-h-[260px] overflow-auto px-2.5 py-2 font-mono text-[11px] leading-[1.4]">
      {Array.from(text).map((letter, i) =>
        allowed.has(letter) ? letter : <mark key={i} className="rounded-sm bg-[#c23732] px-0.5 text-white">{letter}</mark>,
      )}
    </pre>
  );
}

function Picker({ count, picked, onPick, tally, word }: {
  count: number;
  picked: number;
  onPick: (index: number) => void;
  tally: (index: number) => string;
  word: string;
}) {
  return (
    <div className="mb-5 flex flex-wrap justify-center gap-2">
      {Array.from({ length: count }, (_, index) => (
        <button
          type="button"
          key={index}
          aria-pressed={picked === index}
          onClick={() => onPick(index)}
          className={`rounded-full border px-3 py-2 text-[13px] sm:py-1 ${
            picked === index ? 'border-[#363636] bg-[#363636] text-white' : 'border-[#e5e5e5] bg-white text-[#363636] hover:border-[#bbb]'
          }`}
        >
          {word} {index + 1}
          <span className={picked === index ? 'ml-1.5 text-[#bbb]' : 'ml-1.5 text-[#888]'}>{tally(index)}</span>
        </button>
      ))}
    </div>
  );
}

function Score({ id, slug }: { id: string; slug: string }) {
  const run = envRuns[id]?.[slug];
  if (run?.score == null) return null;
  return (
    <p className={footer}>
      score {Math.round(run.score * 100)}%
      {run.wins != null && run.attempts != null && <span className="text-[#555]"> {run.wins} of {run.attempts}</span>}
    </p>
  );
}

function Prompt({ text }: { text: string }) {
  return (
    <div className="mx-auto max-w-[1160px] px-5 pt-2">
      <div className="max-w-[1100px]">
        <h2 className={specTitle}>Prompt</h2>
        <div className="max-h-[200px] overflow-auto rounded-[14px] bg-[#f6f6f7] px-4 py-3 leading-[1.55] text-[#333]">
          <p className="whitespace-pre-wrap break-words text-[14px]">{text}</p>
        </div>
      </div>
    </div>
  );
}

export function OneHandPage() {
  const { prompt, attempts } = data.onehand;
  const [picked, setPicked] = useState(0);
  const dark = resultColors();
  return (
    <main>
      <div className="bg-[#fafafa] px-5 py-5">
        <div className="mx-auto max-w-[1160px]">
          <Picker
            count={attempts[models[0].slug as keyof typeof attempts].length}
            picked={picked}
            onPick={setPicked}
            word="Attempt"
            tally={i => `${models.filter(({ slug }) => attempts[slug as keyof typeof attempts]?.[i]?.won).length}/${models.length}`}
          />
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-12">
            <div className={`${panel} ${dark.edge} sm:col-span-2 lg:col-span-6`}>
              <h2 className={`${panelTitle} ${dark.bar}`}>Input</h2>
              <Keyboard />
            </div>
            <div className={`${panel} ${reference.edge} ${reference.fill} sm:col-span-2 lg:col-span-6`}>
              <h2 className={`${panelTitle} ${reference.bar}`}>
                Answer <VerdictMark passed label="Reference answer" />
              </h2>
              <Program name="Answer" text={data.onehand.reference} />
              <p className={footer}>score 100%</p>
            </div>
            {models.map(({ slug, name }) => {
              const attempt = attempts[slug as keyof typeof attempts]?.[picked];
              const { edge, bar, fill } = resultColors(attempt?.won);
              return (
                <div key={slug} className={`${panel} ${edge} ${fill} lg:col-span-3`}>
                  <h2 className={`${panelTitle} ${bar}`}>
                    {name}
                    {attempt && <VerdictMark passed={attempt.won} />}
                  </h2>
                  {attempt?.program
                    ? <Program name={`${name}, attempt ${picked + 1}`} text={attempt.program} />
                    : <p className="px-2.5 py-2 font-mono text-[13px] text-[#888]">{attempt ? 'no program sent' : 'not run yet'}</p>}
                  {attempt && <p className="px-2.5 pb-2 text-[12px] opacity-80">{attempt.reason}</p>}
                  <Score id="onehand" slug={slug} />
                </div>
              );
            })}
          </div>
        </div>
      </div>
      <Prompt text={prompt} />
    </main>
  );
}

function Said({ label, text, right }: { label: string; text: string; right?: boolean }) {
  const tone = right === undefined ? '' : `rounded px-1 text-white ${resultColors(right).bar}`;
  return (
    <div className="grid grid-cols-[58px_1fr] gap-2 py-0.5">
      <dt className="font-sans text-[12px] text-[#888]">{label}</dt>
      <dd className="min-w-0 break-words">
        <span className={tone}>{text || '(nothing)'}</span>
        {right !== undefined && <span className="sr-only"> ({right ? 'right' : 'wrong'})</span>}
      </dd>
    </div>
  );
}

const seats = [
  ['Inventor', 'Has 60 seconds to write a note explaining a made-up code, then writes 8 messages in that code.'],
  ['Partner', 'Gets the note and the 8 coded messages, and turns them back into English.'],
  ['Guesser', 'Gets the coded messages and the meaning of 2 of them, but no note, and tries to work out the other 6.'],
];

export function CodetalkPage() {
  const { rounds } = data.codetalk;
  const [picked, setPicked] = useState(0);
  const played = Object.values(rounds).find(each => each.length) ?? [];
  const dark = resultColors();
  return (
    <main>
      <div className="bg-[#fafafa] px-5 py-5">
        <div className="mx-auto max-w-[1160px]">
          <Picker count={played.length} picked={picked} onPick={setPicked} word="Round" tally={() => ''} />
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-4">
            <div className={`${panel} ${dark.edge} bg-white sm:col-span-2 lg:col-span-4`}>
              <h2 className={`${panelTitle} ${dark.bar}`}>Input</h2>
              <ol className="grid gap-2 border-b border-black/10 px-2.5 py-2.5 text-[13px] leading-[1.45] sm:grid-cols-3">
                {seats.map(([seat, does]) => (
                  <li key={seat}>
                    <span className="block font-mono font-semibold text-[#222]">{seat}</span>
                    {does}
                  </li>
                ))}
              </ol>
              <ol className="grid list-inside list-decimal gap-x-6 px-2.5 py-2 font-mono text-[12px] leading-[1.6] md:grid-cols-2">
                {played[picked]?.messages.map((message, index) => (
                  <li key={index} className="break-words">
                    {message.english}
                    {message.told && <span className="ml-1.5 font-sans text-[#888]">(guesser is told this one)</span>}
                  </li>
                ))}
              </ol>
            </div>
            {models.map(({ slug, name }) => {
              const round = rounds[slug as keyof typeof rounds]?.[picked];
              const won = round ? round.score > 0 : undefined;
              const { edge, bar, fill } = resultColors(won);
              return (
                <div key={slug} className={`${panel} ${edge} ${fill}`}>
                  <h2 className={`${panelTitle} ${bar}`}>
                    {name}
                    {won !== undefined && <VerdictMark passed={won} />}
                  </h2>
                  {round ? (
                    <>
                      <p className="px-2.5 pt-2 text-[12px]">
                        Round score {Math.round(round.score * 100)}% · {round.reason} · note written in {round.seconds.toFixed(1)} s
                      </p>
                      <h3 className="px-2.5 pt-2 font-mono text-[12px] font-semibold">The inventor’s note</h3>
                      <pre tabIndex={0} aria-label={`${name}’s note`} className="mx-2.5 mt-1 max-h-[150px] overflow-auto whitespace-pre-wrap break-words bg-white/70 p-2 font-mono text-[11px] leading-[1.4] text-[#333]">
                        {round.note || '(no note)'}
                      </pre>
                      <h3 className="px-2.5 pt-3 font-mono text-[12px] font-semibold">The eight messages</h3>
                      <ol tabIndex={0} aria-label={`${name}’s eight messages`} className="max-h-[340px] overflow-auto px-2.5 pb-2 font-mono text-[11px] leading-[1.4] text-[#333]">
                        {round.messages.map((message, index) => (
                          <li key={index} className="border-t border-black/10 py-1.5 first:border-t-0">
                            <dl>
                              <Said label={`Coded ${index + 1}`} text={message.coded} />
                              <Said label="Partner" text={message.partner} right={message.partnerRight} />
                              {message.told
                                ? <Said label="Guesser" text="was told this one" />
                                : <Said label="Guesser" text={message.guesser} right={!message.guesserRight} />}
                            </dl>
                          </li>
                        ))}
                      </ol>
                    </>
                  ) : (
                    <p className="px-2.5 py-2 text-[13px] text-[#666]">
                      No rounds played. The provider’s safety filter rejected the game’s prompt on all six rounds, before the model answered.
                    </p>
                  )}
                  <Score id="codetalk" slug={slug} />
                </div>
              );
            })}
          </div>
          <p className="mt-3 text-[13px] text-[#666]">
            A round scores well when the partner can read the messages and the guesser cannot: the score is the share of the 6 messages the partner gets right, minus the share the guesser gets right. On the guesser’s line, green means the guess was wrong.
          </p>
        </div>
      </div>
      <Prompt text={data.codetalk.prompt} />
    </main>
  );
}
