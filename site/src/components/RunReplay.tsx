import { useEffect, useRef, useState } from "react";

interface IndexEntry {
  model: string;
  seed: number;
  score: number;
  reason: string;
  run: string;
}

interface Step {
  tail: string;
  reply: Record<string, unknown> | null;
  action?: [string, number, number];
  outcome: string;
}

interface Run {
  model: string;
  seed: number;
  score: number;
  reason: string;
  ticket: string;
  goal: string;
  schema?: Record<string, unknown>;
  steps: Step[];
  video: string;
  fps: number;
  size?: [number, number];
}

const pill = "rounded-full border px-3 py-2 text-[13px] tabular-nums sm:py-1";
const on = "border-[#363636] bg-[#363636] text-white";
const off = "border-[#e5e5e5] text-[#363636] hover:border-[#bbb]";

/** Step through a saved run: the picture and prompt the model got, its reply, and what happened. */
const RunReplay = ({ env }: { env: string }) => {
  const base = `/rl/replays/${env}`;
  const [index, setIndex] = useState<IndexEntry[]>([]);
  const [picked, setPicked] = useState<IndexEntry>();
  const [run, setRun] = useState<Run>();
  const [failed, setFailed] = useState(false);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const video = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    setIndex([]);
    setPicked(undefined);
    fetch(`${base}/index.json`)
      .then((r) => (r.ok ? r.json() : []))
      .then((rows: IndexEntry[]) => {
        setIndex(rows);
        setPicked(rows[0]);
      })
      .catch(() => {});
  }, [base]);

  useEffect(() => {
    setRun(undefined);
    setFailed(false);
    setStep(0);
    setPlaying(false);
    if (!picked) return;
    const controller = new AbortController();
    fetch(`${base}/${picked.run}`, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw new Error("Failed to fetch replay");
        return r.json();
      })
      .then(setRun)
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, [base, picked]);

  // Frame k of the film is the picture sent with request k.
  useEffect(() => {
    if (video.current && run)
      video.current.currentTime = (step + 0.5) / run.fps;
  }, [step, run]);

  useEffect(() => {
    if (!playing || !run) return;
    const timer = setInterval(() => {
      setStep((s) => {
        if (s + 1 >= run.steps.length) setPlaying(false);
        return Math.min(s + 1, run.steps.length - 1);
      });
    }, 900);
    return () => clearInterval(timer);
  }, [playing, run]);

  if (!index.length)
    return (
      <p className="mt-10 text-[15px] text-[#666]">
        No step-by-step replay is saved for this environment yet.
      </p>
    );
  const modelNames = [...new Set(index.map((r) => r.model))];
  const current = run?.steps[step];
  const action = current?.action;
  const click = action?.[0] === "use"
    ? [action[1], action[2]]
    : !action && current?.reply?.move === "use"
      ? [Number(current.reply.x), Number(current.reply.y)]
      : undefined;

  return (
    <section className="mt-14" data-testid="run-replay">
      <h2 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[24px] font-medium text-[#111]">
        Step through a run
      </h2>
      <p className="mt-1 text-[15px] text-[#666]">
        Every request the model got (the picture and the full prompt), its
        reply, and what the move did.
      </p>

      <div className="mt-4 flex flex-wrap gap-2">
        {modelNames.map((name) => (
          <button
            key={name}
            onClick={() => setPicked(index.find((r) => r.model === name))}
            className={`${pill} ${picked?.model === name ? on : off}`}
          >
            {name}
          </button>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        {index
          .filter((r) => r.model === picked?.model)
          .map((r) => (
            <button
              key={r.run}
              onClick={() => setPicked(r)}
              className={`${pill} ${picked === r ? on : off}`}
            >
              Run {r.seed} · {r.score ? "won" : "lost"}
            </button>
          ))}
      </div>

      {failed && (
        <p className="mt-6 text-[15px] text-[#b91c1c]">
          This run could not be loaded. Try another run or reload the page.
        </p>
      )}
      {run && current && (
        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-[3fr_2fr]">
          <div>
            <div className="relative">
              <video
                ref={video}
                src={`${base}/${run.video}`}
                muted
                playsInline
                preload="auto"
                aria-label="The picture sent with this request"
                className="block w-full rounded-[14px] border border-[#ececec] bg-[#f4f4f5]"
              />
              {click && (
                <span
                  aria-label="Where the model pointed"
                  className="pointer-events-none absolute h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-full border-[3px] border-[#ff3b6b]"
                  style={{
                    left: `${(click[0] / (run.size?.[0] ?? 960)) * 100}%`,
                    top: `${(click[1] / (run.size?.[1] ?? 640)) * 100}%`,
                  }}
                />
              )}
            </div>
            <div className="mt-3 flex items-center gap-3">
              <button
                onClick={() => setStep(Math.max(step - 1, 0))}
                className={`${pill} ${off}`}
                aria-label="Previous request"
              >
                ←
              </button>
              <button
                onClick={() => setPlaying(!playing)}
                className={`${pill} ${off}`}
              >
                {playing ? "Pause" : "Play"}
              </button>
              <button
                onClick={() =>
                  setStep(Math.min(step + 1, run.steps.length - 1))
                }
                className={`${pill} ${off}`}
                aria-label="Next request"
              >
                →
              </button>
              <input
                type="range"
                min={0}
                max={run.steps.length - 1}
                value={step}
                onChange={(e) => setStep(Number(e.target.value))}
                className="flex-1"
                aria-label="Request"
              />
              <span className="text-[13px] tabular-nums text-[#666]">
                Request {step + 1} of {run.steps.length}
              </span>
            </div>
            <p className="mt-3 text-[14px] text-[#444]">
              <span className="font-semibold">Result of the run:</span>{" "}
              {run.score ? "won" : "lost"} ({run.reason})
            </p>
          </div>

          <div className="flex flex-col gap-3 text-[13px] leading-[1.5]">
            <div>
              <div className="mb-1 font-semibold text-[#111]">Reply</div>
              <pre className="overflow-x-auto whitespace-pre-wrap rounded-[12px] bg-[#f6f6f7] p-3 font-mono text-[12px]">
                {current.reply
                  ? JSON.stringify(current.reply, null, 1)
                  : "Not saved for this run"}
              </pre>
            </div>
            <div>
              <div className="mb-1 font-semibold text-[#111]">
                What happened
              </div>
              <p className="rounded-[12px] bg-[#f6f6f7] p-3">
                {action && (
                  <strong>
                    {action[0]}{click && ` (${click[0]}, ${click[1]})`} ·{" "}
                  </strong>
                )}
                {current.outcome}
              </p>
            </div>
            <div>
              <div className="mb-1 font-semibold text-[#111]">
                Prompt sent with the picture
              </div>
              <pre className="max-h-[320px] overflow-y-auto whitespace-pre-wrap rounded-[12px] bg-[#f6f6f7] p-3 font-mono text-[12px]">
                {run.goal + current.tail}
              </pre>
            </div>
            {run.schema && (
              <details>
                <summary className="cursor-pointer font-semibold text-[#111]">
                  Required reply format
                </summary>
                <pre className="mt-1 overflow-x-auto rounded-[12px] bg-[#f6f6f7] p-3 font-mono text-[12px]">
                  {JSON.stringify(run.schema, null, 2)}
                </pre>
              </details>
            )}
          </div>
        </div>
      )}
    </section>
  );
};

export default RunReplay;
