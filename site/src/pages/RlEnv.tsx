import { useEffect, useRef, useState, lazy, Suspense } from 'react';
import { Link, Navigate, useLocation, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, variants, worldForRoute, worldPath, worlds } from '../data/worlds';
import envInputsData from '../data/envInputs.json';
import envSpecsData from '../data/envSpecs.json';
import envCallsData from '../data/envCalls.json';
import envAroundData from '../data/envAround.json';
import Around, { type AroundData } from '../components/Around';
import GeoguesserGallery from '../components/GeoguesserGallery';
import PuzzlePage from '../components/PuzzlePage';
import { resultColors } from '../components/resultColors';
import VerdictBox, { VerdictMark } from '../components/VerdictBox';

const Walk = lazy(() => import('../components/Walk'));

const envAround = envAroundData as Record<string, AroundData>;

// Worlds rebuilt for the page as one 3D scene, from the solids the environment's renderer draws.
const WALKS: Record<string, { src: string; title: string; note: string }> = {
  grocery3d: {
    src: '/rl/scenes/grocery3d.json',
    title: '14 items · Paying by card',
    note: 'The walkthrough shows a simplified version of the first shop.',
  },
  hotelquake: {
    src: '/rl/scenes/hotelquake.json',
    title: 'Walk around the room',
    note: "The lamp and pictures swing when the room shakes.",
  },
  cameraman: {
    src: '/rl/scenes/cameraman.json',
    title: 'Walk around the office',
    note: "The six dancers wear outfits from the reference video. Footwork and depth are approximate.",
  },
  mirror: {
    src: '/rl/scenes/mirror.json',
    title: 'Turn the cube',
    note: "Drag to inspect the scrambled cube.",
  },
  spacewalk3d: {
    src: '/rl/scenes/spacewalk3d.json',
    title: 'Fly round the station',
    note: "The faulty panel is amber and the airlock is green.",
  },
  labyrinth: {
    src: '/rl/scenes/labyrinth.json',
    title: 'Go round the board',
    note: "The marble follows the 13 tilts in the Answer clip.",
  },
  dockyard3d: {
    src: '/rl/scenes/dockyard3d.json',
    title: 'Go round the truck',
    note: "The truck backs into the bay and pulls forward.",
  },
  concert3d: {
    src: '/rl/scenes/concert3d.json',
    title: 'Walk through the hall',
    note: "Each bump costs 1.5 seconds. Fans move aside when there’s room.",
  },
  cottagebowl3d: {
    src: '/rl/scenes/cottagebowl3d.json',
    title: 'Walk around the kitchen',
    note: "The cook can stand in nine positions and turn in quarter turns.",
  },
};

const pill = (on: boolean) =>
  `rounded-full px-3 py-1 text-[12px] font-medium ${on ? 'bg-[#111] text-white' : 'bg-[#f0f0f0] text-[#444] hover:bg-[#e4e4e4]'}`;

const World = ({ id, name }: { id: string; name: string }) => {
  const walk = WALKS[id];
  const [drawn, setDrawn] = useState(true);
  if (!walk || (!drawn && id === 'grocery3d')) return <Around data={envAround[id]} name={name} />;
  if (!drawn) {
    return (
      <div className="mb-10 aspect-video overflow-hidden rounded-[14px] bg-[#111]">
        <Stage input={envInputs[id]} name={name} aspect={16 / 9} />
      </div>
    );
  }
  return (
    <div className="mb-10">
      <h2 className="mb-2.5 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">{walk.title}</h2>
      <Suspense fallback={<div className="w-full rounded-[14px] bg-[#111]" style={{ aspectRatio: 16 / 9 }} />}>
        <Walk src={walk.src} name={name} note={walk.note} motion={id !== 'grocery3d'} onFail={() => setDrawn(false)} />
      </Suspense>
    </div>
  );
};

interface EnvInput {
  note?: string;
  // Real footage behind the task, shown at the top: its own clip, else the round's input clip.
  real?: { video?: string; aspect?: number; sound?: boolean; caption?: string; by?: string; href?: string; text: string };
  prompt: string;
  images: string[];
  total: number;
  video?: string;
  aspect?: number;
  outputs?: Record<string, string>;
  // For tasks answered in words: what each model answered on the clip shown.
  answers?: Record<string, { text: string; won: boolean; reason: string }>;
  // Several clips of the same task, each with its own input and answers; the page shows one at a time.
  rounds?: (Pick<EnvInput, 'prompt' | 'total' | 'video' | 'aspect' | 'answers' | 'correct'> & { name: string })[];
  // The answer the grader accepts for the round shown (`scripts/correct.py`), or where the
  // result is a run, a clip of one that wins (`scripts/winning.py`). The panel is titled "Answer";
  // `score` is what the grader gives it when that is not full marks.
  correct?: { label: string; text?: string; video?: string; score?: number };
}

const envInputs = envInputsData as Record<string, EnvInput>;

// The text maze the model is sent, drawn one square per character.
const MazeView = ({ prompt, name }: { prompt: string; name: string }) => {
  const canvas = useRef<HTMLCanvasElement>(null);
  const rows = prompt.split('\n').filter((line) => /^[#SG ]+$/.test(line) && line.includes('#'));
  const columns = Math.max(...rows.map((line) => line.length));
  const size = 4;

  useEffect(() => {
    const pen = canvas.current?.getContext('2d');
    if (!pen) return;
    pen.fillStyle = '#f4f1ea';
    pen.fillRect(0, 0, columns * size, rows.length * size);
    pen.fillStyle = '#23262d';
    const marks: [string, number, number][] = [];
    rows.forEach((line, y) => {
      [...line].forEach((letter, x) => {
        if (letter === '#') pen.fillRect(x * size, y * size, size, size);
        else if (letter !== ' ') marks.push([letter, x, y]);
      });
    });
    // A see-through ring finds the square without hiding the passages round it.
    marks.forEach(([letter, x, y]) => {
      const colour = letter === 'S' ? '#16a34a' : '#ff5a36';
      pen.fillStyle = colour;
      pen.fillRect(x * size, y * size, size, size);
      pen.globalAlpha = 0.3;
      pen.beginPath();
      pen.arc((x + 0.5) * size, (y + 0.5) * size, size * 4.5, 0, Math.PI * 2);
      pen.fill();
      pen.globalAlpha = 1;
      pen.strokeStyle = colour;
      pen.lineWidth = 2;
      pen.stroke();
    });
  }, [prompt]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="mx-auto mb-10 max-w-[980px]">
      <h2 className="mb-2.5 text-[21px] font-medium tracking-[-0.02em] text-[#282828]">
        {(rows.length - 1) / 2} by {(columns - 1) / 2} cells
      </h2>
      <div className="overflow-hidden rounded-[14px] bg-[#111] p-3 sm:p-5">
        <canvas
          ref={canvas}
          width={columns * size}
          height={rows.length * size}
          role="img"
          aria-label={`${name}: walk from S to G`}
          className="block h-auto w-full rounded-[6px]"
        />
      </div>
      <p className="mt-2 text-[12px] leading-[1.4] text-[#777]">
        The model receives this maze as {rows.length} lines of {columns} characters and walks from S (green) to G (orange).
      </p>
    </div>
  );
};

interface EnvSpec {
  category: 'interactive' | 'predictive' | 'digital';
  agent?: boolean;
  objective: string;
}

const envSpecs = envSpecsData as Record<string, EnvSpec>;

const specTitle = 'mb-2 text-[12px] font-semibold uppercase tracking-[0.08em] text-[#888]';

interface SavedCall {
  prompt: string;
  pictures: string[];
  answer: unknown;
}

interface SavedRun {
  variant?: string;
  seed?: number;
  score: number;
  reason?: string;
  rebuilt?: boolean;
  calls: SavedCall[];
}

const envCalls = envCallsData as Record<string, string[]>;

// Prompts that draw a grid in characters need fixed-width columns.
const DRAWN = /^#{8,}$/m;
const callPill = (on: boolean) =>
  `rounded-full px-3.5 py-1 text-[14px] ${
    on ? 'bg-[#363636] text-white' : 'border border-[#e5e5e5] text-[#363636] hover:border-[#bbb]'
  }`;

// One saved attempt per model, call by call: what was sent and what came back.
const SavedCalls = ({ envId }: { envId: string }) => {
  const available = models.filter((m) => envCalls[envId]?.includes(m.slug));
  const [slug, setSlug] = useState(available[0]?.slug);
  const [run, setRun] = useState<SavedRun>();
  const [step, setStep] = useState(0);

  useEffect(() => {
    setRun(undefined);
    setStep(0);
    if (!slug) return;
    let current = true;
    fetch(`/rl/calls/${envId}/${slug}.json`)
      .then((r) => r.json())
      .then((saved: SavedRun) => current && setRun(saved))
      .catch(() => {});
    return () => {
      current = false;
    };
  }, [envId, slug]);

  if (!slug) return null;
  const call = run?.calls[Math.min(step, run.calls.length - 1)];
  // The saved grade applies to the whole attempt, not to individual steps.
  const singleAnswer = run?.calls.length === 1;
  const replyColors = singleAnswer ? resultColors(run.score === 1).fill : 'bg-[#f4f4f5] text-[#222]';

  return (
    <section className="mt-12">
      <h2 className="font-['Google_Sans','Noto_Sans',sans-serif] text-[24px] font-medium text-[#111]">
        {envId === 'alarm' ? 'Earlier screen-only attempt, call by call' : 'One attempt, call by call'}
      </h2>
      {envId === 'alarm' && (
        <p className="mt-1 text-[15px] text-[#666]">
          These runs used the hub screen. The scores above come from separate VM runs.
        </p>
      )}
      {run?.rebuilt && (
        <p className="mt-1 max-w-[820px] text-[15px] text-[#666]">
          This run saved the model's notes and actions, not the requests. The pictures and text here are drawn again by
          replaying those actions, and the replay ends on the saved score.
        </p>
      )}

      <div className="mt-5 flex flex-wrap items-center gap-2">
        {available.map((m) => (
          <button key={m.slug} onClick={() => setSlug(m.slug)} className={callPill(m.slug === slug)}>
            {m.name}
          </button>
        ))}
        {run && (
          <VerdictBox
            passed={run.score === 1}
            label={run.score === 1 ? 'Full credit' : 'Below full credit'}
            className="ml-auto gap-2 px-3 py-2 text-[14px] tabular-nums"
          >
            <span>
              {run.variant ? `${run.variant}, ` : ''}score {Math.round(run.score * 100)}%
              {run.reason ? `: ${run.reason}` : ''}
            </span>
          </VerdictBox>
        )}
      </div>

      {run && call && (
        <div className="mt-4 overflow-hidden rounded-[20px] border border-[#eaeaea] bg-white">
          <div className="flex items-center gap-2 overflow-x-auto border-b border-[#f1f1f1] px-4 py-3" role="tablist" aria-label="Calls">
            {run.calls.map((each, i) => (
              <button
                key={i}
                role="tab"
                aria-selected={i === step}
                aria-label={`Call ${i + 1} of ${run.calls.length}`}
                onClick={() => setStep(i)}
                className={`relative h-[46px] w-[64px] shrink-0 overflow-hidden rounded-[8px] border-2 bg-[#f1f1f3] text-[13px] tabular-nums text-[#555] ${
                  i === step ? 'border-[#ff5a36]' : 'border-transparent opacity-60 hover:opacity-100'
                }`}
              >
                {each.pictures[0] ? (
                  <img src={`/rl/calls/pictures/${each.pictures[0]}`} alt="" loading="lazy" className="h-full w-full object-cover" />
                ) : (
                  i + 1
                )}
              </button>
            ))}
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2">
            <div className="space-y-3 bg-[#f7f7f7] p-4">
              <h3 className={specTitle}>
                {call.pictures.length === 0
                  ? 'No picture sent'
                  : call.pictures.length === 1
                    ? 'Picture sent'
                    : `${call.pictures.length} pictures sent`}
              </h3>
              <div
                className={
                  call.pictures.length > 4 ? 'grid max-h-[640px] grid-cols-3 gap-2 overflow-y-auto' : 'space-y-3'
                }
              >
                {call.pictures.map((picture, i) => (
                  <img
                    key={`${picture}-${i}`}
                    src={`/rl/calls/pictures/${picture}`}
                    alt={`Picture ${i + 1} sent to the model`}
                    loading="lazy"
                    className="mx-auto block max-h-[560px] max-w-full rounded-[10px] border border-[#e5e5e5]"
                  />
                ))}
              </div>
            </div>
            <div className="min-w-0 space-y-5 p-4">
              <div>
                <h3 className={specTitle}>Text sent</h3>
                <p
                  className={`max-h-[180px] overflow-auto leading-[1.55] text-[#333] ${
                    DRAWN.test(call.prompt)
                      ? 'whitespace-pre font-mono text-[12px]'
                      : 'whitespace-pre-wrap break-words text-[14px]'
                  }`}
                >
                  {call.prompt}
                </p>
              </div>
              <div>
                <h3 className={specTitle}>Model answered</h3>
                <pre className={`max-h-[300px] overflow-auto whitespace-pre-wrap break-words rounded-[10px] p-3 text-[12.5px] leading-[1.5] ${replyColors}`}>
                  {JSON.stringify(call.answer, null, 1)}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};

// Fill the panel when the shapes are close; otherwise show the whole picture.
const fitClass = (own: number | null, panel: number) =>
  `absolute inset-0 h-full w-full ${
    own !== null && Math.abs(own / panel - 1) < 0.095 ? 'object-cover' : 'object-contain'
  }`;

const RealFootage = ({ input, name, round, onRound }: {
  input: EnvInput;
  name: string;
  round: number;
  onRound: (index: number) => void;
}) => {
  const { real, rounds } = input;
  const footage = real?.video ?? input.video;
  if (!real || !footage) return null;
  const shape = real.aspect ?? input.aspect ?? 16 / 9;
  return (
    <div className="mb-10 flex flex-col items-center">
      <div
        className="relative w-full overflow-hidden rounded-[14px] bg-[#111]"
        style={{ aspectRatio: shape, maxWidth: shape < 1 ? 300 : shape < 1.2 ? 460 : undefined }}
      >
        <ModelVideo key={footage} src={footage} label={`Real footage in ${name}`} sound={real.sound} className="absolute inset-0 h-full w-full object-contain" />
      </div>
      {real.caption && <p className="mt-2 max-w-[640px] text-center text-[14px] text-[#666]">{real.caption}</p>}
      {real.by && real.href && (
        <a href={real.href} target="_blank" rel="noopener noreferrer" className="mt-2 text-[12px] font-medium text-[#c2410c] hover:underline">
          Footage: {real.by}
        </a>
      )}
      {rounds && (
        <div className="mt-3 flex flex-wrap gap-2">
          {rounds.map((each, number) => (
            <button key={each.name} type="button" aria-pressed={number === round} onClick={() => onRound(number)} className={pill(number === round)}>
              {each.name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

const ModelVideo = ({
  src,
  label,
  className,
  aspect,
  controls = true,
  sound = false,
}: {
  src: string;
  label: string;
  className?: string;
  aspect?: number;
  controls?: boolean;
  sound?: boolean;
}) => {
  const ref = useRef<HTMLVideoElement>(null);
  const [own, setOwn] = useState<number | null>(null);
  const [muted, setMuted] = useState(true);

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            video.play().catch(() => {});
          } else {
            video.pause();
          }
        }
      },
      { rootMargin: '120px' },
    );
    observer.observe(video);
    return () => observer.disconnect();
  }, [src]);

  const video = (
    <video
      ref={ref}
      src={src}
      aria-label={label}
      controls={controls}
      loop
      muted={muted}
      playsInline
      preload="metadata"
      onLoadedMetadata={(e) => setOwn(e.currentTarget.videoWidth / e.currentTarget.videoHeight)}
      onVolumeChange={(e) => setMuted(e.currentTarget.muted)}
      className={className ?? fitClass(own, aspect ?? 16 / 9)}
    />
  );
  if (!sound) return video;
  // Browsers only start a clip on their own when it is muted, so the sound is one press away.
  return (
    <>
      {video}
      <button
        type="button"
        aria-pressed={!muted}
        onClick={() => {
          setMuted(!muted);
          ref.current?.play().catch(() => {});
        }}
        className="absolute right-3 top-3 rounded-full bg-[#363636] px-4 py-1.5 text-[14px] text-white hover:bg-[#222]"
      >
        {muted ? 'Turn sound on' : 'Turn sound off'}
      </button>
    </>
  );
};

// What the model is shown, filling the stage: its clip, its pictures in turn, or its text.
const Stage = ({ input, name, aspect }: { input: EnvInput; name: string; aspect: number }) => {
  const [frame, setFrame] = useState(0);
  const [held, setHeld] = useState(false);
  const count = input.images.length;

  useEffect(() => setFrame(0), [input]);

  useEffect(() => {
    if (count < 2 || held) return;
    const timer = window.setInterval(() => setFrame((f) => (f + 1) % count), 700);
    return () => window.clearInterval(timer);
  }, [input, count, held]);

  if (!input.video && count === 0) {
    return (
      <p
        className={`h-full w-full overflow-hidden bg-[#fafafa] px-3 py-2 text-left text-[#555] ${
          DRAWN.test(input.prompt) ? 'whitespace-pre font-mono text-[8px] leading-[1.25]' : 'whitespace-pre-wrap text-[12px] leading-[1.4]'
        }`}
      >
        {input.prompt}
      </p>
    );
  }

  return (
    <div
      className="relative h-full max-w-full overflow-hidden"
      style={{ aspectRatio: aspect }}
      onMouseEnter={() => setHeld(true)}
      onMouseLeave={() => setHeld(false)}
    >
      {input.video ? (
        <ModelVideo
          src={input.video}
          label={`What the model is shown in ${name}`}
          controls={Boolean(input.real)}
          className="absolute inset-0 h-full w-full object-contain"
        />
      ) : (
        <>
          <img
            src={input.images[Math.min(frame, count - 1)]}
            alt={`What the model is shown in ${name}`}
            className="absolute inset-0 h-full w-full object-contain"
          />
          {input.total > 1 && (
            <span className="pointer-events-none absolute right-2 top-2 rounded-full bg-black/70 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-white">
              {count < input.total ? `${count} of ${input.total} pictures` : `${frame + 1} / ${count}`}
            </span>
          )}
        </>
      )}
    </div>
  );
};

const arrow = 'rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]';
const display = "font-['Google_Sans','Noto_Sans',sans-serif]";
const panel = 'flex min-w-0 flex-col border-[3px]';
const panelTitle = 'flex items-center justify-between gap-2 px-2.5 py-1.5 font-mono text-[14px] font-semibold text-white';
const reference = resultColors(true);
const step =
  'inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]';
const answerText = (text: string) =>
  `max-h-[150px] overflow-auto break-words font-mono leading-[1.35] ${
    text.includes('\n') ? 'whitespace-pre text-[11px]' : text.length > 40 ? 'text-[14px]' : 'text-[20px]'
  }`;

const RlEnv = () => {
  const { id } = useParams<{ id: string }>();
  const { search, hash } = useLocation();
  const world = id === undefined ? worlds[0] : worldForRoute(id);
  const [round, setRound] = useState(0);

  useEffect(() => setRound(0), [id]);

  useEffect(() => {
    window.scrollTo(0, 0);
    const previous = document.title;
    document.title = world ? `${world.name} — Whimsical Bench` : 'Whimsical Bench';
    const icons = [...document.querySelectorAll<HTMLLinkElement>('link[rel="icon"]')].map((link) => [link, link.href] as const);
    icons.forEach(([link]) => (link.href = '/rl/favicon.svg'));
    return () => {
      document.title = previous;
      icons.forEach(([link, href]) => (link.href = href));
    };
  }, [world]);

  if (!world) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-white px-5 font-['Noto_Sans',sans-serif] text-[#363636]">
        <p className="mb-4 text-[20px]">Environment not found.</p>
        <Link to="/" className="rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]">
          Back to the first environment
        </Link>
      </div>
    );
  }

  if (id === world.id && world.slug) {
    return <Navigate to={{ pathname: worldPath(world), search, hash }} replace />;
  }

  const index = worlds.indexOf(world);
  const runs = envRuns[world.id] ?? {};
  // Cameraman grades similarity continuously, so compare the displayed takes.
  const bestTake = world.id === 'cameraman'
    ? Math.max(...models.map(model => runs[model.slug]?.score ?? -Infinity))
    : undefined;
  const whole = envInputs[world.id];
  const rounds = whole?.rounds;
  const input = rounds ? { ...whole, ...rounds[Math.min(round, rounds.length - 1)] } : whole;
  const spec = envSpecs[world.id];
  const aspect = input?.aspect ?? 16 / 9;
  const prevWorld = worlds[(index + worlds.length - 1) % worlds.length];
  const nextWorld = worlds[(index + 1) % worlds.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);
  const correct = input?.correct;
  // Where the best answer the environment allows is below full marks, scores are shown as a share of it.
  const top = correct?.score ?? 1;
  // A wide picture is too small in a row of five: the input and answer take one row, the models the next.
  const wide = aspect >= 1.2;
  // The maze is drawn above the results, so its Input panel would only repeat it.
  // Keysound shows the typed-note clip and the answers only: no spectrogram panel or saved calls.
  const above = world.id === 'maze' || world.id === 'keysound';

  const results = (
    <>
      <div className="bg-[#fafafa] px-5 py-5">
        <div className="mx-auto max-w-[1160px]">
        {rounds && (
          <div className="mb-5 flex flex-wrap justify-center gap-2">
            {rounds.map((each, number) => {
              const given = Object.values(each.answers ?? {});
              const right = given.filter((answer) => answer.won).length;
              const asked = given.length;
              return (
                <button
                  key={each.name}
                  type="button"
                  onClick={() => setRound(number)}
                  aria-pressed={number === round}
                  className={`rounded-full border px-3 py-1 text-[13px] ${
                    number === round
                      ? 'border-[#363636] bg-[#363636] text-white'
                      : 'border-[#e5e5e5] bg-white text-[#363636] hover:border-[#bbb]'
                  }`}
                >
                  {each.name}
                  <span className={number === round ? 'ml-1.5 text-[#bbb]' : 'ml-1.5 text-[#888]'}>
                    {right}/{asked}
                  </span>
                </button>
              );
            })}
          </div>
        )}

        <div
          className={`mx-auto grid grid-cols-1 gap-1.5 sm:grid-cols-2 ${wide ? 'lg:grid-cols-6' : correct ? 'lg:grid-cols-5' : 'lg:grid-cols-4'}`}
          style={wide || correct ? undefined : { maxWidth: Math.round(4 * Math.min(380, 380 * aspect)) + 18 }}
        >
          {!above && (
            <div className={`${panel} border-[#363636] bg-white ${wide ? (correct ? 'lg:col-span-3' : 'lg:col-span-4 lg:col-start-2') : ''}`}>
              <h2 className={`${panelTitle} bg-[#363636]`}>Input</h2>
              <div className="relative flex justify-center overflow-hidden bg-[#fafafa]" style={{ aspectRatio: aspect }}>
                {input ? (
                  <Stage input={input} name={world.name} aspect={aspect} />
                ) : world.video ? (
                  <ModelVideo src={fallbackSource(world)} label={`${world.name} replay`} controls={false} className="h-full max-w-full object-contain" />
                ) : (
                  <img src={fallbackSource(world)} alt={`${world.name} replay`} className="h-full max-w-full object-contain" />
                )}
              </div>
            </div>
          )}
          {correct && (
            <div className={`${panel} ${reference.edge} ${reference.fill} ${above ? 'lg:col-span-6' : wide ? 'lg:col-span-3' : ''}`}>
              <h2 className={`${panelTitle} ${reference.bar}`} title={correct.label}>
                Answer <VerdictMark passed label="Reference answer" />
              </h2>
              {correct.video ? (
                <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                  <ModelVideo src={correct.video} label={`${correct.label} on ${world.name}`} aspect={aspect} />
                </div>
              ) : (
                <p className={`px-2.5 py-2 ${answerText(correct.text ?? '')}`}>{correct.text}</p>
              )}
              <p className="mt-auto border-t border-black/10 px-2.5 py-1.5 font-mono text-[12.5px] leading-[1.6]">
                score 100%
                {top < 1 && <span className="text-[#888]"> scores are a share of this</span>}
              </p>
            </div>
          )}
          {models.map((model) => {
            const other = runs[model.slug]
              ? undefined
              : variants.find((each) => each.of === model.slug && runs[each.slug]);
            const slug = other?.slug ?? model.slug;
            const name = other?.name ?? model.name;
            const run = runs[slug];
            const video = input?.outputs?.[slug] ?? run?.video;
            const answer = input?.answers?.[slug];
            const won = answer?.won ?? (video ? run?.won : undefined);
            const score = run?.score;
            const pct = score !== undefined ? Math.min(100, Math.round((score / top) * 100)) : null;
            const topTake = bestTake !== undefined && score !== undefined ? score === bestTake : undefined;
            const positive = topTake ?? won;
            const { edge, bar, fill } = resultColors(positive);
            const rank = topTake === undefined ? undefined : topTake ? 'Top score' : 'Lower score';

            return (
              <div key={model.slug} className={`${panel} ${edge} ${fill} ${wide ? 'lg:col-span-2' : ''}`}>
                <h2 className={`${panelTitle} ${bar}`}>
                  <span className="min-w-0">
                    {name}
                    {other && <span className="ml-2 text-[12px] font-normal">{other.note}</span>}
                  </span>
                  {positive !== undefined && <VerdictMark passed={positive} label={rank} />}
                </h2>
                {answer ? (
                  <p title={answer.reason} className={`px-2.5 py-2 ${answerText(answer.text)}`}>
                    {answer.text}
                  </p>
                ) : video ? (
                  <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                    <ModelVideo src={video} label={`${name} attempting ${world.name}`} aspect={aspect} />
                  </div>
                ) : (
                  <p className="px-2.5 py-2 font-mono text-[13px] text-[#888]">
                    {pct === null ? 'not run yet' : 'no saved answer'}
                  </p>
                )}
                {pct !== null && (
                  <p className="mt-auto border-t border-black/10 px-2.5 py-1.5 font-mono text-[12.5px] leading-[1.6]">
                    score {pct}%
                    {topTake && <span className="ml-2 font-semibold">Top score</span>}
                    {run?.wins !== undefined && run?.attempts !== undefined && (
                      <span className="text-[#555]">
                        {' '}
                        {run.wins} of {run.attempts}
                        {spec?.agent && (['alarm', 'hotelquake'].includes(world.id) ? ' with full credit' : ' won')}
                      </span>
                    )}
                    {!answer && video && run?.variant && <span className="text-[#555]"> · {run.variant}</span>}
                  </p>
                )}
              </div>
            );
          })}
        </div>
        {world.id === 'cameraman' && (
          <p className="mt-3 text-[14px] text-[#666]">
            The replays show each saved camera path with the walkthrough’s dancers. Scores use the original tracked poses.
          </p>
        )}
        </div>
      </div>

    </>
  );
  let preview = null;
  if (world.id === 'geoguesser') {
    preview = <GeoguesserGallery />;
  } else if (spec?.category === 'interactive' && envAround[world.id]) {
    preview = <World key={world.id} id={world.id} name={world.name} />;
  } else if (world.id === 'maze' && input) {
    preview = <MazeView key={input.prompt} prompt={input.prompt} name={world.name} />;
  } else if (input?.real) {
    preview = <RealFootage key={world.id} input={input} name={world.name} round={round} onRound={setRound} />;
  }

  const rest = (
    <div className="mx-auto max-w-[1160px] px-5 pt-2">
            {input && (spec?.agent || !envCalls[world.id]?.length) && (
              <div className="max-w-[1100px]">
                <h2 className={specTitle}>Prompt</h2>
                <p
                  className={`max-h-[200px] overflow-auto rounded-[14px] bg-[#f6f6f7] px-4 py-3 leading-[1.55] text-[#333] ${
                    DRAWN.test(input.prompt)
                      ? 'whitespace-pre font-mono text-[12px]'
                      : 'whitespace-pre-wrap break-words text-[14px]'
                  }`}
                >
                  {input.prompt}
                </p>
              </div>
            )}

            {(!spec?.agent || world.id === 'alarm') && world.id !== 'keysound' && (
              <SavedCalls key={`calls-${world.id}`} envId={world.id} />
            )}
    </div>
  );

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="px-5 pb-2 pt-6 text-center">
        <Link to="/" className={`${display} text-[22px] font-medium text-[#222]`}>
          Whimsical Bench
        </Link>
      </header>

      <div className="mx-auto max-w-[1160px] px-5 pb-5 pt-3 text-center">
        <h1 className={`${display} text-[32px] font-medium leading-[1.15] text-[#222] md:text-[46px]`}>{world.name}</h1>
        <p className="mx-auto mt-3 max-w-[640px] text-[17px] leading-[1.5] text-[#555]">{spec?.objective ?? world.text}</p>
        <div className="mt-4 flex justify-center gap-2.5">
          <Link to={worldPath(prevWorld)} aria-label={`Previous: ${prevWorld.name}`} className={arrow}>
            ← Previous
          </Link>
          <Link to={worldPath(nextWorld)} aria-label={`Next: ${nextWorld.name}`} className={arrow}>
            Next →
          </Link>
        </div>
      </div>

      {world.id === 'backwards' || world.id === 'sudoku1000' || world.id === 'longword' || world.id === 'timedreply' ? (
        <PuzzlePage key={world.id} id={world.id} />
      ) : (
        <>
          {preview && <div className="mx-auto max-w-[1160px] px-5 pt-6">{preview}</div>}
          {world.id !== 'geoguesser' && (
            <>
              {results}
              {rest}
            </>
          )}
        </>
      )}
      <div className="flex justify-center pb-16 pt-10">
        <a href={codeHref} target="_blank" rel="noopener noreferrer" className={step}>
          {world.href ? 'Source' : 'View code'}
        </a>
      </div>
    </div>
  );
};

export default RlEnv;
