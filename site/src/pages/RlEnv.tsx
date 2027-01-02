import { useEffect, useRef, useState, lazy, Suspense } from 'react';
import { Link, Navigate, useLocation, useNavigate, useParams } from 'react-router-dom';
import { REPO, envRuns, fallbackSource, models, ranked, variants, worldForRoute, worldPath, worlds } from '../data/worlds';
import envInputsData from '../data/envInputs.json';
import envSpecsData from '../data/envSpecs.json';
import envAroundData from '../data/envAround.json';
import Around, { type AroundData } from '../components/Around';
import GeoguesserGallery from '../components/GeoguesserGallery';
import WeighGallery from '../components/WeighGallery';
import ChessBoard from '../components/ChessBoard';
import Code from '../components/Backwards';
import SudokuGrid from '../components/SudokuGrid';
import { CodetalkPage, OneHandPage } from '../components/WordGames';
import { resultColors } from '../components/resultColors';
import VerdictBox, { VerdictMark } from '../components/VerdictBox';

const Walk = lazy(() => import('../components/Walk'));
import type { Action } from '../components/Walk';

const envAround = envAroundData as Record<string, AroundData>;

// Worlds rebuilt for the page as one 3D scene, from the solids the environment's renderer draws.
const WALKS: Record<string, { src: string; note: string }> = {
  alarm: {
    src: '/rl/scenes/alarm.json',
    note: 'The bedroom the models’ photographs were rendered from. The hub is on the nightstand.',
  },
  grocery3d: {
    src: '/rl/scenes/grocery3d.json',
    note: 'The first shop, exported from the scene the models’ pictures were rendered from.',
  },
  hotelroom: {
    src: '/rl/scenes/hotelroom.json',
    note: 'The first of the six rooms, before anything is packed.',
  },
  earthquake: {
    src: '/rl/scenes/earthquake.json',
    note: 'Things fall, slide and topple when the office shakes.',
  },
  cameraman: {
    src: '/rl/scenes/cameraman.json',
    note: "The six dancers wear outfits from the reference video. Footwork and depth are approximate.",
  },
  mirror: {
    src: '/rl/scenes/mirror.json',
    note: "Drag to inspect the scrambled cube.",
  },
  spacewalk3d: {
    src: '/rl/scenes/spacewalk3d.json',
    note: "The faulty panel is amber and the airlock is green.",
  },
  labyrinth: {
    src: '/rl/scenes/labyrinth.json',
    note: "The marble follows the 13 tilts in the Answer clip.",
  },
  dockyard3d: {
    src: '/rl/scenes/dockyard3d.json',
    note: "The truck backs into the bay and pulls forward.",
  },
  concert3d: {
    src: '/rl/scenes/concert3d.json',
    note: "Each bump costs 1.5 seconds. Fans move aside when there’s room. In a scored walk, the fifth bump gets you thrown out.",
  },
  cottagebowl3d: {
    src: '/rl/scenes/cottagebowl3d.json',
    note: "The cook can stand in nine positions and turn in quarter turns.",
  },
};

const pill = (on: boolean) =>
  `rounded-full px-3 py-2 text-[12px] font-medium sm:py-1 ${on ? 'bg-[#111] text-white' : 'bg-[#f0f0f0] text-[#444] hover:bg-[#e4e4e4]'}`;

// The actions the agent can take in each interactive world, shown as controls on its walkthrough.
// A third entry moves the visitor's view the same way; the rest only say what the action does.
const CONTROLS: Record<string, Action[]> = {
  grocery3d: [['← Step left', 'Step one lane left. Takes 10 seconds.', 'stepLeft', 523.6, 1832.6], ['Step right →', 'Step one lane right. Takes 10 seconds.', 'stepRight', 523.6, 1832.6], ['Join lane', 'Join the lane straight ahead. This ends the task.']],
  hotelroom: [['See room', 'Check the room and packing list.'], ['↶ Look left', 'Turn to face the next wall on the left.', 'wallLeft'], ['Look right ↷', 'Turn to face the next wall on the right.', 'wallRight'], ['Take item', 'Take the item at a point (x, y) in the picture.'], ['Put back', 'Put a taken item back.'], ['Check out', 'Leave the room. This ends the task.']],
  earthquake: [['See office', 'Check the office and packing list.'], ['↶ Look left', 'Turn to look left.', 'wallLeft'], ['Look right ↷', 'Turn to look right.', 'wallRight'], ['Take item', 'Take the item at a point (x, y) in the picture.'], ['Sit on sofa', 'Sit on the sofa.'], ['Get under desk', 'Get under the desk.'], ['Stand up', 'Stand up again.'], ['Leave', 'Leave the office. This ends the task.']],
  cottagebowl3d: [['See kitchen', 'Check the kitchen and ticket.'], ['↶ Turn left', 'Turn a quarter turn left.', 'left'], ['Turn right ↷', 'Turn a quarter turn right.', 'right'], ['↑ Forward', 'Step forward.', 'ahead'], ['↓ Back', 'Step back.', 'back'], ['← Left', 'Step sideways to the left.', 'stepLeft'], ['Right →', 'Step sideways to the right.', 'stepRight'], ['Use object', 'Use the object at a point (x, y) in the picture.'], ['Wait', 'Wait one move while the cooking goes on.']],
  concert3d: [['View hall', 'See the hall from eye level.'], ['↶ Turn left', 'Turn up to 180° to the left.', 'left'], ['Turn right ↷', 'Turn up to 180° to the right.', 'right'], ['↑ Walk', 'Walk up to 3 metres. The fifth person walked into ends the walk with a score of 0.', 'ahead']],
  dockyard3d: [['Look from cab', 'Look through the windshield and side mirrors.'], ['↑ Drive', 'Drive for 0.2 to 2 seconds, steering from −32° to 32°, gas and brake from 0 to 1.'], ['↓ Reverse', 'Reverse for 0.2 to 2 seconds, steering from −32° to 32°, gas and brake from 0 to 1.']],
  spacewalk3d: [['Helmet view', 'Check the helmet view and flight status.'], ['↶ Turn left', 'Turn left.'], ['Turn right ↷', 'Turn right.'], ['Look up', 'Look up.'], ['Look down', 'Look down.'], ['Thrust', 'Thrust along any axis.'], ['Coast', 'Drift without thrust.'], ['Repair', 'Repair the panel.'], ['Latch', 'Latch on.']],
  labyrinth: [['Check board', 'Check the board without moving the marble.'], ['Tilt', 'Tilt right and toward you from −1 to 1 for 0.1 to 2 seconds.']],
  mirror: [['Turn a face', 'Turn one face of a cube. Up to 300 turns per cube.']],
};

const World = ({ id, name }: { id: string; name: string }) => {
  const walk = WALKS[id];
  const [drawn, setDrawn] = useState(true);
  // The 3D world is heavy: it loads when scrolled to and is let go once well past, which phones need.
  const [near, setNear] = useState(false);
  const spot = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const box = spot.current;
    if (!box) return;
    const watch = new IntersectionObserver(
      ([seen]) => {
        // keep its height when it is let go, so the page does not jump
        if (!seen.isIntersecting) box.style.minHeight = `${box.offsetHeight}px`;
        setNear(seen.isIntersecting);
      },
      { rootMargin: '25% 0px' },
    );
    watch.observe(box);
    return () => watch.disconnect();
  }, [drawn]);
  if (!walk || (!drawn && id === 'grocery3d')) return <Around data={envAround[id]} name={name} />;
  if (!drawn) {
    return (
      <div className="mb-10 aspect-video overflow-hidden rounded-[14px] bg-[#111]">
        <Stage input={envInputs[id]} name={name} aspect={16 / 9} />
      </div>
    );
  }
  return (
    <div className="mb-10" ref={spot}>
      {near ? (
        <Suspense fallback={<div className="w-full rounded-[14px] bg-[#111]" style={{ aspectRatio: 16 / 9 }} />}>
          <Walk src={walk.src} name={name} note={walk.note} actions={CONTROLS[id]} motion={id !== 'grocery3d'} onFail={() => setDrawn(false)} />
        </Suspense>
      ) : (
        <div className="aspect-[4/3] w-full rounded-[14px] bg-[#111] sm:aspect-video" />
      )}
    </div>
  );
};

interface EnvInput {
  note?: string;
  // Real footage behind the task, shown at the top: its own clip, else the round's input clip.
  real?: { video?: string; aspect?: number; width?: number; sound?: boolean; caption?: string; by?: string; href?: string; text: string };
  prompt: string;
  images: string[];
  total: number;
  // Milliseconds each still stays up when the pictures play in turn.
  hold?: number;
  video?: string;
  aspect?: number;
  outputs?: Record<string, string>;
  // For tasks answered in words: what each model answered on the clip shown.
  answers?: Record<string, { text: string; won: boolean; reason: string; walk?: string; steps?: number; moves?: string[]; boards?: string[] }>;
  // Several clips of the same task, each with its own input and answers; the page shows one at a time.
  rounds?: (Partial<Pick<EnvInput, 'prompt' | 'total' | 'video' | 'aspect' | 'answers' | 'correct'>> & { name: string })[];
  // The answer the grader accepts for the round shown (`scripts/correct.py`), or where the
  // result is a run, a clip of one that wins (`scripts/winning.py`). The panel is titled "Answer";
  // `score` is what the grader gives it when that is not full marks.
  correct?: { label: string; text?: string; detail?: string; video?: string; score?: number; walk?: string; moves?: string[]; boards?: string[] };
}

const envInputs = envInputsData as Record<string, EnvInput>;

const MAZE_MOVES: Record<string, [number, number]> = { U: [0, -1], D: [0, 1], L: [-1, 0], R: [1, 0] };

const mazeRows = (prompt: string) =>
  prompt.split('\n').filter((line) => /^[#SG ]+$/.test(line) && line.includes('#'));

// Steps a submitted walk the way the environment does: it ends at the goal, a wall or a letter that is no move.
const mazeTrace = (rows: string[], walk: string) => {
  const top = rows.findIndex((line) => line.includes('S'));
  let at: [number, number] = [rows[top].indexOf('S'), top];
  const cells = [at];
  let wall: [number, number] | undefined;
  for (const letter of walk) {
    const move = MAZE_MOVES[letter];
    if (!move) break;
    const ahead: [number, number] = [at[0] + move[0], at[1] + move[1]];
    if ((rows[ahead[1]]?.[ahead[0]] ?? '#') === '#') {
      wall = ahead;
      break;
    }
    at = ahead;
    cells.push(at);
    if (rows[at[1]][at[0]] === 'G') break;
  }
  return { cells, wall };
};

// The text maze the model is sent, drawn one square per character, with a submitted walk on top.
// `near` shows only the squares round the walk, since a walk of a few steps is a speck on the whole maze.
const MazeView = ({ prompt, name, walk, near, real, colour = '#2563eb' }: {
  prompt: string;
  name: string;
  walk?: string;
  near?: boolean;
  // The route that wins, drawn under the walk for comparison.
  real?: string;
  colour?: string;
}) => {
  const canvas = useRef<HTMLCanvasElement>(null);
  const rows = mazeRows(prompt);
  const columns = Math.max(...rows.map((line) => line.length));
  const { cells, wall } = mazeTrace(rows, walk ?? '');
  const size = near ? 14 : 4;
  let [left, upper, wide, tall] = [0, 0, columns, rows.length];
  if (near) {
    const xs = cells.map(([x]) => x).concat(wall ? [wall[0]] : []);
    const ys = cells.map(([, y]) => y).concat(wall ? [wall[1]] : []);
    tall = Math.max(27, Math.max(...ys) - Math.min(...ys) + 13);
    wide = Math.max(Math.round(tall * 1.5), Math.max(...xs) - Math.min(...xs) + 13);
    tall = Math.max(tall, Math.round(wide / 1.5));
    const fit = (low: number, high: number, span: number, whole: number) =>
      Math.max(0, Math.min(whole - span, Math.round((low + high - span) / 2)));
    left = fit(Math.min(...xs), Math.max(...xs), wide, columns);
    upper = fit(Math.min(...ys), Math.max(...ys), tall, rows.length);
  }

  useEffect(() => {
    const pen = canvas.current?.getContext('2d');
    if (!pen) return;
    const middle = ([x, y]: [number, number]): [number, number] => [(x - left + 0.5) * size, (y - upper + 0.5) * size];
    pen.fillStyle = '#f4f1ea';
    pen.fillRect(0, 0, wide * size, tall * size);
    pen.fillStyle = '#23262d';
    const marks: [string, number, number][] = [];
    rows.slice(upper, upper + tall).forEach((line, y) => {
      [...line.slice(left, left + wide)].forEach((letter, x) => {
        if (letter === '#') pen.fillRect(x * size, y * size, size, size);
        else if (letter !== ' ') marks.push([letter, x, y]);
      });
    });
    // A see-through ring finds the square without hiding the passages round it.
    marks.forEach(([letter, x, y]) => {
      const tone = letter === 'S' ? '#16a34a' : '#ff5a36';
      pen.fillStyle = tone;
      pen.fillRect(x * size, y * size, size, size);
      pen.globalAlpha = 0.3;
      pen.beginPath();
      pen.arc((x + 0.5) * size, (y + 0.5) * size, near ? size * 1.6 : size * 4.5, 0, Math.PI * 2);
      pen.fill();
      pen.globalAlpha = 1;
      pen.strokeStyle = tone;
      pen.lineWidth = 2;
      pen.stroke();
    });
    if (walk === undefined) return;
    if (real) {
      pen.strokeStyle = '#ff5a36';
      pen.globalAlpha = 0.55;
      pen.lineWidth = size * 0.7;
      pen.lineJoin = 'round';
      pen.lineCap = 'round';
      pen.beginPath();
      mazeTrace(rows, real).cells.forEach((cell, n) => (n ? pen.lineTo(...middle(cell)) : pen.moveTo(...middle(cell))));
      pen.stroke();
      pen.globalAlpha = 1;
    }
    if (cells.length > 1) {
      pen.strokeStyle = colour;
      pen.lineWidth = near ? size * 0.45 : 2.2;
      pen.lineJoin = 'round';
      pen.lineCap = 'round';
      pen.beginPath();
      cells.forEach((cell, n) => (n ? pen.lineTo(...middle(cell)) : pen.moveTo(...middle(cell))));
      pen.stroke();
    }
    if (near) {
      // Where the walk ended, and the wall it ran into.
      const [x, y] = middle(cells[cells.length - 1]);
      pen.fillStyle = colour;
      pen.beginPath();
      pen.arc(x, y, size * 0.42, 0, Math.PI * 2);
      pen.fill();
      if (wall) {
        const [wx, wy] = middle(wall);
        const arm = size * 0.32;
        pen.strokeStyle = '#ef4444';
        pen.lineWidth = 3;
        pen.beginPath();
        pen.moveTo(wx - arm, wy - arm);
        pen.lineTo(wx + arm, wy + arm);
        pen.moveTo(wx + arm, wy - arm);
        pen.lineTo(wx - arm, wy + arm);
        pen.stroke();
      }
    }
  }, [prompt, walk, near, real]); // eslint-disable-line react-hooks/exhaustive-deps

  const picture = (
    <canvas
      ref={canvas}
      width={wide * size}
      height={tall * size}
      role="img"
      aria-label={walk === undefined ? `${name}: walk from S to G` : `${name}: the walk drawn on the maze`}
      className={`block h-auto w-full ${near || walk !== undefined ? '' : 'rounded-[6px]'}`}
    />
  );
  if (walk !== undefined) return picture;
  return (
    <div className="mx-auto mb-10 max-w-[980px]">
      <div className="overflow-hidden rounded-[14px] bg-[#111] p-3 sm:p-5">{picture}</div>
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

// Prompts that draw a grid in characters need fixed-width columns.
const DRAWN = /^#{8,}$/m;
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
        style={{ aspectRatio: shape, maxWidth: real.width ?? (shape < 1 ? 300 : shape < 1.2 ? 460 : undefined) }}
      >
        <ModelVideo key={footage} src={footage} label={`Real footage in ${name}`} sound={real.sound} className="absolute inset-0 h-full w-full object-contain" />
      </div>
      {rounds && (
        <div className="mt-3 flex flex-wrap justify-center gap-2">
          {rounds.map((each, number) => (
            <button key={each.name} type="button" aria-pressed={number === round} onClick={() => onRound(number)} className={pill(number === round)}>
              {each.name}
              {each.answers && (
                <span className={number === round ? 'ml-1.5 text-[#bbb]' : 'ml-1.5 text-[#777]'}>
                  {Object.values(each.answers).filter((answer) => answer.won).length}/{Object.keys(each.answers).length}
                </span>
              )}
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
    const timer = window.setInterval(() => setFrame((f) => (f + 1) % count), input.hold ?? 700);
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
    text.includes('\n') ? 'whitespace-pre-wrap text-[11px]' : text.length > 40 ? 'text-[14px]' : 'text-[20px]'
  }`;

const RlEnv = () => {
  const { id } = useParams<{ id: string }>();
  const { search, hash } = useLocation();
  const world = id === undefined ? worlds[0] : worldForRoute(id);
  const [round, setRound] = useState(0);
  const navigate = useNavigate();

  useEffect(() => setRound(0), [id]);

  // Left and right arrow keys step through the environments, unless a player or board on the page is using them.
  useEffect(() => {
    if (!world) return;
    const at = ranked.indexOf(world);
    const press = (event: KeyboardEvent) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!step || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if ((event.target as Element).closest?.('input, textarea, select, button, video, canvas, [tabindex], [contenteditable], [aria-roledescription]')) return;
      navigate(worldPath(ranked[(at + step + ranked.length) % ranked.length]));
    };
    window.addEventListener('keydown', press);
    return () => window.removeEventListener('keydown', press);
  }, [world, navigate]);

  useEffect(() => {
    window.scrollTo(0, 0);
    const icons = [...document.querySelectorAll<HTMLLinkElement>('link[rel="icon"]')].map((link) => [link, link.href] as const);
    icons.forEach(([link]) => (link.href = '/rl/favicon.svg'));
    return () => {
      icons.forEach(([link, href]) => (link.href = href));
    };
  }, [world]);

  if (!world) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-white px-5 font-['Noto_Sans',sans-serif] text-[#363636]">
        <p className="mb-4 text-[20px]">Environment not found.</p>
        <Link to="/" className="rounded-full bg-[#363636] px-5 py-2 text-[15px] text-white hover:bg-[#222]">
          Back to Whimsical Bench
        </Link>
      </div>
    );
  }

  if (id === world.id && world.slug) {
    return <Navigate to={{ pathname: worldPath(world), search, hash }} replace />;
  }

  const index = ranked.indexOf(world);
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
  const prevWorld = ranked[(index + ranked.length - 1) % ranked.length];
  const nextWorld = ranked[(index + 1) % ranked.length];
  const codeHref = world.href ?? (world.folder ? `${REPO}/tree/main/${world.folder}` : REPO);
  // Timed Reply has no Answer panel: the target is in the prompt.
  const correct = world.id === 'timedreply' ? undefined : input?.correct;
  // Where the best answer the environment allows is below full marks, scores are shown as a share of it.
  const top = correct?.score ?? 1;
  // A wide picture is too small in a row of five: the input and answer take one row, the models the next.
  const wide = aspect >= 1.2;
  // Geoguesser and Weigh show every photo with the guesses under it.
  const gallery = world.id === 'geoguesser' || world.id === 'weigh';
  // The maze is drawn above the results, so its Input panel would only repeat it.
  // Keysound shows the typed-note clip and the answers only: no spectrogram panel or saved calls.
  const above = world.id === 'maze' || world.id === 'keysound';
  // An interactive world opens with its walkthrough and has no Input panel, unless its input is
  // the target itself: Cameraman's is the real clip the camera has to match. Last Alarm keeps its
  // Input panel too: the hub's screen up close is half of what the model is sent.
  const walked = spec?.category === 'interactive' && Boolean(envAround[world.id]) && !input?.video;
  // The footage at the top carries the round buttons; without it they sit above the results.
  const footage = Boolean(input?.real && (input.real.video ?? input.video))
    && !gallery && world.id !== 'maze' && !walked;
  // A predictive page opens with its footage and has no Input panel either.
  // Sudoku 1000's board is drawn above the results, so it has no Input panel either.
  const bare = walked || (footage && spec?.category === 'predictive') || world.id === 'sudoku1000' || world.id === 'timedreply';

  const results = (
    <>
      <div className="bg-[#fafafa] px-5 py-5">
        <div className="mx-auto max-w-[1160px]">
        {rounds && !footage && (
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
          className={`mx-auto grid grid-cols-1 gap-1.5 sm:grid-cols-2 ${world.id === 'timedreply' ? 'lg:grid-cols-4' : bare ? 'lg:grid-cols-5' : wide ? 'lg:grid-cols-12' : correct ? 'lg:grid-cols-6' : 'lg:grid-cols-5'}`}
          style={bare ? (wide ? undefined : { maxWidth: 1160 }) : wide || correct ? undefined : { maxWidth: Math.round(5 * Math.min(380, 380 * aspect)) + 24 }}
        >
          {!above && !bare && (
            <div className={`${panel} border-[#363636] bg-white ${wide ? (correct ? 'lg:col-span-6' : 'lg:col-span-8 lg:col-start-3') : ''}`}>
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
            <div className={`${panel} ${reference.edge} ${reference.fill} ${bare ? '' : above ? 'lg:col-span-full' : wide ? 'lg:col-span-6' : ''}`}>
              <h2 className={`${panelTitle} ${reference.bar}`} title={correct.label}>
                Answer <VerdictMark passed label="Reference answer" />
              </h2>
              {correct.video ? (
                <div className="relative bg-[#111]" style={{ aspectRatio: aspect }}>
                  <ModelVideo src={correct.video} label={`${correct.label} on ${world.name}`} aspect={aspect} />
                </div>
              ) : correct.walk !== undefined && input ? (
                <>
                  <MazeView key={input.prompt} prompt={input.prompt} name={world.name} walk={correct.walk} colour="#ff5a36" />
                  <p className={`px-2.5 py-2 ${answerText(correct.text ?? '')}`}>{correct.text}</p>
                </>
              ) : correct.boards && correct.moves ? (
                <ChessBoard boards={correct.boards} moves={correct.moves} label={`The answer’s moves on ${world.name}, played one at a time`} note={correct.text?.match(/\((.*)\)$/)?.[1]} />
              ) : world.id === 'backwards' ? (
                <Code name="Answer" text={correct.text ?? ''} />
              ) : (
                <p className={`px-2.5 py-2 ${answerText(correct.text ?? '')}`}>{correct.text}</p>
              )}
              {correct.detail && <p className="break-words border-t border-black/10 px-2.5 py-1.5 font-mono text-[11px] leading-[1.45] text-[#555]">{correct.detail}</p>}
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
            // Timed Reply is graded on time taken: its panel shows the reply that came closest to 25 s.
            const answer = world.id === 'timedreply' ? undefined : input?.answers?.[slug];
            const closest = world.id === 'timedreply'
              ? run?.seconds?.reduce((best, each) => (Math.abs(each - 25) < Math.abs(best - 25) ? each : best))
              : undefined;
            const won = answer?.won ?? (video ? run?.won : undefined);
            const score = run?.score;
            const pct = score !== undefined ? Math.min(100, Math.round((score / top) * 100)) : null;
            const topTake = bestTake !== undefined && score !== undefined ? score === bestTake : undefined;
            const positive = topTake ?? won;
            const { edge, bar, fill } = resultColors(positive);
            const rank = topTake === undefined ? undefined : topTake ? 'Top score' : 'Lower score';

            return (
              <div key={model.slug} className={`${panel} ${edge} ${fill} ${wide && !bare ? 'lg:col-span-3' : ''}`}>
                <h2 className={`${panelTitle} ${bar}`}>
                  <span className="min-w-0">
                    {name}
                    {other && <span className="ml-2 text-[12px] font-normal">{other.note}</span>}
                  </span>
                  {positive !== undefined && <VerdictMark passed={positive} label={rank} />}
                </h2>
                {answer?.walk !== undefined && input ? (
                  <>
                    <MazeView key={input.prompt} prompt={input.prompt} name={world.name} walk={answer.walk} real={correct?.walk} near />
                    <p title={answer.reason} className={`px-2.5 py-2 ${answerText(answer.text)}`}>
                      {answer.text}
                      <span className="block font-sans text-[12px] text-[#888]">Zoomed in on S (green){correct?.walk !== undefined && '; the real route is orange, the model’s walk blue'}</span>
                    </p>
                  </>
                ) : answer?.boards && answer.moves ? (
                  <ChessBoard
                    boards={answer.boards}
                    moves={answer.moves}
                    real={correct?.boards?.at(-1)}
                    label={`${name}’s moves on ${world.name}, played one at a time`}
                    note={!answer.won && correct?.boards ? 'Red squares differ from the real board' : undefined}
                  />
                ) : answer && world.id === 'backwards' ? (
                  <Code name={name} text={answer.text} reason={answer.reason} />
                ) : closest !== undefined ? (
                  <div className="px-2.5 py-7 text-center">
                    <p className={`${display} text-[44px] font-medium leading-none tabular-nums`}>{closest.toFixed(1)} s</p>
                    <p className="mt-2 text-[13px] text-[#555]">
                      closest of {run?.seconds?.length} replies, {Math.abs(closest - 25).toFixed(1)} s {closest < 25 ? 'early' : 'late'}
                    </p>
                  </div>
                ) : answer ? (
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
                        {(spec?.agent || world.id === 'alarm') && (['alarm', 'earthquake'].includes(world.id) ? ' with full credit' : ' won')}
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
  } else if (world.id === 'weigh') {
    preview = <WeighGallery />;
  } else if (spec?.category === 'interactive' && (envAround[world.id] || WALKS[world.id])) {
    preview = <World key={world.id} id={world.id} name={world.name} />;
  } else if (world.id === 'sudoku1000' && input) {
    preview = <SudokuGrid prompt={input.prompt} />;
  } else if (world.id === 'maze' && input) {
    preview = <MazeView key={input.prompt} prompt={input.prompt} name={world.name} />;
  } else if (input?.real) {
    preview = <RealFootage key={world.id} input={input} name={world.name} round={round} onRound={setRound} />;
  }

  // The instructions wrap; a grid drawn in characters keeps its columns.
  const drawing = input?.prompt.search(DRAWN) ?? -1;

  const rest = (
    <div className="mx-auto max-w-[1160px] px-5 pt-2">
            {input && (
              <div className="max-w-[1100px]">
                <h2 className={specTitle}>Prompt</h2>
                <div className="max-h-[200px] overflow-auto rounded-[14px] bg-[#f6f6f7] px-4 py-3 leading-[1.55] text-[#333]">
                  <p className="whitespace-pre-wrap break-words text-[14px]">{drawing < 0 ? input.prompt : input.prompt.slice(0, drawing).trimEnd()}</p>
                  {drawing >= 0 && <pre className="mt-3 w-max font-mono text-[12px]">{input.prompt.slice(drawing)}</pre>}
                </div>
              </div>
            )}
    </div>
  );

  return (
    <div className="min-h-screen bg-white font-['Noto_Sans',sans-serif] text-[17px] leading-[1.6] text-[#363636]">
      <header className="mx-auto max-w-[1160px] px-5 pt-5">
        <Link to={{ pathname: '/', hash: world.id }} className="inline-flex items-center gap-1.5 rounded-full border border-[#e5e5e5] px-4 py-1.5 text-[15px] text-[#363636] hover:border-[#bbb] hover:text-[#111]">
          ← All environments
        </Link>
      </header>

      <div className="mx-auto max-w-[1160px] px-5 pb-5 pt-5 text-center">
        <h1 className={`${display} text-[32px] font-medium leading-[1.15] text-[#222] md:text-[46px]`}>{world.name}</h1>
        <p className="mx-auto mt-3 whitespace-pre-line max-w-[640px] text-[17px] leading-[1.5] text-[#555]">{spec?.objective ?? world.text}</p>
        <div className="mt-4 flex flex-wrap items-center justify-center gap-x-3 gap-y-2">
          <Link to={worldPath(prevWorld)} aria-label={`Previous: ${prevWorld.name}`} className={arrow}>
            ← {prevWorld.name}
          </Link>
          <span className="text-[15px] tabular-nums text-[#777]">{index + 1} of {ranked.length}</span>
          <Link to={worldPath(nextWorld)} aria-label={`Next: ${nextWorld.name}`} className={arrow}>
            {nextWorld.name} →
          </Link>
        </div>
      </div>

      {world.id === 'onehand' ? (
        <OneHandPage />
      ) : world.id === 'codetalk' ? (
        <CodetalkPage />
      ) : (
        <>
          {/* An interactive world's results come first, with its walkthrough under them. */}
          {spec?.category === 'interactive' && results}
          {preview && <div className="mx-auto max-w-[1160px] px-5 pt-6">{preview}</div>}
          {spec?.category !== 'interactive' && !gallery && results}
          {rest}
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
