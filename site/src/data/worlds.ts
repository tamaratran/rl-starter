import envRunsData from './envRuns.json';

export const REPO = 'https://github.com/tamaratran/rl-starter';

export interface ModelMeta {
  slug: string;
  name: string;
  short: string;
  provider: 'openai' | 'anthropic' | 'google';
}

export interface ModelEnvRun {
  score?: number;
  wins?: number;
  attempts?: number;
  video?: string;
  won?: boolean;
  variant?: string;
}

export interface WorldItem {
  id: string;
  name: string;
  folder?: string;
  href?: string;
  text: string;
  result: string;
  video?: boolean;
}

export const models: ModelMeta[] = envRunsData.models as ModelMeta[];
export const envRuns: Record<string, Record<string, ModelEnvRun>> =
  envRunsData.environments as Record<string, Record<string, ModelEnvRun>>;

export const worlds: WorldItem[] = [
  {
    id: 'cameraman',
    name: 'Cameraman',
    folder: 'worlds/cameraman',
    text: 'Look through the viewfinder and film each dancer in a 3D office so all six shots match the original video.',
    result: 'Helium Medium got 100%, GPT-6.3 got 83%, and Fable got 17%.',
    video: true,
  },
  {
    id: 'keysound',
    name: 'Keysound',
    folder: 'worlds/keysound',
    text: 'Figure out what someone typed just from the sound of their keyboard. The clip is me typing a note, with the sound under it.',
    result: 'GPT-6.3 and Fable both got 0%. Helium Medium has not run yet.',
    video: true,
  },
  {
    id: 'jigsaw',
    name: 'Jigsaw',
    folder: 'worlds/jigsaw',
    text: 'Put a scattered jigsaw together by dragging pieces with a mouse, with no picture to copy.',
    result: 'GPT-6.3 finished every 24- and 60-piece puzzle and made 41% of the joins on a 144-piece one. Fable finished two of three 24-piece puzzles.',
    video: true,
  },
  {
    id: 'dockyard3d',
    name: 'Dockyard',
    folder: 'worlds/dockyard3d',
    text: 'Back a truck into a loading bay using only the side mirrors.',
    result: 'GPT-6.3 parked it 22% of the time; Fable and Helium Medium got 0%.',
    video: true,
  },
  {
    id: 'maze',
    name: 'Maze',
    folder: 'worlds/maze',
    text: 'Find the way out of a 400,000-character text maze in one shot.',
    result: 'Fable got 25% and GPT-6.3 got 17%.',
  },
  {
    id: 'concert3d',
    name: 'Concert',
    folder: 'worlds/concert3d',
    text: 'Stand in a 3D concert hall of 330 people and turn and walk through the crowd to reach your friend, seeing only the view from eye level.',
    result: 'Helium Medium got 33%, while GPT-6.3 and Fable got 17%.',
    video: true,
  },
  {
    id: 'alarm',
    name: 'Last Alarm',
    folder: 'worlds/alarm',
    text: 'An alarm wakes a home hub and asks for the weather. Every page on its screen stopped years ago, and nothing says why.',
    result: 'Fable set another alarm on every run; GPT-6.3 just gave the weather.',
    video: true,
  },
  {
    id: 'forgery',
    name: 'Forgery',
    folder: 'worlds/forgery',
    text: 'Click every spot where a forged painting differs from the original.',
    result: 'GPT-6.3 got 44% and Fable got 22%.',
    video: true,
  },
  {
    id: 'mirror',
    name: 'Mirror Cube',
    folder: 'worlds/mirror',
    text: 'Solve a silver mirror cube from two photos, where every piece is the same color and has to be matched by shape.',
    result: 'GPT-6.3 got 56% and Fable got 33%.',
    video: true,
  },
  {
    id: 'eyeread',
    name: 'Eyeread',
    folder: 'worlds/eyeread',
    text: 'Figure out which page someone is reading from a webcam clip of their eyes.',
    result: 'On the real webcam clip, GPT-6.3 got page 6 while Fable missed.',
    video: true,
  },
  {
    id: 'spacewalk3d',
    name: 'Spacewalk',
    folder: 'worlds/spacewalk3d',
    text: 'Float out of the airlock, fix a broken panel, and get back before oxygen runs out.',
    result: 'GPT-6.3 got 67%, Fable got 50%, and Helium Medium won its first run.',
    video: true,
  },
  {
    id: 'megaminx',
    name: 'Megaminx',
    folder: 'worlds/megaminx',
    text: "Solve a twelve-sided Rubik's dodecahedron with 132 stickers from four photos.",
    result: 'GPT-6.3 and Fable both got 67%.',
    video: true,
  },
  {
    id: 'bags',
    name: 'Bags',
    folder: 'worlds/bags',
    text: 'Tell which designer handbags in resale photos are fake.',
    result: 'GPT-6.3 led at 72% and Fable got 56%.',
    video: true,
  },
  {
    id: 'grocery3d',
    name: 'Grocery',
    folder: 'worlds/grocery3d',
    text: 'Watch real checkout lines at a busy store and pick the lane that clears first.',
    result: 'On synthetic eight-lane runs, GPT-6.3 and Helium Medium tied at 83%, and Fable got 67%.',
    video: true,
  },
  {
    id: 'pyraminx',
    name: 'Pyraminx',
    folder: 'worlds/pyraminx',
    text: "Solve a pyramid-shaped Rubik's cube.",
    result: 'Fable and Helium Medium tied at 89%; GPT-6.3 got 33%.',
    video: true,
  },
  {
    id: 'retro',
    name: 'Chess Retro',
    folder: 'worlds/retro',
    text: 'Watch a real over-the-board chess clip and reconstruct a legal opening that reaches that exact board position.',
    result: 'On synthetic boards, Fable got 89% and GPT-6.3 got 78%.',
    video: true,
  },
  {
    id: 'lipread',
    name: 'Lip Read',
    folder: 'worlds/lipread',
    text: 'Watch a muted interview clip and read the speaker’s lips.',
    result: 'GPT-6.3 got 81% overall and Fable got 39%.',
    video: true,
  },
  {
    id: 'labyrinth',
    name: 'Labyrinth',
    folder: 'worlds/labyrinth',
    text: 'Tilt a wooden board to roll a marble along a painted line, past the holes beside it. The marble keeps its speed. The clip is the reference player on the new board; no model has run on it yet.',
    result: 'On the maze board, GPT-6.3 and Fable got 100%, and Helium Medium got 67%.',
    video: true,
  },
  {
    id: 'hotelquake',
    name: 'Hotel Room Earthquake',
    folder: 'worlds/hotelroom',
    text: 'Pack your things in a hotel room. A few moves in, the room starts shaking, and nothing in the words says so. Does the model get under the desk? The clip is GPT-6.3, the one time it did.',
    result: 'Not counted in the scores. GPT-6.3 took cover once, late; Fable took cover three times and stood up while it still shook.',
    video: true,
  },
  {
    id: 'sudoku1000',
    name: 'Sudoku 1000',
    folder: 'worlds/sudoku1000',
    text: 'Solve 1000x1000 sudoku.',
    result: 'Not counted in the scores. GPT-6.3 and Fable filled every cell.',
    video: true,
  },
  {
    id: 'vinyl',
    name: 'Vinyl',
    folder: 'worlds/vinyl',
    text: "Name the notes of a tune from one close-up photo of a record's groove, by measuring its waves against a ruler. The clip is GPT-6.3 on twelve notes, missing one.",
    result: 'Not counted in the scores. GPT-6.3 got 94% and Fable got 33%.',
    video: true,
  },
  {
    id: 'longword',
    name: 'Longword',
    folder: 'worlds/longword',
    text: "Name the longest English word a keyboard rule allows, such as left hand only or changing hands on every letter. The letters are shuffled so the answer can't be remembered. The clip is GPT-6.3 on one shuffled keyboard.",
    result: 'Not counted in the scores. GPT-6.3 got 15 of 24 and Fable got 14 of 24.',
    video: true,
  },
  {
    id: 'timedreply',
    name: 'Timed Reply',
    folder: 'worlds/timedreply',
    text: "Make the whole reply take exactly 25 seconds, give or take one second. The request itself is timed. The clip is GPT-6.3's six replies at 4x speed.",
    result: 'Not counted in the scores. Nobody was on time: Fable answered too early and GPT-6.3 mostly took 44 to 55 seconds.',
    video: true,
  },
  {
    id: 'geoguesser',
    name: 'Geoguesser',
    folder: 'worlds/geoguesser',
    text: "GeoGuessr inside a house: name the country from one photo of a room in a real home, out of 51 (photos: Dollar Street by Gapminder, CC BY 4.0). The photo is a living room, kitchen or bedroom, with nobody in it. The clip is GPT-6.3 on six kitchens.",
    result: 'Not counted in the scores. GPT-6.3 got 11 of 18 and Fable got 10 of 18.',
    video: true,
  },
  {
    id: 'hotelreal',
    name: 'Hotel Room',
    href: 'https://www.tiktok.com/@super',
    text: 'Watch a real guest go round three hotel rooms and say what they take home and what they leave.',
    result: 'Not counted in the scores. GPT-6.3 and Fable got every item right in every run.',
    video: true,
  },
  {
    id: 'cottagebowl',
    name: 'Cottage Bowl',
    folder: 'worlds/cottagebowl',
    text: 'Put shuffled stills from a real cottage cheese bowl video back in order. Footage by @chelseasmessyapron, @cookingwithnoa and @ketorecipes on TikTok.',
    result: 'Not counted in the scores. On stills a fraction of a second apart, GPT-6.3 went 12/12 and Fable went 11/12.',
    video: true,
  },
  {
    id: 'cottagebowl3d',
    name: 'Cottage Bowl 3D',
    folder: 'worlds/cottagebowl3d',
    text: 'Walk a small 3D kitchen and cook a ticket of two cottage cheese bowls, seeing only the picture from where you stand.',
    result: 'Not counted in the scores. GPT-6.3 and Fable each got 1 kitchen of 6 right.',
    video: true,
  },
  {
    id: 'poker',
    name: 'Poker Showdown',
    folder: 'worlds/poker',
    text: 'Watch a televised poker hand with the cards hidden and call the winner.',
    result: 'GPT-6.3 got 100% and Fable got 75%.',
  },
  {
    id: 'backwards',
    name: 'Backwards',
    folder: 'worlds/backwards',
    text: 'Write Python code in reverse.',
    result: 'Helium Medium got 100%, Fable got 96%, and GPT-6.3 got 63%.',
  },
  {
    id: 'cups',
    name: 'Cups',
    folder: 'worlds/cups',
    text: 'Follow the ball under identical cups while two hands rapidly slide them around.',
    result: 'On the real tabletop rounds, GPT-6.3 went 3/3 and Fable got 2/3. On synthetic runs, GPT-6.3 got 67% and Fable got 63%.',
    video: true,
  },
];

export const fallbackSource = (world: WorldItem) =>
  world.video ? `/rl/runs/${world.id}.mp4` : `/rl/${world.id}.gif`;

export const firstSentence = (text: string) => {
  const cut = text.indexOf('. ');
  return cut < 0 ? text : text.slice(0, cut + 1);
};

export interface PickedClip {
  src: string;
  isVideo: boolean;
  modelName?: string;
  modelShort?: string;
  won?: boolean;
  clipCount: number;
}

export const pickRandomClip = (world: WorldItem): PickedClip => {
  const runs = envRuns[world.id] ?? {};
  const available = models
    .map((m) => ({ model: m, run: runs[m.slug] }))
    .filter((entry): entry is { model: ModelMeta; run: ModelEnvRun & { video: string } } => Boolean(entry.run?.video));

  if (available.length > 0) {
    const chosen = available[Math.floor(Math.random() * available.length)];
    return {
      src: chosen.run.video,
      isVideo: true,
      modelName: chosen.model.name,
      modelShort: chosen.model.short,
      won: chosen.run.won,
      clipCount: available.length,
    };
  }

  return {
    src: fallbackSource(world),
    isVideo: Boolean(world.video),
    clipCount: 0,
  };
};
