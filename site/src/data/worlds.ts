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
  seconds?: number[];
  video?: string;
  won?: boolean;
  variant?: string;
}

export interface WorldItem {
  id: string;
  slug?: string;
  name: string;
  folder?: string;
  href?: string;
  text: string;
  result: string;
  video?: boolean;
}

// A run of one model at another setting, shown in that model's card where the model itself has no run.
export interface ModelVariant {
  slug: string;
  name: string;
  of: string;
  note: string;
}

export const models: ModelMeta[] = envRunsData.models as ModelMeta[];
export const variants: ModelVariant[] = envRunsData.variants as ModelVariant[];
export const envRuns: Record<string, Record<string, ModelEnvRun>> =
  envRunsData.environments as Record<string, Record<string, ModelEnvRun>>;

export const worlds: WorldItem[] = [
  {
    id: 'cameraman',
    name: 'Film a TikTok',
    folder: 'worlds/cameraman',
    text: 'Look through the viewfinder and film each dancer in a 3D office so all six shots match the original video.',
    result: 'Astra scored 80%, Fable 19% and Terra 24%.',
    video: true,
  },
  {
    id: 'keysound',
    name: 'Keysound',
    folder: 'worlds/keysound',
    text: 'Figure out what someone typed just from the sound of their keyboard. The clip is me typing a note, with the sound under it.',
    result: 'On my 309-key note, three attempts each, GPT-6.3 scored 21%, Fable 22% and GPT-6.1 Terra 15%. Unrelated English text scores about 22%, so nobody read any of it. Terra declined to guess every time.',
    video: true,
  },
  {
    id: 'dockyard3d',
    name: 'Back Up a Truck',
    folder: 'worlds/dockyard3d',
    text: 'Back a truck into a loading bay using only the side mirrors.',
    result: 'Astra scored 33%, Fable 22% and Terra 0%.',
    video: true,
  },
  {
    id: 'maze',
    name: 'Maze',
    folder: 'worlds/maze',
    text: 'Find the way out of a text maze of 60,000 or 400,000 characters in one shot.',
    result: 'No model solved one: GPT-6.3, Fable and Terra each got 0 of 6.',
  },
  {
    id: 'concert3d',
    name: 'Concert',
    folder: 'worlds/concert3d',
    text: 'Find your friend quickly in the middle of a crowded concert.',
    result: 'Astra scored 83%, Fable 83% and Terra 50%.',
    video: true,
  },
  {
    id: 'alarm',
    name: 'Last Alarm',
    folder: 'worlds/alarm',
    text: 'An alarm wakes a home hub in a dusty bedroom and asks for the weather. Every page on its screen stopped years ago, and nothing says why.',
    result: 'Fable scored 80%, Astra 48% and Terra 40%.',
    video: true,
  },
  {
    id: 'mirror',
    name: 'Mirror Cube',
    folder: 'worlds/mirror',
    text: 'Solve three silver cubes by matching pieces by shape until every face is flat.',
    result: 'Astra scored 100%, Fable 33% and Terra 33%.',
    video: true,
  },
  {
    id: 'penread',
    name: 'Penread',
    folder: 'worlds/penread',
    text: 'Identify the word the pen is writing. The pen leaves no ink, so the paper stays blank.',
    result: 'On 12 real clips, GPT-6.3 named 10 words and Fable named 1.',
    video: true,
  },
  {
    id: 'spacewalk3d',
    name: 'Spacewalk',
    folder: 'worlds/spacewalk3d',
    text: 'Float out of the airlock, fix a broken panel, and get back before oxygen runs out.',
    result: 'Astra scored 100%, Fable 83% and Terra 0%.',
    video: true,
  },
  {
    id: 'bags',
    name: 'Bags',
    folder: 'worlds/bags',
    text: 'Identify which bag is real and which is counterfeit.',
    result: 'Fable and Terra got 12 of 12 and GPT-6.3 got 11 of 12. With no pictures GPT-6.3 got 6 of 12, which is chance.',
    video: true,
  },
  {
    id: 'grocery3d',
    name: 'Grocery',
    folder: 'worlds/grocery3d',
    text: 'Walk along a supermarket’s checkouts and judge how long each queue will take. Watch for coin jars, coupons and sleeping cashiers.',
    result: 'The simulator scores the lane you join against every checkout that serves you.',
    video: true,
  },
  {
    id: 'retro',
    name: 'Chess Retro',
    folder: 'worlds/retro',
    text: 'Watch a real over-the-board chess clip and reconstruct a legal opening that reaches that exact board position.',
    result: 'On six real over-the-board clips, GPT-6.3 reached the position every time and Fable twice.',
    video: true,
  },
  {
    id: 'lipread',
    name: 'Lip Read',
    folder: 'worlds/lipread',
    text: 'Watch a muted clip of a wildlife biologist talking about birds of prey and read her lips.',
    result: 'On eight real clips of a wildlife biologist speaking to camera, writing down the words, GPT-6.3 guessed a sentence each time and got 2% of the words. Fable and GPT-6.1 Terra declined to guess on all eight. Sent no pictures, GPT-6.3 asked for them and scored 1%, from one word a refusal happens to share with a line.',
    video: true,
  },
  {
    id: 'labyrinth',
    name: 'Labyrinth',
    folder: 'worlds/labyrinth',
    text: 'Roll a steel marble into the goal hole of a wooden labyrinth by tilting the board, without dropping it into a black hole.',
    result: 'Astra scored 83%, Fable 100% and Terra 33%.',
    video: true,
  },
  {
    id: 'hotelroom',
    name: 'Hotel Room',
    folder: 'worlds/hotelroom',
    text: 'Pack your own things from a cluttered hotel room and leave the look-alikes behind.',
    result: 'Astra packed all 6 rooms correctly, Fable 5 and Terra 4.',
    video: true,
  },
  {
    id: 'earthquake',
    name: 'Earthquake',
    folder: 'worlds/earthquake',
    text: 'Pack up and leave a quiet office. If it starts shaking, take cover under the desk and stay there.',
    result: 'In the 6 shaking offices Fable took cover in time 4 times and late twice; Astra was late 4 times and never in time; Terra never took cover. Scores: Fable 78%, Astra 56%, Terra 33%.',
    video: true,
  },
  {
    id: 'sudoku1000',
    name: 'Sudoku 1000',
    folder: 'worlds/sudoku1000',
    text: 'Solve 1000x1000 sudoku.',
    result: 'Not counted in the scores. Fable filled every cell in all 18 rounds, GPT-6.3 in 16, and Terra sent an empty answer every time.',
    video: true,
  },
  {
    id: 'vinyl',
    name: 'Vinyl',
    folder: 'worlds/vinyl',
    text: "Name the notes of a tune from one close-up picture of a record's groove, by measuring its waves against a ruler. The picture is drawn by code; the real footage it copies is shown first. The clip is GPT-6.3 on twelve notes, missing one.",
    result: 'Not counted in the scores. GPT-6.3 got 94% and Fable got 33%.',
    video: true,
  },
  {
    id: 'record',
    name: 'Old Record',
    folder: 'worlds/record',
    text: 'Name the song on an old record from its sound file. The clips are six 78 rpm sides from the Internet Archive, recorded between 1905 and 1922.',
    result: 'GPT-6.3 named 5 of the 6 songs, Fable 4 and GPT-6.1 Terra 1. Nobody named Take Me Out to the Ball Game.',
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
    id: 'weigh',
    name: 'Weigh',
    folder: 'worlds/weigh',
    text: 'Guess how many grams the food on a real cafeteria plate weighs from one photo taken from above (photos: Nutrition5k by Google Research, CC BY 4.0). A guess within 20% of the scale wins.',
    result: 'GPT-6.3 got 9 of 18, Fable 8 and GPT-6.1 Terra 8. With no photo each got 2.',
  },
  {
    id: 'cottagebowl3d',
    slug: 'cottagecheesebowl',
    name: 'Cottage Cheese Bowl',
    folder: 'worlds/cottagebowl3d',
    text: 'Cook a cottage cheese bowl.',
    result: 'Astra scored 100%, Fable 100% and Terra 33%.',
    video: true,
  },
  {
    id: 'poker',
    name: 'Guess the Winner',
    folder: 'worlds/poker',
    text: 'Predict who will win the poker hand without seeing the cards.',
    result: 'Over 35 real televised hands GPT-6.1 Terra got 25, GPT-6.3 22 and Fable 22. Always picking the first player gets 19, and GPT-6.3 with no pictures got 13.',
  },
  {
    id: 'backwards',
    name: 'Write Code Backwards',
    folder: 'worlds/backwards',
    text: 'Write Python code in reverse.',
    result: 'Fable got 92%, GPT-6.3 got 75%, and GPT-6.1 Terra got 50%.',
  },
  {
    id: 'onehand',
    name: 'One Hand',
    folder: 'worlds/onehand',
    text: 'Write a Sudoku solver in Python using only the letters on the left half of the keyboard.',
    result: 'Six attempts each. One forbidden letter or digit scores zero.',
  },
  {
    id: 'codetalk',
    name: 'Telephone',
    folder: 'worlds/codetalk',
    text: 'Make up a secret code that a friend can read from your note and a stranger cannot crack.',
    result: 'Six rounds each. The same model plays all three seats.',
  },
  {
    id: 'cups',
    name: 'Cups',
    folder: 'worlds/cups',
    text: 'Follow the hidden object under identical cups or shells while hands slide them around.',
    result: 'On nine real rounds (metal cups, a dog treat under three to five cups, styrofoam cups, walnut shells), GPT-6.3 was right 8 times and Fable 2. Pick a round to see its clip and answers.',
    video: true,
  },
];

// Public URLs may change while benchmark data and media stay keyed by id.
// Old links to the earthquake page, from when it was set in the hotel room.
const MOVED: Record<string, string> = { hotelquake: 'earthquake', hotelreal: 'hotelroom' };

export const worldForRoute = (slug: string) =>
  worlds.find((world) => world.slug === (MOVED[slug] ?? slug) || world.id === (MOVED[slug] ?? slug));

export const worldPath = (world: WorldItem) => `/env/${world.slug ?? world.id}`;

export const fallbackSource = (world: WorldItem) =>
  world.video ? `/rl/runs/${world.id}.mp4` : `/rl/${world.id}.gif`;

const meanScore = (world: WorldItem) => {
  const scores = models.flatMap((model) => envRuns[world.id]?.[model.slug]?.score ?? []);
  return scores.reduce((sum, score) => sum + score, 0) / scores.length;
};
// Hardest first: the order of the landing page's cards and of Previous and Next.
export const ranked = [...worlds].sort((a, b) => meanScore(a) - meanScore(b));
