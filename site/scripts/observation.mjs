// One isolated headless renderer for a benchmark process. No server or external requests.
import { createInterface } from 'node:readline';
import { chromium } from 'playwright-core';
import { build } from 'vite';

const bundle = await build({
  configFile: false,
  logLevel: 'error',
  build: {
    write: false,
    lib: { entry: 'src/observation.ts', name: 'observation', formats: ['iife'] },
  },
});
const browser = await chromium.launch({
  channel: 'chrome',
  // GTAOPass builds its denoising texture with Math.random on startup.
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--js-flags=--random-seed=42'],
});
try {
  const page = await browser.newPage();
  await page.route('**/*', (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/') return route.fulfill({ contentType: 'text/html', body: '<!doctype html>' });
    if (/^\/rl\/scenes\/[\w/-]+\.(jpg|hdr|json|glb|png|webp)$/.test(path)) return route.fulfill({ path: 'public' + path });
    return route.abort();
  });
  await page.goto('http://observation.localhost/');
  await page.addScriptTag({ content: bundle[0].output[0].code });
  const lines = createInterface({ input: process.stdin });
  for await (const line of lines) {
    const png = await page.evaluate((frame) => window.observation.draw(frame), JSON.parse(line));
    process.stdout.write(png + '\n');
  }
} finally {
  await browser.close();
}
