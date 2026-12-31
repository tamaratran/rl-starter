import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react-swc";

// Clips and pictures keep their address when they are re-filmed, and whimsicalbench.com lets
// browsers reuse a saved copy for four hours. Tagging each address in the page data with the
// file's own hash makes a changed file a new address.
const stamped = (): Plugin => ({
  name: "stamped-media",
  enforce: "pre",
  transform(code, id) {
    if (!/\/src\/data\/[^/]+\.json$/.test(id)) return;
    return code.replace(/"(\/rl\/[^"?\\]+\.(?:mp4|jpg|png|gif|webp))"/g, (whole, path) => {
      const file = `public${path}`;
      if (!existsSync(file)) return whole;
      return `"${path}?v=${createHash("md5").update(readFileSync(file)).digest("hex").slice(0, 8)}"`;
    });
  },
});

export default defineConfig({
  server: { port: 8080 },
  plugins: [stamped(), react()],
});
