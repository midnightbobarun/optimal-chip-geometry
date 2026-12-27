import { defineConfig } from "vite";

export default defineConfig({
  // Relative asset paths so the build works from a GitHub Pages project
  // subpath (https://<user>.github.io/optimal-chip-geometry/) as well as
  // from a local dev server root.
  base: "./",
  server: { port: 5173 },
});
