import { defineConfig } from "vite";

// Tauri loads ui/dist via relative paths; dev server on the Tauri default port.
export default defineConfig({
  base: "./",
  clearScreen: false,
  server: { port: 1420, strictPort: true },
  build: { outDir: "dist", target: "es2022", emptyOutDir: true },
});
