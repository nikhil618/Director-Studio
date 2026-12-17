/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendUrl = process.env.DS_BACKEND_URL?.trim() || "http://127.0.0.1:8790";

// Node 25+ defines its own global localStorage, which is undefined without
// --localstorage-file and hides jsdom's storage in tests. Turn it off where
// this Node knows the flag.
const testExecArgv = process.allowedNodeEnvironmentFlags.has("--experimental-webstorage")
  ? ["--no-experimental-webstorage"]
  : [];

export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    allowedHosts: true,
    proxy: {
      "/api": {
        target: backendUrl,
        changeOrigin: true,
      },
    },
  },
  test: {
    execArgv: testExecArgv,
  },
});

