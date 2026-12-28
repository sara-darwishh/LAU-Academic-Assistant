import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  // "npm run dev" serves the page; questions go to the Python server.
  server: { proxy: { "/ask": api, "/plan": api, "/simulate": api, "/rules": api } },
  test: { environment: "jsdom", globals: true },
});
