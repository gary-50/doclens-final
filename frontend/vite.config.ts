import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "/static/",
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8010",
      "/storage": "http://127.0.0.1:8010"
    }
  }
});
