import path from "node:path";
import type { NextConfig } from "next";

const api = process.env.API_URL ?? "http://127.0.0.1:8010";

const config: NextConfig = {
  distDir: process.env.NEXT_DIST_DIR ?? ".next", // the desktop app has its own build next to the development one
  outputFileTracingRoot: path.resolve(),
  devIndicators: false,
  // The browser only talks to this server; requests to /api are passed on to FastAPI.
  rewrites: async () => [{ source: "/api/:path*", destination: `${api}/api/:path*` }],
  experimental: { proxyTimeout: 180_000 }, // a rewrite by the local model can take a while
};

export default config;
