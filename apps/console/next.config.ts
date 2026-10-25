import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // The repo (and the home dir above it) hold other lockfiles; pin tracing to this app.
  outputFileTracingRoot: process.cwd(),
  // Lint runs separately; a missing ESLint install should never block a demo build.
  eslint: { ignoreDuringBuilds: true },
  // A second build (e.g. one pointed at a public tunnel API) can live next to the dev server's .next without
  // clobbering it: NEXT_DIST_DIR=.next-public pnpm build && NEXT_DIST_DIR=.next-public pnpm exec next start -p 3001
  distDir: process.env.NEXT_DIST_DIR || ".next",
};

export default nextConfig;
