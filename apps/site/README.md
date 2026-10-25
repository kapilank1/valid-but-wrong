# Valid-But-Wrong project site

Static site for Cal Hacks judges. Next.js (App Router) + TypeScript + Tailwind, `output: "export"`. No backend and no tracking. Every figure is loaded from `public/data/` (copied from `results/` or written by the export script). The audit table at the bottom of the page lists each one with its source file.

## Run

From the repo root, on this machine (pnpm may need the OS certificate store because antivirus re-signs TLS):

```powershell
$env:NODE_USE_SYSTEM_CA = "1"
pnpm --dir apps/site install
pnpm --dir apps/site dev      # http://localhost:3001
```

## Build

```powershell
pnpm --dir apps/site test     # rounding and “copied JSON matches results/”
pnpm --dir apps/site build    # writes apps/site/out
```

`out/` is gitignored. Open `out/index.html` or serve the folder. If Windows reports `EBUSY` on `out`, a preview server still has that folder open; close it and build again.

## Regenerate the data

```powershell
uv run python scripts/export_site_data.py
```

That copies `results/detector_eval_r2.json`, `results/arms_race.json`, `results/trt_bench.json`, `results/trt_bench_battery.json`, `results/bench_summary.json`, and `results/edge_bench.json` into `public/data/`, and writes `facts.json`, `ses9_ppo.json`, and `ses9_bias.json`. The replays are SES-9, holdout seed 0: PPO armed at T+190 s, and a full-intensity bias at T+60 s, downsampled to about 2 Hz with alert edges kept. It does not modify `results/` or the detector.

## Deploy

Not deployed yet. Two options when you want it public:

- **Vercel.** Import the GitHub repo, set the root directory to `apps/site`, framework Next.js. `output: "export"` produces the static site. No environment variables.
- **GitHub Pages.** `pnpm --dir apps/site build`, then publish `apps/site/out`. For a project site (`https://<user>.github.io/valid-but-wrong/`) set `basePath` and `assetPrefix` in `next.config.ts` to `/valid-but-wrong` and rebuild. A user site (`https://<user>.github.io/`) does not need a base path.

Placeholders still open: team member names, the Devpost URL, the demo video URL, and a console screenshot at `public/images/console.png`.
