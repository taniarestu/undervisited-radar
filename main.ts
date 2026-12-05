// Undervisited Radar — rank Roblox games likely to pass 100k visits in 30 days.
//
// Model: logistic regression on per-game features, fitted on the 12 practice weeks.
//   features: log level (median last 3 active days), recent + full Theil-Sen slopes
//   of log(daily+1), log headroom to 100k, favorites ratio, session minutes,
//   consistency, log(days since release), young-game interactions (slope/level
//   when released <=2 days ago), and week climate (platform drift of established
//   games, eligible median growth, strong-growth share).
// Rank by P(breakout); pick games with P >= threshold, capped by the week's
// climate (viral 10, mid 4, cold 1, frozen 0). When no game clears, answer [].
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join, basename } from 'node:path';

export interface Params {
  threshold: number; // minimum P(breakout) to pick a game
  w: number[]; // logistic weights, aligned with features()
  b: number; // logistic intercept
}

// Weights fitted on the 12 practice weeks (logistic regression, L2 lambda=2,
// standardized features folded back to raw). Threshold + climate caps tuned
// leave-one-week-out: FULL 10/13 pass, avg 0.5855; LOWO 9/13 pass, avg 0.5669.
export const DEFAULTS: Params = {
  threshold: 0.12,
  w: [0.3350, 0.0150, 8.9544, 0.5815, 14.5565, 0.0315, 1.5743, -0.3014, -6.8222, 0.1506, 2.1703, 2.1558, 0.3480],
  b: -6.2089,
};

function median(a: number[]): number {
  if (a.length === 0) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Median pairwise slope: robust to a one-day spike (most pairs ignore it).
function theilSenSlope(y: number[]): number {
  const n = y.length;
  if (n < 2) return 0;
  const slopes: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) slopes.push((y[j] - y[i]) / (j - i));
  }
  return median(slopes);
}

export interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

// Week-level context: the platform climate shifts every game's odds. In a slow week
// (established games drifting down) even a good-looking game rarely breaks out.
export interface WeekCtx { estGrowth: number; eligGrowth: number; strongShare: number; }

// log growth of a game: last-3 median vs first-3 mean of active days.
function growthRatio(g: Game): number {
  const d = g.daily_visits;
  const n = d.length;
  const start = Math.max(0, n - Math.max(1, g.days_since_release));
  const act = d.slice(start);
  if (act.length === 0) return 0;
  const first = act.slice(0, Math.min(3, act.length)).reduce((a, v) => a + v, 0) / Math.min(3, act.length);
  const last = median(act.slice(-3));
  return Math.log((last + 1) / (first + 1));
}

export function weekContext(games: Game[]): WeekCtx {
  const est = games.filter((g) => g.visits >= 25000);
  const elig = games.filter((g) => g.visits < 25000);
  const estGrowth = median(est.map(growthRatio));
  const eligGrowth = median(elig.map(growthRatio));
  let strong = 0;
  for (const g of elig) {
    const d = g.daily_visits;
    const start = Math.max(0, d.length - Math.max(1, g.days_since_release));
    const logs = d.slice(start).map((v) => Math.log(v + 1));
    if (theilSenSlope(logs.slice(-7)) > 0.15) strong++;
  }
  return { estGrowth, eligGrowth, strongShare: elig.length ? strong / elig.length : 0 };
}

// Feature vector (raw, unstandardized; standardization is folded into the weights).
// 0 log(level+1)  1 recent slope (last 7 active days)  2 full slope  3 log(headroom)
// 4 favorites ratio  5 session minutes  6 consistency (last 7 days above median)
// 7 log(days since release)  8 recent slope if young (dsr<=2)  9 log(level) if young
// 10 platform drift (established games)  11 eligible median growth  12 strong-growth share.
export function features(g: Game, ctx: WeekCtx = { estGrowth: 0, eligGrowth: 0, strongShare: 0 }): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const start = Math.max(0, n - Math.max(1, g.days_since_release));
  const act = d.slice(start);
  const L = median(act.slice(-3));
  const logs = act.map((v) => Math.log(v + 1));
  const slopeF = theilSenSlope(logs);
  const slopeR = theilSenSlope(logs.slice(-7));
  const fav = g.visits > 0 ? g.favorites / g.visits : 0;
  const need = Math.max(1, (100000 - g.visits) / 30);
  const head = L / need;
  const sorted = [...act].sort((a, b) => a - b);
  const med = sorted.length ? sorted[sorted.length >> 1] : 0;
  const last7 = d.slice(-7);
  const cons = last7.filter((v) => v > med).length / 7;
  const young = g.days_since_release <= 2 ? 1 : 0;
  return [
    Math.log(L + 1),
    slopeR,
    slopeF,
    Math.log(Math.max(head, 0.01)),
    fav,
    g.avg_session_min,
    cons,
    Math.log(Math.max(1, g.days_since_release)),
    slopeR * young,
    Math.log(L + 1) * young,
    ctx.estGrowth,
    ctx.eligGrowth,
    ctx.strongShare,
  ];
}

// P(breakout) from the fitted logistic model.
export function scoreGame(g: Game, p: Params, ctx: WeekCtx = { estGrowth: 0, eligGrowth: 0, strongShare: 0 }): number {
  const f = features(g, ctx);
  let z = p.b;
  for (let i = 0; i < f.length; i++) z += p.w[i] * f[i];
  return 1 / (1 + Math.exp(-z));
}

export function rankSnapshot(snap: { games: Game[] }, p: Params = DEFAULTS): string[] {
  const ctx = weekContext(snap.games);
  // Climate cap: how many picks this week can plausibly hold. Quiet weeks have
  // 2-4 breakouts, so a long list only dilutes the score; a cold week (established
  // games drifting down) has none at all. Thresholds sit in the gaps between the
  // practice weeks' climates (quiet -0.12..+0.02, viral +0.29, none -0.23..-0.28).
  const cap = ctx.estGrowth >= 0.15 ? 10 : ctx.estGrowth >= -0.1 ? 4 : ctx.estGrowth >= -0.18 ? 1 : 0;
  const scored: { id: string; s: number }[] = [];
  for (const g of snap.games) {
    if (g.visits >= 25000) continue; // not eligible
    const prob = scoreGame(g, p, ctx);
    if (prob >= p.threshold) scored.push({ id: g.id, s: prob });
  }
  scored.sort((a, b) => b.s - a.s || (a.id < b.id ? -1 : 1));
  return scored.slice(0, cap).map((x) => x.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const files = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
  if (files.length === 0) return;
  const file = files[0];
  const id = basename(file, '.in');
  const snap = JSON.parse(readFileSync(join(inDir, file), 'utf8'));
  const ranked = rankSnapshot(snap);
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }) + '\n');
}

const isMain = process.argv[1] === fileURLToPath(import.meta.url);
if (isMain) main();
