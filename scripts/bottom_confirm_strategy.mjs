// Strategy-level part of the pre-registered test (output/bottom_confirm/预注册.md): every signal set written by
// bottom_confirm.py, plus timing shifts of the main signals, run through the strategy- backtest engine for two configs
// (tracked Exeter and c94), then criteria S2-S5.
//
//   STRATEGY_DIR=../strategy- node scripts/bottom_confirm_strategy.mjs
//   BC_OUT=bottom_drawdown ... runs the same on output/bottom_drawdown/ (bottom_drawdown.py)
//
// STRATEGY_DIR must be a strategy- checkout with public/custom-inputs.json restored
// (node scripts/build-pages.mjs --restore-only). S1 (the five criteria) is check.mjs in that repository:
//   node scripts/robustness/check.mjs --settings <cfg> --gfsi <B0.json> --candidate-gfsi <Tp.json>
// with the event files written here to output/bottom_confirm/events/.
import {Worker, isMainThread, parentPort} from 'node:worker_threads';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {availableParallelism} from 'node:os';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const DIR = resolve(process.env.STRATEGY_DIR ?? '../strategy-') + '/';
const OUT = new URL(`../output/${process.env.BC_OUT ?? 'bottom_confirm'}/`, import.meta.url);
const SPLIT = '2016-10-21', REV = '0'.repeat(40), THROUGH = '2026-12-11';
const {loadEngine, run, summary, clone} = await import(pathToFileURL(DIR + 'scripts/robustness/lib.mjs').href);

function configs() {
  const T = JSON.parse(readFileSync(DIR + 'tracking/config.json', 'utf8')).custom;
  const rule = (c, id) => c.rules.find(r => r.id === id);
  const tracked = clone(T);
  // c94: 设置 11 (tracked + revisionZeroGateReleaseEnabled) + vix反转 34 天 + 黄点 TDC 53 + 动量回看投票 + GFSI 优先级 94
  const c94 = clone(T); c94.revisionZeroGateReleaseEnabled = true;
  rule(c94, 'triangle').days = 34; rule(c94, 'yellow').unlock.tdcThreshold = 53;
  c94.momentum.lookbackVote = true; rule(c94, 'gfsi').priority = 94;
  return {tracked, c94};
}
const gfsi = events => ({sourceRevision: REV, through: THROUGH, events: Object.fromEntries(events.filter(d => d >= '2010').map(d => [d, true]))});

if (!isMainThread) {
  const C = loadEngine({}), CF = configs();
  parentPort.on('message', ({i, cfg, events}) => {
    try {
      const s = summary(run(C, CF[cfg], {gfsi: gfsi(events)}), SPLIT);
      parentPort.postMessage({i, s: {cagr: s.full.cagr, mdd: s.full.mdd, sharpe: s.full.sharpe, from: s.full.mddWindow[0], to: s.full.mddWindow[1], sharpeA: s.A.sharpe, sharpeB: s.B.sharpe}});
    } catch (e) { parentPort.postMessage({i, error: e.message}); }
  });
} else {
  const sets = JSON.parse(readFileSync(new URL('signals_all.json', OUT), 'utf8'));
  const main = Object.fromEntries(sets.filter(s => s.family === 'main').map(s => [s.rule, s.dates]));
  mkdirSync(new URL('events/', OUT), {recursive: true});
  for (const [rule, dates] of Object.entries(main)) writeFileSync(new URL(`events/${rule}.json`, OUT), JSON.stringify(gfsi(dates)));
  // the market calendar for timing shifts
  const D = JSON.parse(readFileSync(DIR + 'public/custom-inputs.json', 'utf8')).dates, pos = new Map(D.map((d, i) => [d, i]));
  const jobs = [];
  const add = (family, variant, rule, events) => { for (const cfg of ['tracked', 'c94']) jobs.push({family, variant, rule, cfg, events}); };
  for (const s of sets) add(s.family, s.variant, s.rule, s.dates);
  for (const [rule, dates] of Object.entries(main)) {
    const inSample = dates.filter(d => d >= '2010' && pos.has(d));
    for (const k of [-3, -2, -1, 1, 2, 3]) {
      add('shift', `all${k > 0 ? '+' : ''}${k}`, rule, inSample.map(d => D[pos.get(d) + k]));
      for (const d of inSample) add('shift', `${d}${k > 0 ? '+' : ''}${k}`, rule, inSample.map(x => x === d ? D[pos.get(x) + k] : x));
    }
  }
  const N = Number(process.env.WORKERS ?? availableParallelism()), res = new Array(jobs.length);
  let next = 0, done = 0;
  const ws = Array.from({length: N}, () => new Worker(new URL(import.meta.url)));
  await Promise.all(ws.map(w => new Promise(ok => {
    const feed = () => { if (next >= jobs.length) { w.off('message', on); return ok(); } const i = next++; w.postMessage({i, cfg: jobs[i].cfg, events: jobs[i].events}); };
    const on = m => { res[m.i] = m; if (++done % 100 === 0) process.stderr.write(`\r${done}/${jobs.length}`); feed(); };
    w.on('message', on); feed();
  })));
  await Promise.all(ws.map(w => w.terminate()));
  const rows = jobs.map((j, i) => ({family: j.family, variant: j.variant, rule: j.rule, cfg: j.cfg, ...(res[i].s ?? {error: res[i].error})}));
  const bad = rows.filter(r => r.error);
  if (bad.length) throw new Error(`${bad.length} backtests failed, e.g. ${bad[0].error}`);
  const cols = ['family', 'variant', 'rule', 'cfg', 'cagr', 'mdd', 'sharpe', 'from', 'to', 'sharpeA', 'sharpeB'];
  writeFileSync(new URL('strategy.csv', OUT), [cols.join(','), ...rows.map(r => cols.map(c => typeof r[c] === 'number' ? +r[c].toFixed(5) : r[c]).join(','))].join('\n') + '\n');

  // criteria S2-S5 (S1 is check.mjs); all thresholds as written in 预注册.md
  const pick = (f, rule, cfg) => rows.filter(r => f(r.family) && r.rule === rule && r.cfg === cfg);
  const min = xs => Math.min(...xs.map(r => r.mdd)), med = xs => { const s = xs.map(r => r.cagr).sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  const p = x => (x * 100).toFixed(1);
  const crit = [];
  for (const cfg of ['tracked', 'c94']) {
    const b0 = pick(f => f === 'main', 'B0', cfg)[0];
    const W0 = pick(f => f === 'win', 'B0', cfg), DL0 = pick(f => f === 'data' || f === 'loo', 'B0', cfg), SH0 = pick(f => f === 'shift', 'B0', cfg);
    for (const rule of Object.keys(main)) {
      const m = pick(f => f === 'main', rule, cfg)[0];
      const W = pick(f => f === 'win', rule, cfg), DL = pick(f => f === 'data' || f === 'loo', rule, cfg);
      const SH = pick(f => f === 'shift', rule, cfg), P = pick(f => f === 'param', rule, cfg);
      const worst = xs => xs.reduce((a, r) => r.mdd < a.mdd ? r : a);
      crit.push({cfg, rule, cagr: p(m.cagr), mdd: p(m.mdd), sharpe: m.sharpe.toFixed(3),
        S2_worst: p(min(W)), S2_worst_B0: p(min(W0)), S2_median_cagr: p(med(W)), S2_median_cagr_B0: p(med(W0)), S2_windows_below_45: W.filter(r => r.mdd < -0.45).length,
        S2: min(W) >= min(W0) - 1e-9 && med(W) >= med(W0) - 0.02,
        S3_worst: p(min(DL)), S3_worst_B0: p(min(DL0)), S3_at: worst(DL).variant, S3: min(DL) >= min(DL0) - 1e-9,
        S4_worst: p(min(SH)), S4_worst_B0: p(min(SH0)), S4_at: worst(SH).variant, S4: min(SH) >= min(SH0) - 1e-9,
        S5_worst: P.length ? p(min(P)) : '', S5_at: P.length ? worst(P).variant : '', S5_floor: p(b0.mdd - 0.065), S5_median_cagr: P.length ? p(med(P)) : '', S5_cagr_floor: p(b0.cagr - 0.02),
        S5: P.length ? min(P) >= b0.mdd - 0.065 - 1e-9 && med(P) >= b0.cagr - 0.02 - 1e-9 : ''});
    }
  }
  const ck = Object.keys(crit[0]);
  writeFileSync(new URL('strategy_criteria.csv', OUT), [ck.join(','), ...crit.map(r => ck.map(k => r[k]).join(','))].join('\n') + '\n');

  // descriptive: the live period after the frozen panel (2026-10-22 ->), replayed on the stored daily extension with
  // the live vix-reversal series (the frozen one stops earlier and would freeze the targets)
  const live = JSON.parse(readFileSync(DIR + 'public/daily-live.json', 'utf8'));
  const {frozenInputs} = await import(pathToFileURL(DIR + 'scripts/robustness/lib.mjs').href);
  const I = frozenInputs(), vix = live.vixTermRelease?.through > I.vix.through ? live.vixTermRelease : I.vix;
  const C = loadEngine({}), CF = configs(), rep = [];
  for (const [rule, dates] of Object.entries(main)) for (const cfg of ['tracked', 'c94']) {
    const data = C.extendInputs(I.panel, live.customHistory, I.rates, vix, CF[cfg], gfsi(dates), I.bb, I.rz);
    const H = C.run(data, {...CF[cfg], end: data.meta.end}).history, i0 = H.findIndex(p => p.date >= '2026-10-22');
    let pk = 0, mdd = 0; for (const p of H.slice(i0)) { pk = Math.max(pk, p.nav); mdd = Math.min(mdd, p.nav / pk - 1); }
    rep.push({rule, cfg, signal: dates.filter(d => d > '2026-10-22').join(' '), from: H[i0].date, to: H.at(-1).date, nav: (H.at(-1).nav / H[i0].nav).toFixed(3), mdd: p(mdd)});
  }
  writeFileSync(new URL('live_replay.csv', OUT), ['rule,cfg,signal,from,to,nav,mdd', ...rep.map(r => Object.values(r).join(','))].join('\n') + '\n');
  console.table(rep);
  console.log(`\n${rows.length} backtests`); console.table(crit.map(r => ({cfg: r.cfg, rule: r.rule, cagr: r.cagr, mdd: r.mdd, S2: r.S2, S3: r.S3, S4: r.S4, S5: r.S5})));
}
