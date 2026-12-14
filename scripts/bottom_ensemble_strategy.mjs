// Strategy-level part of the pre-registered ensemble test (output/bottom_ensemble/预注册.md): every signal set written
// by bottom_ensemble.py, timing shifts of the main sets, and a run without GFSI, through the strategy- engine with the
// user's 设置_12 (decision config); main sets also with the tracked Exeter config and c94 (information only).
//
//   node scripts/strategy_gfsi_weights.mjs <scratch strategy- copy>          (once; adds weighted GFSI events)
//   STRATEGY_DIR=<scratch strategy- copy> SETTINGS=<设置_12.json> node scripts/bottom_ensemble_strategy.mjs
//
// The copy needs public/custom-inputs.json restored (node scripts/build-pages.mjs --restore-only). S1 (five criteria)
// is check.mjs in that copy with --settings <设置_12.json> --gfsi events/B0.json --candidate-gfsi events/<rule>.json.
import {Worker, isMainThread, parentPort} from 'node:worker_threads';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {availableParallelism} from 'node:os';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const DIR = resolve(process.env.STRATEGY_DIR ?? '../strategy-') + '/';
const OUT = new URL('../output/bottom_ensemble/', import.meta.url);
const SPLIT = '2016-10-21', REV = '0'.repeat(40), THROUGH = '2026-12-11', GAP = 60;
const {loadEngine, run, summary, clone, readSettings} = await import(pathToFileURL(DIR + 'scripts/robustness/lib.mjs').href);
if (!readFileSync(DIR + 'public/custom-backtest.js', 'utf8').includes('gfsiWeighted(')) throw new Error('run strategy_gfsi_weights.mjs on STRATEGY_DIR first');

function configs() {
  const T = JSON.parse(readFileSync(DIR + 'tracking/config.json', 'utf8')).custom, rule = (c, id) => c.rules.find(r => r.id === id);
  const s12 = readSettings(process.env.SETTINGS), tracked = clone(T), c94 = clone(T);
  c94.revisionZeroGateReleaseEnabled = true; rule(c94, 'triangle').days = 34; rule(c94, 'yellow').unlock.tdcThreshold = 53;
  c94.momentum.lookbackVote = true; rule(c94, 'gfsi').priority = 94;
  const off = clone(s12); rule(off, 'gfsi').action = 'ignore';
  return {s12, tracked, c94, off};
}
// the strategy calendar: an event on a day the strategy does not trade moves to its next trading day
const CAL = JSON.parse(readFileSync(DIR + 'public/custom-inputs.json', 'utf8')).dates, POS = new Map(CAL.map((d, i) => [d, i]));
const onCal = d => POS.has(d) || d > CAL.at(-1) ? d : CAL.find(x => x > d);  // days after the panel are kept for the live replay
function gfsi(set) {
  const ev = {}, w = {};
  set.dates.forEach((d0, i) => {
    const d = onCal(d0); if (!d || d < '2010') return;
    ev[d] = true; if (set.weights) w[d] = (w[d] ?? 0) + set.weights[i];
  });
  return {sourceRevision: REV, through: THROUGH, events: ev,
    ...(set.weights ? {weights: w, minLevel: set.minLevel ?? 0, onlyIfNotLower: set.onlyIfNotLower === true} : {})};
}
const withDays = (cfg, days) => { if (!days) return cfg; const c = clone(cfg); c.rules.find(r => r.id === 'gfsi').days = days; return c; };

if (!isMainThread) {
  const C = loadEngine({}), CF = configs();
  parentPort.on('message', ({i, cfg, set, exposure}) => {
    try {
      const res = run(C, withDays(CF[cfg], set.days), {gfsi: gfsi(set)}), s = summary(res, SPLIT);
      const ex = exposure ? Object.entries(res.details.points).map(([d, p]) => [d, p.targetExposure]) : null;
      parentPort.postMessage({i, s: {cagr: s.full.cagr, mdd: s.full.mdd, sharpe: s.full.sharpe, from: s.full.mddWindow[0], to: s.full.mddWindow[1], sharpeA: s.A.sharpe, sharpeB: s.B.sharpe}, ex});
    } catch (e) { parentPort.postMessage({i, error: e.message}); }
  });
} else {
  const sets = JSON.parse(readFileSync(new URL('signals_all.json', OUT), 'utf8'));
  const main = Object.fromEntries(sets.filter(s => s.family === 'main').map(s => [s.rule, s]));
  const RULES = Object.keys(main);
  mkdirSync(new URL('events/', OUT), {recursive: true});
  for (const [r, s] of Object.entries(main)) writeFileSync(new URL(`events/${r}.json`, OUT), JSON.stringify(gfsi(s)));
  const moved = new Set(sets.flatMap(s => s.dates.filter(d => d >= '2010' && d <= CAL.at(-1) && !POS.has(d))));
  console.log(`event dates not on the strategy calendar (moved to the next trading day): ${[...moved].sort().join(' ') || 'none'}`);

  const jobs = [], add = (family, variant, rule, cfg, set, exposure = false) => jobs.push({family, variant, rule, cfg, set, exposure});
  for (const s of sets) add(s.family, s.variant, s.rule, 's12', s, s.family === 'main');
  add('off', 'off', 'none', 'off', {dates: []}, true);
  for (const r of RULES) for (const cfg of ['tracked', 'c94']) add('info', cfg, r, cfg, main[r]);
  // timing shifts on the strategy calendar: all signals, and each decline (signals <= 60 trading days apart)
  for (const r of RULES) {
    const s = main[r], ds = s.dates.map(onCal).filter(d => d && d >= '2010' && POS.has(d)), ix = ds.map(d => POS.get(d));
    const ep = []; ix.forEach((x, j) => ep.push(j && x - ix[j - 1] <= GAP ? ep[j - 1] : j));
    const shifted = (k, which) => ({...s, dates: ds.map((d, j) => which(j) ? CAL[Math.min(CAL.length - 1, Math.max(0, ix[j] + k))] : d)});
    for (const k of [-3, -2, -1, 1, 2, 3]) {
      add('shift', `all${k > 0 ? '+' : ''}${k}`, r, 's12', shifted(k, () => true));
      for (const e of new Set(ep)) add('shift', `${ds[e]}${k > 0 ? '+' : ''}${k}`, r, 's12', shifted(k, j => ep[j] === e));
    }
  }
  const N = Number(process.env.WORKERS ?? availableParallelism()), res = new Array(jobs.length);
  let next = 0, done = 0;
  const ws = Array.from({length: N}, () => new Worker(new URL(import.meta.url)));
  await Promise.all(ws.map(w => new Promise(ok => {
    const feed = () => { if (next >= jobs.length) { w.off('message', on); return ok(); } const i = next++; const j = jobs[i]; w.postMessage({i, cfg: j.cfg, set: j.set, exposure: j.exposure}); };
    const on = m => { res[m.i] = m; if (++done % 100 === 0) process.stderr.write(`\r${done}/${jobs.length}`); feed(); };
    w.on('message', on); feed();
  })));
  await Promise.all(ws.map(w => w.terminate()));
  const bad = res.filter(r => r.error);
  if (bad.length) throw new Error(`${bad.length} backtests failed, e.g. ${bad[0].error}`);
  const rows = jobs.map((j, i) => ({family: j.family, variant: j.variant, rule: j.rule, cfg: j.cfg, ...res[i].s}));
  const cols = ['family', 'variant', 'rule', 'cfg', 'cagr', 'mdd', 'sharpe', 'from', 'to', 'sharpeA', 'sharpeB'];
  writeFileSync(new URL('strategy.csv', OUT), [cols.join(','), ...rows.map(r => cols.map(c => typeof r[c] === 'number' ? +r[c].toFixed(5) : r[c]).join(','))].join('\n') + '\n');

  // R: days whose target exposure is below the run without GFSI
  const exOf = f => new Map(res[jobs.findIndex(f)].ex), off = exOf(j => j.family === 'off');
  const red = RULES.map(r => {
    const ex = exOf(j => j.family === 'main' && j.rule === r), days = [];
    for (const [d, x] of ex) if (x < off.get(d) - 1e-9) days.push([d, x, off.get(d)]);
    return {rule: r, days: days.length, worst_gap: days.length ? Math.min(...days.map(([, x, o]) => x - o)).toFixed(2) : '0',
      first: days[0]?.[0] ?? '', last: days.at(-1)?.[0] ?? '', list: days.map(([d, x, o]) => `${d}:${x.toFixed(2)}<${o.toFixed(2)}`).join(' ')};
  });
  writeFileSync(new URL('reduction.csv', OUT), ['rule,days,worst_gap,first,last,list', ...red.map(r => [r.rule, r.days, r.worst_gap, r.first, r.last, r.list].join(','))].join('\n') + '\n');

  // criteria S2-S5 and R against B0, all in 设置_12
  const pick = (f, rule) => rows.filter(r => r.cfg === 's12' && f(r.family) && r.rule === rule);
  const min = xs => Math.min(...xs.map(r => r.mdd)), med = xs => { const s = xs.map(r => r.cagr).sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  const worst = xs => xs.reduce((a, r) => r.mdd < a.mdd ? r : a), p = x => (x * 100).toFixed(1);
  const b0 = pick(f => f === 'main', 'B0')[0], W0 = pick(f => f === 'win', 'B0'), DL0 = pick(f => f === 'data' || f === 'loo', 'B0'), SH0 = pick(f => f === 'shift', 'B0');
  const R0 = red.find(r => r.rule === 'B0').days;
  const crit = RULES.map(rule => {
    const m = pick(f => f === 'main', rule)[0], W = pick(f => f === 'win', rule), DL = pick(f => f === 'data' || f === 'loo', rule);
    const SH = pick(f => f === 'shift', rule), P = pick(f => f === 'param', rule), R = red.find(r => r.rule === rule).days;
    return {rule, cagr: p(m.cagr), mdd: p(m.mdd), sharpe: m.sharpe.toFixed(3), R_days: R, R_B0: R0, R: R <= R0,
      S2_worst: p(min(W)), S2_worst_B0: p(min(W0)), S2_median_cagr: p(med(W)), S2_median_cagr_B0: p(med(W0)), S2_windows_below_45: W.filter(r => r.mdd < -0.45).length,
      S2: min(W) >= min(W0) - 1e-9 && med(W) >= med(W0) - 0.02,
      S3_worst: p(min(DL)), S3_worst_B0: p(min(DL0)), S3_at: worst(DL).variant, S3: min(DL) >= min(DL0) - 1e-9,
      S4_worst: p(min(SH)), S4_worst_B0: p(min(SH0)), S4_at: worst(SH).variant, S4: min(SH) >= min(SH0) - 1e-9,
      S5_worst: P.length ? p(min(P)) : '', S5_at: P.length ? worst(P).variant : '', S5_floor: p(b0.mdd - 0.065), S5_median_cagr: P.length ? p(med(P)) : '', S5_cagr_floor: p(b0.cagr - 0.02),
      S5: P.length ? min(P) >= b0.mdd - 0.065 - 1e-9 && med(P) >= b0.cagr - 0.02 - 1e-9 : ''};
  });
  const ck = Object.keys(crit[0]);
  writeFileSync(new URL('strategy_criteria.csv', OUT), [ck.join(','), ...crit.map(r => ck.map(k => r[k]).join(','))].join('\n') + '\n');
  const info = rows.filter(r => r.family === 'info' || r.family === 'main' || r.family === 'off').map(r => ({cfg: r.family === 'info' ? r.variant : r.cfg, rule: r.rule, cagr: p(r.cagr), mdd: p(r.mdd), sharpe: r.sharpe.toFixed(3)}));
  writeFileSync(new URL('configs.csv', OUT), ['cfg,rule,cagr,mdd,sharpe', ...info.map(r => Object.values(r).join(','))].join('\n') + '\n');

  // descriptive: the live period after the frozen panel (2026-10-22 ->), 设置_12
  const live = JSON.parse(readFileSync(DIR + 'public/daily-live.json', 'utf8'));
  const {frozenInputs} = await import(pathToFileURL(DIR + 'scripts/robustness/lib.mjs').href);
  const I = frozenInputs(), vix = live.vixTermRelease?.through > I.vix.through ? live.vixTermRelease : I.vix;
  const C = loadEngine({}), CF = configs(), rep = [];
  for (const [rule, s] of [...Object.entries(main), ['none', null]]) {
    const cfg = s ? CF.s12 : CF.off, g = s ? gfsi(s) : gfsi({dates: []});
    const data = C.extendInputs(I.panel, live.customHistory, I.rates, vix, cfg, g, I.bb, I.rz);
    const out = C.run(data, {...cfg, end: data.meta.end}), H = out.history, i0 = H.findIndex(q => q.date >= '2026-10-22');
    let pk = 0, mdd = 0; for (const q of H.slice(i0)) { pk = Math.max(pk, q.nav); mdd = Math.min(mdd, q.nav / pk - 1); }
    const ex = Object.entries(out.details.points).filter(([d]) => d >= '2026-10-22').map(([d, q]) => `${d.slice(5)}:${q.targetExposure.toFixed(2)}`);
    rep.push({rule, from: H[i0].date, to: H.at(-1).date, nav: (H.at(-1).nav / H[i0].nav).toFixed(3), mdd: p(mdd), targets: ex.join(' ')});
  }
  writeFileSync(new URL('live_replay.csv', OUT), ['rule,from,to,nav,mdd,targets', ...rep.map(r => Object.values(r).join(','))].join('\n') + '\n');
  console.log(`\n${rows.length} backtests`);
  console.table(crit.map(r => ({rule: r.rule, cagr: r.cagr, mdd: r.mdd, R: `${r.R_days}/${r.R_B0}`, S2: r.S2, S3: r.S3, S4: r.S4, S5: r.S5})));
  console.table(rep.map(({targets, ...r}) => r));
}
