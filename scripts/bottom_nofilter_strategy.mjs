// Strategy-level part of the pre-registered test output/bottom_nofilter/预注册.md: B1 against B1n (no trend filter)
// for every signal set written by bottom_nofilter.py, plus timing shifts and runs without GFSI, in the user's
// 设置_12 and in 设置_12 with the blue dot's capped comparison (strategy- blueCappedCompareEnabled).
//
//   STRATEGY_DIR=<strategy- on claude/nifty-ritchie-36qgbn, inputs restored> SETTINGS=<设置_12.json> \
//   node scripts/bottom_nofilter_strategy.mjs
//
// S1 (five criteria) is check.mjs in strategy- with --settings <设置_12.json> --gfsi events/B1.json
// --candidate-gfsi events/B1n.json (and --cfg blueCappedCompareEnabled=true for the second config).
import {Worker, isMainThread, parentPort} from 'node:worker_threads';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {availableParallelism} from 'node:os';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const DIR = resolve(process.env.STRATEGY_DIR ?? '../strategy-') + '/';
const OUT = new URL('../output/bottom_nofilter/', import.meta.url);
const SPLIT = '2016-10-21', REV = '0'.repeat(40), THROUGH = '2026-12-11', GAP = 60, BASE = 'B1', CAND = 'B1n';
const {loadEngine, run, summary, clone, readSettings} = await import(pathToFileURL(DIR + 'scripts/robustness/lib.mjs').href);
if (!readFileSync(DIR + 'public/custom-backtest.js', 'utf8').includes('blueCappedCompareEnabled')) throw new Error('STRATEGY_DIR lacks blueCappedCompareEnabled');

function configs() {
  const s12 = readSettings(process.env.SETTINGS), cap = {...clone(s12), blueCappedCompareEnabled: true};
  const off = c => { const o = clone(c); o.rules.find(r => r.id === 'gfsi').action = 'ignore'; return o; };
  return {s12, cap, s12_off: off(s12), cap_off: off(cap)};
}
const CFGS = ['s12', 'cap'];
const CAL = JSON.parse(readFileSync(DIR + 'public/custom-inputs.json', 'utf8')).dates, POS = new Map(CAL.map((d, i) => [d, i]));
const onCal = d => POS.has(d) || d > CAL.at(-1) ? d : CAL.find(x => x > d);
function gfsi(set) {
  const ev = {};
  for (const d0 of set.dates) { const d = onCal(d0); if (d && d >= '2010') ev[d] = true; }
  return {sourceRevision: REV, through: THROUGH, events: ev};
}

if (!isMainThread) {
  const C = loadEngine({}), CF = configs();
  parentPort.on('message', ({i, cfg, set, exposure}) => {
    try {
      const res = run(C, CF[cfg], {gfsi: gfsi(set)}), s = summary(res, SPLIT);
      const ex = exposure ? Object.entries(res.details.points).map(([d, p]) => [d, p.targetExposure]) : null;
      parentPort.postMessage({i, s: {cagr: s.full.cagr, mdd: s.full.mdd, sharpe: s.full.sharpe, from: s.full.mddWindow[0], to: s.full.mddWindow[1]}, ex});
    } catch (e) { parentPort.postMessage({i, error: e.message}); }
  });
} else {
  const sets = JSON.parse(readFileSync(new URL('signals_all.json', OUT), 'utf8'));
  const main = Object.fromEntries(sets.filter(s => s.family === 'main').map(s => [s.rule, s]));
  const RULES = [BASE, CAND];
  mkdirSync(new URL('events/', OUT), {recursive: true});
  for (const r of RULES) writeFileSync(new URL(`events/${r}.json`, OUT), JSON.stringify(gfsi(main[r])));

  const jobs = [], add = (family, variant, rule, cfg, set, exposure = false) => jobs.push({family, variant, rule, cfg, set, exposure});
  for (const cfg of CFGS) {
    for (const s of sets) add(s.family, s.variant, s.rule, cfg, s, s.family === 'main');
    add('off', 'off', 'none', cfg + '_off', {dates: []}, true);
    for (const r of RULES) {
      const s = main[r], ds = s.dates.map(onCal).filter(d => d && d >= '2010' && POS.has(d)), ix = ds.map(d => POS.get(d));
      const ep = []; ix.forEach((x, j) => ep.push(j && x - ix[j - 1] <= GAP ? ep[j - 1] : j));
      const shifted = (k, which) => ({...s, dates: ds.map((d, j) => which(j) ? CAL[Math.min(CAL.length - 1, Math.max(0, ix[j] + k))] : d)});
      for (const k of [-3, -2, -1, 1, 2, 3]) {
        add('shift', `all${k > 0 ? '+' : ''}${k}`, r, cfg, shifted(k, () => true));
        for (const e of new Set(ep)) add('shift', `${ds[e]}${k > 0 ? '+' : ''}${k}`, r, cfg, shifted(k, j => ep[j] === e));
      }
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
  const rows = jobs.map((j, i) => ({family: j.family, variant: j.variant, rule: j.rule, cfg: j.cfg.replace('_off', ''), ...res[i].s}));
  const cols = ['family', 'variant', 'rule', 'cfg', 'cagr', 'mdd', 'sharpe', 'from', 'to'];
  writeFileSync(new URL('strategy.csv', OUT), [cols.join(','), ...rows.map(r => cols.map(c => typeof r[c] === 'number' ? +r[c].toFixed(5) : r[c]).join(','))].join('\n') + '\n');

  const p = x => (x * 100).toFixed(1), red = [], crit = [];
  for (const cfg of CFGS) {
    const exOf = f => new Map(res[jobs.findIndex(f)].ex), off = exOf(j => j.family === 'off' && j.cfg === cfg + '_off');
    const R = {};
    for (const r of RULES) {
      const ex = exOf(j => j.family === 'main' && j.rule === r && j.cfg === cfg), days = [];
      for (const [d, x] of ex) if (x < off.get(d) - 1e-9) days.push([d, x, off.get(d)]);
      R[r] = days.length;
      red.push([cfg, r, days.length, days.map(([d, x, o]) => `${d}:${x.toFixed(2)}<${o.toFixed(2)}`).join(' ')]);
    }
    const pick = (f, rule) => rows.filter(r => r.cfg === cfg && f(r.family) && r.rule === rule);
    const min = xs => Math.min(...xs.map(r => r.mdd)), med = xs => { const s = xs.map(r => r.cagr).sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
    const worst = xs => xs.reduce((a, r) => r.mdd < a.mdd ? r : a), tol = 5e-4;
    const b = pick(f => f === 'main', BASE)[0];
    for (const rule of RULES) {
      const m = pick(f => f === 'main', rule)[0], W = pick(f => f === 'win', rule), DL = pick(f => f === 'data' || f === 'loo', rule);
      const SH = pick(f => f === 'shift', rule), P = pick(f => f === 'param', rule);
      const W0 = pick(f => f === 'win', BASE), DL0 = pick(f => f === 'data' || f === 'loo', BASE), SH0 = pick(f => f === 'shift', BASE);
      crit.push({cfg, rule, cagr: p(m.cagr), mdd: p(m.mdd), sharpe: m.sharpe.toFixed(3), R_days: R[rule], R: R[rule] <= R[BASE],
        S2_worst: p(min(W)), S2_median_cagr: p(med(W)), S2: min(W) >= min(W0) - tol && med(W) >= med(W0) - 0.02,
        S3_worst: p(min(DL)), S3_at: worst(DL).variant, S3: min(DL) >= min(DL0) - tol,
        S4_worst: p(min(SH)), S4_at: worst(SH).variant, S4: min(SH) >= min(SH0) - tol,
        S5_worst: p(min(P)), S5_at: worst(P).variant, S5_median_cagr: p(med(P)),
        S5: min(P) >= b.mdd - 0.065 - tol && med(P) >= b.cagr - 0.02 - tol});
    }
  }
  const ck = Object.keys(crit[0]);
  writeFileSync(new URL('strategy_criteria.csv', OUT), [ck.join(','), ...crit.map(r => ck.map(k => r[k]).join(','))].join('\n') + '\n');
  writeFileSync(new URL('reduction.csv', OUT), ['cfg,rule,days,list', ...red.map(r => r.join(','))].join('\n') + '\n');

  // what the system did with the signals B1n adds: day by day from the signal to 53 trading days after
  const C = loadEngine({}), CF = configs(), extra = main[CAND].dates.filter(d => !main[BASE].dates.includes(d) && d <= CAL.at(-1));
  const lines = ['cfg,signal,date,b1_winner,b1n_winner,b1_target,b1n_target,b1n_cap,b1n_state,nav_ratio'];
  const epi = ['cfg,signal,end,b1_return,b1n_return,difference_pp,days_gfsi_won,days_gfsi_capped,days_flat_rule'];
  for (const cfg of CFGS) {
    const A = run(C, CF[cfg], {gfsi: gfsi(main[BASE])}).details.points, B = run(C, CF[cfg], {gfsi: gfsi(main[CAND])}).details.points;
    for (const s of extra) {
      const i0 = POS.get(onCal(s)), span = CAL.slice(i0, Math.min(CAL.length, i0 + 60)), d0 = CAL[i0 - 1];
      let won = 0, capped = 0, flat = 0;
      for (const d of span) {
        const a = A[d], b = B[d], c = b.cccStressBlueLimit;
        if (b.winningRule === 'gfsi') won++; if (c?.applied) capped++; if (b.targetExposure === 0) flat++;
        lines.push([cfg, s, d, a.winningRule, b.winningRule, a.targetExposure.toFixed(2), b.targetExposure.toFixed(2), c?.applied ? (c.gfsiAbove ? 'GFSI限高' : 'CCC压力') : '', `"${b.state}"`, ((b.nav / B[d0].nav) / (a.nav / A[d0].nav)).toFixed(4)].join(','));
      }
      const e = span.at(-1), ra = A[e].nav / A[d0].nav - 1, rb = B[e].nav / B[d0].nav - 1;
      epi.push([cfg, s, e, p(ra), p(rb), p(rb - ra), won, capped, flat].join(','));
    }
  }
  writeFileSync(new URL('extra_signals_daily.csv', OUT), lines.join('\n') + '\n');
  writeFileSync(new URL('extra_signals.csv', OUT), epi.join('\n') + '\n');

  // descriptive: the live period after the frozen panel (2026-10-22 ->)
  const live = JSON.parse(readFileSync(DIR + 'public/daily-live.json', 'utf8'));
  const {frozenInputs} = await import(pathToFileURL(DIR + 'scripts/robustness/lib.mjs').href);
  const I = frozenInputs(), vix = live.vixTermRelease?.through > I.vix.through ? live.vixTermRelease : I.vix, rep = [];
  for (const cfg of CFGS) for (const rule of RULES) {
    const data = C.extendInputs(I.panel, live.customHistory, I.rates, vix, CF[cfg], gfsi(main[rule]), I.bb, I.rz);
    const out = C.run(data, {...CF[cfg], end: data.meta.end}), H = out.history, i0 = H.findIndex(q => q.date >= '2026-10-22');
    rep.push([cfg, rule, H[i0].date, H.at(-1).date, (H.at(-1).nav / H[i0].nav).toFixed(3)]);
  }
  writeFileSync(new URL('live_replay.csv', OUT), ['cfg,rule,from,to,nav', ...rep.map(r => r.join(','))].join('\n') + '\n');
  console.log(`\n${rows.length} backtests`);
  console.table(crit.map(r => ({cfg: r.cfg, rule: r.rule, cagr: r.cagr, mdd: r.mdd, R: r.R_days, S2: r.S2, S3: r.S3, S4: r.S4, S5: r.S5})));
  console.log(epi.join('\n'));
}
