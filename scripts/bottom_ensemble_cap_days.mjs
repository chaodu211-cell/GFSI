// Descriptive follow-up to output/bottom_ensemble/结果.md, not pre-registered: in 设置_12, the GFSI holding days swept
// with GFSI限高 on and off, and with the blue dot's comparison after the caps (strategy_blue_capped.mjs); plus timing
// shifts at the configured days (all signals, and the 2011 signal alone, moved 1-3 trading days either way), and B1's
// parameter neighbourhood (the S5 sets in signals_all.json) with GFSI限高 on and off.
// "inputs" is the GFSI signal already in the strategy's public/custom-inputs.json.
//
//   STRATEGY_DIR=<strategy- copy> BLUECAP_DIR=<copy patched by strategy_blue_capped.mjs> SETTINGS=<设置_12.json> \
//   node scripts/bottom_ensemble_cap_days.mjs
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const OUT = new URL('../output/bottom_ensemble/', import.meta.url), SPLIT = '2016-10-21';
const DAYS = [40, 43, 46, 50, 53, 56, 58, 60, 63, 64], pct = x => (x * 100).toFixed(1);
const events = r => JSON.parse(readFileSync(new URL(`events/${r}.json`, OUT), 'utf8'));
const sweep = [['engine', 'gfsi_above_cap', 'signals', 'days', 'cagr', 'mdd', 'mdd_from', 'mdd_to']];
const shifts = [['engine', 'gfsi_above_cap', 'signals', 'cagr', 'mdd', 'worst_mdd_all_shifted', 'all_at', 'worst_mdd_2011_shifted', 'at_2011', 'worst_mdd_params', 'params_at']];
const PARAM = JSON.parse(readFileSync(new URL('signals_all.json', OUT), 'utf8')).filter(s => s.family === 'param' && s.rule === 'B1');
for (const [engine, dir] of [['as_is', process.env.STRATEGY_DIR], ['blue_capped', process.env.BLUECAP_DIR]]) {
  const D = resolve(dir) + '/';
  const {loadEngine, run, summary, clone, readSettings} = await import(pathToFileURL(D + 'scripts/robustness/lib.mjs').href);
  if (readFileSync(D + 'public/custom-backtest.js', 'utf8').includes('cappedForBlue(') !== (engine === 'blue_capped')) throw new Error(`${D}: wrong patch`);
  const C = loadEngine({}), CAL = JSON.parse(readFileSync(D + 'public/custom-inputs.json', 'utf8')).dates;
  const POS = new Map(CAL.map((d, i) => [d, i]));
  const move = (g, k, only) => ({...g, events: Object.fromEntries(Object.keys(g.events).map(d =>
    [POS.has(d) && (!only || d.startsWith(only)) ? CAL[Math.min(CAL.length - 1, Math.max(0, POS.get(d) + k))] : d, true]))});
  for (const cap of engine === 'as_is' ? [true, false] : [true]) {
    const cfg = readSettings(process.env.SETTINGS);
    cfg.gfsiAboveCapEnabled = cap;
    for (const sig of ['inputs', 'B0', 'B1']) {
      const g = sig === 'inputs' ? null : events(sig), go = c => g ? run(C, c, {gfsi: g}) : run(C, c);
      for (const n of DAYS) {
        const c = clone(cfg); c.rules.find(r => r.id === 'gfsi').days = n;
        const s = summary(go(c), SPLIT).full;
        sweep.push([engine, cap, sig, n, pct(s.cagr), pct(s.mdd), ...s.mddWindow]);
      }
      if (!g) continue;
      const m = run(C, cfg, {gfsi: g}).metrics, worst = only => {
        let w = [0, 0];
        for (const k of [-3, -2, -1, 1, 2, 3]) { const x = run(C, cfg, {gfsi: move(g, k, only)}).metrics.mdd; if (x < w[0]) w = [x, k]; }
        return [pct(w[0]), (w[1] > 0 ? '+' : '') + w[1]];
      };
      // B1's parameter neighbourhood, events placed on the strategy calendar as bottom_ensemble_strategy.mjs does
      let wp = ['', ''];
      if (sig === 'B1') {
        let w = [0, ''];
        for (const set of PARAM) {
          const ev = {};
          for (const d0 of set.dates) { const d = POS.has(d0) || d0 > CAL.at(-1) ? d0 : CAL.find(x => x > d0); if (d && d >= '2010') ev[d] = true; }
          const c = clone(cfg); if (set.days) c.rules.find(r => r.id === 'gfsi').days = set.days;
          const x = run(C, c, {gfsi: {...g, events: ev}}).metrics.mdd; if (x < w[0]) w = [x, set.variant];
        }
        wp = [pct(w[0]), w[1]];
      }
      shifts.push([engine, cap, sig, pct(m.cagr), pct(m.mdd), ...worst(null), ...worst('2011'), ...wp]);
    }
  }
}
const csv = rows => rows.map(r => r.join(',')).join('\n') + '\n';
writeFileSync(new URL('gfsi_days_cap.csv', OUT), csv(sweep));
writeFileSync(new URL('cap_shifts.csv', OUT), csv(shifts));
console.table(shifts.slice(1));
