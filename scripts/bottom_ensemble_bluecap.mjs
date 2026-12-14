// Descriptive, not part of output/bottom_ensemble/预注册.md: the main signal sets with the engine as it is and with
// the blue dot's comparison taken after the caps (strategy_blue_capped.mjs). Reduction days are counted against the
// same engine's run without GFSI.
//
//   STRATEGY_DIR=<copy patched by strategy_gfsi_weights.mjs> BLUECAP_DIR=<same, plus strategy_blue_capped.mjs> \
//   SETTINGS=<设置_12.json> node scripts/bottom_ensemble_bluecap.mjs
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const OUT = new URL('../output/bottom_ensemble/', import.meta.url);
const RULES = ['B0', 'B1', 'Tp', 'A2', 'A5', 'A6', 'A7'];
const events = r => JSON.parse(readFileSync(new URL(`events/${r}.json`, OUT), 'utf8'));
const rows = [['engine', 'cfg', 'rule', 'cagr', 'mdd', 'sharpe', 'reduction_days', 'reduction_dates']];
for (const [engine, dir] of [['as_is', process.env.STRATEGY_DIR], ['blue_capped', process.env.BLUECAP_DIR]]) {
  const D = resolve(dir) + '/';
  const {loadEngine, run, clone, readSettings} = await import(pathToFileURL(D + 'scripts/robustness/lib.mjs').href);
  const src = readFileSync(D + 'public/custom-backtest.js', 'utf8');
  if (!src.includes('gfsiWeighted(') || src.includes('cappedForBlue(') !== (engine === 'blue_capped')) throw new Error(`${D}: wrong patches`);
  const C = loadEngine({}), T = JSON.parse(readFileSync(D + 'tracking/config.json', 'utf8')).custom;
  const rule = (c, id) => c.rules.find(r => r.id === id);
  const c94 = clone(T);
  c94.revisionZeroGateReleaseEnabled = true; rule(c94, 'triangle').days = 34; rule(c94, 'yellow').unlock.tdcThreshold = 53;
  c94.momentum.lookbackVote = true; rule(c94, 'gfsi').priority = 94;
  for (const [name, cfg] of Object.entries({s12: readSettings(process.env.SETTINGS), tracked: clone(T), c94})) {
    const off = clone(cfg); rule(off, 'gfsi').action = 'ignore';
    const o = run(C, off, {gfsi: events('B0')}), base = o.details.points;
    const line = (r, res) => {
      const red = Object.entries(res.details.points).filter(([d, p]) => p.targetExposure < base[d].targetExposure - 1e-9).map(([d]) => d);
      const m = res.metrics;
      rows.push([engine, name, r, (m.cagr * 100).toFixed(1), (m.mdd * 100).toFixed(1), m.sharpe.toFixed(3), red.length, red.join(' ')]);
    };
    for (const r of RULES) line(r, run(C, cfg, {gfsi: events(r)}));
    line('none', o);
  }
}
writeFileSync(new URL('blue_capped.csv', OUT), rows.map(r => r.join(',')).join('\n') + '\n');
console.table(rows.slice(1).map(r => r.slice(0, 7)));
