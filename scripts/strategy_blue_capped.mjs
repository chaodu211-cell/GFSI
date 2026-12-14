// Descriptive check, not part of output/bottom_ensemble/预注册.md: the blue dot's "only if not lower" comparison with
// both exposures taken after the CCC stress cap / GFSI限高. The engine compares them before the caps, so with GFSI限高
// on, the blue dot (3x) can step aside for GFSI's 4x, after which GFSI is capped to well under 3x (2020-04-22: 1.44x).
// Apply it to a scratch copy of strategy-, never to the production checkout:
//
//   node scripts/strategy_blue_capped.mjs /path/to/scratch/strategy-
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const file = resolve(process.argv[2] ?? '', 'public/custom-backtest.js');
let s = readFileSync(file, 'utf8');
if (s.includes('cappedForBlue(')) throw new Error(`${file} is already patched`);
const from = 'const blueExposure=comparisonExposure(blue),baselineExposure=comparisonExposure(baseline);';
const n = s.split(from).length - 1;
if (n !== 1) throw new Error(`anchor found ${n} times`);
s = s.replace(from, () => `const cappedForBlue=(r,x)=>cfg.cccStressBlueLimitEnabled?stressBlueLimit(data,cfg,t,defaultAsset,x,cfg.gfsiAboveCapEnabled===true&&r?.id===GFSI.id&&!!(mask&ABOVE_MASK)).exposure:x;
      const blueExposure=cappedForBlue(blue,comparisonExposure(blue)),baselineExposure=cappedForBlue(baseline,comparisonExposure(baseline));`);
writeFileSync(file, s);
console.log(`patched ${file}`);
