// Research patch for the 36-rule ensemble test (output/bottom_ensemble/预注册.md): lets the strategy- engine size the
// GFSI bottom position by the share of rules that fired. Apply it to a scratch copy of strategy-, never to the
// production checkout:
//
//   node scripts/strategy_gfsi_weights.mjs /path/to/scratch/strategy-
//
// A GFSI file may then carry, next to the usual events {date: true}:
//   weights        {date: w}: each event adds w to the GFSI level for the rule's `days` trading days
//   minLevel       the GFSI rule is off while the level is below this (default: any level above 0)
//   onlyIfNotLower the GFSI rule is used only if its exposure, after the CCC stress cap / GFSI限高, is not below
//                  the exposure (after the same caps) of the rule that would win without it: the winner picked again
//                  with GFSI left out, the blue dot's own "not lower" comparison included. Otherwise the day runs
//                  as if GFSI were off.
// The GFSI target is then rule.value x min(1, level). Files without `weights` run exactly as before.
//
// Correction (2026-12-14, after the first run): the first version compared GFSI with the next rule in the list
// after the blue dot had already stepped aside for GFSI's uncapped 4x, so on some days it fell back to a lower rule
// (2020-04-22: CCC above-200 at 1.5x instead of the blue dot at 3x). That did not match the definition in
// output/bottom_ensemble/预注册.md; 结果.md reports both runs.
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const file = resolve(process.argv[2] ?? '', 'public/custom-backtest.js');
let s = readFileSync(file, 'utf8');
if (s.includes('gfsiWeighted(')) throw new Error(`${file} is already patched`);
const once = (from, to) => {
  const n = s.split(from).length - 1;
  if (n !== 1) throw new Error(`anchor found ${n} times: ${from.slice(0, 80)}`);
  s = s.replace(from, () => to);
};
once('  function resolveTarget(data,cfg,t,last,explain=false){',
`  const GFSI_WEIGHTED=new WeakMap();
  function gfsiWeighted(data,cfg){
    const s=data.gfsiSignals,days=cfg.rules[GFSI_INDEX].days,key=days+'|'+data.dates.length;
    let memo=GFSI_WEIGHTED.get(data);
    if(memo?.key===key)return memo;
    const w=data.dates.map(d=>Number(s.weights[d]??0)),level=new Float64Array(w.length);
    let acc=0;
    for(let i=0;i<w.length;i++){acc+=w[i];if(i>=days)acc-=w[i-days];level[i]=Math.max(0,acc);}
    memo={key,level,minLevel:Number(s.minLevel??0),onlyIfNotLower:s.onlyIfNotLower===true};
    GFSI_WEIGHTED.set(data,memo);
    return memo;
  }
  function resolveTarget(data,cfg,t,last,explain=false){`);
once(`}).filter(r=>r.active&&r.action!=='ignore').sort((a,b)=>b.priority-a.priority||a.index-b.index);`,
`}).filter(r=>r.active&&r.action!=='ignore').sort((a,b)=>b.priority-a.priority||a.index-b.index);
    const gfsiW=data.gfsiSignals?.weights?gfsiWeighted(data,cfg):null,gfsiLevel=gfsiW?gfsiW.level[t]:null;
    if(gfsiW&&!(gfsiLevel>1e-12&&gfsiLevel>=gfsiW.minLevel-1e-12))active=active.filter(r=>r.id!==GFSI.id);`);
once(`if(rule.action==='long'||isBottomFishing(rule))return rule.value;`,
  `if(rule.action==='long'||isBottomFishing(rule))return rule.id===GFSI.id&&gfsiLevel!==null?rule.value*Math.min(1,gfsiLevel):rule.value;`);
once('    const comparisonExposure=r=>limitRuleExposure(r,ruleExposure(r));',
`    const comparisonExposure=r=>limitRuleExposure(r,ruleExposure(r));
    if(gfsiW?.onlyIfNotLower&&active.some(r=>r.id===GFSI.id)){
      // the winner as the engine picks it below: the blue dot only if not lower than the first other rule
      const pick=list=>{
        const base=list.find(r=>r.id!=='blue'),bl=list.find(r=>r.id==='blue'&&['blue_ladder','long','scale'].includes(r.action));
        const be=bl?comparisonExposure(bl):0,ba=comparisonExposure(base);
        const ok=!bl||bl.onlyIfNotLower===false||be+1e-12*Math.max(1,Math.abs(be),Math.abs(ba))>=ba;
        return list.filter(r=>!(r===bl&&!ok))[0];
      };
      const capped=r=>{const x=comparisonExposure(r);return cfg.cccStressBlueLimitEnabled?stressBlueLimit(data,cfg,t,defaultAsset,x,cfg.gfsiAboveCapEnabled===true&&r?.id===GFSI.id&&!!(mask&ABOVE_MASK)).exposure:x;};
      const rest=active.filter(r=>r.id!==GFSI.id),g=pick(active);
      if(g?.id===GFSI.id&&capped(g)<capped(pick(rest))-1e-12)active=rest;
    }`);
writeFileSync(file, s);
console.log(`patched ${file}`);
