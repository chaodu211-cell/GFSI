"""Build a single self-contained HTML of the dashboard (data and d3 inlined) for GitHub Pages: _site/index.html"""
import os, re, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, '_site', 'index.html')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
sys.path.insert(0, ROOT)
import build_dashboard as bd
head = bd.HEAD
css = head[head.index('<style>'):head.index('</style>') + len('</style>')]
FILES = {'daily': 'daily.csv', 'triggers': 'triggers.csv', 'bofa': 'bofa_triggers.csv', 'stats': 'stats.csv', 'components': 'components.csv',
         'validation': 'validation.csv', 'robust': 'robustness.csv', 'signals': 'signals.csv', 'sigstats': 'sigstats.csv',
         'rules': 'rules.csv', 'zonestats': 'zonestats.csv', 'zonedd': 'zone_dd.csv'}
data = ''.join(f'<script type="text/plain" id="csv-{k}">{open(os.path.join(ROOT, "output/web", f), encoding="utf-8").read()}</script>\n' for k, f in FILES.items())
d3 = open(os.path.join(ROOT, 'dashboard/d3.min.js'), encoding='utf-8').read()
page = open(os.path.join(ROOT, 'output/web/index.html'), encoding='utf-8').read()
page = '\n'.join(l for l in page.split('\n') if not l.startswith('<meta name='))
last = open(os.path.join(ROOT, 'output/web/daily.csv'), encoding='utf-8').read().strip().split('\n')[-1].split(',')[0]
html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GFSI 代理面板（纳斯达克）</title>
{css}
<style>.lbar .note{{color:var(--color-fg-muted)}}</style>
<script>{d3}</script>
{data}
<script>
window.dash = (() => {{
  const ids = {list(FILES)};
  const store = {{}}, draws = new Map();
  for (const id of ids) {{
    const rows = d3.csvParse(document.getElementById('csv-' + id).textContent.trim());
    const out = rows.map((o) => {{ const x = {{}}; for (const c of rows.columns) x[c] = o[c] === '' ? null : o[c]; return x; }});
    out.columns = rows.columns; store[id] = out;
  }}
  const run = (n) => {{ const f = draws.get(n); if (f) document.querySelectorAll('[data-draw="' + n + '"]').forEach((el) => {{ try {{ f(el); }} catch (e) {{ console.error(n, e); }} }}); }};
  const runAll = () => {{ for (const n of draws.keys()) run(n); }};
  let t; window.addEventListener('resize', () => {{ clearTimeout(t); t = setTimeout(runAll, 150); }});
  return {{ colors: ['var(--cds-chart-1)', 'var(--cds-chart-2)', 'var(--cds-chart-3)', 'var(--cds-chart-4)'], runAll,
    data: (id) => ({{ status: store[id] ? 'ok' : 'missing', data: store[id] || [], columns: (store[id] || {{}}).columns }}),
    onData: (fn) => fn(), setLink: () => {{}}, params: () => ({{}}),
    draw: (n, fn) => {{ if (fn) {{ draws.set(n, fn); return; }} run(n); }} }};
}})();
</script></head><body>
<div class="lbar"><span class="note">数据截至 {last}，每个工作日美股收盘后由 GitHub 自动更新。</span></div>
<div id="dash-root">
{page}
</div>
<script>dash.runAll();</script>
</body></html>"""
open(OUT, 'w', encoding='utf-8').write(html)
print(len(html.encode()) // 1024, 'KB')
