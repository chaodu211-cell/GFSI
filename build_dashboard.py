"""Builds dashboard/index.html from the page source output/web/index.html plus a small local runtime.
server.py calls build() on start, so edits to the page source show up after a restart."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
HEAD = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GFSI 代理面板（纳斯达克）</title>
<style>
:root{color-scheme:light;--color-fg:#191919;--color-fg-muted:#666;--color-bg:#fff;--color-panel:#fafafa;--color-border-line:#e5e5e5;
--color-ok:#0a9c22;--color-warn:#e0a000;--color-bad:#dc3c3d;--font-anthropic-sans:system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;--font-anthropic-serif:Georgia,"Songti SC",serif;
--cds-font-size-caption:12px;--cds-font-size-body:14px;--cds-font-size-heading:16px;--cds-font-size-title:20px;--cds-font-weight-medium:600;
--cds-gap-xs:4px;--cds-gap-sm:8px;--cds-gap-md:12px;--cds-gap-lg:20px;--cds-gap-xl:36px;--cds-pad-lg:16px;--cds-radius:10px;
--cds-chart-1:#257de0;--cds-chart-2:#f47230;--cds-chart-3:#00b894;--cds-chart-4:#f2a600;--cds-chart-muted:#c9c9c9;--cds-chart-status-critical:#dc3c3d;
--cds-chart-grid:#ececec;--cds-chart-axis:#b5b5b5;--cds-chart-reference:#8a8a8a;--cds-text-secondary:#666;--cds-surface-popover:#fff;--cds-border:#e0e0e0;--cds-shadow-popover:0 4px 16px rgba(0,0,0,.12)}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--color-fg:#efefef;--color-fg-muted:#9c9c9c;--color-bg:#191919;--color-panel:#222;--color-border-line:#333;
--color-ok:#2ec04a;--cds-chart-1:#338ced;--cds-chart-2:#e76624;--cds-chart-3:#00a888;--cds-chart-4:#d28e05;--cds-chart-muted:#555;
--cds-chart-grid:#2c2c2c;--cds-chart-axis:#555;--cds-chart-reference:#888;--cds-text-secondary:#9c9c9c;--cds-surface-popover:#262626;--cds-border:#3a3a3a}}
body{margin:0;background:var(--color-bg);color:var(--color-fg);font:15px/1.55 var(--font-anthropic-sans)}
#dash-root{padding:20px max(4vw,16px) 48px}
.dash-skeleton{background:linear-gradient(90deg,var(--color-panel),var(--color-border-line));min-height:1em;border-radius:6px}
.lbar{position:sticky;top:0;z-index:10;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;padding:10px max(4vw,16px);background:var(--color-panel);border-bottom:1px solid var(--color-border-line);font-size:13px}
.lbar button{min-height:36px;padding:0 16px;border-radius:999px;border:0;background:var(--cds-chart-1);color:#fff;font:inherit;font-weight:600;cursor:pointer}
.lbar button:disabled{opacity:.55;cursor:progress}
.lbar .msg{color:var(--color-fg-muted)}
.lbar .bar{width:140px;height:6px;border-radius:3px;background:var(--color-border-line);overflow:hidden}
.lbar .bar i{display:block;height:100%;width:0;background:var(--cds-chart-1);transition:width .4s}
.lbar details{flex-basis:100%}
.lbar pre{max-height:220px;overflow:auto;background:var(--color-bg);border:1px solid var(--color-border-line);border-radius:6px;padding:8px;font-size:12px;white-space:pre-wrap;margin:6px 0 0}
</style>
<script src="/dashboard/d3.min.js"></script>
<script>
// Minimal local stand-in for the dashboard runtime: loads CSVs from output/web and runs the drawings.
window.dash = (() => {
  const FILES = {daily: 'daily.csv', triggers: 'triggers.csv', bofa: 'bofa_triggers.csv', stats: 'stats.csv', components: 'components.csv',
    validation: 'validation.csv', robust: 'robustness.csv', signals: 'signals.csv', sigstats: 'sigstats.csv',
    rules: 'rules.csv', zonestats: 'zonestats.csv', zonedd: 'zone_dd.csv'};
  const store = {}, status = {}, draws = new Map();
  const colors = ['var(--cds-chart-1)', 'var(--cds-chart-2)', 'var(--cds-chart-3)', 'var(--cds-chart-4)'];
  function run(name) { const f = draws.get(name); if (f) document.querySelectorAll('[data-draw="' + name + '"]').forEach((el) => { try { f(el); } catch (e) { console.error(name, e); } }); }
  function runAll() { for (const n of draws.keys()) run(n); }
  async function loadAll() {
    await Promise.all(Object.entries(FILES).map(async ([id, f]) => {
      status[id] = 'loading';
      try {
        const r = await fetch('/output/web/' + f + '?t=' + Date.now()); if (!r.ok) throw new Error(r.status);
        const rows = d3.csvParse(await r.text());
        const data = rows.map((o) => { const x = {}; for (const c of rows.columns) x[c] = o[c] === '' ? null : o[c]; return x; });
        data.columns = rows.columns; store[id] = data; status[id] = 'ok';
      } catch (e) { status[id] = 'error'; store[id] = []; }
    }));
    runAll();
  }
  let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(runAll, 150); });
  return { colors, loadAll,
    data: (id) => ({ status: status[id] || 'loading', data: store[id] || [], columns: (store[id] || {}).columns }),
    onData: (fn) => fn(), setLink: () => {}, params: () => ({}),
    draw: (name, fn) => { if (fn) { draws.set(name, fn); return; } run(name); } };
})();
</script></head><body>
<div class="lbar">
  <button type="button" id="upd">更新数据</button>
  <div class="bar" aria-hidden="true"><i id="prog"></i></div>
  <span class="msg" id="msg">数据截至 —</span>
  <details><summary class="msg">运行日志</summary><pre id="log"></pre></details>
</div>
<div id="dash-root">
"""
TAIL = r"""
</div>
<script>
{
  const btn = document.getElementById('upd'), msg = document.getElementById('msg'), prog = document.getElementById('prog'), logEl = document.getElementById('log');
  const showDate = () => { const d = dash.data('daily').data; msg.textContent = d.length ? '数据截至 ' + d[d.length - 1].date : '没有读到数据'; };
  let timer = null;
  async function poll() {
    let s; try { s = await (await fetch('/api/status', { cache: 'no-store' })).json(); } catch (e) { msg.textContent = '连不上本地服务，请确认 server.py 在运行'; return; }
    logEl.textContent = s.log.join('\n'); logEl.scrollTop = logEl.scrollHeight;
    if (s.running) {
      btn.disabled = true; prog.style.width = Math.round((s.step - 0.5) / s.steps * 100) + '%';
      msg.textContent = '正在更新（' + s.step + '/' + s.steps + '）：' + s.label;
      timer = setTimeout(poll, 1500); return;
    }
    btn.disabled = false; prog.style.width = s.ok === false ? '0' : (s.ok ? '100%' : '0');
    if (s.ok === false) { msg.textContent = '更新失败：' + (s.error || '') + '（展开运行日志查看）'; return; }
    await dash.loadAll(); showDate();
    if (s.ok) msg.textContent += '，更新完成于 ' + s.finished;
  }
  btn.addEventListener('click', async () => {
    btn.disabled = true; msg.textContent = '开始更新…';
    try { await fetch('/api/update', { method: 'POST' }); } catch (e) { msg.textContent = '连不上本地服务，请确认 server.py 在运行'; btn.disabled = false; return; }
    clearTimeout(timer); poll();
  });
  dash.loadAll().then(() => { showDate(); return fetch('/api/status').then((r) => r.json()).then((s) => { if (s.running) poll(); }); }).catch(() => {});
}
</script>
</body></html>
"""


def build():
    page = open(os.path.join(ROOT, 'output', 'web', 'index.html'), encoding='utf-8').read()
    page = '\n'.join(l for l in page.split('\n') if not l.startswith('<meta name='))
    open(os.path.join(ROOT, 'dashboard', 'index.html'), 'w', encoding='utf-8').write(HEAD + page + TAIL)


if __name__ == '__main__':
    build(); print('dashboard/index.html written')
