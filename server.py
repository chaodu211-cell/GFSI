"""Local dashboard server. Run `python server.py`, then open http://127.0.0.1:8765
The "更新数据" button on the page re-runs update.py in the background."""
import json, os, sys, threading, time, webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import update, build_dashboard

PORT = int(os.environ.get('GFSI_PORT', '8765'))
STATE = {'running': False, 'step': 0, 'steps': len(update.STEPS), 'label': '', 'log': [], 'ok': None,
         'started': None, 'finished': None, 'error': None}
LOCK = threading.Lock()

def worker():
    def log(s):
        with LOCK:
            STATE['log'].append(s); STATE['log'] = STATE['log'][-400:]
    def on_step(i, n, label):
        with LOCK: STATE.update(step=i, label=label)
    try:
        update.run(log=log, on_step=on_step)
        with LOCK: STATE.update(ok=True, error=None)
    except Exception as e:
        log(f'出错：{e}')
        with LOCK: STATE.update(ok=False, error=str(e))
    finally:
        with LOCK: STATE.update(running=False, finished=time.strftime('%Y-%m-%d %H:%M:%S'))

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)
    def log_message(self, *a):
        pass
    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(b))); self.end_headers()
        self.wfile.write(b)
    def end_headers(self):
        if self.path.startswith('/output/'): self.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.path = '/dashboard/index.html'
        if self.path.startswith('/api/status'):
            with LOCK: return self._json(dict(STATE, log=STATE['log'][-60:]))
        if not (self.path.startswith('/dashboard/') or self.path.startswith('/output/web/')):
            return self.send_error(404)
        return super().do_GET()
    def do_POST(self):
        if self.path != '/api/update':
            return self.send_error(404)
        with LOCK:
            if STATE['running']:
                return self._json({'started': False, 'reason': '正在更新中'})
            STATE.update(running=True, step=0, label='准备', log=[], ok=None, error=None,
                         started=time.strftime('%Y-%m-%d %H:%M:%S'), finished=None)
        threading.Thread(target=worker, daemon=True).start()
        self._json({'started': True})

if __name__ == '__main__':
    build_dashboard.build()
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    url = f'http://127.0.0.1:{PORT}/'
    print(f'GFSI 面板已启动：{url}  （关闭此窗口即停止）')
    if '--no-browser' not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
