"""Read-only PACE demo server. Local run: .venv/bin/python demo/serve.py
Public deployment: set PACE_PUBLIC=1 — binds 0.0.0.0 (PORT env honored),
disables SoHo/street-view/provider-config routes, and rate-limits agent calls."""
import argparse
import gzip
import json
import os
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import random
import sys
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
for _layer in ("engine", "data_prep", "web"):
    _p = str(Path(__file__).resolve().parent / _layer)
    if _p not in sys.path:
        sys.path.insert(0, _p)

PUBLIC = os.environ.get('PACE_PUBLIC') == '1'
HOST = '0.0.0.0' if PUBLIC else '127.0.0.1'
PLAN_LIMIT_PER_IP = int(os.environ.get('PACE_PLAN_PER_IP_HOUR', '6'))
PLAN_LIMIT_GLOBAL = int(os.environ.get('PACE_PLAN_GLOBAL_HOUR', '60'))
ASSETS = {"/": ("city.html", "text/html; charset=utf-8"),
          "/soho": ("index.html", "text/html; charset=utf-8"),
          "/city.js": ("city.js", "text/javascript; charset=utf-8"),
          "/city.css": ("city.css", "text/css; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
WEB_DIR = Path(__file__).resolve().parent / "web"


class Handler(BaseHTTPRequestHandler):
    engine = None
    city_payload = None
    deepseek_key = ''
    ready = False
    plan_hits = defaultdict(deque)
    plan_global = deque()
    plan_lock = threading.Lock()

    def check_ready(self):
        if Handler.ready:
            return False
        body = b'{"error":"PACE is starting; retry in a moment."}'
        self.send_response(503)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Retry-After', '30')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def plan_allowed(self):
        if not PUBLIC:
            return True
        now = time.time()
        ip = (self.headers.get('X-Forwarded-For', '').split(',')[0].strip()
              or self.client_address[0])
        with Handler.plan_lock:
            for window in (Handler.plan_hits[ip], Handler.plan_global):
                while window and now - window[0] > 3600:
                    window.popleft()
            if (len(Handler.plan_hits[ip]) >= PLAN_LIMIT_PER_IP
                    or len(Handler.plan_global) >= PLAN_LIMIT_GLOBAL):
                return False
            Handler.plan_hits[ip].append(now)
            Handler.plan_global.append(now)
            return True

    def do_POST(self):
        path = urlparse(self.path).path
        if self.check_ready():
            return
        if path == '/api/providers/foursquare':
            if PUBLIC:
                self.reply_json({'error': 'Provider configuration is local-only.'}, 403)
                return
            self.configure_foursquare()
            return
        if path != '/api/plan/refine':
            self.send_error(404)
            return
        if not self.plan_allowed():
            self.reply_json({'error': 'Agent requests are rate-limited; try again later.'}, 429)
            return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=12000:raise ValueError('Invalid request size')
            body=json.loads(self.rfile.read(length));instruction=str(body.get('instruction','')).strip()
            if not 1<=len(instruction)<=500:raise ValueError('Enter a request of up to 500 characters')
            q=parse_qs(str(body.get('query','')))
            result=self.engine.recommend(float(q['x'][0]),float(q['y'][0]),q.get('theme',['coffee'])[0],
                float(q.get('budget',['30'])[0]),mood=q.get('mood',['balanced'])[0],
                depart_at=q.get('when',['now'])[0],end_at=q.get('until',[None])[0],
                known_only=q.get('known_only',['0'])[0]=='1',cuisine=q.get('cuisine',[None])[0],enrich=False)
            from deepseek_agent import refine
            plan=self.engine.plan(result,q.get('style',['mixed'])[0])
            current_ids=body.get('current_ids',[])
            if isinstance(current_ids,list):
                by_id={p['id']:p for p in result['pois']}
                chosen=[by_id[id] for id in current_ids[:30] if isinstance(id,str) and id in by_id]
                if chosen:plan['stops']=[{'poi':p} for p in chosen]
            revised=refine(result,plan,instruction,self.deepseek_key)
            if revised.get('agent_status') not in (None,'ok'):
                self.reply_json({'error':'Agent could not revise this area plan. Please try again.'},502);return
            self.reply_json(revised)
        except (ValueError,KeyError,TypeError,json.JSONDecodeError) as error:
            self.reply_json({'error':str(error)},400)

    def reply_json(self, data, status=200, attachment=None):
        body=json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        if attachment:self.send_header('Content-Disposition',f'attachment; filename="{attachment}"')
        self.end_headers();self.wfile.write(body)

    def do_GET(self):
        if self.check_ready():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if PUBLIC and (path == '/soho' or path == '/api/demo' or path.startswith('/img/')):
            self.send_error(404)
            return
        if path == '/api/providers':
            self.reply_json(self.engine.provider.status());return
        if path == '/api/agent/status':
            self.reply_json({'configured': bool(self.deepseek_key), 'model': 'deepseek-flash'});return
        if path == '/api/city':
            self.send_response(200)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Encoding','gzip')
            self.send_header('Content-Length',str(len(self.city_payload)))
            self.end_headers();self.wfile.write(self.city_payload);return
        if path in ('/api/search','/api/snap','/api/surprise','/api/route'):
            q=parse_qs(parsed.query)
            try:
                if path=='/api/search':result={'results':self.engine.search(q.get('q',[''])[0]),'source':'local_osm'}
                elif path=='/api/snap':
                    if 'lon' in q:
                        from area_engine import TO_M
                        x,y=TO_M(float(q['lon'][0]),float(q['lat'][0]))
                    else:x,y=float(q['x'][0]),float(q['y'][0])
                    result=self.engine.snap(x,y)
                elif path=='/api/route':
                    result=self.engine.route_to_poi(float(q['x'][0]),float(q['y'][0]),q['poi_id'][0])
                else:
                    from area_engine import PRESETS
                    choices=[(name,xy,theme) for name,xy in PRESETS.items() for theme in ('coffee','art','food','books','shopping')]
                    random.shuffle(choices);result=None
                    for name,xy,theme in choices[:18]:
                        try:
                            result=self.engine.recommend(*xy,theme,float(q.get('budget',['30'])[0]),mood=q.get('mood',['balanced'])[0],
                                                         depart_at=q.get('when',['now'])[0],end_at=q.get('until',[None])[0],known_only=q.get('known_only',['0'])[0]=='1',enrich=False)
                            # Search locally first, then spend API calls on one candidate only.
                            result=self.engine.recommend(*xy,theme,float(q.get('budget',['30'])[0]),mood=q.get('mood',['balanced'])[0],
                                                         depart_at=q.get('when',['now'])[0],end_at=q.get('until',[None])[0],known_only=q.get('known_only',['0'])[0]=='1');result['start_name']=name;break
                        except ValueError:continue
                    if result is None:raise ValueError('No suitable mixed area found. Try a longer time budget.')
                self.reply_json(result)
            except (ValueError,KeyError) as error:self.reply_json({'error':str(error)},400)
            return
        if path in ('/api/recommend','/api/export','/api/plan'):
            if path == '/api/plan' and not self.plan_allowed():
                self.reply_json({'error': 'Agent requests are rate-limited; try again later.'}, 429)
                return
            q=parse_qs(parsed.query)
            try:
                result=self.engine.recommend(float(q['x'][0]),float(q['y'][0]),q.get('theme',['coffee'])[0],
                                             float(q.get('budget',['30'])[0]),mood=q.get('mood',['balanced'])[0],
                                             depart_at=q.get('when',['now'])[0],end_at=q.get('until',[None])[0],known_only=q.get('known_only',['0'])[0]=='1',
                                             cuisine=q.get('cuisine',[None])[0])
                if path=='/api/export':self.reply_json(result['area_geojson'],attachment='pace-manhattan-area.geojson')
                elif path=='/api/plan':
                    from deepseek_agent import enhance
                    plan=self.engine.plan(result,q.get('style',['mixed'])[0])
                    self.reply_json(enhance(result,plan,self.deepseek_key))
                else:self.reply_json(result)
            except (ValueError,KeyError) as error:self.reply_json({'error':str(error)},400)
            return
        if path in ASSETS:
            name, kind = ASSETS[path]
            target = WEB_DIR / name
        elif path == "/api/demo":
            target, kind = ROOT / "outputs/pace_demo/data.json", "application/json; charset=utf-8"
        elif (match := re.fullmatch(r"/img/(b[0-9]+)/([0-9]+\.jpg)", path)):
            target = ROOT / "data/annotations/nyc_streetview_v1/images/soho" / match[1] / match[2]
            kind = "image/jpeg"
        else:
            self.send_error(404)
            return
        if not target.is_file():
            self.send_error(404)
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob: https://tile.openstreetmap.org; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # Public deployments log method+path+status (no query strings) for debugging.
        if not PUBLIC:
            return
        try:
            path = urlparse(self.requestline.split(' ')[1]).path
            status = args[1] if len(args) > 1 else ''
        except (IndexError, AttributeError):
            path, status = '?', ''
        print(f"{self.client_address[0]} {self.command} {path} {status}",
              file=sys.stderr, flush=True)

    def configure_foursquare(self):
        # Loopback-only, JSON-only, same-origin configuration; never return/store the key.
        expected=f'http://127.0.0.1:{self.server.server_port}'
        if self.headers.get('Origin')!=expected or self.headers.get_content_type()!='application/json':
            self.reply_json({'error':'Local same-origin configuration requests only'},403);return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=4096:raise ValueError('Invalid configuration request size')
            data=json.loads(self.rfile.read(size));key=data.get('api_key') if isinstance(data,dict) else None
            if not isinstance(key,str) or not 10<=len(key)<=2048 or any(c.isspace() for c in key):raise ValueError('Invalid API key format')
            from foursquare import FoursquareProvider, ProviderError
            candidate=FoursquareProvider(api_key=key)
            try:candidate.search((-74.00055,40.72347),300,'coffee')
            except ProviderError as e:
                self.reply_json({'error':str(e)},502);return
            self.engine.provider=candidate
            self.reply_json(candidate.status())
        except (ValueError,TypeError):self.reply_json({'error':'Invalid configuration request; check the API key'},400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get('PORT', 8795)))
    args = parser.parse_args()
    from area_engine import AreaEngine
    from deepseek_agent import local_key
    # Listen first, load the engine after: visitors during the 30-60s boot get 503+Retry-After.
    server = ThreadingHTTPServer((HOST, args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"PACE demo on port {args.port} ({'public' if PUBLIC else 'local loopback'}), loading engine…",
          flush=True)
    Handler.engine = AreaEngine()
    Handler.deepseek_key = local_key(ROOT)
    if PUBLIC:
        # Public deployments answer from recorded OSM data only; no outbound provider calls.
        from foursquare import FoursquareProvider
        Handler.engine.provider = FoursquareProvider(api_key='')
    Handler.city_payload = gzip.compress(json.dumps(Handler.engine.public_data(),ensure_ascii=False,separators=(',',':')).encode(),compresslevel=5)
    Handler.ready = True
    print(f"PACE ready on port {args.port}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    server.shutdown()
