"""Provider subscription quota tracker for the LiteLLM proxy.

Providers with a subscription tariff (Anthropic OAuth, ChatGPT/Codex) report how much of the
5h / 7d window is used in response headers. On every successful call we parse those headers,
keep the latest value per credential in memory and persist it to
LiteLLM_CredentialsTable.credential_info["quota"] (throttled, only on change).

Loaded as a callback (litellm_settings.callbacks). It also registers:
  GET /quota      JSON, master key or admin UI session
  GET /ui/quota   one-page view for the admin
  GET /ui/quota/data  same JSON, reachable with the UI session cookie (scoped to /ui)
"""
import re
import time

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger

_PFX = "llm_provider-"
_THROTTLE = 30  # seconds between DB writes per credential


def _norm(headers: dict) -> dict:
    out = {}
    for k, v in (headers or {}).items():
        k = str(k).lower()
        out[k[len(_PFX):] if k.startswith(_PFX) else k] = v
    return out


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _label(minutes):
    """Name a window by the length the provider reports."""
    m = int(minutes)
    if m % 1440 == 0:
        return f"{m // 1440}d"
    return f"{m // 60}h" if m % 60 == 0 else f"{m}m"


_ANTHROPIC = re.compile(r"^anthropic-ratelimit-unified-(.+)-utilization$")


def parse_quota(headers: dict, now: float | None = None) -> dict | None:
    """Return {provider, windows:[{label, used_pct, resets_at}], updated_at}, or None without quota headers.

    Nothing is assumed about plans: a window is returned only if the response reports it,
    and it is labelled with what the response says.
    """
    now = time.time() if now is None else now
    h = _norm(headers)
    windows = []
    for k in h:
        m = _ANTHROPIC.match(k)
        u = _f(h[k]) if m else None
        if u is None:
            continue
        r = _f(h.get(f"anthropic-ratelimit-unified-{m.group(1)}-reset"))
        windows.append({"label": m.group(1), "used_pct": round(u * 100, 1), "resets_at": int(r) if r else None})
    if windows:
        return {"provider": "anthropic", "windows": windows, "updated_at": int(now)}
    for slot in ("primary", "secondary"):
        p = _f(h.get(f"x-codex-{slot}-used-percent"))
        wm = _f(h.get(f"x-codex-{slot}-window-minutes"))
        if p is None or wm == 0:  # absent, or reported as an empty slot
            continue
        after = _f(h.get(f"x-codex-{slot}-reset-after-seconds"))
        windows.append(
            {"label": _label(wm) if wm else "лимит", "used_pct": round(p, 1),
             "resets_at": int(now + after) if after is not None else None}
        )
    return {"provider": "chatgpt", "windows": windows, "updated_at": int(now)} if windows else None


def _headers_of(kwargs, response_obj) -> dict:
    hp = (kwargs.get("standard_logging_object") or {}).get("hidden_params") or {}
    h = hp.get("additional_headers") or {}
    if not h:
        h = (getattr(response_obj, "_hidden_params", None) or {}).get("additional_headers") or {}
    return h


def _default_resolve_cred(kwargs) -> str | None:
    lp = kwargs.get("litellm_params") or {}
    if lp.get("litellm_credential_name"):
        return lp["litellm_credential_name"]
    mid = (lp.get("model_info") or {}).get("id") or ((lp.get("metadata") or {}).get("model_info") or {}).get("id")
    if not mid:
        return None
    from litellm.proxy.proxy_server import llm_router

    dep = llm_router.get_deployment(model_id=mid) if llm_router else None
    return getattr(getattr(dep, "litellm_params", None), "litellm_credential_name", None)


async def _default_save(cred: str, quota: dict) -> None:
    from prisma import Json

    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return
    tbl = prisma_client.db.litellm_credentialstable
    row = await tbl.find_unique(where={"credential_name": cred})
    if row is None:
        return
    info = dict(row.credential_info or {})
    info["quota"] = quota
    await tbl.update(where={"credential_name": cred}, data={"credential_info": Json(info)})


async def _default_load_rows():
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return []
    rows = await prisma_client.db.litellm_credentialstable.find_many()
    return [(r.credential_name, r.credential_info) for r in rows]


class QuotaTracker(CustomLogger):
    def __init__(self, save=_default_save, clock=time.time, resolve_cred=_default_resolve_cred, load_rows=_default_load_rows):
        super().__init__()
        self.state: dict[str, dict] = {}
        self._saved: dict[str, tuple[float, tuple]] = {}
        self._save, self._clock, self._resolve, self._load_rows = save, clock, resolve_cred, load_rows

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            q = parse_quota(_headers_of(kwargs, response_obj), now=self._clock())
            cred = self._resolve(kwargs) if q else None
            if not q or not cred:
                return
            self.state[cred] = q
            sig = tuple((w["label"], w["used_pct"]) for w in q["windows"])
            at, last = self._saved.get(cred, (0.0, None))
            if sig != last and self._clock() - at >= _THROTTLE:
                self._saved[cred] = (self._clock(), sig)
                await self._save(cred, q)
        except Exception:  # a tracker must never break a request
            verbose_proxy_logger.exception("quota_tracker failed")

    def load(self, rows) -> None:
        """Merge persisted values; never overwrite fresher in-memory ones."""
        for name, info in rows:
            q = (info or {}).get("quota")
            if q and q.get("updated_at", 0) > self.state.get(name, {}).get("updated_at", 0):
                self.state[name] = q

    async def load_from_db(self) -> None:
        try:
            self.load(await self._load_rows())
        except Exception:
            verbose_proxy_logger.exception("quota_tracker: load from db failed")


def _authorized(request) -> bool:
    import jwt

    from litellm.proxy import proxy_server as ps

    mk = str(ps.master_key or "")
    if not mk:
        return False
    if request.headers.get("authorization", "").removeprefix("Bearer ").strip() == mk:
        return True
    tok = request.cookies.get("token")
    if not tok:
        return False
    try:
        jwt.decode(tok, mk, algorithms=["HS256"])
        return True
    except Exception:
        return False


_PAGE = """<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Квоты провайдеров</title>
<style>
:root{--bg:#fff;--fg:#0b1220;--card:#fff;--muted:#f3f4f6;--mfg:#6b7280;--border:#e5e7eb;--ok:#15803d;--warn:#b45309;--bad:#dc2626;--r:.5rem}
@media(prefers-color-scheme:dark){:root{--bg:#3d3d3d;--fg:#f4f4f5;--card:#3d3d3d;--muted:#2a2a2a;--mfg:#c4c4c8;--border:#52525b;--ok:#4ade80;--warn:#fbbf24;--bad:#f87171}}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
h1{font-size:20px;font-weight:600;margin:0 0 4px}.sub{color:var(--mfg);font-size:13px;margin:0 0 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:16px}
.head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:12px}
.name{font-weight:600;word-break:break-all}
.tag{font-size:12px;padding:2px 8px;border-radius:999px;background:var(--muted);color:var(--mfg);white-space:nowrap}
.row{display:flex;justify-content:space-between;font-size:13px;margin-top:10px}.row b{font-weight:600}.row span{color:var(--mfg)}
.bar{height:8px;background:var(--muted);border-radius:999px;overflow:hidden;margin-top:6px}
.bar i{display:block;height:100%;border-radius:999px;background:var(--ok)}.bar i.w{background:var(--warn)}.bar i.d{background:var(--bad)}
.foot{margin-top:14px;font-size:12px;color:var(--mfg)}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
button{font:inherit;font-size:13px;padding:6px 14px;border:1px solid var(--border);border-radius:var(--r);background:var(--card);color:var(--fg);cursor:pointer;white-space:nowrap}
button:hover{background:var(--muted)}button:disabled{opacity:.6;cursor:default}
.empty{color:var(--mfg);padding:32px;text-align:center;border:1px dashed var(--border);border-radius:var(--r)}
</style>
<div class=top><div><h1>Квоты провайдеров</h1><p class=sub>Остаток подписки по каждому credential. Обновляется по мере запросов.</p></div><button id=b type=button>Обновить</button></div>
<div id=r class=grid></div>
<script>
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const f=t=>t?new Date(t*1000).toLocaleString('ru-RU',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'}):'—';
const P={anthropic:'Anthropic',chatgpt:'ChatGPT'};
const btn=document.getElementById('b');
function load(){btn.disabled=true;return fetch(location.pathname.replace(/\/?$/,'/')+'data',{credentials:'same-origin',cache:'no-store'}).then(r=>r.json()).then(d=>{
 const el=document.getElementById('r'),cs=d.credentials||[];
 if(!cs.length){el.className='empty';el.innerHTML='Данных пока нет — они появятся после первых запросов';return}
 el.className='grid';
 el.innerHTML=cs.map(c=>`<div class=card><div class=head><span class=name>${esc(c.name)}</span><span class=tag>${esc(P[c.provider]||c.provider)}</span></div>`+
  c.windows.map(w=>{const u=Math.min(Math.max(w.used_pct,0),100);return `<div class=row><b>${esc(w.label)}</b><span>${w.used_pct}% · сброс ${f(w.resets_at)}</span></div>
  <div class=bar><i class="${u>=90?'d':u>=70?'w':''}" style="width:${u}%"></i></div>`}).join('')+
  `<div class=foot>обновлено ${f(c.updated_at)}</div></div>`).join('');
}).finally(()=>{btn.disabled=false})}
btn.onclick=load;load();
</script>"""

# the admin UI embeds this page in an iframe (general_settings.plugins) from the same origin
_FRAME_HEADERS = {"X-Frame-Options": "SAMEORIGIN", "Content-Security-Policy": "frame-ancestors 'self'"}


def _install(tracker: "QuotaTracker") -> None:
    from starlette.responses import HTMLResponse, JSONResponse
    from starlette.routing import Route

    from litellm.proxy.proxy_server import app

    async def quota_json(request):
        if not _authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        await tracker.load_from_db()
        return JSONResponse({"credentials": [{"name": n, **q} for n, q in sorted(tracker.state.items())]})

    async def quota_page(request):
        if not _authorized(request):
            return HTMLResponse("unauthorized", status_code=401)
        return HTMLResponse(_PAGE, headers=_FRAME_HEADERS)

    if any(getattr(r, "name", "") == "quota_page" for r in app.router.routes):
        return
    app.router.routes.insert(0, Route("/quota", quota_json, methods=["GET"], name="quota_json"))
    # the admin UI scopes its session cookie to /ui, so the page must read its data from under /ui too
    app.router.routes.insert(0, Route("/ui/quota/data", quota_json, methods=["GET"], name="quota_data"))
    for p in ("/ui/quota", "/ui/quota/"):
        app.router.routes.insert(0, Route(p, quota_page, methods=["GET"], name="quota_page"))
    verbose_proxy_logger.warning("quota_tracker: /quota and /ui/quota registered")


class _Installed(QuotaTracker):
    def __init__(self) -> None:
        super().__init__()
        try:
            _install(self)
        except Exception:
            verbose_proxy_logger.exception("quota_tracker: route install failed")


proxy_handler_instance = _Installed()
