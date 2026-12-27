"""Client conversations for the LiteLLM admin, read from the router's own spend logs.

Nothing is stored: the page shows what LiteLLM_SpendLogs holds, so its depth is the log
retention. One log row is one model call and repeats the earlier history, so a conversation is
rebuilt from the final answers of a session plus the user messages that precede each of them.

Loaded as a callback (litellm_settings.callbacks). Routes, proxy admin or master key only:
  GET /ui/dialogs            the page (embedded through general_settings.plugins)
  GET /ui/dialogs/people     people, lobby identity and agent profile joined
  GET /ui/dialogs/sessions   ?person=&offset=
  GET /ui/dialogs/messages   ?session=
"""
import json
import re
from collections import Counter

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger

_PAGE_SIZE = 30
_LOBBY = "lobby"
_GUEST = "guest"

# Hermes chat sessions; bare uuids are one-off and auxiliary calls
_SID = "^[0-9]{8}_[0-9]{6}_"
_MSGS = (
    "jsonb_array_elements(case when jsonb_typeof({r}.proxy_server_request->'messages')='array' "
    "then {r}.proxy_server_request->'messages' else '[]'::jsonb end) with ordinality"
)
_FINAL = (
    "(coalesce(jsonb_typeof({r}.response->'choices'->0->'message'->'tool_calls'),'null')<>'array' "
    "and coalesce({r}.response->'choices'->0->'message'->>'content','')<>'')"
)
# user messages after the last final answer already present in the request
_NEW_USERS = (
    "(select json_agg(e->'content' order by o)::text from " + _MSGS + " x(e,o) where e->>'role'='user' and o > "
    "coalesce((select max(o2) from " + _MSGS + " y(e2,o2) where e2->>'role'='assistant' "
    "and coalesce(jsonb_typeof(e2->'tool_calls'),'null')<>'array' and coalesce(e2->>'content','')<>''),0))"
)
# tools called by a response; only the tool_call wrapper needs its arguments, they hold the real names
_TOOLS = (
    "(select json_agg(json_build_array(c->'function'->>'name', case when c->'function'->>'name'='tool_call' "
    "then c->'function'->>'arguments' end) order by o)::text from jsonb_array_elements("
    "case when jsonb_typeof({r}.response->'choices'->0->'message'->'tool_calls')='array' "
    "then {r}.response->'choices'->0->'message'->'tool_calls' else '[]'::jsonb end) with ordinality x(c,o))"
)
_REVIEW = "Review the conversation above"
_LAST_USER = "jsonb_path_query_array({r}.proxy_server_request, '$.messages[*] ? (@.role==\"user\")')->-1->>'content'"
_SYSTEM = "(select string_agg(e->>'content',' ') from " + _MSGS + " x(e,o) where e->>'role'='system')"

SQL_USERS = """select user_id, metadata::text as metadata, extract(epoch from created_at)::float8 as created
from "LiteLLM_UserTable" """

SQL_SESSIONS = f"""select session_id, coalesce("user",'') as usr, coalesce(team_id,'') as team,
 case when team_id='{_LOBBY}' then coalesce(metadata->>'user_api_key_customer_member_id','') else '' end as member,
 extract(epoch from min("startTime"))::float8 as first, extract(epoch from max("startTime"))::float8 as last
from "LiteLLM_SpendLogs"
where session_id ~ '{_SID}' and model_group is distinct from 'compressor'
group by 1,2,3,4"""

SQL_HEADS = f"""select k.sid as session_id, substring(h.sys from '[*][*]Source:[*][*] (.{{0,20}})') as src,
 substring(h.sys from '[*][*]User:[*][*] (.{{0,80}})') as who, h.users
from unnest(string_to_array($1, ',')) as k(sid)
cross join lateral (select {_SYSTEM.format(r='s')} as sys, {_NEW_USERS.format(r='s')} as users
 from (select proxy_server_request from "LiteLLM_SpendLogs" where session_id=k.sid
  and model_group is distinct from 'compressor' order by "startTime" limit 1) s) h"""

SQL_MESSAGES = f"""with r as (select request_id, "startTime" as t, {_FINAL.format(r='l')} as final,
  row_number() over (order by "startTime" desc) as rn
 from "LiteLLM_SpendLogs" l where session_id=$1 and model_group is distinct from 'compressor')
select extract(epoch from r.t)::float8 as at, r.final, coalesce(s.team_id,'') as team, s.status, s.model,
 case when r.final or r.rn=1 then {_NEW_USERS.format(r='s')} end as users,
 case when not r.final and coalesce({_LAST_USER.format(r='s')},'') not like '{_REVIEW}%' then {_TOOLS.format(r='s')} end as tools,
 case when r.final then s.response->'choices'->0->'message'->>'content' end as answer
from r join "LiteLLM_SpendLogs" s using (request_id) order by r.t"""


# ---- text -----------------------------------------------------------------------------------

_SKIP = re.compile(
    r"^\s*(?:\[[^\]\n]{1,80}\]\s*)?(?:Review the conversation above|\[ASYNC DELEGATION|\[IMPORTANT: Background process"
    r"|\[Cron delivery|\[Continuing toward your standing goal)"
)
_NOISE = [
    re.compile(r"\[/?OUT-OF-BAND USER MESSAGE[^\]]*\]"),
    re.compile(
        r"Gateway message origin \(JSON data[^\n]*\n\{[^\n]*\}\n"
        r"Do not guess a reply destination when these fields are insufficient\.\s*"
    ),
    re.compile(r"\[System: The skills available in this conversation changed.*?\](?=\s*(?:\n|$))", re.S),
    re.compile(r"\[System note: This is the user's very first message ever\..*?not an interrogation\.\]", re.S),
    re.compile(r"\[System note: .*?\](?=\s*(?:\n\n|$))", re.S),
    re.compile(r"\[Note: model was just switched[^\]]*\]"),
    re.compile(r"\[image '[^\n]*?' saved at: [^\]]*\]"),
]
_MEDIA = [
    (re.compile(r"\[User sent audio: [^\]]*\]"), "🎤 голосовое"),
    (re.compile(r"\[The user sent an image but.*?using image_url: [^\]]*\]", re.S), "🖼 изображение"),
    (re.compile(r"\[The user sent an image~.*?\](?=\s*(?:\n\n|$))", re.S), "🖼 изображение"),
    (re.compile(r"\[The user sent a video attachment: '([^']*)'[^\]]*\]"), r"🎬 \1"),
    (re.compile(r"\[The user sent a document: '([^']*)'[^\]]*\]"), r"📎 \1"),
]


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for part in content if isinstance(content, list) else []:
        if isinstance(part, dict):
            if isinstance(part.get("text"), str):
                out.append(part["text"])
            elif "image" in str(part.get("type")):
                out.append("🖼 изображение")
    return "\n".join(out)


def clean_user(content) -> str:
    """The words the person wrote; '' for notes that Hermes sends in the user role."""
    t = text_of(content)
    if t.lstrip().startswith("[CONTEXT COMPACTION"):
        t = re.split(r"--- END OF CONTEXT SUMMARY[^\n]*", t)[-1] if "--- END OF CONTEXT SUMMARY" in t else ""
    t = re.sub(r"\[STILL IN PROGRESS[^\]]*\]", "", t)
    if "[INTERNAL NOTIFICATION" in t or _SKIP.match(t):
        return ""
    for rx in _NOISE:
        t = rx.sub("", t)
    for rx, repl in _MEDIA:
        t = rx.sub(repl, t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def _is_review(contents) -> bool:
    return bool(contents) and text_of(contents[-1]).lstrip().startswith(_REVIEW)


def tool_names(raw) -> list:
    """Names from [[name, arguments of tool_call or null], ...]; tool_call gives the tools it wraps."""
    out = []
    for name, args in json.loads(raw or "[]"):
        inner = []
        if args:
            try:
                parsed = json.loads(args)
                calls = parsed.get("calls") or [parsed]
                inner = [c["name"] for c in calls if isinstance(c, dict) and isinstance(c.get("name"), str)]
            except (ValueError, AttributeError, TypeError):
                pass
        out += inner or [name or "?"]
    return [re.sub(r"^connectors__(.+?)__", r"\1: ", n) for n in out]


def tools_line(names) -> str:
    return " · ".join(n if c == 1 else f"{n} ×{c}" for n, c in Counter(names).items())


def build_messages(rows) -> list:
    out, pending, tools, models = [], [], [], []
    seen = set()
    for r in rows:
        contents = json.loads(r["users"] or "[]")
        if _is_review(contents):  # background skill review, the client never sees it
            continue
        tools += tool_names(r["tools"])
        if r["final"] or r["tools"]:  # not failed calls and not the steps of a background review
            models.append((r["model"] or "?").split("/")[-1])
        for c in contents:
            t = clean_user(c)
            repeated = text_of(c).lstrip().startswith("[CONTEXT COMPACTION") and t in seen
            if t and t not in pending and not repeated:
                pending.append(t)
                seen.add(t)
                out.append({"role": "user", "text": t, "at": r["at"], "team": r["team"]})
        if r["final"]:
            out.append({"role": "assistant", "text": r["answer"], "at": r["at"], "team": r["team"],
                        "tools": tools_line(tools), "models": " · ".join(dict.fromkeys(models))})
            pending, tools, models = [], [], []
    if out and out[-1]["role"] == "user":
        out.append({"role": "none", "text": "В логах нет ответа на это сообщение", "at": out[-1]["at"], "team": out[-1]["team"], "tools": tools_line(tools)})
    return out


def label(raw) -> str:
    """The value of a system prompt field; the prompt may be JSON-escaped."""
    v = re.split(r"\\n|\n", raw or "")[0].replace('\\"', '"').strip()
    m = re.match(r'"([^"]*)"?', v)
    return (m.group(1) if m else v).strip()


# ---- people ---------------------------------------------------------------------------------


def stage_of(team: str) -> str:
    # client teams that existed before the guest/paid split were all paid
    return team if team in (_LOBBY, _GUEST) else "paid"


def join_people(users, sessions) -> dict:
    """{key: person}. Key = agent profile, or the lobby id while the person has no profile."""
    owner, created = {}, {}
    for u in users:
        try:
            ids = (json.loads(u["metadata"] or "{}") or {}).get("person") or []
        except ValueError:
            ids = []
        for i in [ids] if isinstance(ids, str) else ids:
            owner[i] = u["user_id"]
        created[u["user_id"]] = u["created"]
    people = {}
    for s in sessions:
        key = s["usr"] or owner.get(s["member"]) or s["member"]
        if not key:
            continue
        p = people.setdefault(key, {"key": key, "ids": set(), "last": 0, "sessions": {}, "created": None})
        if s["member"]:
            p["ids"].add(s["member"])
        if key in created:
            p["created"] = created[key]
            p["ids"].update(i for i, o in owner.items() if o == key)
        x = p["sessions"].setdefault(s["session_id"], {"id": s["session_id"], "first": s["first"], "last": 0, "stage": ""})
        x["first"] = min(x["first"], s["first"])
        if s["last"] >= x["last"]:
            x["last"], x["stage"] = s["last"], stage_of(s["team"])
        if s["last"] >= p["last"]:
            p["last"], p["stage"] = s["last"], stage_of(s["team"])
    for p in people.values():
        p["ids"] = sorted(p["ids"])
        p["sessions"] = sorted(p["sessions"].values(), key=lambda x: -x["last"])
    return people


async def _default_query(sql: str, *args):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return []
    return await prisma_client.db.query_raw(sql, *args)


class Dialogs:
    def __init__(self, query=_default_query):
        self._q = query
        self._names: dict[str, str] = {}

    async def _people(self) -> dict:
        return join_people(await self._q(SQL_USERS), await self._q(SQL_SESSIONS))

    async def _heads(self, ids) -> dict:
        return {h["session_id"]: h for h in await self._q(SQL_HEADS, ",".join(ids))} if ids else {}

    async def people(self) -> list:
        people = await self._people()
        ask = {k: [s["id"] for s in p["sessions"][:3]] for k, p in people.items() if k not in self._names}
        heads = await self._heads([i for ids in ask.values() for i in ids])
        for k, ids in ask.items():
            name = next((n for n in (label((heads.get(i) or {}).get("who")) for i in ids) if n), "")
            if name:
                self._names[k] = name
        out = [
            {"key": k, "name": self._names.get(k, ""), "ids": p["ids"], "last": p["last"], "stage": p["stage"]}
            for k, p in people.items()
        ]
        return sorted(out, key=lambda p: -p["last"])

    async def sessions(self, key: str, offset: int) -> dict:
        p = (await self._people()).get(key)
        if not p:
            return {"sessions": [], "next": None, "created": None}
        part = p["sessions"][offset : offset + _PAGE_SIZE]
        heads = await self._heads([s["id"] for s in part])
        out = []
        for s in part:
            h = heads.get(s["id"]) or {}
            if not h.get("src"):  # subagents and jobs have no chat behind them
                continue
            texts = [t for t in (clean_user(c) for c in json.loads(h["users"] or "[]")) if t]
            channel = re.match(r"\w*", h["src"]).group(0)
            out.append({**s, "channel": channel, "title": (texts[-1] if texts else "")[:140]})
        end = offset + _PAGE_SIZE
        return {"sessions": out, "next": end if end < len(p["sessions"]) else None, "created": p["created"]}

    async def messages(self, session: str) -> list:
        return build_messages(await self._q(SQL_MESSAGES, session))


# ---- http -----------------------------------------------------------------------------------


def _authorized(request) -> bool:
    """Master key or a proxy admin session. Other UI users must not read clients' conversations."""
    import secrets

    import jwt

    from litellm.proxy import proxy_server as ps

    mk = str(ps.master_key or "")
    if not mk:
        return False
    bearer = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if secrets.compare_digest(bearer.encode(), mk.encode()):
        return True
    try:
        claims = jwt.decode(request.cookies.get("token") or "", mk, algorithms=["HS256"])
    except Exception:
        return False
    return claims.get("user_role") == "proxy_admin"


_PAGE = r"""<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Диалоги</title>
<style>
:root{--bg:#fff;--fg:#0b1220;--muted:#f3f4f6;--mfg:#4b5563;--border:#e5e7eb;--me:#dbeafe;--sel:#eef2ff;--code:#e5e7eb;--lobby:#b45309;--guest:#1d4ed8;--paid:#15803d}
@media(prefers-color-scheme:dark){:root{--bg:#262626;--fg:#f4f4f5;--muted:#363636;--mfg:#b4b4b8;--border:#484848;--me:#1e3a5f;--sel:#3b3b46;--code:#1f1f1f;--lobby:#fbbf24;--guest:#93c5fd;--paid:#4ade80}}
*{box-sizing:border-box}
body{margin:0;height:100vh;height:100dvh;display:grid;grid-template-columns:270px 310px 1fr;background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.col{display:flex;flex-direction:column;min-width:0;min-height:0;border-right:1px solid var(--border)}
.head{padding:12px;border-bottom:1px solid var(--border)}.list{overflow:auto;flex:1}
h1{font-size:16px;margin:0}.title{display:flex;justify-content:space-between;align-items:center;gap:8px;min-height:30px;overflow-wrap:anywhere}
input,select,button{font:inherit;font-size:13px;color:var(--fg);background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:5px 10px}
input,select{width:100%;margin-top:8px}button{cursor:pointer}
.item{display:block;width:100%;text-align:left;border:0;border-bottom:1px solid var(--border);border-radius:0;padding:10px 12px}
.item:hover{background:var(--muted)}.item.on{background:var(--sel)}
.line{display:flex;justify-content:space-between;gap:8px}.line b{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sub{color:var(--mfg);font-size:12px;overflow-wrap:anywhere}.nowrap{white-space:nowrap}
.lobby{color:var(--lobby)}.guest{color:var(--guest)}.paid{color:var(--paid)}
.mark{padding:8px 12px;font-size:12px;color:var(--mfg);background:var(--muted);text-align:center}
#msgs{padding:16px}.m{max-width:760px;margin:0 0 12px;padding:9px 13px;border-radius:12px;background:var(--muted);white-space:pre-wrap;overflow-wrap:anywhere}
.m.user{background:var(--me);margin-left:auto;width:fit-content}.m.none{background:none;border:1px dashed var(--border);color:var(--mfg)}
.m .sub{display:block;margin-top:4px}.m .tools{margin:0 0 4px}
.m a{color:var(--guest)}.m code{font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--code);border-radius:4px;padding:1px 4px}
.m pre{margin:6px 0;padding:8px 10px;background:var(--code);border-radius:8px;overflow-x:auto;white-space:pre;overflow-wrap:normal}.m pre code{background:none;padding:0}
.m blockquote{margin:6px 0;padding:2px 10px;border-left:3px solid var(--guest)}
.m .tbl{overflow-x:auto;margin:6px 0}.m table{border-collapse:collapse;font-size:13px}.m th,.m td{border:1px solid var(--border);padding:4px 8px;text-align:left;overflow-wrap:normal}
.spoiler{background:var(--mfg);color:transparent;border-radius:4px;cursor:pointer}.spoiler *{color:transparent}.spoiler.open,.spoiler.open *{background:none;color:inherit}.empty{padding:24px;color:var(--mfg);text-align:center}.back{display:none;flex-shrink:0;min-height:40px}
@media(max-width:900px){body{grid-template-columns:1fr}.col{display:none;border:0}body[data-v=people] #cp,body[data-v=sessions] #cs,body[data-v=chat] #cm{display:flex}.back{display:inline-block}}
</style>
<body data-v=people>
<div class=col id=cp><div class=head><div class=title><h1>Диалоги</h1><button id=reload type=button>Обновить</button></div>
<input id=q placeholder="Имя, профиль или ID"><select id=f><option value="">Все</option><option value=stuck>Застряли в лобби</option><option value=guest>Гости с профилем</option><option value=paid>Платные</option></select></div><div class=list id=people></div></div>
<div class=col id=cs><div class=head><div class=title><b id=pname>Сессии</b><button class=back data-to=people type=button>Назад</button></div></div><div class=list id=sessions><div class=empty>Выберите человека</div></div></div>
<div class=col id=cm><div class=head><div class=title><b id=sname>Переписка</b><button class=back data-to=sessions type=button>Назад</button></div></div><div class=list id=msgs><div class=empty>Выберите сессию</div></div></div>
<script>
const $=i=>document.getElementById(i),S={lobby:'лобби',guest:'гость',paid:'платный'};
const base=location.pathname.replace(/\/?$/,'/');
const t=x=>new Date(x*1000).toLocaleString('ru-RU',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'});
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const get=(p,q)=>fetch(base+p+(q?'?'+new URLSearchParams(q):''),{credentials:'same-origin',cache:'no-store'}).then(r=>{if(!r.ok)throw new Error(r.status===401?'Нет доступа: войдите как администратор':'Ошибка '+r.status);return r.json()});
const note=(box,text)=>box.replaceChildren(el('div','empty',text));
const view=v=>document.body.dataset.v=v;
const pick=(box,b)=>{box.querySelectorAll('.on').forEach(x=>x.classList.remove('on'));b.classList.add('on')};
let all=[],person=null,session=null;
function line(a,b,cls){const l=el('div','line');l.append(el('b','',a),el('span','sub nowrap '+(cls||''),b));return l}
function drawPeople(){const q=$('q').value.trim().toLowerCase(),f=$('f').value;
 const xs=all.filter(p=>(!f||p.stage===(f==='stuck'?'lobby':f))&&(!q||[p.name,p.key,...p.ids].join(' ').toLowerCase().includes(q)));
 if(!xs.length)return note($('people'),'Никого не найдено');
 $('people').replaceChildren(...xs.map(p=>{const b=el('button','item'+(p.key===person?' on':''));b.type='button';
  const l=el('div','line');const ids=el('span','sub');[...new Set([p.key,...p.ids])].forEach((x,i)=>ids.append(i?' · ':'',el('span','nowrap',x)));l.append(ids,el('span','sub nowrap',t(p.last)));
  b.append(line(p.name||p.key,S[p.stage],p.stage),l);
  b.onclick=()=>{pick($('people'),b);openPerson(p)};return b}))}
function loadPeople(){$('reload').disabled=true;note($('people'),'Загрузка…');
 return get('people').then(d=>{all=d.people;drawPeople()}).catch(e=>note($('people'),e.message)).finally(()=>$('reload').disabled=false)}
function openPerson(p){person=p.key;session=null;$('pname').textContent=p.name||p.key;note($('msgs'),'Выберите сессию');$('sname').textContent='Переписка';view('sessions');note($('sessions'),'Загрузка…');more(p,0,{marked:false,n:0})}
function more(p,offset,st){return get('sessions',{person:p.key,offset}).then(d=>{if(person!==p.key)return;const box=$('sessions');if(!offset)box.replaceChildren();
 const mark=()=>{st.marked=true;box.append(el('div','mark','Создан профиль '+p.key+' · '+t(d.created)))};
 for(const s of d.sessions){if(d.created&&!st.marked&&s.stage==='lobby')mark();st.n++;
  const b=el('button','item');b.type='button';b.append(line(s.title||'Без текста',S[s.stage],s.stage),el('div','sub',s.channel+' · '+t(s.first)+(s.last-s.first>60?' – '+t(s.last):'')));
  b.onclick=()=>{pick(box,b);openSession(s)};box.append(b)}
 if(d.next!=null){const b=el('button','item sub','Показать более ранние');b.type='button';b.onclick=()=>{b.disabled=true;more(p,d.next,st).then(()=>b.remove())};box.append(b);if(!st.n)b.click()}
 else if(!st.n)note(box,'В логах нет переписки')}).catch(e=>{if(person===p.key)note($('sessions'),e.message)})}
// Markdown of the agent's answers, by the rules of Hermes' telegram_markdown.py: "_" and list markers stay text
const INLINE=new RegExp([
 '(?<!`)(`{1,2})(?!`)([^`\\n]+)\\1(?!`)',
 '\\[([^\\]]+)\\]\\(([^()]*(?:\\([^()]*\\)[^()]*)*)\\)',
 '(https?:\\/\\/[^\\s<>*|~]+)',
 '^#{1,6}[ \\t]+(.+)$',
 '(?<![\\\\*])\\*\\*\\*(?=[^\\s*])([^\\n]+?)(?<=[^\\s*])\\*\\*\\*(?!\\*)',
 '(?<!\\\\)\\*\\*(?=\\S)((?:(?!\\n\\n)[^])+?)(?<=\\S)\\*\\*(?!\\*)',
 '(?<![\\\\*])\\*(?=[^\\s*])((?:\\*\\*[^\\n]+?\\*\\*|[^\\n*])+)(?<=\\S)\\*(?!\\*)',
 '~~(.+?)~~','\\|\\|(.+?)\\|\\|','^MEDIA:[ \\t]*(\\S.*)$'].join('|'),'gm');
function link(label,url){url=url.trim();
 if(/^[a-z0-9-]+(\.[a-z0-9-]+)+([\/?#:]\S*)?$/i.test(url))url='https://'+url;
 if(!/^(https?:\/\/|mailto:|tg:)\S+$/i.test(url))return inline(el('span'),label);
 const a=inline(el('a'),label);a.href=url;a.target='_blank';a.rel='noopener noreferrer';return a}
function inline(box,src){let pos=0;
 for(const m of src.matchAll(INLINE)){let n,end=m.index+m[0].length;
  if(m[2]!=null)n=el('code','',m[2]);
  else if(m[3]!=null)n=link(m[3],m[4]);
  else if(m[5]!=null){let u=m[5].replace(/[.,;:!?'"]+$/,'');if(u.endsWith(')')&&!u.includes('('))u=u.replace(/[).,;:!?'"]+$/,'');
   n=el('a','',u);n.href=u;n.target='_blank';n.rel='noopener noreferrer';end=m.index+u.length}
  else if(m[6]!=null)n=inline(el('b'),m[6].replace(/\*\*(.+?)\*\*/g,'$1'));
  else if(m[7]!=null){n=el('b');n.append(inline(el('i'),m[7]))}
  else if(m[8]!=null)n=inline(el('b'),m[8]);
  else if(m[9]!=null)n=inline(el('i'),m[9]);
  else if(m[10]!=null)n=inline(el('s'),m[10]);
  else if(m[11]!=null){n=inline(el('span','spoiler'),m[11]);n.onclick=()=>n.classList.add('open')}
  else n=el('span','','📎 '+m[12].trim().replace(/^[`"']|[`"']$/g,'').split('/').pop());
  box.append(src.slice(pos,m.index),n);pos=end}
 box.append(src.slice(pos));return box}
const cells=l=>l.trim().replace(/^\||\|$/g,'').split(/(?<!\\)\|/).map(c=>c.trim().replace(/\\\|/g,'|'));
function table(rows){const w=el('div','tbl'),tb=el('table');
 rows.forEach((r,i)=>{if(i===1)return;const tr=el('tr');cells(r).forEach(c=>tr.append(inline(el(i?'td':'th'),c)));tb.append(tr)});w.append(tb);return w}
function prose(box,src){const ls=src.split('\n');let text=[];
 const flush=()=>{const x=text.join('\n').replace(/^\s*\n|\s+$/g,'');text=[];if(x)box.append(inline(el('div'),x))};
 for(let i=0;i<ls.length;i++){
  if(ls[i].includes('|')&&/^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$/.test(ls[i+1]||'')){flush();let j=i+2;while(j<ls.length&&ls[j].includes('|'))j++;box.append(table(ls.slice(i,j)));i=j-1}
  else if(/^(\*\*)?>{1,3} /.test(ls[i])){flush();const q=[];while(i<ls.length&&/^(\*\*)?>{1,3}( |$)/.test(ls[i]))q.push(ls[i++].replace(/^(\*\*)?>{1,3} ?/,''));i--;box.append(inline(el('blockquote'),q.join('\n')))}
  else text.push(ls[i])}
 flush()}
function md(box,src){src=src.replace(/\r\n/g,'\n').replace(/\[\[audio_as_voice\]\]\n?/g,'');let pos=0;
 for(const m of src.matchAll(/^((?:(?!```)[^\n])*)```[^`\n]*\n([^]*?)^[ \t]*```[ \t]*$/gm)){
  prose(box,src.slice(pos,m.index)+m[1]);const pre=el('pre');pre.append(el('code','',m[2].replace(/\n$/,'')));box.append(pre);pos=m.index+m[0].length}
 prose(box,src.slice(pos));return box}
function openSession(s){session=s.id;view('chat');$('sname').textContent=s.title||'Переписка';note($('msgs'),'Загрузка…');
 get('messages',{session:s.id}).then(d=>{if(session!==s.id)return;if(!d.messages.length)return note($('msgs'),'В логах нет сообщений');
  $('msgs').replaceChildren(...d.messages.map(m=>{const e=m.role==='assistant'?md(el('div','m assistant'),m.text):el('div','m '+m.role,m.text);if(m.tools)e.prepend(el('span','sub tools','🔧 '+m.tools));if(m.role!=='none')e.append(el('span','sub',(m.role==='user'?'Клиент':'Агент')+' · '+t(m.at)+(m.models?' · '+m.models:'')));return e}));$('msgs').scrollTop=0}).catch(e=>{if(session===s.id)note($('msgs'),e.message)})}
document.querySelectorAll('.back').forEach(b=>b.onclick=()=>view(b.dataset.to));
$('q').oninput=drawPeople;$('f').onchange=drawPeople;$('reload').onclick=loadPeople;loadPeople();
</script>"""

# the admin UI embeds this page in an iframe (general_settings.plugins) from the same origin
_HEADERS = {
    "X-Frame-Options": "SAMEORIGIN",
    "Content-Security-Policy": "frame-ancestors 'self'",
    "Cache-Control": "no-store",
}


def make_routes(dialogs: Dialogs, authorized=_authorized) -> list:
    from starlette.responses import HTMLResponse, JSONResponse
    from starlette.routing import Route

    def guarded(name, handler):
        async def endpoint(request):
            if not authorized(request):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            try:
                return JSONResponse(await handler(request.query_params), headers=_HEADERS)
            except Exception:
                verbose_proxy_logger.exception("dialogs_page: %s failed", name)
                return JSONResponse({"error": "internal error"}, status_code=500)

        return Route(f"/ui/dialogs/{name}", endpoint, methods=["GET"], name=f"dialogs_{name}")

    async def page(request):
        if not authorized(request):
            return HTMLResponse("unauthorized", status_code=401)
        return HTMLResponse(_PAGE, headers=_HEADERS)

    async def people(q):
        return {"people": await dialogs.people()}

    async def sessions(q):
        offset = q.get("offset", "0")
        return await dialogs.sessions(q.get("person", ""), int(offset) if offset.isdigit() else 0)

    async def messages(q):
        return {"messages": await dialogs.messages(q.get("session", ""))}

    return [
        guarded("people", people),
        guarded("sessions", sessions),
        guarded("messages", messages),
        *(Route(p, page, methods=["GET"], name="dialogs_page") for p in ("/ui/dialogs", "/ui/dialogs/")),
    ]


class _Installed(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        try:
            from litellm.proxy.proxy_server import app

            if not any(getattr(r, "name", "") == "dialogs_page" for r in app.router.routes):
                app.router.routes[0:0] = make_routes(Dialogs())  # ahead of the /ui static mount
        except Exception:
            verbose_proxy_logger.exception("dialogs_page: route install failed")


proxy_handler_instance = _Installed()
