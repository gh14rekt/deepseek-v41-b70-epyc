#!/usr/bin/env python3
"""api85: an OpenAI-compatible loopback adapter in front of Codex's TP8 multi-slot worker (steve85).

It is based on legacy85/server/server.py (serve-1). The changes from serve-1 are:
  * One held session per owner (0..slots-1). The owner comes from the API key (keys file). Each owner has at most one
    active request at the worker and the rest wait in a per-owner queue (H3).
  * Full IDs go to the worker on every turn. The live worker reuses only a strict extension of held KV and
    reports it in @@P (H4). The optional D! frame refuses if that continuation is unavailable. The adapter keeps its own copy of the held ids only for the tokenizer seam and to log
    mismatches (M5).
  * Interrupted answers (cancel/length/stop) keep held = prompt + emitted ids, which is what the worker holds. Only an
    answer the client saw in full can be substituted back by merge_known. A stop-string cut forces a plain re-render,
    and the worker's LCP takes care of the rest (M1).
  * SSE keepalive comments while queued or reading. The client disconnect is polled, so a cancel reaches the worker
    even before the first token (M3, M2 on the adapter side).
  * Tool results are put in tool_calls order before rendering, on every path (M4).
  * finish_reason is "length" when a tool-call block is cut off. The stop-string scan is incremental (L1, L2).
  * Loopback only, Host header checked, keys only in the Authorization / x-api-key headers (never in URLs).
  * Greedy by default. Profile 250 accepts optional temperature, top_p and min_p when sampling231 is enabled.
  * Two front-ends over one driver: OpenAI /v1/chat/completions (OpenCode, the chat page) and Anthropic Messages
    /v1/messages + /v1/messages/count_tokens (DSH). Listing at /v1/models and /models (DSH reads <origin>/models).
    Dynamic worker uses a shared 512K pool. Legacy model IDs retain 128K.
Default listen port 47386 (the live-test port).

Wire (ASCII, '\n'-terminated, decimal ids), agreed with Codex in steve85-wire / steve85-wire-yes:
  adapter -> worker:  G <rid> <owner> <max_new> <nstop> [stop ids...] <length> [ids...]
                      C <rid>
  Dynamic worker: D <rid> <context> <owner> <max_new> <nstop> [stop ids...] <length> [ids...]
  Profile 250: S, S+ and S! take temperature and top_p immediately after <rid>,
               then the same fields as D, D+ and D! respectively. See ../LIVE.md.
               N, N+ and N! take min_p as a third number. Only sent to a worker that announces minp=1.
  worker -> adapter:  @@READY proto=1 slots=<n> maxctx=<n> eos=<id>
                      @@J <rid> <done>                       (optional D+ job, completed prompt tokens including reuse)
    in (conditional)  D! <rid> <required-held> <context> <owner> <max-new> <stop-count> <stops...> <n> <ids...>
                      @@P <rid> reused=<n> prefill=<m>          (once, before the first @@T)
                      @@T <rid> <id> [<id>...]                  (committed tokens; a stop id that ends the answer is
                                                                 included. The worker's held KV after @@END is the prompt
                                                                 + every emitted id EXCEPT the final sampled one, which an
                                                                 exact extension recomputes. @@P is authoritative: the
                                                                 adapter never reports or assumes reuse of its own.)
                      @@END <rid> stop|length|cancelled|error [code]   (exactly once per rid)
"""
import argparse
import asyncio
import hmac
import itertools
import json
import os
import re
import shlex
import stat
import sys
import threading
import time
import uuid
from pathlib import Path

import jinja2
from aiohttp import web

HERE = Path(__file__).resolve().parent
THINK_END = 128822  # </think>
TOOL_ERROR_PREFIX = "[tool error] "
EOS_DEFAULT = 1  # <｜end▁of▁sentence｜>; checked against the tokenizer and @@READY
PROTO = "1"


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")


LOG_FILE = None
CFG = {}


def jerr(cls, msg, typ="invalid_request_error", code=None):
    """An error body both OpenAI and Anthropic clients read: {"type": "error", "error": {type, message, code}}."""
    e = {"type": typ, "message": msg}
    if code:
        e["code"] = code
    return cls(text=json.dumps({"type": "error", "error": e}), content_type="application/json")


def too_long(n, maxctx):
    # worded so DSH's isContextWindowExceededError ("prompt is too long for this model", "maximum context length")
    # and OpenAI clients (code context_length_exceeded) both classify it as a context overflow
    return jerr(web.HTTPBadRequest, f"prompt is too long for this model: {n} tokens; the maximum context length is "
                f"{maxctx} tokens (input + output, per user)", code="context_length_exceeded")


# ---------------------------------------------------------------------------------------------- tokenizer
class Tokenizer:
    """llama.cpp's tokenizer for this model (bin/tokhelper, vocabulary only). A CPU helper, not the worker."""

    def __init__(self, tokhelper, gguf, libdir):
        import subprocess
        env = dict(os.environ, LD_LIBRARY_PATH=str(libdir))
        self.p = subprocess.Popen([str(tokhelper), str(gguf)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.lock = threading.Lock()
        self.p.stdin.write(b"V\n")
        self.p.stdin.flush()
        n = int(self.p.stdout.readline().split()[1])
        self.pieces = [bytes.fromhex(self.p.stdout.readline().strip().decode()) for _ in range(n)]

    def encode(self, text_bytes: bytes):
        if not text_bytes:
            return []
        with self.lock:
            self.p.stdin.write(b"T " + text_bytes.hex().encode() + b"\n")
            self.p.stdin.flush()
            r = self.p.stdout.readline().split()
        if not r or r[0] != b"I":
            raise RuntimeError("tokenizer failed")
        return [int(x) for x in r[1:]]

    def eos_id(self):
        try:
            return self.pieces.index("<｜end▁of▁sentence｜>".encode())
        except ValueError:
            return None

    def bytes_of(self, ids):
        return b"".join(self.pieces[i] for i in ids)


class StreamText:
    """Token bytes in, whole UTF-8 text out (a character split over tokens waits for its last byte)."""

    def __init__(self):
        self.buf = b""

    def add(self, b: bytes) -> str:
        self.buf += b
        for cut in range(len(self.buf), max(-1, len(self.buf) - 4), -1):
            try:
                s = self.buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[cut:]
            return s
        return ""

    def flush(self) -> str:
        s = self.buf.decode("utf-8", "replace")
        self.buf = b""
        return s


# ---------------------------------------------------------------------------------------------- template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


_jenv = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
_jenv.filters["tojson"] = _tojson
_jenv.globals["raise_exception"] = _raise
TEMPLATE = _jenv.from_string((HERE / "chat_template.jinja").read_text())


def render(messages, thinking: bool, effort, tools=None, response_format=None) -> str:
    kw = dict(messages=messages, add_generation_prompt=True, thinking_mode="thinking" if thinking else "chat",
              drop_thinking=False, reasoning_effort=effort)
    if tools:
        kw["tools"] = tools
    if response_format:
        kw["response_format"] = response_format
    return TEMPLATE.render(**kw)


# ---------------------------------------------------------------------------------------------- tool calls
DSML = "｜DSML｜"
CALLS_TAG = "<" + DSML + " calls>"
CALLS_CLOSE = "</" + DSML + " calls>"
CALLS_OPEN = "\n\n" + CALLS_TAG
INVOKE_CLOSE = "</" + DSML + " invoke>"
PARAM_CLOSE = "</" + DSML + " parameter>"
RE_CALLS = re.compile(CALLS_TAG + r"\n?(.*?)\n?" + CALLS_CLOSE, re.S)
RE_INVOKE = re.compile(r"<" + DSML + r' invoke name="([^"]*)">\n?(.*?)\n?' + INVOKE_CLOSE, re.S)
RE_PARAM = re.compile(r"<" + DSML + r' parameter name="([^"]*)" string="(true|false)">(.*?)' + PARAM_CLOSE, re.S)
RE_SPACE = re.compile(r"\s*")


class Grammar:
    """The tags of a calls block with what may stand before each of them."""

    def __init__(self, gap, last):
        invoke, param = r"<" + DSML + r' invoke name="([^"]*)">', r"<" + DSML + r' parameter name="([^"]*)" string="(true|false)">'
        self.calls_end = re.compile(gap + CALLS_CLOSE)
        self.invoke = re.compile(gap + invoke)
        self.param = re.compile(gap + param)
        self.invoke_end = re.compile(last + INVOKE_CLOSE + "(?=" + gap + "(?:" + CALLS_CLOSE + "|" + invoke + "))")


WRITTEN = Grammar(r"\n", r"\n\n?")          # as chat_template.jinja writes it
SPACED = Grammar(r"\s*", r"\s*")


def cut_tag(text, i):
    """Whether the text ends at i, or inside the tag that starts there (or in the one after a closed invoke)."""
    i = RE_SPACE.match(text, i).end()
    if text.startswith(INVOKE_CLOSE, i):
        i = RE_SPACE.match(text, i + len(INVOKE_CLOSE)).end()
    return text.find(">", i) < 0 and (CALLS_CLOSE.startswith(text[i:i + 3]) or text.startswith("<" + DSML[0], i))


def scan_calls(text, i, cut=False, g=WRITTEN):
    """The calls block at i, read in the order it was written: [(name, [(key, is string, value)])].
    A value is written as it is, so it may hold any tag, even a whole calls block. Of the readings that follow the
    grammar the one with the shortest values that uses the whole text wins, else the first complete one, unless the
    answer was cut off. None: the text ends inside the block. ValueError: not this grammar.
    Values stay positions until a reading is chosen: a batch of n parameters has about n * n possible values."""
    start, first, odd, dead = i, None, False, set()
    todo = [(i + len(CALLS_TAG), None, (), None)]   # position, open call, what was read (a linked list), open value
    while todo:
        i, name, read, value = todo.pop()
        if value:                               # the next closer this value may end at; the later ones wait below it
            j = text.find(PARAM_CLOSE, i)
            while j >= 0:
                k = j + len(PARAM_CLOSE)
                if g.param.match(text, k) or g.invoke_end.match(text, k):
                    todo.append((k, name, read, value))
                    key, is_str, at = value
                    todo.append((k, name, (read, key, (is_str, at, j)), None))
                    break
                odd |= not cut_tag(text, k)
                j = text.find(PARAM_CLOSE, k)
            continue
        if (i, name is None) in dead:
            continue
        dead.add((i, name is None))
        if name is None:
            e = g.calls_end.match(text, i)
            m = g.invoke.match(text, i)
            if e:
                if RE_SPACE.match(text, e.end()).end() == len(text):
                    return unlink(text, read)
                first = first or (read,)
            elif m:
                todo.append((m.end(), m.group(1), (read, m.group(1), None), None))
            else:
                odd |= not cut_tag(text, i)
            continue
        e = g.invoke_end.match(text, i)
        p = g.param.match(text, i)
        if e:
            todo.append((e.end(), None, read, None))
        elif p:
            todo.append((p.end(), name, read, (p.group(1), p.group(2) == "true", p.end())))
        else:
            odd |= not cut_tag(text, i)
    if first and not cut:
        return unlink(text, first[0])
    if odd and g is WRITTEN:
        return scan_calls(text, start, cut, SPACED)
    if odd and not first:
        raise ValueError("calls")
    return None


def unlink(text, read):
    flat, out = [], []
    while len(read) == 3:
        flat.append(read[1:])
        read = read[0]
    for key, value in reversed(flat):
        if value is None:
            out.append((key, []))
        else:
            is_str, a, b = value
            out[-1][1].append((key, is_str, text[a:b]))
    return out


def loose_calls(text, i):
    """Blocks the scanner refuses (stray text between tags): the closest closers, as before release 273."""
    m = RE_CALLS.search(text, i)
    if not m:
        return None
    return [(inv.group(1), [(p.group(1), p.group(2) == "true", p.group(3)) for p in RE_PARAM.finditer(inv.group(2))])
            for inv in RE_INVOKE.finditer(m.group(1))]


def split_tool_calls(text, cut=False):
    """(content before the calls block, [tool calls], closed) for an answer that may end with a DSML calls block.
    closed=False means a calls block was opened but never closed (cut off): no calls are returned then (L1).
    cut: the answer stopped at its token limit, so text after a block means the block was part of a value."""
    i = text.find(CALLS_TAG)
    if i < 0:
        return text, [], True
    content = text[:i]
    if content.endswith("\n\n"):
        content = content[:-2]
    try:
        found = scan_calls(text, i, cut)
    except ValueError:
        found = None if cut else loose_calls(text, i)   # a cut answer may end inside a value: no guess
    if found is None:
        return content, [], False
    calls = []
    for name, params in found:
        args = {}
        for k, is_str, v in params:
            if is_str:
                args[k] = v
            else:
                try:
                    args[k] = json.loads(v)
                except ValueError:
                    args[k] = v
        if list(args) == ["arguments"] and isinstance(args["arguments"], str):
            arg_s = args["arguments"]
        else:
            arg_s = json.dumps(args, ensure_ascii=False)
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": arg_s}})
    return content, calls, True


# ---------------------------------------------------------------------------------------------- worker link
class WorkerError(Exception):
    pass


def _check_private_dir(d: Path):
    st = d.stat()
    if st.st_uid != os.getuid() or (st.st_mode & 0o077):
        raise SystemExit(f"api85: {d} must be owned by uid {os.getuid()} with mode 0700 (is {oct(st.st_mode & 0o777)})")


class Worker:
    """The worker connection: spawn a command (stdin/stdout), connect to a Unix socket, or open a FIFO pair.
    Lines starting with @@ are routed by rid; anything else is logged. A lost connection fails every active rid."""

    def __init__(self, mode, target):
        self.mode, self.target = mode, target
        self.reader = self.writer = self.proc = None
        self.state, self.detail = "connecting", ""
        self.info = {}
        self.queues = {}
        self.wlock = asyncio.Lock()
        self.ready = asyncio.Event()
        self.task = None
        self.eos_warning = ""
        self.epoch = 0  # bumps on every (re)connect: held sessions are void after that

    async def run(self):
        while True:
            try:
                await self._connect()
                await self._serve()
            except SystemExit as e:  # a configuration fault: stay down, say why
                self._lost()
                self.state, self.detail = "fault", str(e)
                log(f"worker fault: {e}")
                return
            except (OSError, WorkerError, asyncio.IncompleteReadError, ValueError, KeyError) as e:
                self.detail = str(e)
            self._lost()
            if self.mode == "cmd":
                self.state = "stopped"
                log(f"worker exited ({self.detail}); not restarting it (cmd mode)")
                return
            await asyncio.sleep(float(CFG.get("reconnect_s", 2)))

    def _lost(self):
        self.ready.clear()
        if self.state == "ready":
            log(f"worker connection lost: {self.detail}")
        self.state = "connecting"
        for q in list(self.queues.values()):
            q.put_nowait(("LOST", []))
        try:
            if self.writer:
                self.writer.close()
        except Exception:
            pass
        self.reader = self.writer = None

    async def _connect(self):
        limit = 1 << 24
        if self.mode == "cmd":
            self.proc = await asyncio.create_subprocess_exec(*shlex.split(self.target), stdin=asyncio.subprocess.PIPE,
                                                             stdout=asyncio.subprocess.PIPE, limit=limit)
            self.reader, self.writer = self.proc.stdout, self.proc.stdin
        elif self.mode == "unix":
            p = Path(self.target)
            _check_private_dir(p.parent)
            self.reader, self.writer = await asyncio.open_unix_connection(str(p), limit=limit)
        elif self.mode == "fifo":
            d = Path(self.target)
            _check_private_dir(d)
            tw, fw = d / "to_worker", d / "from_worker"
            while not (tw.exists() and fw.exists()):
                await asyncio.sleep(0.5)
            for f in (tw, fw):
                if not stat.S_ISFIFO(f.stat().st_mode):
                    raise SystemExit(f"api85: {f} is not a FIFO")
            loop = asyncio.get_running_loop()
            # Open order (the worker must use the same one): to_worker first, then from_worker.
            wfd = await loop.run_in_executor(None, os.open, str(tw), os.O_WRONLY)
            rfd = await loop.run_in_executor(None, os.open, str(fw), os.O_RDONLY)
            self.reader = asyncio.StreamReader(limit=limit)
            await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(self.reader), os.fdopen(rfd, "rb", 0))
            wt, wp = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin, os.fdopen(wfd, "wb", 0))
            self.writer = asyncio.StreamWriter(wt, wp, None, loop)
        else:
            raise SystemExit(f"api85: unknown worker mode {self.mode}")
        self.state, self.detail = "handshake", ""

    async def _serve(self):
        while True:
            line = await self.reader.readline()
            if not line:
                raise WorkerError("worker closed the connection")
            s = line.decode("ascii", "replace").strip()
            if not s.startswith("@@"):
                continue
            parts = s.split()
            kind = parts[0][2:]
            if kind == "READY":
                info = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
                if info.get("proto") != PROTO:
                    raise SystemExit(f"api85: worker speaks proto {info.get('proto')}, need {PROTO}")
                self.info = {"slots": int(info["slots"]), "maxctx": int(info["maxctx"]), "eos": int(info["eos"])}
                self.progress = info.get("progress") == "1"
                self.conditional = info.get("conditional") == "1"
                self.elastic234 = info.get("elastic234") == "1" and self.info["maxctx"] == 524288
                self.spaces = info.get("spaces") == "1" and self.info["maxctx"] == 524288
                self.minp = info.get("minp") == "1" and self.info["maxctx"] == 524288
                self.last_owner = None
                bad = [o for o in OWNERS if o >= self.info["slots"]]
                if bad:
                    raise SystemExit(f"api85: owners {bad} need more slots than the worker has ({self.info['slots']})")
                tok_eos = TOK.eos_id() if TOK else None
                if tok_eos is not None and tok_eos != self.info["eos"]:
                    log(f"WARNING: worker eos={self.info['eos']} but the tokenizer's end-of-sentence id is {tok_eos}")
                    self.eos_warning = f"worker eos {self.info['eos']} != tokenizer {tok_eos}"
                self.epoch += 1
                self.state = "ready"
                self.ready.set()
                log(f"worker ready: {self.info} (epoch {self.epoch})")
                continue
            if len(parts) < 2:
                log("worker: malformed frame")
                continue
            q = self.queues.get(parts[1])
            if q is not None:
                q.put_nowait((kind, parts[2:]))
            elif kind != "T":
                log("worker: stale response")

    async def send(self, line: str):
        if self.state != "ready" or not self.writer:
            raise WorkerError("the worker is not connected")
        async with self.wlock:
            self.writer.write(line.encode("ascii") + b"\n")
            await self.writer.drain()


WORKER = None
TOK = None
RID = itertools.count(1)


# ---------------------------------------------------------------------------------------------- owners
class Session:
    """This owner's conversation as token ids (prompt + every emitted id; the worker's KV lacks the last one) and the
    messages behind it (for merge_known). Used only to tokenize at the seam and to log misses; reuse is @@P's."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.ids = []
        self.raw = b""
        self.msgs = []
        self.mode = None
        self.epoch = None
        self.space = 0
        self.stale = False


# Conversations that lost their owner slot. The worker keeps their KV under the
# same workspace number and decides on its own whether a prompt extends it. This
# copy only restores the exact answers and token boundaries that make it extend.
SHELF = []           # [(last use, Session)], newest last
SHELF_MAX, SHELF_S = 24, 6 * 3600
SPACE_HEADER = "X-B70-Space"


def space_of(request):
    """Workspace number given by the local gateway. Zero means: keep nothing."""
    tags = request.headers.getall(SPACE_HEADER, [])
    if len(tags) == 1 and re.fullmatch(r"[0-9a-f]{15}", tags[0]):
        return int(tags[0], 16)
    if tags:
        raise jerr(web.HTTPBadRequest, "invalid workspace header")
    return 0


def own_space(sess, space):
    """A held conversation serves only its own workspace. Older workers do not tell them apart."""
    return sess.space == space or not getattr(WORKER, "spaces", False)


def keep(kept):
    """Put a displaced conversation on the shelf, once.
    A predecessor of an edited or compacted conversation leaves first when the list is full."""
    if kept.epoch != WORKER.epoch:
        return
    SHELF[:] = [x for x in SHELF if x[1].space != kept.space or x[1].mode != kept.mode or x[1].ids != kept.ids]
    SHELF.append((time.monotonic(), kept))
    while len(SHELF) > SHELF_MAX:
        SHELF.remove(next((v for v in SHELF if v[1].stale), SHELF[0]))


class Move:
    """Changes of one owner's conversation on behalf of one request, held under the owner lock.
    The shelf, shared by all owners, changes in one step when the worker admits the request. Until then a
    taken conversation stays on it, so a refused or cancelled request has nothing to put back there."""
    FIELDS = ("ids", "raw", "msgs", "mode", "epoch", "space")

    def __init__(self, sess):
        self.sess, self.open = sess, True
        self.before = [getattr(sess, k) for k in self.FIELDS]
        self.out, self.taken = [], None

    def displace(self, prompt=None):
        sess = self.sess
        if sess.space and len(sess.ids) > 4096 and sess.epoch == WORKER.epoch:
            kept = Session()
            for k in self.FIELDS:
                setattr(kept, k, getattr(sess, k))
            kept.stale = prompt is not None and 2 * first_diff(prompt, sess.raw) >= len(sess.raw)
            self.out.append(kept)
        sess.clear()

    def take(self, item):
        self.taken = item
        self.displace()
        for k in self.FIELDS:
            setattr(self.sess, k, getattr(item[1], k))

    def commit(self):
        if self.open:
            self.open = False
            # Another owner may have taken or pushed it out in the meantime.
            SHELF[:] = [x for x in SHELF if x is not self.taken]
            for kept in self.out:
                keep(kept)

    def rollback(self):
        if self.open:
            self.open = False
            for k, v in zip(self.FIELDS, self.before):
                setattr(self.sess, k, v)


def change_of(sess, req):
    """Where a prompt left the held conversation: position and role only, never content."""
    if req is None or not sess.msgs:
        return ""
    for i, (ours, echo) in enumerate(zip(sess.msgs, req.input)):
        known = isinstance(ours, KnownAnswer)
        if not (ours.matches(echo) if known else ours == echo):
            role = str(echo.get("role"))[:12]
            return f"; message {i} of {len(sess.msgs)}/{len(req.input)} differs ({'own answer' if known else role})"
    return f"; messages {len(sess.msgs)}/{len(req.input)} agree"


def recall(sess, req, space, move):
    """Under the owner lock. Pick the longest conversation of this workspace that the request continues."""
    now = time.monotonic()
    SHELF[:] = [(t, v) for t, v in SHELF if now - t < SHELF_S and v.epoch == WORKER.epoch]
    same = sess.space == space
    if same and PreparedPrompt.extends(sess, req.mode, req.prompt):
        return
    best = None
    for item in SHELF:
        v = item[1]
        if not space or v.space != space or v.mode != req.mode or (best and len(v.ids) <= len(best[1].ids)):
            continue
        if v.msgs:
            _, known = merge_known(v, req.input, req.mode)
            if len(req.input) > len(v.msgs) and all(a is b or a == b for a, b in zip(v.msgs, known)):
                best = item
        elif PreparedPrompt.extends(v, req.mode, req.prompt):
            best = item
    if best is None:
        if not same:
            move.displace()
        return
    move.take(best)
    log(f"recalled {len(best[1].ids)} held tokens, {len(SHELF)} conversations on the shelf")


class Owner:
    def __init__(self, idx, name):
        self.idx, self.name = idx, name
        self.lock = asyncio.Lock()
        self.waiting = 0
        self.session = Session()
        self.stats = {"requests": 0, "reused_tokens": 0, "prefill_tokens": 0, "answer_tokens": 0, "misses": 0}


OWNERS = {}  # idx -> Owner
KEYS = []  # [(key bytes, owner idx)]


def load_keys(path):
    p = Path(path)
    st = p.stat()
    if st.st_mode & 0o077:
        raise SystemExit(f"api85: keys file {p} must not be readable by group/others (chmod 600)")
    data = json.loads(p.read_text())
    out, names = [], {}
    for k in data["keys"]:
        o = int(k["owner"])
        key = str(k["key"])
        if not 0 <= o < 4 or o in names or any(kb == key.encode() for kb, _ in out):
            raise SystemExit("keys must identify distinct owners 0..3")
        if len(key) < 16:
            raise SystemExit("api85: keys must be at least 16 characters")
        out.append((key.encode(), o))
        names.setdefault(o, k.get("name", f"owner{o}"))
    return out, names


def owner_of(request):
    if any(k in request.query for k in ("key", "api_key", "token", "access_token")):
        raise jerr(web.HTTPBadRequest, "keys are not accepted in URLs; use the Authorization header")
    h = request.headers.get("Authorization", "")
    key = h[7:].strip() if h.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
    if not key:
        raise jerr(web.HTTPUnauthorized, "missing API key", "authentication_error")
    kb = key.encode()
    found = None
    for k, o in KEYS:  # compare against every key (constant work per request)
        if hmac.compare_digest(k, kb):
            found = o
    if found is None:
        raise jerr(web.HTTPUnauthorized, "invalid API key", "authentication_error")
    return OWNERS[found]


# ---------------------------------------------------------------------------------------------- messages
def _text_of(c):
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if isinstance(b, dict))
    return c or ""


def _calls_key(tcs):
    out = []
    for tc in tcs or []:
        fn = tc.get("function", tc)
        a = fn.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                pass
        ident = tc.get("id")
        # Anthropic Messages changes only the prefix of our generated call ID.
        if isinstance(ident, str) and ident.startswith("toolu_"):
            ident = "call_" + ident[6:]
        out.append((ident, tc.get("type", "function"), fn.get("name"),
                    json.dumps(a, sort_keys=True, ensure_ascii=False)))
    return out


def order_tool_results(msgs):
    """Put each run of role=tool messages in the tool_calls order of the assistant message before it (M4), so
    the held path (where the assistant message is our exact text, without tool_calls ids) and a fresh render agree."""
    out, ids, i = [], [], 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "tool":
            j = i
            while j < len(msgs) and msgs[j].get("role") == "tool":
                j += 1
            run = msgs[i:j]
            if ids and len(run) > 1:
                pos = {cid: n for n, cid in enumerate(ids) if cid}
                run = sorted(run, key=lambda t: pos.get(t.get("tool_call_id", ""), len(ids)))  # stable
            out.extend(run)
            i = j
            continue
        if m.get("role") == "assistant":
            ids = [tc.get("id") or (tc.get("function") or {}).get("id", "") for tc in (m.get("tool_calls") or [])]
        out.append(m)
        i += 1
    return out


class KnownAnswer:
    """An answer issued by this adapter. Never built from client-provided metadata."""

    __slots__ = ("rendered", "visible", "calls")

    def __init__(self, fin):
        self.rendered = {"role": "assistant", "content": fin["exact_c"], "reasoning_content": fin["exact_r"]}
        self.visible = (fin["content"] or "").strip()
        self.calls = _calls_key(fin["calls"])

    def matches(self, m):
        if m.get("role") != "assistant" or _text_of(m.get("content")).strip() != self.visible:
            return False
        # A caller may omit earlier reasoning. Never overwrite an explicit edit.
        for key in ("reasoning_content", "thinking"):
            if m.get(key) and m[key] != self.rendered["reasoning_content"]:
                return False
        if set(m) - {"role", "content", "reasoning_content", "thinking", "tool_calls"}:
            return False
        return _calls_key(m.get("tool_calls")) == self.calls


def merge_known(sess, msgs, mode):
    """Render exact answers on the unchanged branch and retain their identities.

    Keep the cache separate from the template's input. Saving only the rendered
    dictionaries loses the matching information one request later, so a client
    omitting reasoning previously forced a full prefill from the third step on.
    A change anywhere in the prefix prevents restoration beyond that point.
    """
    if sess.mode != mode or not sess.msgs:
        return msgs, msgs
    view, known = list(msgs), list(msgs)
    for i, (ours, echo) in enumerate(zip(sess.msgs, msgs)):
        if not isinstance(ours, KnownAnswer):
            if ours != echo:
                break
            continue
        if not ours.matches(echo):
            break
        view[i] = ours.rendered
        known[i] = ours
    return view, known


def norm_messages(msgs):
    out = []
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m:
            raise jerr(web.HTTPBadRequest, "each message needs a role")
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for b in c:
                if isinstance(b, dict) and b.get("type") in ("image_url", "image", "input_image"):
                    raise jerr(web.HTTPBadRequest, "images are not supported")
                if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text"):
                    parts.append(b.get("text", ""))
                elif isinstance(b, str):
                    parts.append(b)
            m["content"] = "\n\n".join(parts)
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") == "tool" and m.pop("is_error", False):
            # the DSV4.1 template has no error flag for tool results: keep an explicit, fixed text marker (both APIs)
            m["content"] = TOOL_ERROR_PREFIX + (m.get("content") or "")
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function", tc))
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a) if a.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"arguments": a}
                tcs.append(dict(tc, function=fn))
            m["tool_calls"] = tcs
        out.append(m)
    return order_tool_results(out)


def parse_mode(body):
    thinking = True
    kw = body.get("chat_template_kwargs") or {}
    t = body.get("thinking")
    if isinstance(t, dict):
        thinking = t.get("type", "enabled") != "disabled"
    elif isinstance(t, bool):
        thinking = t
    if "enable_thinking" in body:
        thinking = bool(body["enable_thinking"])
    if "enable_thinking" in kw:
        thinking = bool(kw["enable_thinking"])
    if isinstance(kw.get("thinking"), bool):
        thinking = kw["thinking"]
    if kw.get("thinking_mode") in ("chat", "thinking"):
        thinking = kw["thinking_mode"] == "thinking"
    effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort"):
        effort = body["reasoning"]["effort"]
    if effort == "none":
        thinking, effort = False, "high"
    elif effort == "minimal":
        effort = "low"
    elif effort == "xhigh":
        effort = "max"
    if not (effort in ("low", "medium", "high", "max") or (isinstance(effort, int) and 1 <= effort <= 100)):
        effort = "high"
    if str(body.get("model", "")).endswith("-chat"):
        thinking = False
    return thinking, effort


def first_diff(a: bytes, b: bytes):
    n = min(len(a), len(b))
    lo, hi = 0, n  # binary search on prefix equality (memcmp-speed slices)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def lcp_ids(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---------------------------------------------------------------------------------------------- one request
class PreparedPrompt:
    """One HTTP request, one tokenization on the common path.

    A session replaces its ID list and raw bytes together, never mutates
    either in place. Recheck both identities under the owner lock. Even
    identical text can have different token boundaries after generation.
    """
    __slots__ = ("owner", "epoch", "tokenizer", "mode", "prompt", "raw", "held", "tail", "space")

    def __init__(self, owner, mode, prompt, space=0):
        self.owner, self.epoch, self.tokenizer = owner, WORKER.epoch, TOK
        self.mode, self.prompt, self.space = mode, prompt, space
        s = owner.session
        self.held = s.ids if own_space(s, space) and self.extends(s, mode, prompt) else None
        self.raw = s.raw if self.held is not None else b""
        self.tail = None

    @staticmethod
    def extends(session, mode, prompt):
        return bool(session.epoch == WORKER.epoch and session.mode == mode and session.ids
                    and len(prompt) > len(session.raw) and prompt.startswith(session.raw))

    async def encode(self):
        self.tail = await asyncio.get_running_loop().run_in_executor(
            None, self.tokenizer.encode, self.prompt[len(self.raw):])
        return len(self.held or ()) + len(self.tail)

    def valid(self, owner, mode, prompt, space=0):
        if (self.owner is not owner or self.epoch != WORKER.epoch or self.tokenizer is not TOK
                or self.mode != mode or self.prompt is not prompt or self.space != space or self.tail is None):
            return False
        s = owner.session
        if self.held is None:
            return not (own_space(s, space) and self.extends(s, mode, prompt))
        return own_space(s, space) and s.epoch == self.epoch and s.mode == mode and s.ids is self.held and s.raw is self.raw


def require_continuation(ready, owner, *, locked=False):
    # A conditional redecision must never silently become a full new
    # prompt. Decline on contention or a different previous dispatch.
    if (not ready or not getattr(WORKER, "conditional", False)
            or owner.waiting or (not locked and owner.lock.locked())
            or WORKER.queues or getattr(WORKER, "last_owner", None) is not owner
            or any(o is not owner and (o.lock.locked() or o.waiting) for o in OWNERS.values())):
        raise jerr(web.HTTPConflict, "continuation unavailable", code="continuation_unavailable")


class Gone(Exception):
    pass


async def run_job(owner: Owner, prompt_bytes: bytes, mode, max_new_req, stop_ids, on_event, ctl):
    """Queue on the owner, tokenize, run one rid at the worker, keep the session in step with the worker's slot.
    Returns (end, code, prompt_ids, gen, timings)."""
    sess = owner.session
    strict = ctl.get("strict_extension", False)
    if strict:
        require_continuation(WORKER.state == "ready", owner)
    if owner.waiting >= int(CFG.get("max_queue_per_owner", 4)):
        raise jerr(web.HTTPTooManyRequests, "too many queued requests for this key", "rate_limit_error")
    progress = ctl.get("progress")
    if progress is not None:
        progress["phase"] = "queued"
    owner.waiting += 1
    t_q = time.time()
    try:
        acq = asyncio.ensure_future(owner.lock.acquire())
        while not acq.done():
            await asyncio.wait([acq, ctl["gone"]], return_when=asyncio.FIRST_COMPLETED)
            if ctl["gone"].done() and not acq.done():
                acq.cancel()
                try:
                    await acq
                except asyncio.CancelledError:
                    pass
                else:
                    owner.lock.release()
                raise Gone()
    finally:
        owner.waiting -= 1
    move = None
    try:
        if ctl["gone"].done():
            raise Gone()
        if WORKER.state != "ready":
            try:
                await asyncio.wait_for(WORKER.ready.wait(), timeout=float(CFG.get("worker_wait_s", 30)))
            except asyncio.TimeoutError:
                raise WorkerError("the worker is not connected")
        maxctx, eos = WORKER.info["maxctx"], WORKER.info["eos"]
        dynamic = maxctx == 524288
        maxctx = context_limit(ctl.get("model", ""), maxctx)
        if dynamic:
            # The worker selects the physical lease after strict prefix and
            # park checks. A pending owner books no pages while in its queue.
            elastic = getattr(WORKER, "elastic234", False)
            if not elastic and sum(ACTIVE_CTX.values()) + maxctx > 524288:
                raise pool_busy()
            ACTIVE_CTX[owner.idx] = 0 if elastic else maxctx
        if sess.epoch is not None and sess.epoch != WORKER.epoch:
            sess.clear()
        space = ctl.get("space", 0)
        move = Move(sess)
        # The preceding job may have finished while this request was
        # waiting. Restore exact historic answers against this state now.
        request = ctl.get("parsed")
        if request is not None:
            request.refresh()
            if getattr(WORKER, "spaces", False) and not strict:
                recall(sess, request, space, move)
                request.refresh()
            prompt_bytes = request.prompt
        prepared = ctl.pop("prepared", None)
        current = prepared is not None and prepared.valid(owner, mode, prompt_bytes, space)
        if strict:
            require_continuation(current and prepared.held is not None, owner, locked=True)
        if not current:
            prepared = PreparedPrompt(owner, mode, prompt_bytes, space)
            await prepared.encode()
            if WORKER.state != "ready" or not prepared.valid(owner, mode, prompt_bytes, space):
                raise WorkerError("worker changed during tokenization")
        old_count = len(prepared.held or ())
        if prepared.held is not None:
            ids = prepared.held + prepared.tail
        else:
            ids = prepared.tail
            if sess.ids:
                owner.stats["misses"] += 1
                log(f"[{owner.name}] miss: first differing byte {first_diff(prompt_bytes, sess.raw)} of held "
                    f"{len(sess.raw)} / prompt {len(prompt_bytes)} bytes; token lcp {lcp_ids(ids, sess.ids)} of held "
                    f"{len(sess.ids)}; mode {'same' if sess.mode == mode else 'changed'}"
                    f"{change_of(sess, request)}")
        room = maxctx - len(ids)
        if room < 1:
            raise too_long(len(ids), maxctx)
        if strict and (not dynamic or old_count < 2):
            raise jerr(web.HTTPConflict, "continuation unavailable", code="continuation_unavailable")
        if strict and max_new_req is not None and int(max_new_req) > room:
            raise too_long(len(ids) + int(max_new_req), maxctx)
        max_new = room if max_new_req is None else max(1, min(int(max_new_req), room))
        stops = sorted(set([eos] + list(stop_ids)))
        rid = str(next(RID))
        q = asyncio.Queue()
        WORKER.queues[rid] = q
        gen, tm = [], {"queue_s": round(time.time() - t_q, 3), "prompt_tokens": len(ids)}
        t0 = time.time()
        cancelled_by_us = False
        bad_lease = False
        issued = not (dynamic and elastic)
        end = code = None
        prev_epoch = WORKER.epoch
        WORKER.last_owner = owner
        # An elastic request can wait for capacity without touching this
        # owner's slot. Move holds the exact answer identities until admission.
        if prepared.held is None and getattr(WORKER, "spaces", False):
            move.displace(prompt_bytes)  # the worker keeps the replaced conversation, so do we
        sess.ids, sess.raw, sess.msgs, sess.mode, sess.epoch = [], b"", [], None, None  # unknown until @@END
        sent = False
        try:
            report = dynamic and progress is not None and getattr(WORKER, "progress", False)
            # Conditional requests still validate both the full prefix and its length.
            # Sampling is independent of KV identity and never enters Req.mode.
            frame = worker_frame(rid, maxctx, dynamic, report, old_count-1 if strict else 0, ctl.get("sampling"))
            tm["context_limit"] = maxctx
            if getattr(WORKER, "spaces", False):
                await WORKER.send(f"W {rid} {owner.idx} {space}")
            sent = True
            await WORKER.send(f"{frame} {owner.idx} {max_new} {len(stops)} " + " ".join(map(str, stops)) +
                              f" {len(ids)} " + " ".join(map(str, ids)))
            while end is None:
                get = asyncio.ensure_future(q.get())
                waits = [get] + ([] if cancelled_by_us else [ctl["gone"]])
                done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                if get not in done:
                    get.cancel()
                    cancelled_by_us = True
                    await WORKER.send(f"C {rid}")
                    continue
                kind, data = get.result()
                # Release this owner's lock only after a malformed job is
                # retired. An early return would orphan work in the C++ queue.
                if dynamic and elastic and not bad_lease:
                    if kind == "P":
                        caps = [x[9:] for x in data if x.startswith("physical=")]
                        physical = int(caps[0]) if (len(caps) == 1 and caps[0].isascii()
                            and caps[0].isdigit() and len(caps[0]) <= 6) else 0
                        allowed = (262144, 263168, 524288) if maxctx == 524288 else (maxctx,)
                        bad_lease = issued or physical not in allowed or len(ids) + max_new > physical
                        if not bad_lease:
                            ACTIVE_CTX[owner.idx] = physical
                            issued = True
                    elif not issued and (kind in ("T", "J") or (kind == "END" and data and data[0] not in ("error", "cancelled"))):
                        bad_lease = True
                if bad_lease and kind != "LOST":
                    if kind == "END":
                        raise WorkerError("invalid physical lease")
                    if not cancelled_by_us:
                        cancelled_by_us = True
                        await WORKER.send(f"C {rid}")
                    continue
                if kind == "P":
                    move.commit()
                    kv = dict(x.split("=", 1) for x in data if "=" in x)
                    tm["reused"] = int(kv.get("reused", 0))
                    tm["prefill"] = int(kv.get("prefill", len(ids)))
                    if progress is not None:
                        progress["phase"] = "prefill"
                        if report and not gen and 0 <= tm["reused"] <= len(ids) and tm["reused"] + tm["prefill"] == len(ids):
                            progress.update(total=len(ids), reused=tm["reused"], done=tm["reused"])
                    await on_event("P", tm)
                elif kind == "J" and report:
                    join_progress(progress, data)
                elif kind == "T":
                    toks = [int(x) for x in data]
                    if "ttft_s" not in tm:
                        if progress is not None:
                            progress["phase"] = "generating"
                        tm["ttft_s"] = round(time.time() - t0, 3)
                    gen.extend(toks)
                    if not cancelled_by_us:
                        want_stop = await on_event("T", toks)
                        if want_stop:
                            cancelled_by_us = True
                            await WORKER.send(f"C {rid}")
                elif kind == "END":
                    end = data[0] if data else "error"
                    code = data[1] if len(data) > 1 else None
                elif kind == "LOST":
                    raise WorkerError("the worker connection was lost during the request")
        except BaseException:
            if sent:
                move.commit()  # the worker's slot is unknown, so is the owner's
            raise
        finally:
            WORKER.queues.pop(rid, None)
        tm["total_s"] = round(time.time() - t0, 3)
        tm["answer_tokens"] = len(gen)
        untouched = (WORKER.epoch == prev_epoch and not gen and "reused" not in tm and
                     ((end == "cancelled" and not issued and code is None) or
                      (end == "error" and (strict or not issued) and
                       code in ("continuation_unavailable", "busy", "context_busy", "toolong"))))
        if untouched:
            move.rollback()
        else:
            move.commit()
        if end == "error":
            log(f"[{owner.name}] rid {rid} error {code}")
            return end, code, ids, gen, tm
        # Finalize the echo under the same lock as ids and raw. A
        # waiting request must never observe new ids with stale messages.
        answer = ctl.get("answer")
        if answer is not None:
            ctl["finished"] = answer.finish(gen, end, request.thinking)
        # No generated token means an interrupted prefill may be partial.
        # Never publish the entire proposed input as resident in this case.
        if WORKER.epoch == prev_epoch and not (end == "cancelled" and not gen):
            sess.ids = ids + gen
            sess.raw = prepared.raw + TOK.bytes_of(sess.ids[old_count:] if old_count else sess.ids)
            sess.mode = mode
            sess.epoch = WORKER.epoch
            sess.space = space
            if (answer is not None and answer.stop_hit is None and end != "cancelled"
                    and not ctl["gone"].done()):
                sess.msgs = request.known + [KnownAnswer(ctl["finished"])]
        st = owner.stats
        st["requests"] += 1
        st["reused_tokens"] += tm.get("reused", 0)
        st["prefill_tokens"] += tm.get("prefill", 0)
        st["answer_tokens"] += len(gen)
        dec_s = tm["total_s"] - tm.get("ttft_s", tm["total_s"])
        tm["answer_tok_per_s"] = round(max(0, len(gen) - 1) / dec_s, 2) if dec_s > 0 else None
        log(f"[{owner.name}] rid {rid}: prompt {len(ids)} (reused {tm.get('reused')}, prefill {tm.get('prefill')}), "
            f"queued {tm['queue_s']} s, ttft {tm.get('ttft_s')} s, answer {len(gen)} tok, {tm['answer_tok_per_s']} tok/s, "
            f"end {end}{' (client/stop cancel)' if cancelled_by_us else ''}")
        return end, code, ids, gen, tm
    finally:
        if move is not None:
            move.rollback()  # refused before the worker saw it; otherwise already settled
        ACTIVE_CTX.pop(owner.idx, None)
        owner.lock.release()


def start_watch(request, ctl):
    """Polls the client connection; resolves ctl['gone'] when it closes."""
    async def watch():
        while True:
            tr = request.transport
            if tr is None or tr.is_closing():
                return
            await asyncio.sleep(0.25)
    ctl["gone"] = asyncio.ensure_future(watch())


def sse(obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def sse_ev(obj):
    """Anthropic framing: the event name equals data.type (DSH's parseSse refuses a mismatch)."""
    return b"event: " + obj["type"].encode() + b"\ndata: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


ERR_MAP = {"continuation_unavailable": (web.HTTPConflict, "continuation_unavailable"),
           "context_busy": (web.HTTPTooManyRequests, "context_busy"), "toolong": (web.HTTPBadRequest, "context_length_exceeded"), "busy": (web.HTTPServiceUnavailable, "busy"),
           "badreq": (web.HTTPInternalServerError, "badreq"), "internal": (web.HTTPServiceUnavailable, "internal")}


class Answer:
    """Token ids in; reasoning, visible content, stop-string and tool-call state out (shared by both APIs)."""

    def __init__(self, thinking, tools, stops, eos):
        self.tools, self.stops, self.eos = tools, stops, eos
        self.maxstop = max([len(s) for s in stops], default=0)
        self.hold = max(len(CALLS_OPEN) if tools else 0, self.maxstop)
        self.rtext, self.ctext = StreamText(), StreamText()
        self.in_think = thinking
        self.reasoning = self.content = ""
        self.sent = self.scanned = 0
        self.stop_hit = None  # the stop string that matched

    def take(self, toks):
        """-> new reasoning text"""
        r = ""
        for t in toks:
            if t == self.eos:
                continue
            if self.in_think:
                if t == THINK_END:
                    self.in_think = False
                    r += self.rtext.flush()
                    continue
                r += self.rtext.add(TOK.pieces[t])
            elif self.stop_hit is None:
                self.content += self.ctext.add(TOK.pieces[t])
        self.reasoning += r
        if self.stops and self.stop_hit is None:
            c = self.content
            frm = max(0, self.scanned - self.maxstop + 1)  # L2: only the new tail (+ overlap)
            best, which = -1, None
            for s in self.stops:
                j = c.find(s, frm)
                if j >= 0 and (best < 0 or j < best):
                    best, which = j, s
            if best >= 0:
                self.content = c[:best]
                self.stop_hit = which
            self.scanned = len(self.content)
        return r

    def new_content(self):
        """-> content that can be shown now (a possible tool-call block or stop-string start is held back)"""
        c = self.content
        n = None
        if self.tools:
            j = c.find(CALLS_TAG)
            if j >= 0:
                n = max(self.sent, j - 2 if c[max(0, j - 2):j] == "\n\n" else j)
        if n is None:
            n = len(c) if (self.stop_hit is not None or not self.hold) else max(self.sent, len(c) - self.hold)
        out = c[self.sent:n]
        self.sent = max(self.sent, n)
        return out

    def finish(self, gen, end, thinking):
        tail_r = self.rtext.flush()
        self.reasoning += tail_r
        if self.stop_hit is None:
            self.content += self.ctext.flush()
        content, calls, closed = split_tool_calls(self.content, end != "stop") if self.tools else (self.content, [], True)
        if self.stop_hit is not None or end == "cancelled":
            calls = []      # the text ends where the caller's stop string was, maybe inside a value that holds a whole block
        raw = TOK.bytes_of([t for t in gen if t != self.eos]).decode("utf-8", "replace")
        if thinking:
            j = raw.find("</think>")
            exact_r, exact_c = (raw[:j], raw[j + len("</think>"):]) if j >= 0 else (raw, "")
        else:
            exact_r, exact_c = None, raw
        if self.stop_hit is not None:
            kind = "stop_sequence"
        elif end == "length" or (self.tools and not closed):
            kind = "length"
        elif calls:
            kind = "tool_calls"
        else:
            kind = "stop"
        return {"tail_r": tail_r, "content": content, "rest": content[self.sent:] if len(content) > self.sent else "",
                "calls": calls, "kind": kind, "exact_r": exact_r, "exact_c": exact_c}


class Req:
    """One parsed generation request, independent of the API it came in on."""

    def __init__(self, owner, msgs, thinking, effort, tools, response_format, max_new, stops, stream, space=0):
        self.space = space
        self.owner, self.thinking, self.effort, self.tools = owner, thinking, effort, tools
        self.mode = ("thinking" if thinking else "chat", str(effort), json.dumps(tools, sort_keys=True),
                     json.dumps(response_format, sort_keys=True))
        self.input, self.response_format = msgs, response_format
        self.max_new, self.stops, self.stream = max_new, stops, stream
        self.render_source, self.render_epoch = None, None
        self.refresh()

    def refresh(self):
        session = self.owner.session
        epoch = None if WORKER is None else WORKER.epoch
        # Messages are published by replacement, never by in-place edit.
        if self.render_source is session.msgs and self.render_epoch == epoch:
            return
        if session.epoch == epoch and own_space(session, self.space):
            self.msgs, self.known = merge_known(session, self.input, self.mode)
        else:
            self.msgs = self.known = self.input
        try:
            self.prompt = render(self.msgs, self.thinking, self.effort, self.tools, self.response_format).encode()
        except jinja2.exceptions.TemplateError as e:
            raise jerr(web.HTTPBadRequest, f"template: {e}")
        self.render_source, self.render_epoch = session.msgs, epoch


ACTIVE_CTX = {}
SIZES = (128, 64, 256, 512)


def variant(k, chat):
    return model_name() + ("" if k == 128 else f"-{k}k") + ("-chat" if chat else "")


def context_limit(model, maximum):
    for k in SIZES:
        if model in (variant(k, True), variant(k, False)):
            if k != 128 and maximum != 524288:
                raise jerr(web.HTTPBadRequest, "dynamic context unavailable", code="context_unavailable")
            return min(k * 1024, maximum)
    if maximum == 524288 and str(model).startswith(model_name() + "-"):
        raise jerr(web.HTTPBadRequest, "unknown context size", code="model_not_found")
    return min(131072, maximum)


def pool_busy():
    return jerr(web.HTTPTooManyRequests, "The 512K context pool is busy. Retry or select a smaller context.",
                "rate_limit_error", "context_busy")


async def precheck(req: Req, model, strict=False):
    """Refuse an oversize prompt with a plain HTTP error before any stream starts (DSH reads the status + text)."""
    if strict:
        require_continuation(WORKER.state == "ready" and WORKER.info["maxctx"] == 524288
                             and not req.stream, req.owner)
    if WORKER.state != "ready":
        return None
    if isinstance(req, Req):
        req.refresh()
    prepared = PreparedPrompt(req.owner, req.mode, req.prompt, getattr(req, "space", 0))
    if strict:
        require_continuation(prepared.held is not None, req.owner)
    n = await prepared.encode()
    # Do not reject a queued request based on a stale rendering. The
    # definitive check runs under its owner lock, even after an epoch change.
    current = (WORKER.state == "ready" and prepared.valid(req.owner, req.mode, req.prompt, prepared.space)
               and (not isinstance(req, Req) or req.render_source is req.owner.session.msgs))
    if strict:
        require_continuation(current, req.owner)
    elif not current:
        return None
    maximum = WORKER.info["maxctx"]
    cap = context_limit(model, maximum)
    if n >= cap:
        raise too_long(n, cap)
    if strict and req.max_new is not None and n + int(req.max_new) > cap:
        raise too_long(n + int(req.max_new), cap)
    if (maximum == 524288 and not getattr(WORKER, "elastic234", False)
            and sum(v for u,v in ACTIVE_CTX.items() if u != req.owner.idx) + cap > maximum):
        raise pool_busy()
    return prepared


# Only an authenticated caller with the per-request handle can poll. Never
# expose a global queue, worker IDs, messages or model output to the client.
PROGRESS = {}
PROGRESS_HEADER = "X-B70-Progress"


def join_progress(state, data):
    if (state.get("phase") != "prefill" or "done" not in state or len(data) != 1
            or not re.fullmatch(r"[0-9]{1,6}", data[0])):
        return
    done = int(data[0])
    if state["done"] <= done <= state["total"]:
        state["done"] = done


def progress_key(request, owner):
    tags = request.headers.getall(PROGRESS_HEADER, [])
    if len(tags) == 1 and re.fullmatch(r"[0-9a-f]{32}", tags[0]):
        return owner.idx, tags[0]
    return None


async def progress_status(request):
    owner = owner_of(request)
    key = progress_key(request, owner)
    state = None if request.query_string else PROGRESS.get(key)
    return web.json_response(state or {"phase": "idle"}, headers={"Cache-Control": "no-store"})


async def drive(request, req: Req, emit):
    key = progress_key(request, req.owner)
    if not key:
        return await drive_with_progress(request, req, emit, None)
    if key in PROGRESS:
        raise web.HTTPConflict(text="Progress handle already in use")
    state = PROGRESS[key] = {"phase": "preparing"}
    try:
        return await drive_with_progress(request, req, emit, state)
    finally:
        if PROGRESS.get(key) is state:
            del PROGRESS[key]


def parse_sampling(body):
    """Only a positive temperature opts into sampling, even with top_p or min_p present."""
    if not CFG.get("sampling231"):
        return None
    t, p, m = body.get("temperature"), body.get("top_p"), body.get("min_p")
    if t is None:
        t = 0
    if p is None:
        p = 1
    if m is None:
        m = 0
    # Worker inputs are binary32. Do not silently turn a positive value into zero.
    if type(t) not in (int, float) or not (t == 0 or 2**-126 <= t <= 2):
        raise jerr(web.HTTPBadRequest, "temperature must be 0 or a positive finite float up to 2",
                   code="invalid_temperature")
    if type(p) not in (int, float) or not (2**-126 <= p <= 1):
        raise jerr(web.HTTPBadRequest, "top_p must be a positive finite float up to 1",
                   code="invalid_top_p")
    if type(m) not in (int, float) or not (m == 0 or 2**-126 <= m <= 1):
        raise jerr(web.HTTPBadRequest, "min_p must be 0 or a positive finite float up to 1",
                   code="invalid_min_p")
    return (float(t), float(p), float(m)) if t else None


def check_min_p(sampling):
    if sampling[2] and not getattr(WORKER, "minp", False):
        raise jerr(web.HTTPBadRequest, "this worker does not support min_p", code="sampling_unavailable")


def worker_frame(rid, maxctx, dynamic, report, required, sampling):
    if not dynamic:
        if sampling:
            raise jerr(web.HTTPBadRequest, "this worker does not support sampling", code="sampling_unavailable")
        return f"G {rid}"
    op = "!" if required else "+" if report else ""
    hold = f" {required}" if required else ""
    if sampling:
        check_min_p(sampling)            # again here: the worker may have come up after the request
        t, p, m = sampling
        if m:
            return f"N{op} {rid} {t:.17g} {p:.17g} {m:.17g}{hold} {maxctx}"
        return f"S{op} {rid} {t:.17g} {p:.17g}{hold} {maxctx}"
    return f"D{op} {rid}{hold} {maxctx}"


async def drive_with_progress(request, req: Req, emit, progress):
    """Run req at the worker. emit is an API front-end with prepare/reasoning/content/finish/error coroutines.
    Returns the emitter's response."""
    model = str(emit.body.get("model", ""))
    strict = request.headers.get("X-B70-Require-Continuation") == "1"
    space = req.space
    sampling = parse_sampling(emit.body)
    if sampling and WORKER.state == "ready" and WORKER.info.get("maxctx") != 524288:
        raise jerr(web.HTTPBadRequest, "this worker does not support sampling", code="sampling_unavailable")
    if sampling and WORKER.state == "ready":
        check_min_p(sampling)
    prepared = await precheck(req, model, strict)
    ctl = {"model": model, "progress": progress, "prepared": prepared, "strict_extension": strict,
           "sampling": sampling, "space": space}
    del prepared
    start_watch(request, ctl)
    ans = Answer(req.thinking, req.tools, req.stops, WORKER.info.get("eos", EOS_DEFAULT))
    ctl.update(parsed=req, answer=ans)
    ka = None
    if req.stream:
        await emit.prepare()
        ka_s = float(CFG.get("keepalive_s", 10))

        async def keepalive():
            while True:
                await asyncio.sleep(min(1.0, ka_s))
                if time.time() - emit.last_write >= ka_s:
                    try:
                        await emit.write(b": ping\n\n")
                    except Exception:
                        return
        ka = asyncio.ensure_future(keepalive())

    async def on_event(kind, data):
        if kind != "T":
            return False
        r = ans.take(data)
        if req.stream:
            try:
                if r:
                    await emit.reasoning(r)
                c = ans.new_content()
                if c:
                    await emit.content(c)
            except (ConnectionResetError, RuntimeError):
                return True
        return ans.stop_hit is not None

    job = asyncio.ensure_future(run_job(req.owner, req.prompt, req.mode, req.max_new, [], on_event, ctl))
    try:
        try:
            end, code, ids, gen, tm = await asyncio.shield(job)
        except asyncio.CancelledError:
            ctl["gone"].cancel()  # handler cancelled: a disconnect; the shielded job cancels the rid itself
            raise
        except Gone:
            return emit.resp if req.stream else web.Response(status=499)
        except WorkerError as e:
            log(f"[{req.owner.name}] error: {e}")
            return await emit.error(web.HTTPServiceUnavailable, str(e), "api_error", "worker_unavailable")
        except web.HTTPException as e:
            if not req.stream:
                raise
            j = json.loads(e.text)["error"]
            return await emit.error(type(e), j["message"], j.get("type", "api_error"), j.get("code"))
    finally:
        if ka:
            ka.cancel()
        if job.done():
            ctl["gone"].cancel()
    if end == "error":
        cls, ecode = ERR_MAP.get(code, (web.HTTPServiceUnavailable, code or "internal"))
        if ecode == "context_length_exceeded":
            e = too_long(len(ids), context_limit(model, WORKER.info["maxctx"]))
            if not req.stream:
                raise e
            return await emit.error(cls, json.loads(e.text)["error"]["message"], "invalid_request_error", ecode)
        return await emit.error(cls, f"the worker refused the request ({code})",
                                "invalid_request_error" if cls is web.HTTPBadRequest else "api_error", ecode)
    fin = ctl["finished"]
    tm["context_used"] = len(ids) + len(gen)
    usage = {"prompt": len(ids), "reused": tm.get("reused", 0), "output": len(gen)}
    return await emit.finish(fin, ans, usage, tm)


class Writer:
    def __init__(self, request):
        self.request = request
        self.resp = None
        self.wlock = asyncio.Lock()
        self.last_write = time.time()

    async def write(self, b):
        async with self.wlock:
            await self.resp.write(b)
            self.last_write = time.time()

    async def open_stream(self):
        self.resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                                "X-Accel-Buffering": "no", "request-id": self.rid})
        await self.resp.prepare(self.request)


# ---------------------------------------------------------------------------------------------- OpenAI front-end
class OpenAIEmit(Writer):
    def __init__(self, request, body, model, thinking):
        super().__init__(request)
        self.body, self.model, self.thinking = body, model, thinking
        self.rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.stream = bool(body.get("stream"))

    def chunk(self, delta, fin=None):
        return {"id": self.rid, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}

    async def prepare(self):
        await self.open_stream()
        await self.write(sse(self.chunk({"role": "assistant", "content": ""})))

    async def reasoning(self, r):
        await self.write(sse(self.chunk({"reasoning_content": r})))

    async def content(self, c):
        await self.write(sse(self.chunk({"content": c})))

    async def error(self, cls, msg, typ, code=None):
        if self.stream:
            try:
                e = {"message": msg, "type": typ}
                if code:
                    e["code"] = code
                await self.write(sse({"error": e}))
                await self.write(b"data: [DONE]\n\n")
            except Exception:
                pass
            return self.resp
        raise jerr(cls, msg, typ, code)

    async def finish(self, fin, ans, u, tm):
        reason = {"stop_sequence": "stop", "length": "length", "tool_calls": "tool_calls", "stop": "stop"}[fin["kind"]]
        usage = {"prompt_tokens": u["prompt"], "completion_tokens": u["output"], "total_tokens": u["prompt"] + u["output"],
                 "prompt_tokens_details": {"cached_tokens": u["reused"]}}
        calls = fin["calls"]
        if self.stream:
            try:
                if fin["tail_r"]:
                    await self.reasoning(fin["tail_r"])
                if fin["rest"]:
                    await self.content(fin["rest"])
                for i, c in enumerate(calls):
                    await self.write(sse(self.chunk({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                                                     "function": {"name": c["function"]["name"],
                                                                                  "arguments": c["function"]["arguments"]}}]})))
                await self.write(sse(self.chunk({}, reason)))
                if (self.body.get("stream_options") or {}).get("include_usage"):
                    await self.write(sse({"id": self.rid, "object": "chat.completion.chunk", "created": self.created,
                                          "model": self.model, "choices": [], "usage": usage, "timings": tm}))
                await self.write(b"data: [DONE]\n\n")
            except (ConnectionResetError, RuntimeError):
                pass
            return self.resp
        content = fin["content"]
        msg = {"role": "assistant", "content": content if (content or not calls) else None}
        if self.thinking:
            msg["reasoning_content"] = ans.reasoning
        if calls:
            msg["tool_calls"] = calls
        return web.json_response({"id": self.rid, "object": "chat.completion", "created": self.created, "model": self.model,
                                  "choices": [{"index": 0, "message": msg, "finish_reason": reason}], "usage": usage,
                                  "timings": tm}, dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def chat_completions(request: web.Request):
    owner = owner_of(request)
    try:
        body = await request.json()
    except Exception:
        raise jerr(web.HTTPBadRequest, "invalid JSON")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise jerr(web.HTTPBadRequest, "messages required")
    if body.get("n", 1) not in (1, None):
        raise jerr(web.HTTPBadRequest, "n must be 1")
    thinking, effort = parse_mode(body)
    tools = body.get("tools") or None
    if body.get("tool_choice") == "none":
        tools = None
    mx = body.get("max_completion_tokens") or body.get("max_tokens") or CFG.get("default_max_tokens")
    stops = body.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    stops = [s for s in stops if isinstance(s, str) and s][:4]
    req = Req(owner, norm_messages(msgs), thinking, effort, tools, body.get("response_format"), mx, stops,
              bool(body.get("stream")), space_of(request))
    return await drive(request, req, OpenAIEmit(request, body, str(body.get("model") or model_name()), thinking))


# ---------------------------------------------------------------------------------------------- Anthropic front-end
ANTH_STOP = {"stop": "end_turn", "stop_sequence": "stop_sequence", "length": "max_tokens", "tool_calls": "tool_use"}


def anth_text(blocks, where):
    if isinstance(blocks, str):
        return blocks
    parts = []
    for b in blocks or []:
        t = b.get("type") if isinstance(b, dict) else None
        if t == "text":
            parts.append(b.get("text", ""))
        elif t in ("image", "document"):
            raise jerr(web.HTTPBadRequest, f"{t} blocks are not supported by this server ({where})")
        else:
            raise jerr(web.HTTPBadRequest, f"unsupported block type {t!r} in {where}")
    return "\n\n".join(parts)


def anth_messages(body):
    """Anthropic Messages request -> the OpenAI-style message list the chat template reads."""
    out = []
    sysv = body.get("system")
    if sysv:
        out.append({"role": "system", "content": anth_text(sysv, "system")})
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            raise jerr(web.HTTPBadRequest, "each message must be an object")
        role, c = m.get("role"), m.get("content")
        if isinstance(c, str):
            c = [{"type": "text", "text": c}]
        if not isinstance(c, list):
            raise jerr(web.HTTPBadRequest, "message content must be a string or a list of blocks")
        if role == "system":
            if any(isinstance(b, dict) and b.get("type") in ("tool_addition", "tool_removal") for b in c):
                raise jerr(web.HTTPBadRequest, "tool_addition/tool_removal are not supported (tool_update is leading-only)")
            out.append({"role": "system", "content": anth_text(c, "system message")})
        elif role == "user":
            texts = []
            for b in c:
                t = b.get("type")
                if t == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "is_error": bool(b.get("is_error")),
                                "content": anth_text(b.get("content") or [], "tool_result")})
                elif t == "text":
                    texts.append(b.get("text", ""))
                else:
                    anth_text([b], "user message")
            if texts:
                out.append({"role": "user", "content": "\n\n".join(texts)})
        elif role == "assistant":
            reasoning, texts, calls, saw_thinking = [], [], [], False
            for b in c:
                t = b.get("type")
                if t == "thinking":
                    saw_thinking = True
                    reasoning.append(b.get("thinking", ""))
                elif t == "redacted_thinking":
                    saw_thinking = True
                elif t == "text":
                    texts.append(b.get("text", ""))
                elif t == "tool_use":
                    inp = b.get("input")
                    calls.append({"id": b.get("id", ""), "type": "function",
                                  "function": {"name": b.get("name", ""), "arguments": inp if isinstance(inp, dict) else {}}})
                else:
                    raise jerr(web.HTTPBadRequest, f"unsupported block type {t!r} in an assistant message")
            msg = {"role": "assistant", "content": "".join(texts)}
            if saw_thinking:
                msg["reasoning_content"] = "".join(reasoning)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            raise jerr(web.HTTPBadRequest, f"unsupported role {role!r}")
    if not any(m["role"] in ("user", "tool") for m in out):
        raise jerr(web.HTTPBadRequest, "messages need at least one user turn")
    return out


def anth_tools(body):
    tools = []
    for t in body.get("tools") or []:
        if t.get("defer_loading"):
            raise jerr(web.HTTPBadRequest, "defer_loading tools are not supported (tool_update is leading-only)")
        if "input_schema" not in t:
            raise jerr(web.HTTPBadRequest, f"tool {t.get('name')!r} has no input_schema (server tools are not supported)")
        tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                       "parameters": t["input_schema"]}})
    tc = body.get("tool_choice") or {}
    if isinstance(tc, dict) and tc.get("type") == "none":
        return None
    return tools or None


def anth_mode(body):
    thinking = (body.get("thinking") or {}).get("type", "enabled") != "disabled"
    effort = (body.get("output_config") or {}).get("effort", "high")
    if effort not in ("low", "medium", "high", "max"):
        effort = "high"
    if str(body.get("model", "")).endswith("-chat"):
        thinking = False
    return thinking, effort


class AnthropicEmit(Writer):
    def __init__(self, request, body, model):
        super().__init__(request)
        self.body, self.model = body, model
        self.rid = "msg_" + uuid.uuid4().hex[:24]
        self.stream = bool(body.get("stream"))
        self.index = -1
        self.open = None  # "thinking" | "text"

    async def ev(self, obj):
        await self.write(sse_ev(obj))

    async def prepare(self):
        await self.open_stream()
        await self.ev({"type": "message_start", "message": {
            "id": self.rid, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})

    async def _block(self, kind):
        if self.open == kind:
            return
        await self._close()
        self.index += 1
        self.open = kind
        cb = {"type": "thinking", "thinking": ""} if kind == "thinking" else {"type": "text", "text": ""}
        await self.ev({"type": "content_block_start", "index": self.index, "content_block": cb})

    async def _close(self):
        if self.open is not None:
            await self.ev({"type": "content_block_stop", "index": self.index})
            self.open = None

    async def reasoning(self, r):
        await self._block("thinking")
        await self.ev({"type": "content_block_delta", "index": self.index, "delta": {"type": "thinking_delta", "thinking": r}})

    async def content(self, c):
        await self._block("text")
        await self.ev({"type": "content_block_delta", "index": self.index, "delta": {"type": "text_delta", "text": c}})

    async def error(self, cls, msg, typ, code=None):
        typ = {"server_error": "api_error"}.get(typ, typ)
        if self.stream:
            try:
                await self.ev({"type": "error", "error": {"type": typ, "message": msg}})
            except Exception:
                pass
            return self.resp
        raise jerr(cls, msg, typ, code)

    async def finish(self, fin, ans, u, tm):
        stop_reason = ANTH_STOP[fin["kind"]]
        usage = {"input_tokens": u["prompt"] - u["reused"], "output_tokens": u["output"],
                 "cache_read_input_tokens": u["reused"], "cache_creation_input_tokens": 0}
        calls = [{"type": "tool_use", "id": "toolu_" + c["id"][5:], "name": c["function"]["name"],
                  "args": c["function"]["arguments"]} for c in fin["calls"]]
        if self.stream:
            try:
                if fin["tail_r"]:
                    await self.reasoning(fin["tail_r"])
                elif self.index < 0 and ans.reasoning == "" and self.body_thinking():
                    await self._block("thinking")  # an empty thinking block keeps the turn shape
                if fin["rest"]:
                    await self.content(fin["rest"])
                await self._close()
                for c in calls:
                    self.index += 1
                    await self.ev({"type": "content_block_start", "index": self.index,
                                   "content_block": {"type": "tool_use", "id": c["id"], "name": c["name"], "input": {}}})
                    await self.ev({"type": "content_block_delta", "index": self.index,
                                   "delta": {"type": "input_json_delta", "partial_json": c["args"]}})
                    await self.ev({"type": "content_block_stop", "index": self.index})
                await self.ev({"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": ans.stop_hit},
                               "usage": usage})
                await self.ev({"type": "message_stop"})
            except (ConnectionResetError, RuntimeError):
                pass
            return self.resp
        content = []
        if self.body_thinking():
            content.append({"type": "thinking", "thinking": ans.reasoning, "signature": ""})
        if fin["content"]:
            content.append({"type": "text", "text": fin["content"]})
        for c in calls:
            try:
                inp = json.loads(c["args"])
            except ValueError:
                inp = {}
            content.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": inp if isinstance(inp, dict) else {}})
        return web.json_response({"id": self.rid, "type": "message", "role": "assistant", "model": self.model,
                                  "content": content, "stop_reason": stop_reason, "stop_sequence": ans.stop_hit,
                                  "usage": usage, "timings": tm}, dumps=lambda o: json.dumps(o, ensure_ascii=False),
                                 headers={"request-id": self.rid})

    def body_thinking(self):
        return anth_mode(self.body)[0]


async def anth_request(request):
    owner = owner_of(request)
    try:
        body = await request.json()
    except Exception:
        raise jerr(web.HTTPBadRequest, "invalid JSON")
    if not isinstance(body, dict):
        raise jerr(web.HTTPBadRequest, "the body must be an object")
    thinking, effort = anth_mode(body)
    tools = anth_tools(body)
    msgs = norm_messages(anth_messages(body))
    return owner, body, thinking, effort, tools, msgs


async def messages(request: web.Request):
    owner, body, thinking, effort, tools, msgs = await anth_request(request)
    mx = body.get("max_tokens")
    if not isinstance(mx, int) or mx < 1:
        raise jerr(web.HTTPBadRequest, "max_tokens (a positive integer) is required")
    stops = [s for s in (body.get("stop_sequences") or []) if isinstance(s, str) and s][:4]
    req = Req(owner, msgs, thinking, effort, tools, None, mx, stops, bool(body.get("stream")), space_of(request))
    return await drive(request, req, AnthropicEmit(request, body, str(body.get("model") or model_name())))


async def count_tokens(request: web.Request):
    owner, body, thinking, effort, tools, msgs = await anth_request(request)
    req = Req(owner, msgs, thinking, effort, tools, None, None, [], False, space_of(request))
    n = len(await asyncio.get_running_loop().run_in_executor(None, TOK.encode, req.prompt))
    return web.json_response({"input_tokens": n})


# ---------------------------------------------------------------------------------------------- listing
def model_name():
    return CFG.get("model_name", "deepseek-v4.1-flash")


def model_entries():
    ctx = WORKER.info.get("maxctx") if WORKER.state == "ready" else None
    base = {"object": "model", "owned_by": "local", "input_modalities": ["text"], "output_modalities": ["text"],
            "api_capabilities": {"anthropic_messages": {"system_prompt_update": "in-history", "tool_update": "leading-only"},
                                 "openai_chat_completions": {}},
            "sampling": "greedy only; temperature/top_p/top_k/seed are ignored"}
    if CFG.get("sampling231") and ctx == 524288:
        base["sampling"] = ("Greedy when temperature is omitted or zero. Sampling uses temperature (0,2] "
                            "and global top_p (0,1], default 1. " +
                            ("min_p [0,1], default 0, drops tokens below that share of the most likely one, "
                             "after temperature. " if getattr(WORKER, "minp", False) else "") +
                            "Positive parameters are normal binary32 values. top_k and seed are ignored.")
    if ctx == 524288:
        return [dict(base, id=variant(k, chat), name=f"DeepSeek V4.1 Flash · {k}K " +
                     ("Chat" if chat else "Thinking"), context_window=k*1024, context_length=k*1024,
                     max_output_tokens=min(k*1024, int(CFG.get("max_output_tokens") or (65536 if k == 512 else 32768))))
                for k in SIZES for chat in (False, True)]
    if ctx:  # announced from the worker's @@READY, never hard-coded
        out_max = int(CFG.get("max_output_tokens") or max(1, ctx // 4))
        base.update(context_window=ctx, context_length=ctx, max_output_tokens=min(out_max, ctx))
    m = model_name()
    return [dict(base, id=m, name="DeepSeek V4.1 Flash (local)"),
            dict(base, id=m + "-chat", name="DeepSeek V4.1 Flash, no thinking (local)")]


async def models(request):
    owner_of(request)
    return web.json_response({"object": "list", "data": model_entries()})


async def session_info(request):
    o = owner_of(request)
    return web.json_response({"owner": o.idx, "name": o.name, "held_tokens": len(o.session.ids),
                              "busy": o.lock.locked(), "waiting": o.waiting, "stats": o.stats,
                              "worker": WORKER.state, "maxctx": WORKER.info.get("maxctx")})


async def tokenize(request):
    owner_of(request)
    body = await request.json()
    ids = await asyncio.get_running_loop().run_in_executor(None, TOK.encode, str(body.get("content", "")).encode())
    return web.json_response({"tokens": ids})


async def health(request):
    return web.json_response({"status": WORKER.state, "detail": WORKER.detail if WORKER.state != "ready" else WORKER.eos_warning,
                              "slots": WORKER.info.get("slots"), "maxctx": WORKER.info.get("maxctx"),
                              "active_context_tokens": sum(ACTIVE_CTX.values()),
                              "busy_owners": sum(o.lock.locked() for o in OWNERS.values())})


async def index(request):
    return web.FileResponse(HERE / "chat.html", headers={"Cache-Control": "no-store"})


LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


@web.middleware
async def guard(request, handler):
    host = request.host.rsplit(":", 1)[0].strip("[]") if request.host else ""
    if host not in LOOPBACK_HOSTS:  # DNS-rebinding guard
        return web.Response(status=421, text="loopback only")
    if request.headers.get("Origin") and request.method != "GET":
        o = request.headers["Origin"]
        oh = o.split("://", 1)[-1].rsplit(":", 1)[0].strip("[]")
        if oh not in LOOPBACK_HOSTS:
            return web.Response(status=403, text="cross-origin requests are refused")
    resp = await handler(request)
    try:
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Cache-Control", "no-store")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    except Exception:
        pass
    return resp


async def advertise_continuation(request, response):
    # The local gateway must detect an older API (which would ignore a
    # conditional header) before attempting a long hidden retry.
    if (request.path == "/v1/chat/completions" and response.status == 200 and
            WORKER.state == "ready" and getattr(WORKER, "conditional", False)
            and WORKER.info["maxctx"] == 524288):
        response.headers["X-B70-Continuation"] = "1"


async def on_startup(app):
    global TOK
    TOK = Tokenizer(CFG["tokhelper"], CFG["gguf"], CFG["libdir"])
    WORKER.task = asyncio.ensure_future(WORKER.run())
    log(f"api85 on {CFG['host']}:{CFG['port']}, worker {WORKER.mode} {WORKER.target}, owners "
        f"{sorted((o.idx, o.name) for o in OWNERS.values())}")


async def on_shutdown(app):
    log("api85 stopping")
    if WORKER.task:
        WORKER.task.cancel()
    if WORKER.proc and WORKER.proc.returncode is None:
        try:
            WORKER.proc.stdin.close()
        except Exception:
            pass


def main():
    global CFG, WORKER, KEYS, LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--port", type=int)
    ap.add_argument("--keys")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--worker-cmd", help="spawn this command and talk over its stdin/stdout")
    g.add_argument("--worker-unix", help="connect to the worker's Unix stream socket (parent dir must be 0700)")
    g.add_argument("--worker-fifo", help="dir (0700) with FIFOs to_worker / from_worker made by the worker")
    a = ap.parse_args()
    CFG = json.loads(Path(a.config).read_text()) if Path(a.config).exists() else {}
    CFG.setdefault("host", "127.0.0.1")
    CFG.setdefault("port", 47386)  # the live-test port (Codex steve86-ports)
    CFG.setdefault("tokhelper", str(HERE / "bin" / "tokhelper"))
    CFG.setdefault("libdir", str(HERE / "lib"))
    if not CFG.get("gguf"):
        raise SystemExit("Set gguf to the first model shard in the local config")
    CFG.setdefault("keys", str(HERE / "keys.json"))
    if a.port:
        CFG["port"] = a.port
    if a.keys:
        CFG["keys"] = a.keys
    cdir = Path(a.config).resolve().parent
    for k in ("keys", "log_dir", "tokhelper", "gguf", "libdir"):  # relative paths are relative to the config file
        if CFG.get(k) and not Path(CFG[k]).is_absolute():
            CFG[k] = str(cdir / CFG[k])
    if CFG["host"] not in ("127.0.0.1", "::1"):
        raise SystemExit("api85: host must be 127.0.0.1 or ::1 (loopback only)")
    if a.worker_cmd:
        wm = ("cmd", a.worker_cmd)
    elif a.worker_unix:
        wm = ("unix", a.worker_unix)
    elif a.worker_fifo:
        wm = ("fifo", a.worker_fifo)
    elif CFG.get("worker"):
        wm = (CFG["worker"]["mode"], CFG["worker"]["target"])
    else:
        raise SystemExit("api85: give --worker-cmd, --worker-unix or --worker-fifo")
    if CFG.get("log_dir"):
        Path(CFG["log_dir"]).mkdir(parents=True, exist_ok=True)
        LOG_FILE = Path(CFG["log_dir"]) / "api85.log"
    KEYS, names = load_keys(CFG["keys"])
    for o, n in names.items():
        OWNERS[o] = Owner(o, n)
    WORKER = Worker(*wm)
    app = web.Application(client_max_size=64 << 20, middlewares=[guard])
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/models", models)  # DSH lists at <origin>/models
    app.router.add_post("/v1/messages", messages)
    app.router.add_post("/v1/messages/count_tokens", count_tokens)
    app.router.add_get("/v1/session", session_info)
    app.router.add_get("/v1/progress", progress_status)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/tokenize", tokenize)
    app.on_response_prepare.append(advertise_continuation)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host=CFG["host"], port=int(CFG["port"]), access_log=None, handle_signals=True,
                shutdown_timeout=5, print=None)


if __name__ == "__main__":
    main()
