"""CPU checks for exact owner echoes, the tokenizer seam and conditional requests."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

import server as api


class Prepared(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.a, self.b = api.Owner(0, "test"), api.Owner(1, "other")
        self.sent, self.encoded = [], []
        self.generated = "unseen first</think>test<｜end▁of▁sentence｜>".encode()
        self.blocked = None
        self.error = None
        self.worker = SimpleNamespace(queues={}, epoch=1, state="ready", conditional=True,
                                      info={"maxctx": 524288, "eos": 10}, send=self.send)
        setup = patch.multiple(api, OWNERS={0: self.a, 1: self.b}, CFG={}, ACTIVE_CTX={},
                               WORKER=self.worker, log=lambda *a: None,
                               TOK=SimpleNamespace(encode=self.encode, bytes_of=bytes))
        setup.start()
        self.addCleanup(setup.stop)
        self.model = api.variant(64, False)
        self.one = [dict(role="user", content="one")]
        more = lambda x: [dict(role="assistant", content="test"), dict(role="user", content=x)]
        self.two, self.three = self.one + more("two"), self.one + more("two") + more("three")

    def tearDown(self):
        self.assertFalse(api.ACTIVE_CTX or self.worker.queues)
        self.assertFalse(self.a.lock.locked() or self.a.waiting)

    def req(self, msgs, owner=None, thinking=True, stream=False):
        return api.Req(owner or self.a, msgs, thinking, "low", None, None, 259, [], stream)

    def encode(self, text):
        self.encoded.append(text)
        return list(text)

    async def send(self, frame):
        fields = frame.split()
        op, rid = fields[:2]
        self.assertIn(op, ("D", "D!"))
        self.sent.append(fields)
        if self.blocked:
            started, release = self.blocked
            self.blocked = None
            started.set()
            await release.wait()
        queue = self.worker.queues[rid]
        if self.error:
            queue.put_nowait(("END", ["error", self.error]))
            return
        i = 1 if op == "D!" else 0
        count = int(fields[i + 5])
        size = int(fields[i + 6 + count])
        self.assertEqual(len(fields[i + 7 + count:]), size)
        reused = int(fields[2]) if i else 0
        queue.put_nowait(("P", [f"reused={reused}", f"prefill={size - reused}"]))
        queue.put_nowait(("T", list(map(str, self.generated))))
        queue.put_nowait(("END", ["stop"]))

    async def run_req(self, req, *, prepared=None, strict=False, stop=None):
        if prepared is None:
            prepared = await api.precheck(req, self.model, strict)
        def finish(gen, end, thinking):
            self.assertTrue(req.owner.lock.locked())
            return dict(exact_r="unseen first", exact_c="test", content="test", calls=[])
        ctl = dict(parsed=req, prepared=prepared, strict_extension=strict, model=self.model,
                   gone=asyncio.get_running_loop().create_future(),
                   answer=SimpleNamespace(stop_hit=stop, finish=finish))
        async def event(*args):
            return False
        try:
            return await api.run_job(req.owner, req.prompt, req.mode, req.max_new, [], event, ctl)
        finally:
            ctl["gone"].cancel()

    def snapshot(self):
        s = self.a.session
        return s.ids, s.raw, s.msgs, s.mode, s.epoch

    async def test_one_tokenization_then_two_tail_only(self):
        for i, msgs in enumerate((self.one, self.two, self.three)):
            old = self.a.session.raw
            req = self.req(msgs)
            _, _, ids, _, _ = await self.run_req(req)
            self.assertEqual(bytes(ids), req.prompt)
            self.assertEqual(len(self.encoded), i + 1)
            self.assertEqual(old + self.encoded[-1], req.prompt)
            self.assertEqual(self.a.session.raw, req.prompt + self.generated)
            self.assertEqual(self.a.session.raw.count(b"unseen first"), i + 1)
            self.assertIsInstance(self.a.session.msgs[-1], api.KnownAnswer)

    async def test_overlap_rechecks_held_tokens_and_hidden_echo(self):
        started, release = self.blocked = asyncio.Event(), asyncio.Event()
        first = self.req(self.one)
        task = asyncio.create_task(self.run_req(first))
        await asyncio.wait_for(started.wait(), 2)
        try:
            second = self.req(self.two)
            old = await api.precheck(second, self.model)
            self.assertNotIn(b"unseen first", old.prompt)
            queued = asyncio.create_task(self.run_req(second, prepared=old))
        finally:
            release.set()
        await task
        _, _, ids, _, _ = await queued
        self.assertTrue(bytes(ids).startswith(first.prompt + self.generated))
        self.assertEqual(bytes(ids).count(self.generated), 1)
        self.assertEqual(self.encoded[-1], bytes(ids)[len(first.prompt + self.generated):])
        third = self.req(self.three)
        self.assertEqual(third.prompt.count(self.generated), 2)
        self.assertTrue(third.prompt.startswith(self.a.session.raw))
        await self.run_req(third, strict=True)

    async def test_epoch_rebuilds_prompt_without_inferred_echo(self):
        await self.run_req(self.req(self.one))
        req = self.req(self.two)
        old = await api.precheck(req, self.model)
        self.assertIsNotNone(old.held)
        self.worker.epoch += 1
        _, _, ids, _, _ = await self.run_req(req, prepared=old)
        self.assertNotIn(b"unseen first", bytes(ids))
        self.assertEqual(self.encoded[-1], bytes(ids))
        self.assertEqual(self.a.session.epoch, 2)

    async def test_mode_and_explicit_edits_cannot_borrow_a_previous_answer(self):
        await self.run_req(self.req(self.one))
        old = await api.precheck(self.req(self.two), self.model)
        for req in (self.req(self.two, thinking=False), self.req(self.two, owner=self.b),
                    self.req([self.one[0], dict(self.two[1], reasoning_content="edited"), self.two[2]])):
            self.assertNotIn(b"unseen first", req.prompt)
            self.assertFalse(old.valid(req.owner, req.mode, req.prompt))
            with self.assertRaises(web.HTTPConflict):
                await api.precheck(req, self.model, True)
        await self.run_req(self.req(self.two, thinking=False), prepared=old)
        self.assertNotIn(b"unseen first", self.encoded[-1])

    async def test_stop_cut_does_not_restore_hidden_text(self):
        await self.run_req(self.req(self.one), stop="cut")
        self.assertFalse(self.a.session.msgs)
        self.assertNotIn(b"unseen first", self.req(self.two).prompt)

    async def test_cap_uses_seam_for_stream_and_plain_http(self):
        for stream in (False, True):
            for offset in (-1, 0, 1):
                req = self.req(self.one, stream=stream)
                s = self.a.session
                s.mode, s.epoch, s.raw = req.mode, self.worker.epoch, req.prompt[:-1]
                # Model a generated prefix with different token boundaries.
                s.ids = [1] * (65536 + offset - 1)
                if offset < 0:
                    p = await api.precheck(req, self.model)
                    self.assertIs(p.held, s.ids)
                    self.assertEqual(len(p.held) + len(p.tail), 65535)
                else:
                    with self.assertRaises(web.HTTPBadRequest) as cm:
                        await api.precheck(req, self.model)
                    self.assertEqual(json.loads(cm.exception.text)["error"]["code"], "context_length_exceeded")
                self.assertEqual(self.encoded[-1], req.prompt[-1:])

    async def test_worker_refusal_preserves_entire_echo(self):
        await self.run_req(self.req(self.one))
        old = self.snapshot()
        for code in ("continuation_unavailable", "context_busy", "busy", "toolong"):
            self.error = code
            end, reason, *_ = await self.run_req(self.req(self.two), strict=True)
            self.assertEqual((end, reason), ("error", code))
            self.assertEqual(self.sent[-1][0], "D!")
            self.assertEqual(int(self.sent[-1][2]), len(old[0]) - 1)
            for x, y in zip(old, self.snapshot()):
                self.assertIs(x, y)
        self.error = None
        _, _, ids, _, tm = await self.run_req(self.req(self.two), strict=True)
        self.assertEqual(tm["reused"], len(old[0]) - 1)
        self.assertEqual(ids[:len(old[0])], old[0])

    async def test_changed_held_even_if_same_bytes_rejected(self):
        await self.run_req(self.req(self.one))
        req = self.req(self.two)
        prev = await api.precheck(req, self.model, True)
        self.a.session.ids = list(self.a.session.ids)
        with self.assertRaises(web.HTTPConflict):
            await self.run_req(req, prepared=prev, strict=True)
        self.assertEqual(len(self.sent), 1)
        await self.run_req(req, strict=True)

    async def test_strict_refuses_busy_stale_parked_equal_and_over_budget(self):
        with self.assertRaises(web.HTTPConflict):
            await self.run_req(self.req(self.one), strict=True)
        await self.run_req(self.req(self.one))
        old = self.snapshot()
        req = self.req(self.two)
        for obj, name, value in ((self.a, "waiting", 1), (self.b, "waiting", 1),
                                 (self.worker, "queues", {"another": None}),
                                 (self.worker, "last_owner", self.b), (self.worker, "conditional", False),
                                 (self.worker, "state", "starting"), (self.worker, "epoch", 2),
                                 (req, "prompt", self.a.session.raw)):
            req.refresh()
            with self.subTest(field=name), patch.object(obj, name, value), self.assertRaises(web.HTTPConflict):
                await api.precheck(req, self.model, True)
        for owner in (self.a, self.b):
            async with owner.lock:
                with self.assertRaises(web.HTTPConflict):
                    await api.precheck(req, self.model, True)
        req.max_new = 65537 - len(req.prompt)
        with self.assertRaises(web.HTTPBadRequest):
            await api.precheck(req, self.model, True)
        req.max_new -= 1
        self.assertIsNotNone(await api.precheck(req, self.model, True))
        self.assertEqual(old, self.snapshot())
        self.assertEqual(len(self.sent), 1)
        await self.run_req(req, strict=True)

    async def test_dispatch_in_progress_stale_oversize_is_not_authoritative(self):
        req = self.req(self.one)
        gate, release = asyncio.Event(), asyncio.Event()
        async def change(prepared):
            prepared.tail = [1] * 65536
            gate.set()
            await release.wait()
            return len(prepared.tail)
        with patch.object(api.PreparedPrompt, "encode", change):
            task = asyncio.create_task(api.precheck(req, self.model))
            await asyncio.wait_for(gate.wait(), 2)
            self.worker.epoch += 1
            release.set()
            self.assertIsNone(await task)
        _, _, ids, _, _ = await self.run_req(req)
        self.assertEqual(bytes(ids), req.prompt)

    async def test_header_requires_dynamic_verified_worker_and_plain_request(self):
        await self.run_req(self.req(self.one))
        with self.assertRaises(web.HTTPConflict):
            await api.precheck(self.req(self.two, stream=True), self.model, True)
        header = "X-B70-Continuation"
        for conditional, context, status, path, active in (
            (True, 524288, 200, "/v1/chat/completions", True),
            (False, 524288, 200, "/v1/chat/completions", False),
            (True, 131072, 200, "/v1/chat/completions", False),
            (True, 524288, 409, "/v1/chat/completions", False),
            (True, 524288, 200, "/v1/models", False),
        ):
            with patch.object(self.worker, "conditional", conditional), \
                 patch.dict(self.worker.info, maxctx=context):
                res = web.StreamResponse(status=status)
                await api.advertise_continuation(SimpleNamespace(path=path), res)
                self.assertEqual(res.headers.get(header), "1" if active else None)
                if not conditional or context != 524288:
                    with self.assertRaises(web.HTTPConflict):
                        await api.precheck(self.req(self.two), self.model, True)
        await self.run_req(self.req(self.two), strict=True)

    async def test_new_owner_dispatch_after_preparation_refuses_conditional(self):
        await self.run_req(self.req(self.one))
        req = self.req(self.two)
        p = await api.precheck(req, self.model, True)
        old = self.snapshot()
        await self.run_req(self.req(self.one, self.b))
        with self.assertRaises(web.HTTPConflict):
            await self.run_req(req, prepared=p, strict=True)
        self.assertEqual(self.snapshot(), old)
        self.assertEqual(len(self.sent), 2)
        _, _, ids, _, _ = await self.run_req(req)
        self.assertEqual(ids[:len(old[0])], old[0])
