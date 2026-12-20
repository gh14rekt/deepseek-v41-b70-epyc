"""Preserve an unmodified echo only on acknowledged pre-admission outcomes."""
import asyncio
import unittest
import server as api
import test_prepare223 as fixture


class Pending(unittest.IsolatedAsyncioTestCase):
    req = fixture.Prepared.req
    run_req = fixture.Prepared.run_req
    encode = fixture.Prepared.encode
    snapshot = fixture.Prepared.snapshot
    tearDown = fixture.Prepared.tearDown

    def setUp(self):
        fixture.Prepared.setUp(self)
        self.model = api.variant(512, False)
        self.worker.elastic234 = True
        self.response = None
        self.restart = False

    async def send(self, frame):
        fields = frame.split()
        rid = fields[1]
        q = self.worker.queues[rid]
        if fields[0] == "C":
            q.put_nowait(("END", ["cancelled"]))
            return
        count = int(fields[5])
        size = int(fields[6 + count])
        if self.restart:
            self.worker.epoch += 1
        for item in self.response if self.response is not None else (
            ("P", ["reused=0", f"prefill={size}", "physical=263168"]),
            ("T", list(map(str, self.generated))), ("END", ["stop"])):
            q.put_nowait(item)

    async def seed(self):
        await self.run_req(self.req(self.one))
        old = self.snapshot()
        self.assertTrue(old[0])
        self.assertIsInstance(old[2][-1], api.KnownAnswer)
        return old

    async def test_unadmitted(self):
        old = await self.seed()
        for data in (["cancelled"], ["error", "context_busy"], ["error", "busy"],
                     ["error", "continuation_unavailable"], ["error", "toolong"]):
            with self.subTest(reply=data):
                self.response = [("END", data)]
                end, _, _, gen, tm = await self.run_req(self.req(self.two))
                self.assertEqual(end, data[0])
                self.assertNotIn("reused", tm)
                self.assertEqual(gen, [])
                for one, two in zip(old, self.snapshot()):
                    self.assertIs(one, two)
                req = self.req(self.two)
                prep = await api.precheck(req, self.model, True)
                self.assertIs(old[0], prep.held)
                self.assertTrue(req.prompt.startswith(old[1]))
                self.assertNotIn(b"unseen first", self.req(self.two, owner=self.b).prompt)
                self.assertNotIn(b"unseen first", self.req(self.two, thinking=False).prompt)

    async def test_restart(self):
        await self.seed()
        self.response = [("END", ["cancelled"])]
        self.restart = True
        await self.run_req(self.req(self.two))
        self.assertFalse(self.a.session.ids or self.a.session.msgs)

    async def test_malformed(self):
        await self.seed()
        self.response = [("P", ["physical=1"])]
        with self.assertRaises(api.WorkerError):
            await self.run_req(self.req(self.two))
        self.assertFalse(self.a.session.ids or self.a.session.msgs)

    async def test_after_admission(self):
        await self.seed()
        self.response = [("P", ["physical=263168"]), ("END", ["cancelled"])]
        await self.run_req(self.req(self.two))
        self.assertFalse(self.a.session.msgs)
        self.assertFalse(self.a.session.ids)

    async def test_loss(self):
        await self.seed()
        self.response = [("LOST", [])]
        with self.assertRaises(api.WorkerError):
            await self.run_req(self.req(self.two))
        self.assertFalse(self.a.session.ids or self.a.session.msgs)

    async def test_unknown_refusal(self):
        await self.seed()
        self.response = [("END", ["error", "unrecognised"])]
        await self.run_req(self.req(self.two))
        self.assertFalse(self.a.session.ids or self.a.session.msgs)

    async def test_cancel_via_gone_waits_for_receipt(self):
        old = await self.seed()
        admitted, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def send(frame):
            op, rid = frame.split()[:2]
            if op == "D":
                admitted.set()
            else:
                self.assertEqual(op, "C")
                cancelled.set()
                await release.wait()
                self.worker.queues[rid].put_nowait(("END", ["cancelled"]))
        self.worker.send = send
        req = self.req(self.two)
        prepared = await api.precheck(req, self.model, False)
        gone = asyncio.get_running_loop().create_future()
        async def event(*args):
            self.fail("unexpected admitted event")
        ctl = dict(parsed=req, prepared=prepared, strict_extension=False, model=self.model, gone=gone)
        task = asyncio.create_task(api.run_job(self.a, req.prompt, req.mode, req.max_new, [], event, ctl))
        await asyncio.wait_for(admitted.wait(), 2)
        gone.set_result(None)
        await asyncio.wait_for(cancelled.wait(), 2)
        self.assertTrue(self.a.lock.locked())
        self.assertEqual(api.ACTIVE_CTX, {0:0})
        self.assertFalse(task.done())
        release.set()
        result = await asyncio.wait_for(task, 2)
        self.assertEqual(result[0], "cancelled")
        for a,b in zip(old, self.snapshot()):
            self.assertIs(a,b)
        self.assertFalse(self.a.lock.locked())
        self.assertIs((await api.precheck(self.req(self.two), self.model, True)).held, old[0])

    async def test_cancel_after_token(self):
        await self.seed()
        self.response = [("P", ["physical=263168"]), ("T", ["33"]), ("END", ["cancelled"])]
        end, _, ids, gen, _ = await self.run_req(self.req(self.two))
        self.assertEqual(end, "cancelled")
        self.assertEqual(gen, [33])
        self.assertEqual(self.a.session.ids, ids + gen)
        self.assertFalse(self.a.session.msgs)

    async def test_no_assumption_on_legacy_cancellation(self):
        await self.seed()
        self.worker.elastic234 = False
        self.response = [("END", ["cancelled"])]
        await self.run_req(self.req(self.two))
        self.assertFalse(self.a.session.ids or self.a.session.msgs)
