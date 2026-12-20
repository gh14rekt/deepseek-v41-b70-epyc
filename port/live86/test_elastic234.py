"""Loopback-free admission tests with two owners and explicit worker promises."""
import asyncio
import unittest
from aiohttp import web
import server as api
import test_prepare223 as fixture


class Elastic(unittest.IsolatedAsyncioTestCase):
    req = fixture.Prepared.req
    run_req = fixture.Prepared.run_req
    encode = fixture.Prepared.encode
    tearDown = fixture.Prepared.tearDown

    def setUp(self):
        fixture.Prepared.setUp(self)
        self.model = api.variant(512, False)
        self.worker.elastic234 = True
        self.enqueued = [asyncio.Event(), asyncio.Event()]
        self.proceed = [asyncio.Event(), asyncio.Event()]
        self.actual = [263168, 262144]
        self.cancels = []
        self.drained = asyncio.Event()
        self.c_sent = asyncio.Event()
        self.variation = ""

    async def send(self, frame):
        fields = frame.split()
        op, rid = fields[:2]
        if op == "C":
            self.cancels.append(rid)
            self.c_sent.set()
            await self.drained.wait()
            self.worker.queues[rid].put_nowait(("END", ["cancelled"]))
            return
        self.assertEqual(op, "D")
        self.sent.append(fields)
        owner, budget, stops = map(int, fields[3:6])
        size = int(fields[6 + stops])
        q = self.worker.queues[rid]
        self.enqueued[owner].set()
        await self.proceed[owner].wait()
        if self.actual[owner] < 0:
            q.put_nowait(("END", ["error", "context_busy"]))
            return
        answer = ["reused=0", f"prefill={size}"]
        if self.worker.elastic234:
            answer.append(f"physical={self.actual[owner]}")
        if self.variation == "missing":
            answer.pop()
        if self.variation == "extra":
            answer.append(answer[-1])
        if self.variation == "bad":
            answer[-1] = "physical=x"
        if self.variation == "too_early":
            q.put_nowait(("T", ["1"]))
        q.put_nowait(("P", answer))
        if self.variation == "twice":
            q.put_nowait(("P", answer))
        if self.variation:
            return

        async def finish():
            for _ in range(50):
                if api.ACTIVE_CTX[owner] == self.actual[owner]:
                    break
                await asyncio.sleep(0)
            q.put_nowait(("T", list(map(str, self.generated))))
            q.put_nowait(("END", ["stop"]))
        self.tasks[owner] = asyncio.create_task(finish())

    async def begin(self, owner):
        if not hasattr(self, "tasks"):
            self.tasks = {}
        job = asyncio.create_task(self.run_req(self.req(self.one, owner=(self.a,self.b)[owner])))
        await asyncio.wait_for(self.enqueued[owner].wait(), 2)
        return job

    async def test_inflight_has_no_pages_and_distinct_clients(self):
        a = await self.begin(0)
        b = await self.begin(1)
        self.assertEqual(api.ACTIVE_CTX, {0:0,1:0})
        self.assertEqual([x[2] for x in self.sent], ["524288","524288"])
        self.proceed[0].set()
        self.proceed[1].set()
        seen = False
        for _ in range(200):
            if api.ACTIVE_CTX == {0:263168,1:262144}:
                seen = True
            if a.done() and b.done():
                break
            await asyncio.sleep(0)
        await asyncio.gather(a,b)
        self.assertTrue(seen)
        self.assertNotEqual(id(self.a.session.ids),id(self.b.session.ids))

    async def test_no_handshake_retains_exclusivity(self):
        self.worker.elastic234 = False
        self.actual[0] = 524288
        a = await self.begin(0)
        self.assertEqual(api.ACTIVE_CTX, {0:524288})
        with self.assertRaises(web.HTTPTooManyRequests):
            await self.run_req(self.req(self.one, owner=self.b))
        self.proceed[0].set()
        await a
        self.assertEqual(len(self.sent),1)

    async def test_worker_rejection_does_not_forget_other_owner(self):
        self.actual[1] = -1
        a = await self.begin(0)
        b = await self.begin(1)
        self.proceed[1].set()
        end,reason,*_ = await b
        self.assertEqual((end,reason),("error","context_busy"))
        self.assertEqual(api.ACTIVE_CTX,{0:0})
        self.proceed[0].set()
        await a

    async def test_malformed_claim_drains_cancel_before_releasing_owner(self):
        for variant in ["missing", "bad", "extra", "too_early", "twice", "small", "nonsense"]:
            with self.subTest(case=variant):
                self.c_sent.clear()
                self.drained.clear()
                self.enqueued[0].clear()
                self.proceed[0].clear()
                self.variation = variant
                self.actual[0] = {"small":65536, "nonsense":100}.get(variant, 263168)
                a = await self.begin(0)
                self.proceed[0].set()
                await asyncio.wait_for(self.c_sent.wait(), 2)
                self.assertFalse(a.done())
                self.assertIn(0, api.ACTIVE_CTX)
                self.assertIn(self.cancels[-1], self.worker.queues)
                self.drained.set()
                with self.assertRaises(api.WorkerError):
                    await a
                self.assertNotIn(0, api.ACTIVE_CTX)
                self.assertNotIn(self.cancels[-1], self.worker.queues)
        self.assertEqual(len(self.cancels), 7)


if __name__ == "__main__":
    unittest.main()
