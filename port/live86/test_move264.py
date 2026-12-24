"""CPU checks: the conversation shelf changes on admission only, and a held conversation serves its own workspace."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

import server as api


class Move(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.a, self.b = api.Owner(0, "test"), api.Owner(1, "other")
        self.frames, self.replies = [], [["END", ["error", "busy"]]]
        self.worker = SimpleNamespace(queues={}, epoch=1, state="ready", conditional=True, spaces=True, elastic234=True,
                                      info={"maxctx": 524288, "eos": 10}, send=self.send)
        setup = patch.multiple(api, OWNERS={0: self.a, 1: self.b}, CFG={}, ACTIVE_CTX={}, SHELF=[], WORKER=self.worker,
                               log=lambda *a: None, TOK=SimpleNamespace(encode=list, bytes_of=bytes))
        setup.start()
        self.addCleanup(setup.stop)
        self.model = api.variant(512, False)

    def tearDown(self):
        self.assertFalse(api.ACTIVE_CTX or self.worker.queues or self.a.lock.locked() or self.b.lock.locked())

    async def send(self, frame):
        op, rid = frame.split(" ", 2)[:2]
        self.frames.append(frame)
        if op == "W":
            return
        for kind, data in ([["END", ["cancelled"]]] if op == "C" else self.replies):
            if kind == "raise":
                raise ConnectionResetError()
            self.worker.queues[rid].put_nowait((kind, data))

    def req(self, msgs, space=7, owner=None):
        return api.Req(owner or self.a, msgs, True, "low", None, None, 16, [], False, space)

    def hold(self, text, space=7):
        """Give the owner a finished conversation with an answer whose reasoning the client does not echo."""
        user = dict(role="user", content=text * 5000)
        answer = api.KnownAnswer(dict(exact_c="seen", exact_r="think" * 50, content="seen", calls=[]))
        s = api.Session()
        s.msgs, s.mode, s.epoch, s.space = [user, answer], self.req([user]).mode, 1, space
        s.raw = api.render([user, answer.rendered], True, "low", None, None).encode()
        s.ids = list(s.raw)
        return s, [user, dict(role="assistant", content="seen"), dict(role="user", content="go")]

    def state(self):
        s = self.a.session
        return ([id(s.ids), id(s.msgs), s.raw, s.mode, s.epoch, s.space],
                [(t, id(v.ids), v.space) for t, v in api.SHELF])

    async def ask(self, msgs, space=7, gone=None, owner=None):
        r = self.req(msgs, space, owner)
        ctl = dict(model=self.model, parsed=r, space=space, prepared=await api.precheck(r, self.model),
                   gone=gone or asyncio.get_running_loop().create_future())

        async def event(kind, data):
            return False
        return await api.run_job(r.owner, r.prompt, r.mode, 16, [], event, ctl)

    ADMIT = [["P", ["physical=524288", "reused=0"]], ["T", ["65"]], ["END", ["stop"]]]

    async def test_refused_and_cancelled_change_nothing(self):
        self.a.session, _ = self.hold("A")
        other, resume = self.hold("B")
        api.keep(other)
        before = self.state()
        fresh = [dict(role="user", content="new")]
        # Fresh prompt, conversation from the shelf, another workspace.
        for msgs, space in ((fresh, 7), (resume, 7), (fresh, 9)):
            for _ in range(30):
                self.assertEqual((await self.ask(msgs, space))[:2], ("error", "busy"))
                self.assertEqual(self.state(), before)
            self.replies = []
            gone = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_later(.01, gone.set_result, None)
            self.assertEqual((await self.ask(msgs, space, gone))[0], "cancelled")
            self.assertEqual(self.state(), before)
            self.replies = [["END", ["error", "busy"]]]

    async def test_refused_before_the_worker(self):
        self.a.session, _ = self.hold("A")
        before = self.state()
        with patch.object(api, "context_limit", lambda *a: 40):
            r = self.req([dict(role="user", content="x" * 100)], 9)
            ctl = dict(model=self.model, parsed=r, space=9, gone=asyncio.get_running_loop().create_future())
            with self.assertRaises(web.HTTPException):
                await api.run_job(self.a, r.prompt, r.mode, 16, [], None, ctl)
        self.assertEqual(self.state(), before)
        self.assertFalse(self.frames)

    async def test_admission_moves_once(self):
        self.a.session, mine = self.hold("A")
        a = self.a.session.ids
        other, resume = self.hold("B")
        api.keep(other)
        self.replies = self.ADMIT
        await self.ask(resume)
        self.assertEqual([v.ids for _, v in api.SHELF], [a])
        self.assertEqual(self.a.session.ids[:len(other.ids)], other.ids)
        await self.ask(mine)          # and back
        self.assertEqual(len(api.SHELF), 1)
        self.assertEqual(self.a.session.ids[:len(a)], a)
        # An error after admission is not a refusal.
        self.replies = [self.ADMIT[0], ["END", ["error", "busy"]]]
        held = self.a.session.ids
        await self.ask([dict(role="user", content="new")])
        self.assertEqual(self.a.session.ids, [])
        self.assertIs(api.SHELF[-1][1].ids, held)

    async def test_lost_worker_keeps_the_displaced(self):
        self.a.session, _ = self.hold("A")
        held = self.a.session.ids
        self.replies = [["raise", None]]
        with self.assertRaises(ConnectionResetError):
            await self.ask([dict(role="user", content="new")])
        self.assertEqual(self.a.session.ids, [])
        self.assertEqual([v.ids for _, v in api.SHELF], [held])

    async def test_shelf_is_bounded_without_copies(self):
        first, _ = self.hold("A")
        api.keep(first)
        for _ in range(40):
            again, _ = self.hold("B")
            api.keep(again)
        self.assertEqual(len(api.SHELF), 2)
        for i in range(40):
            v, _ = self.hold(chr(200 + i))
            api.keep(v)
        self.assertEqual(len(api.SHELF), api.SHELF_MAX)

    async def waiting(self, msgs):
        """Owner A waits at the worker with a conversation from the shelf."""
        self.replies = []
        task = asyncio.ensure_future(self.ask(msgs))
        while not self.worker.queues:
            await asyncio.sleep(0)
        rid, = self.worker.queues
        self.replies = self.ADMIT
        return task, self.worker.queues[rid]

    async def test_two_owners(self):
        fresh = [dict(role="user", content="new")]
        for full in (False, True):
            for same in (False, True):
                for admitted in (False, True):
                    with self.subTest(full=full, same=same, admitted=admitted):
                        api.SHELF.clear()
                        self.a.session, _ = self.hold("A")
                        mine = self.a.session.ids
                        target, resume = self.hold("B")
                        api.keep(target)
                        for i in range(api.SHELF_MAX - 1 if full else 3):
                            api.keep(self.hold(chr(200 + i))[0])
                        stamps = {id(v): t for t, v in api.SHELF}
                        # Owner B displaces its own conversation, or an equal copy of the one A waits with.
                        self.b.session, _ = self.hold("B" if same else "C")
                        theirs = self.b.session.ids
                        task, queue = await self.waiting(resume)
                        await self.ask(fresh, owner=self.b)
                        after_b = list(api.SHELF)
                        for kind, data in self.ADMIT if admitted else [["END", ["error", "busy"]]]:
                            queue.put_nowait((kind, data))
                        self.assertEqual((await task)[0], "stop" if admitted else "error")
                        ids = [v.ids for _, v in api.SHELF]
                        self.assertLessEqual(len(ids), api.SHELF_MAX)
                        self.assertEqual(len({bytes(x) for x in ids}), len(ids))
                        self.assertTrue(any(x is theirs for x in ids))
                        if not admitted:
                            self.assertEqual(api.SHELF, after_b)       # nothing of B is reverted
                            self.assertIs(self.a.session.ids, mine)
                        else:
                            self.assertTrue(any(x is mine for x in ids))
                            self.assertEqual(self.a.session.ids[:len(target.ids)], target.ids)
                        for t, v in api.SHELF:
                            self.assertEqual(stamps.get(id(v), t), t)

    async def test_two_owners_take_the_same(self):
        self.a.session, _ = self.hold("A")
        mine = self.a.session.ids
        target, resume = self.hold("B")
        api.keep(target)
        task, queue = await self.waiting(resume)
        await self.ask(resume, owner=self.b)
        self.assertEqual(self.b.session.ids[:len(target.ids)], target.ids)
        self.assertEqual(api.SHELF, [])
        queue.put_nowait(("END", ["error", "busy"]))
        await task
        self.assertIs(self.a.session.ids, mine)
        self.assertEqual(api.SHELF, [])                                # B has it now

    async def test_workspace(self):
        self.a.session, msgs = self.hold("A")
        clean = api.render(msgs, True, "low", None, None).encode()
        own, foreign = self.req(msgs), self.req(msgs, 9)
        self.assertGreater(len(own.prompt), len(clean))
        self.assertEqual(foreign.prompt, clean)                       # counting and checking
        self.assertIsNotNone((await api.precheck(own, self.model)).held)
        p = await api.precheck(foreign, self.model)
        self.assertIsNone(p.held)
        self.assertFalse(p.valid(self.a, foreign.mode, foreign.prompt, 7))
        self.assertTrue(p.valid(self.a, foreign.mode, foreign.prompt, 9))
        # The same raw text is no reason to share either.
        raw = self.a.session.raw + b"more"
        self.assertIsNone(api.PreparedPrompt(self.a, own.mode, raw, 9).held)
        self.assertIsNotNone(api.PreparedPrompt(self.a, own.mode, raw, 7).held)
        self.replies = self.ADMIT
        await self.ask(msgs, 9)
        self.assertEqual(bytes(self.a.session.ids[:-1]), clean)
        self.assertEqual([v.space for _, v in api.SHELF], [7])

    async def test_older_worker_has_no_workspaces(self):
        self.worker.spaces = False
        self.a.session, msgs = self.hold("A", 0)
        self.assertIsNotNone((await api.precheck(self.req(msgs, 9), self.model)).held)
        before = self.state()
        await self.ask([dict(role="user", content="new")], 9)
        self.assertEqual(self.state(), before)


if __name__ == "__main__":
    unittest.main()
