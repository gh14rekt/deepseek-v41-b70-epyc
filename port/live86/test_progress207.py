"""Owner-scoped prompt progress. CPU tests, no model files required."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import make_mocked_request

import server as api


class Progress(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.owners = {i: api.Owner(i, "test") for i in range(2)}
        worker = SimpleNamespace(
            queues={},
            epoch=1,
            state="ready",
            progress=True,
            info={"maxctx": 524288, "eos": 10},
        )
        tokens = SimpleNamespace(encode=list, bytes_of=bytes)
        setup = patch.multiple(
            api,
            OWNERS=self.owners,
            KEYS=[(b"first", 0), (b"second", 1)],
            WORKER=worker,
            TOK=tokens,
            CFG={},
            PROGRESS={},
            ACTIVE_CTX={},
        )
        setup.start()
        self.addCleanup(setup.stop)

    def req(self, key="first", nonce="a" * 32, suffix=""):
        return make_mocked_request(
            "GET",
            "/v1/progress" + suffix,
            headers={"Authorization": "Bearer " + key, api.PROGRESS_HEADER: nonce},
        )

    async def get(self, *args, **kw):
        response = await api.progress_status(self.req(*args, **kw))
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        return json.loads(response.text)

    async def test_access_and_lifetime(self):
        started = asyncio.Event()
        end = asyncio.Event()

        async def hold(request, req, emit, state):
            state.update(phase="prefill", total=77, reused=5, done=25)
            started.set()
            await end.wait()

        with patch.object(api, "drive_with_progress", hold):
            req = SimpleNamespace(owner=self.owners[0])
            job = asyncio.create_task(api.drive(self.req(), req, None))
            await asyncio.wait_for(started.wait(), 2)
            self.assertEqual(
                await self.get(), dict(phase="prefill", total=77, reused=5, done=25)
            )
            for kw in [
                dict(key="second"),
                dict(nonce="b" * 32),
                dict(nonce=""),
                dict(suffix="?any=1"),
            ]:
                self.assertEqual(await self.get(**kw), {"phase": "idle"})
            with self.assertRaises(web.HTTPUnauthorized):
                await self.get(key="unknown")
            with self.assertRaises(web.HTTPConflict):
                await api.drive(self.req(), req, None)
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
            self.assertEqual(await self.get(), {"phase": "idle"})
            end.set()
            await api.drive(self.req(), req, None)
            self.assertFalse(api.PROGRESS)

    async def test_bad_progress(self):
        for state in [
            dict(phase="prefill", total=10, reused=3, done=4),
            dict(phase="preparing"),
            dict(phase="generating", done=0, total=9),
        ]:
            for data in [
                [],
                ["2"],
                ["-1"],
                ["11"],
                ["5", "9"],
                ["5.0"],
                ["1" * 10000],
                ["??"],
            ]:
                before = state.copy()
                api.join_progress(state, data)
                self.assertEqual(state, before)
            api.join_progress(state, ["8"])
            self.assertEqual(
                state.get("done"),
                8 if state["phase"] == "prefill" else before.get("done"),
            )

    async def test_opt_in_and_fallback(self):
        for advertised, optin, dynamic, op in [
            (True, True, True, "D+"),
            (True, False, True, "D"),
            (False, True, True, "D"),
            (True, True, False, "G"),
        ]:
            api.WORKER.info["maxctx"] = 524288 if dynamic else 16384
            api.WORKER.progress = advertised
            state = {} if optin else None
            ctl = {
                "gone": asyncio.get_running_loop().create_future(),
                "progress": state,
            }

            async def send(frame):
                kind, rid, *_ = frame.split()
                self.assertEqual(kind, op)
                q = api.WORKER.queues[rid]
                if state is not None:
                    self.assertEqual(state, {"phase": "queued"})
                q.put_nowait(("P", ["reused=3", "prefill=7"]))
                if op == "D+":
                    for tick in ("6", "5", "100", "9", "10"):
                        q.put_nowait(("J", [tick]))
                q.put_nowait(("T", ["20"]))
                q.put_nowait(("END", ["length"]))

            async def event(kind, data):
                if state is not None:
                    self.assertEqual(
                        state["phase"], "prefill" if kind == "P" else "generating"
                    )
                    if op == "D+":
                        self.assertEqual(state["done"], 3 if kind == "P" else 10)
                    else:
                        self.assertNotIn("done", state)
                return False

            api.WORKER.send = send
            result = await api.run_job(
                self.owners[0], b"0123456789", None, 1, [], event, ctl
            )
            self.assertEqual(result[0], "length")
            self.assertFalse(api.ACTIVE_CTX)
            self.assertFalse(api.WORKER.queues)
            ctl["gone"].cancel()


if __name__ == "__main__":
    unittest.main()
