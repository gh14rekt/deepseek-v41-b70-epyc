import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from aiohttp import web
import server


class Sampling(unittest.TestCase):
    def setUp(self):
        opts = patch.object(server, "CFG", {"sampling231": True})
        opts.start()
        self.addCleanup(opts.stop)
        worker = patch.object(server, "WORKER", SimpleNamespace(minp=True))
        worker.start()
        self.addCleanup(worker.stop)

    def test_explicit_and_implicit(self):
        for body in ({}, {"seed": 17}, {"top_p":.86}, {"temperature": None, "top_p":1}, {"temperature": 0, "top_p": .9},
                     {"temperature": None, "top_p": None}, {"min_p": .1}, {"temperature": 0, "min_p": 1}):
            self.assertIsNone(server.parse_sampling(body))
        for body, result in (({"temperature": 1},(1.,1.,0.)), ({"temperature": .25, "top_p":.86},(.25,.86,0.)),
                             ({"temperature": 2, "top_p":.7, "seed": 8},(2.,.7,0.)), ({"temperature": 1, "min_p": None},(1.,1.,0.)),
                             ({"temperature": 1, "min_p": 0},(1.,1.,0.)), ({"temperature": 1, "min_p": .05},(1.,1.,.05)),
                             ({"temperature": 1, "top_p": .9, "min_p": 1},(1.,.9,1.))):
            self.assertEqual(server.parse_sampling(body),result)

    def test_reject(self):
        for k,bad in (("temperature",[2.001,-1]), ("top_p",[0,1.001,-.1]), ("min_p",[1.001,-.1])):
            for value in bad+[1e-100,10**500,False,True,{},[],".8",float("inf"),float("nan")]:
                with self.subTest(k=k, value=value), self.assertRaises(web.HTTPBadRequest) as ctx:
                    server.parse_sampling({k:value})
                self.assertEqual(json.loads(ctx.exception.text)["error"]["code"], "invalid_"+k)

    def test_legacy_config(self):
        with patch.object(server, "CFG", {}):
            self.assertIsNone(server.parse_sampling({"temperature":1, "top_p":.93}))

    def test_frames(self):
        for suffix, report, required in [("",False,0),("+",True,0),("!",False,87),("!",True,87)]:
            extra=" 87" if required else ""
            for sampling,op,options in ((None,"D",""), ((.5,1.,0.),"S"," 0.5 1"), ((.5,1.,.25),"N"," 0.5 1 0.25")):
                self.assertEqual(server.worker_frame("3",65536,True,report,required,sampling),
                                 f"{op}{suffix} 3{options}{extra} 65536")
        self.assertEqual(server.worker_frame("9",65536,False,False,0,None),"G 9")
        with self.assertRaises(web.HTTPBadRequest):
            server.worker_frame("9",65536,False,False,0,(1.,1.,0.))

    def test_worker_without_min_p(self):
        for worker in (None, SimpleNamespace(minp=False)):
            with patch.object(server, "WORKER", worker):
                with self.assertRaises(web.HTTPBadRequest) as ctx:
                    server.worker_frame("3",65536,True,False,0,(1.,1.,.1))
                self.assertEqual(json.loads(ctx.exception.text)["error"]["code"], "sampling_unavailable")
                self.assertEqual(server.worker_frame("3",65536,True,False,0,(1.,1.,0.)), "S 3 1 1 65536")


if __name__ == "__main__":
    unittest.main()
