"""CPU checks for the tool-call parser: values that contain the block's own tags. No model or server needed."""
import json
import random
import unittest
from types import SimpleNamespace

import server

D = server.DSML
CLOSERS = [server.CALLS_CLOSE, server.INVOKE_CLOSE, server.PARAM_CLOSE]
OPENERS = [server.CALLS_TAG, "<" + D + ' invoke name="x">', "<" + D + ' parameter name="p" string="true">']


def write(calls):
    """What chat_template.jinja writes for a list of (name, arguments)."""
    def par(k, v):
        s = isinstance(v, str)
        return f'<{D} parameter name="{k}" string="{"true" if s else "false"}">{v if s else json.dumps(v)}</{D} parameter>'
    body = "\n".join(f'<{D} invoke name="{n}">\n' + "\n".join(par(k, v) for k, v in a.items()) + f"\n</{D} invoke>" for n, a in calls)
    return f"\n\n<{D} calls>\n{body}\n</{D} calls>"


def read(text):
    content, calls, closed = server.split_tool_calls(text)
    return content, [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls], closed


class Calls(unittest.TestCase):
    def same(self, calls):
        self.assertEqual(read("Text." + write(calls)), ("Text.", calls, True))

    def test_reported(self):
        for q in ["hello"] + ["a" + t + "b" for t in CLOSERS + OPENERS]:
            self.same([("lookup", {"q": q})])

    def test_ordinary(self):
        self.same([("a", {"x": "1", "n": 3}), ("b", {"y": ["p", {"q": None}]})])
        self.same([("none", {})])
        self.same([("a", {"empty": "", "lines": "\n one\n\ntwo \n"})])

    def test_own_source(self):
        self.same([("write", {"path": "x.txt", "text": "before " + write([("inner", {"q": "v"})]) + " after"})])

    def test_random(self):
        r = random.Random(273)
        parts = CLOSERS + OPENERS + ["\n", " ", "x", "</", "｜", '"']
        for _ in range(4000):
            calls = [("t%d" % i, {"k%d" % j: "".join(r.choice(parts) for _ in range(r.randrange(6))) + "." for j in range(r.randrange(3))})
                     for i in range(1 + r.randrange(3))]
            content, got, closed = read(write(calls))
            # Several readings can fit a value made of nothing but tags. Each must write back the same text.
            self.assertTrue(closed)
            self.assertEqual(write(got), write(calls))

    def test_cut(self):
        full = write([("lookup", {"q": "a" + server.CALLS_CLOSE + "b", "n": 2})])
        for n in range(len("\n\n" + server.CALLS_TAG), len(full)):
            content, calls, closed = read(full[:n])
            self.assertEqual((content, calls, closed), ("", [], False), n)

    def test_cut_after_inner_block(self):
        inner = write([("inner", {"q": "v"})])
        full = write([("write", {"text": "before " + inner + " after"})])
        n = full.index(" after") + 3
        self.assertEqual(server.split_tool_calls(full[:n], True)[1:], ([], False))

    def test_text_after_the_block(self):
        self.assertEqual(read(write([("a", {"x": "1"})]) + " Done."), ("", [("a", {"x": "1"})], True))

    def test_long(self):
        r = "x" * 200 + server.PARAM_CLOSE + server.INVOKE_CLOSE
        self.same([("w%d" % i, {"a": r * 300, "b": 1}) for i in range(3)])

    def test_answer_from_tokens(self):
        """The same answer in one piece and byte by byte: same call, and no part of the block shown as text."""
        server.TOK = SimpleNamespace(encode=list, bytes_of=bytes, pieces=[bytes([b]) for b in range(256)])
        for q in ["hello"] + ["a" + t + "b" for t in CLOSERS + OPENERS]:
            gen = list(("Text." + write([("lookup", {"q": q})])).encode())
            for step in (1, 7, len(gen)):
                answer, shown = server.Answer(False, True, [], -1), ""
                for i in range(0, len(gen), step):
                    answer.take(gen[i:i + step])
                    shown += answer.new_content()
                done = answer.finish(gen, "stop", False)
                self.assertEqual("Text.", shown)
                self.assertEqual("tool_calls", done["kind"])
                self.assertEqual([{"q": q}], [json.loads(c["function"]["arguments"]) for c in done["calls"]])

    def test_cut_loose_block(self):
        """Stray text inside an inner block sends a complete answer to the loose reader. A cut one must not get there."""
        inner = write([("inner", {"q": "v"})]).replace(server.INVOKE_CLOSE, "note" + server.INVOKE_CLOSE)
        full = write([("write", {"text": "before " + inner + " after partial remainder"})])
        start = len("\n\n" + server.CALLS_TAG)
        for n in range(start, len(full)):
            self.assertEqual(server.split_tool_calls(full[:n], True)[1:], ([], False), n)
        server.TOK = SimpleNamespace(encode=list, bytes_of=bytes, pieces=[bytes([b]) for b in range(256)])
        gen = list(full[:full.index(" after partial") + 14].encode())
        for step in (1, len(gen)):
            answer = server.Answer(False, True, [], -1)
            for i in range(0, len(gen), step):
                answer.take(gen[i:i + step])
            done = answer.finish(gen, "length", False)
            self.assertEqual(("length", []), (done["kind"], done["calls"]))

    def test_loose(self):
        text = write([("a", {"x": "1"})]).replace("</" + D + " invoke>", "note</" + D + " invoke>")
        self.assertEqual(read(text), ("", [("a", {"x": "1"})], True))


if __name__ == "__main__":
    unittest.main()
