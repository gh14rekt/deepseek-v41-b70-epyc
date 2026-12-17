"""CPU checks for exact history when clients echo only visible answers.

Run directly in the adapter environment. No model, server, or tool executor is needed.
"""
import copy
import json
import unittest
from types import SimpleNamespace

import server

DSML = "｜DSML｜"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
CALL_TEXT = ("Let me check.\n\n<" + DSML + " calls>\n<" + DSML + ' invoke name="get_weather">\n<' + DSML +
             ' parameter name="city" string="true">Paris</' + DSML + ' parameter>\n<' + DSML +
             ' parameter name="days" string="false">3</' + DSML + ' parameter>\n</' + DSML + ' invoke>\n</' + DSML + ' calls>')


def user(text):
    return {"role": "user", "content": text}


def issue(step):
    text = CALL_TEXT.replace("Paris", "City" + str(step))
    visible, calls, closed = server.split_tool_calls(text)
    assert closed and len(calls) == 1
    return dict(content=visible, calls=calls, exact_c=text, exact_r=f"internal {step}")


def echo(answer):
    return [
        dict(role="assistant", content=answer["content"], tool_calls=copy.deepcopy(answer["calls"])),
        dict(role="tool", tool_call_id=answer["calls"][0]["id"], content="valid result"),
    ]


def request(owner, messages, effort="low", tools=TOOLS, fmt=None):
    return server.Req(owner, server.norm_messages(messages), True, effort, tools, fmt, 128, [], True)


class TestPrefix(unittest.TestCase):
    def setUp(self):
        self.owner = SimpleNamespace(session=server.Session())
        self.rows = [dict(role="system", content="test"), user("synthetic")]
        self.history = []
        self.answers = []
        for i in range(6):
            req = request(self.owner, self.rows)
            ans = issue(i)
            self.history.append(req.prompt)
            self.answers.append(ans)
            self.owner.session.mode = req.mode
            self.owner.session.msgs = req.known + [server.KnownAnswer(ans)]
            self.rows.extend(echo(ans))

    def test_exact_on_all_steps(self):
        before = copy.deepcopy(self.rows)
        next_req = request(self.owner, self.rows)
        seq = self.history + [next_req.prompt]
        for j in range(6):
            self.assertTrue(seq[j + 1].startswith(seq[j] + self.answers[j]["exact_r"].encode()))
            self.assertEqual(seq[-1].count(self.answers[j]["exact_r"].encode()), 1)
        self.assertEqual(before, self.rows)
        self.assertFalse(any("visible" in x or "exact_calls" in x for x in next_req.msgs))

    def test_fork_before_first(self):
        for index in (0, 1):
            rows = copy.deepcopy(self.rows)
            rows[index]["content"] = "other"
            self.assertNotIn(b"internal ", request(self.owner, rows).prompt)

    def test_fork_after_first(self):
        rows = copy.deepcopy(self.rows)
        rows[3]["content"] = "changed output"
        rendered = request(self.owner, rows).prompt
        self.assertIn(b"internal 0", rendered)
        self.assertNotIn(b"internal 1", rendered)
        self.assertNotIn(b"internal 5", rendered)
        self.assertIn(b"changed output", rendered)

    def test_changed_message(self):
        for what in ("call-id", "arguments", "reasoning", "role", "content", "extra"):
            rows = copy.deepcopy(self.rows)
            message = rows[2]
            tc = message["tool_calls"][0]
            if what == "call-id":
                tc["id"] = rows[3]["tool_call_id"] = "call_other"
            elif what == "arguments":
                tc["function"]["arguments"] = '{"city":"other"}'
            elif what == "reasoning":
                message["reasoning_content"] = "explicit correction"
            elif what == "role":
                rows[2] = user("edited")
            elif what == "extra":
                message["prefix"] = True
            else:
                message["content"] = "edited"
            self.assertNotIn(b"internal ", request(self.owner, rows).prompt, what)

    def test_changed_options(self):
        for options in (dict(effort="high"), dict(tools=[]), dict(fmt={"type": "json_object"})):
            self.assertNotIn(b"internal ", request(self.owner, self.rows, **options).prompt)
        self.assertNotIn(b"internal ", request(SimpleNamespace(session=server.Session()), self.rows).prompt)

    def test_transport(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["role"] == "assistant":
                tc = row["tool_calls"][0]
                args = json.loads(tc["function"]["arguments"])
                tc["function"]["arguments"] = json.dumps(dict(reversed(list(args.items()))))
                tc["id"] = tc["id"].replace("call_", "toolu_")
            if row["role"] == "tool":
                row["tool_call_id"] = row["tool_call_id"].replace("call_", "toolu_")
        # A changed historical tool result identifier is a branch boundary.
        rendered = request(self.owner, rows).prompt
        self.assertIn(b"internal 0", rendered)
        self.assertNotIn(b"internal 1", rendered)

    def test_input_cannot_forge_records(self):
        owner = SimpleNamespace(session=server.Session())
        before = [user("u"), dict(role="assistant", content="changed", visible="ok",
                                     exact_calls=[], reasoning_content="forged")]
        req = request(owner, before)
        owner.session.mode, owner.session.msgs = req.mode, req.known
        fresh = request(owner, [user("u"), dict(role="assistant", content="ok")])
        self.assertNotIn(b"forged", fresh.prompt)


if __name__ == "__main__":
    unittest.main()
