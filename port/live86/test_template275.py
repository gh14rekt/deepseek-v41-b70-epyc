"""What the chat template writes for typical requests, letter by letter. No model or server needed."""
import unittest

import server

B, E, D = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", server.DSML
U, A, S = "<｜User｜>", "<｜Assistant｜>", "<｜System｜>"


def user(content):
    return {"role": "user", "content": content}


def text(*parts):
    return [{"type": "text", "text": p} for p in parts]


def call(*ids):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "read", "arguments": {"path": i + ".txt"}}} for i in ids]}


def result(i, content):
    return {"role": "tool", "tool_call_id": i, "content": content}


def called(*ids):
    body = "\n".join(f'<{D} invoke name="read">\n<{D} parameter name="path" string="true">{i}.txt</{D} parameter>\n</{D} invoke>' for i in ids)
    return f"\n\n<{D} calls>\n{body}\n</{D} calls>{E}"


class Template(unittest.TestCase):
    def same(self, messages, want, thinking=False, effort="high"):
        self.assertEqual(server.render(server.norm_messages(messages), thinking, effort), B + want)

    def test_effort(self):
        for body, n in (("low", 50), ("minimal", 50), ("medium", 75), ("high", 75), ("xhigh", 100), ("max", 100), (30, 30), (None, 75)):
            thinking, effort = server.parse_mode({"reasoning_effort": body})
            self.same([user("Hi")], f"{S}Reasoning Effort: {n} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                                    f"{U}Hi{A}<think>", thinking, effort)
        self.assertEqual(server.parse_mode({"reasoning_effort": "none"})[0], False)
        self.same([user("Hi")], f"{U}Hi{A}</think>")

    def test_list_content(self):
        self.same([user(text("One", "Two"))], f"{U}One\n\nTwo{A}</think>")
        self.same([{"role": "system", "content": text("Be", "brief")}, user("Hi")], f"{S}Be\n\nbrief{U}Hi{A}</think>")
        self.same([user("One"), user("Two")], f"{U}One\n\nTwo{A}</think>")

    def test_tool_results(self):
        ask = f"{U}Hi{A}</think>{called('a')}"
        self.same([user("Hi"), call("a"), result("a", "line")], f"{ask}{U}<tool_result>line</tool_result>{A}</think>")
        self.same([user("Hi"), call("a"), result("a", text("x", "y"))], f"{ask}{U}<tool_result>x\n\ny</tool_result>{A}</think>")
        self.same([user("Hi"), call("a"), result("a", "line"), user("Next")], f"{ask}{U}<tool_result>line</tool_result>\n\nNext{A}</think>")
        self.same([user("Hi"), call("a"), result("a", "")], f"{ask}{U}<tool_result></tool_result>{A}</think>")
        self.same([user("Hi"), call("a"), result("a", None)], f"{ask}{U}<tool_result>None</tool_result>{A}</think>")

    def test_results_follow_the_calls(self):
        self.same([user("Hi"), call("a", "b"), result("b", "2"), result("a", "1")],
                  f"{U}Hi{A}</think>{called('a', 'b')}{U}<tool_result>1</tool_result>\n\n<tool_result>2</tool_result>{A}</think>")


if __name__ == "__main__":
    unittest.main()
