"""Parse a tool call in Gemma 4's native text format, the inverse of the chat template's format_argument macro.

    <|tool_call>call:NAME{key:VALUE,...}<tool_call|>
    VALUE: <|"|>string<|"|> | true | false | {key:VALUE,...} | [VALUE,...] | a bare number (or None)

Stage B uses it to read the call Gemma writes after a given thought (raw /v1/completions text, special tokens kept).
Tested by round trip through the chat template on every converted teacher call: tools/teacher/test_gemma_calls.py.
"""
import json
import re

Q = '<|"|>'
NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?")


class CallParseError(ValueError):
    pass


def _value(s, i):
    if s.startswith(Q, i):
        j = s.find(Q, i + len(Q))
        if j < 0:
            raise CallParseError("unterminated string")
        return s[i + len(Q):j], j + len(Q)
    if i >= len(s):
        raise CallParseError("value expected")
    if s[i] == "{":
        return _mapping(s, i)
    if s[i] == "[":
        out, i = [], i + 1
        while True:
            if i >= len(s):
                raise CallParseError("unterminated list")
            if s[i] == "]":
                return out, i + 1
            v, i = _value(s, i)
            out.append(v)
            if i < len(s) and s[i] == ",":
                i += 1
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    tok = s[i:j]
    if tok == "true":
        return True, j
    if tok == "false":
        return False, j
    if tok == "None":
        return None, j
    if NUMBER.fullmatch(tok):
        return json.loads(tok), j
    raise CallParseError(f"bare value {tok[:40]!r}")


def _mapping(s, i):
    out, i = {}, i + 1
    while True:
        if i >= len(s):
            raise CallParseError("unterminated mapping")
        if s[i] == "}":
            return out, i + 1
        k = s.find(":", i)
        if k < 0:
            raise CallParseError("key without value")
        key = s[i:k]
        if key.startswith(Q) and key.endswith(Q):
            key = key[len(Q):-len(Q)]
        v, i = _value(s, k + 1)
        out[key] = v
        if i < len(s) and s[i] == ",":
            i += 1


def parse_call(text):
    """{'name': ..., 'arguments': dict} for the first call in `text`, or None if there is no well-formed call."""
    s = text.strip()
    if s.startswith("<|tool_call>"):
        s = s[len("<|tool_call>"):]
    if not s.startswith("call:"):
        return None
    b = s.find("{")
    if b < 0:
        return None
    name = s[len("call:"):b]
    try:
        args, end = _mapping(s, b)
    except CallParseError:
        return None
    rest = s[end:].strip()
    if rest and not rest.startswith("<tool_call|>"):
        return None
    return {"name": name, "arguments": args}
