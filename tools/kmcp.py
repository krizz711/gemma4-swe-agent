"""Minimal client for the Kaggle MCP endpoint (same service the kaggle MCP tools use), for bulk dumps."""
import json, os, pathlib, sys, urllib.request

URL = "https://www.kaggle.com/mcp"
TOKEN = pathlib.Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()
_session = None
_id = 0


def _post(payload):
    global _session
    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if _session:
        headers["Mcp-Session-Id"] = _session
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        sid = r.headers.get("Mcp-Session-Id")
        if sid:
            _session = sid
        body = r.read().decode("utf-8")
    if not body.strip():
        return None
    if body.lstrip().startswith("{"):
        return json.loads(body)
    # SSE: take the last data: line carrying a JSON-RPC message
    msg = None
    for line in body.splitlines():
        if line.startswith("data:"):
            try:
                msg = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                pass
    return msg


def init():
    global _id
    _id += 1
    _post({"jsonrpc": "2.0", "id": _id, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {},
        "clientInfo": {"name": "dump", "version": "0"}}})
    _post({"jsonrpc": "2.0", "method": "notifications/initialized"})


def call(tool, request):
    global _id
    _id += 1
    m = _post({"jsonrpc": "2.0", "id": _id, "method": "tools/call",
               "params": {"name": tool, "arguments": {"request": request}}})
    if m is None or "error" in m:
        raise RuntimeError(str(m)[:500])
    res = m["result"]
    texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
    t = "\n".join(texts)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return t


if __name__ == "__main__":
    init()
    print(json.dumps(call(sys.argv[1], json.loads(sys.argv[2])), indent=1)[:4000])
