"""Dump every discussion topic of the competition (with all comments) to compact markdown."""
import json, sys, time, pathlib
import kmcp

COMP = "gemma-4-developer-agent"
OUT = pathlib.Path(__file__).resolve().parent.parent / "research" / "forum_dump_latest.md"

kmcp.init()
topics = []
page = 1
while True:
    r = kmcp.call("list_competition_topics", {"competitionName": COMP, "sortBy": "Top", "page": page})
    batch = r.get("topics", [])
    if not batch:
        break
    topics += batch
    total = int(r.get("total_count", 0))
    if len(topics) >= total:
        break
    page += 1
print(f"{len(topics)} topics", file=sys.stderr)


def render(c, depth, lines):
    if c.get("is_deleted"):
        return
    a = c.get("author", {})
    tag = c.get("author_type", "")
    tier = a.get("tier", "")
    rank = c.get("competition_ranking")
    head = f"{'  ' * depth}- **{a.get('display_name', '?')}** ({tier}{', ' + tag if tag in ('HOST', 'ADMIN') else ''}{', LB#' + str(rank) if rank else ''}, {c.get('post_date', '')[:10]}, votes {c.get('votes', {}).get('total_votes', 0)}):"
    body = (c.get("raw_markdown") or "").strip().replace("\n", f"\n{'  ' * depth}  ")
    lines.append(head + "\n" + f"{'  ' * depth}  " + body)
    for rep in c.get("replies", []) or []:
        render(rep, depth + 1, lines)


with OUT.open("w", encoding="utf-8") as f:
    for i, t in enumerate(topics):
        try:
            d = kmcp.call("get_forum_topic", {"forumTopicId": t["id"], "includeComments": True, "initialPageSize": 200})["forum_topic"]
        except Exception as e:  # keep going on one bad topic
            f.write(f"\n\n# [{t['id']}] {t['title']}\nERROR {e}\n")
            continue
        fm = d.get("first_message", {})
        a = fm.get("author", {})
        f.write(f"\n\n# [{t['id']}] {t['title']}\nvotes {t.get('votes', 0)} | comments {t.get('comment_count', 0)} | {t.get('post_date', '')[:10]} | by {a.get('display_name')} ({a.get('tier')}, {fm.get('author_type')}, LB#{fm.get('competition_ranking')})\n\n")
        f.write((fm.get("raw_markdown") or "").strip() + "\n")
        lines = []
        for c in d.get("comments", []) or []:
            render(c, 0, lines)
        if lines:
            f.write("\n**Comments:**\n" + "\n".join(lines) + "\n")
        print(f"{i + 1}/{len(topics)} {t['id']}", file=sys.stderr)
        time.sleep(0.2)
print("wrote", OUT)
