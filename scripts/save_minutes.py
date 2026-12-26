"""Save Client A's generated minutes to results/ as JSON (full) and Markdown (readable)."""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vaidh.config import RESULTS
from vaidh.meetings import minutes, meetings_for

MATTER = "matter-a"
m = minutes(MATTER, meetings_for(MATTER)[0]["document_id"], use_cache=False)
(RESULTS / "minutes_matter-a.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")

lines = [f"# Minutes: {m['meeting_id']} ({m['meeting_date']})", "", f"Source: {m['source_file']}. Roles are model predictions; check them against the transcript.", ""]
for title, items in m["sections"].items():
    if not items:
        continue
    lines.append(f"## {title} ({len(items)})")
    for i in items:
        line = f"- [{i['span_id']}, {i['turn_id']}] {i['speaker']}: {i['text']}"
        if i["role"] == "ACTION_ITEM":
            line += f" (owner: {i['owner']}; deadline: {i['deadline']})"
        if i.get("revised_by"):
            line += f" **Not agreed or changed later, see {i['revised_by']['span_id']}.**"
        lines.append(line)
    lines.append("")
(RESULTS / "minutes_matter-a.md").write_text("\n".join(lines), encoding="utf-8")
revised = [(i["span_id"], i["revised_by"]["span_id"]) for i in m["all"] if i.get("revised_by")]
print("statements:", len(m["all"]), "| revised or rejected:", revised)
for i in m["all"]:
    if i["span_id"] in ("S029", "S033"):
        print(i["span_id"], i["role"], "owner:", i.get("owner"), "| deadline:", i.get("deadline"))