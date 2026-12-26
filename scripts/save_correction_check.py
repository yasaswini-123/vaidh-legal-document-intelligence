"""Run the correction and client-separation test and save the evidence to results/correction_check.json."""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vaidh.config import RESULTS, StepError
from vaidh.compare import payment_fields
from vaidh.matters import visible_documents, current_version, set_current, open_citation, get_version

A, REPLY = "matter-a", "matter-a-response"
before = current_version(A, REPLY)

set_current(A, REPLY, "v1")
old = payment_fields(A, REPLY)["date"]                      # citation taken while v1 is current
set_current(A, REPLY, "v2")                                  # the correction
new = payment_fields(A, REPLY)["date"]
reopened = open_citation(A, old["evidence"])                 # the old citation, opened after the correction

b_reply = payment_fields("matter-b", "matter-b-response")
try:
    get_version("matter-b", REPLY, "v1")
    blocked = "NOT BLOCKED"
except StepError as e:
    blocked = f"blocked at step '{e.step}': {e.message}"

out = {
    "current_reply_version": current_version(A, REPLY),
    "current_payment_date": new["value"], "current_evidence": new["evidence"],
    "old_citation": old["evidence"],
    "old_citation_opens_text": reopened["text"][reopened["start"]:reopened["end"]],
    "newer_versions_flagged": reopened["newer_versions"],
    "client_b_date": b_reply["date"]["value"], "client_b_amount": b_reply["amount"]["value"],
    "client_b_visible_private_documents": [k for k, d in visible_documents("matter-b").items() if d["matter_id"] != "public"],
    "client_b_opening_client_a_reply": blocked,
}
(RESULTS / "correction_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
set_current(A, REPLY, before)                                # leave the app as it was