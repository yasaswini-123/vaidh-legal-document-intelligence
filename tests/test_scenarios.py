"""python -m pytest -q   (duplicate, corrected copy, isolation, failure and claim scenarios)"""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import pytest
from vaidh.config import DATA, StepError
from vaidh.ingest import reset_demo, import_file, load_registry
from vaidh.matters import visible_documents, open_citation, set_current, get_version
from vaidh.compare import payment_fields
from vaidh import meetings

@pytest.fixture(autouse=True, scope="module")
def demo():
    reset_demo(); yield; reset_demo()

def test_duplicate_keeps_aliases():
    aliases = load_registry()["documents"]["statute_contract_source_hi"]["versions"]["v1"]["aliases"]
    assert len(aliases) == 2

def test_correction_keeps_old_link():
    old = payment_fields("matter-a", "matter-a-response", "v1")["date"]["evidence"]
    set_current("matter-a", "matter-a-response", "v2")
    assert payment_fields("matter-a", "matter-a-response")["date"]["value"] == "2026-03-30"
    o = open_citation("matter-a", old)
    assert "28 March 2026" in o["quote"] and o["newer_versions"] == ["v2"]
    assert payment_fields("matter-a", "matter-a-petition")["date"]["value"] is None

def test_client_b_cannot_see_a():
    text = json.dumps({k: v for k, v in visible_documents("matter-b").items()}, ensure_ascii=False)
    assert "A-CEDAR-741" not in text
    with pytest.raises(StepError):
        get_version("matter-b", "matter-a-petition", "v1")
    with pytest.raises(StepError):
        meetings.minutes("matter-b", "matter-a-meeting")
    assert payment_fields("matter-b", "matter-b-response")["amount"]["value"] == "INR 160,000"

def test_unreadable_file_names_the_step(tmp_path):
    p = tmp_path / "bad.pdf"; p.write_bytes(b"%PDF-1.4 nonsense")
    with pytest.raises(StepError) as e:
        import_file(p, "matter-a")
    assert e.value.step == "open_pdf"
