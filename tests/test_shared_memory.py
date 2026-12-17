from memrl.shared_memory.store import SharedMemoryStore
from memrl.shared_memory.hook import output_for

def test_antigravity_hook_output_contracts():
    assert output_for({"hookEventName":"SessionStart"}) == {}
    assert output_for({"hookEventName":"PostToolUse"}) == {}
    assert output_for({"hookEventName":"Stop"}) == {"decision":"allow"}
def test_isolation_redaction_and_lifecycle(tmp_path):
    store=SharedMemoryStore(tmp_path/"memory.sqlite3");event={"session_id":"s","kind":"PostToolUse","text":"api_key=sk_abcdefghijklmnopqrstuvwxyz"};assert not store.event("/tmp/a",event)["duplicate"];assert store.event("/tmp/a",event)["duplicate"];assert "abcdefghijklmnopqrstuvwxyz" not in store.connection.execute("SELECT payload_json FROM shared_events").fetchone()[0];item=store.record("/tmp/a",{"type":"decision","body":"Use SQLite WAL."});store.transition("/tmp/a",item["id"],"accepted");store.record("/tmp/b",{"type":"decision","body":"Never return this."});assert [row["id"] for row in store.context("/tmp/a","database",256)["items"]]==[item["id"]]

def test_default_budget_and_oversized_memory(tmp_path):
    store=SharedMemoryStore(tmp_path/"memory.sqlite3")
    store.record("/tmp/a",{"type":"decision","body":"x"*2400})
    context=store.context("/tmp/a","decision")
    assert context["budget_tokens"]==480
    assert context["used_tokens"]==0 and context["items"]==[]

def test_exact_duplicate_preserves_original_provenance(tmp_path):
    store=SharedMemoryStore(tmp_path/"memory.sqlite3")
    original=store.record("/tmp/a",{"type":"decision","body":"Keep WAL enabled.","agent":"cursor","source_ref":"first"})
    duplicate=store.record("/tmp/a",{"type":"decision","body":"Keep WAL enabled.","agent":"codex","source_ref":"second"})
    row=store.connection.execute("SELECT agent,source_ref FROM shared_memories WHERE id=?",(original["id"],)).fetchone()
    assert duplicate=={"id":original["id"],"status":"proposed","duplicate":True}
    assert tuple(row)==("cursor","first")
