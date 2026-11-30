"""Change detection for the live view, run against real database snapshots."""

import db
from live_tables import describe, diff_tables


def changes_after(action):
    before = db.all_tables()
    action()
    after = db.all_tables()
    return diff_tables(before, after), after


def test_no_change_is_empty():
    assert changes_after(lambda: None)[0] == []


def test_transfer_marks_the_asset_cells_and_the_new_history_row():
    changes, after = changes_after(lambda: db.transfer_asset("AST1002", "EMP006"))

    asset = next(c for c in changes if c["table"] == "assets")
    assert (asset["key"], asset["kind"]) == ("AST1002", "updated")
    assert asset["fields"] == {"assigned_to": ("EMP005", "EMP006"),
                               "assigned_to_name": ("Ravi Kumar", "Priya Sharma")}
    assert [c["kind"] for c in changes if c["table"] == "transfer_history"] == ["added"]
    assert [d for d in (describe(c, after) for c in changes) if d] == ["AST1002: Ravi Kumar → Priya Sharma"]


def test_transfer_from_stock_also_marks_status():
    changes, after = changes_after(lambda: db.transfer_asset("AST1003", "EMP005"))
    asset = next(c for c in changes if c["table"] == "assets")
    assert asset["fields"]["status"] == ("Available", "Assigned")
    assert describe(asset, after) == "AST1003: stock → Ravi Kumar"


def test_added_asset():
    changes, after = changes_after(lambda: db.add_asset("Dell Latitude", "Laptop", "Pune", "2025-01-10"))
    assert [(c["table"], c["key"], c["kind"]) for c in changes] == [("assets", "AST1025", "added")]
    assert describe(changes[0], after) == "AST1025 added: Dell Latitude, Pune"


def test_reset_shows_removed_rows():
    db.add_asset("Dell Latitude", "Laptop", "Pune", "2025-01-10")
    changes, after = changes_after(db.init_db)                 # e.g. the API was restarted
    assert [(c["key"], c["kind"]) for c in changes] == [("AST1025", "removed")]
    assert describe(changes[0], after) == "AST1025 removed"
