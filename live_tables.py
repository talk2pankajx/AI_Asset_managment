"""Work out what changed between two /tables snapshots. Pure Python: no Streamlit, no HTTP.

ui.py polls GET /tables and calls diff_tables(previous, current). Comparing the data itself,
rather than listening to the chat, means a change shows up whoever made it: this chat,
another browser tab or another API client.
"""

# The column that identifies a row in each table.
KEYS = {"assets": "asset_code", "employees": "employee_id", "transfer_history": "id"}


def diff_tables(old: dict, new: dict) -> list[dict]:
    """Return one entry per added, removed or edited row:
    {"table", "key", "kind": "added" | "removed" | "updated", "fields": {column: (old, new)}}
    """
    changes = []
    for table, key_col in KEYS.items():
        before = {row[key_col]: row for row in old.get(table, [])}
        after = {row[key_col]: row for row in new.get(table, [])}
        for key, row in after.items():
            if key not in before:
                changes.append({"table": table, "key": key, "kind": "added", "fields": {}})
            elif row != before[key]:
                fields = {c: (before[key].get(c), v) for c, v in row.items() if before[key].get(c) != v}
                changes.append({"table": table, "key": key, "kind": "updated", "fields": fields})
        for key in before.keys() - after.keys():
            changes.append({"table": table, "key": key, "kind": "removed", "fields": {}})
    return changes


def describe(change: dict, tables: dict) -> str | None:
    """One readable line for a change, or None if another line already says it.

    A transfer edits the asset row AND adds a history row; only the asset line is shown.
    """
    if change["table"] == "transfer_history":
        return None
    key, kind = change["key"], change["kind"]
    if kind == "removed":
        return f"{key} removed"
    if kind == "added":
        row = next(r for r in tables[change["table"]] if r[KEYS[change["table"]]] == key)
        if change["table"] == "assets":
            return f"{key} added: {row['asset_name']}, {row['city']}"
        return f"{key} added: {row['name']}"
    if "assigned_to" in change["fields"]:
        old_name, new_name = change["fields"].get("assigned_to_name", change["fields"]["assigned_to"])
        return f"{key}: {old_name or 'stock'} → {new_name or 'stock'}"
    parts = [f"{col} {old or '-'} → {new or '-'}" for col, (old, new) in change["fields"].items()]
    return f"{key}: " + ", ".join(parts)
