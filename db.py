"""Database access layer.

Every query the app can run lives here as a fixed, parameterised function.
The LLM never writes SQL: tools.py calls these functions with cleaned inputs.

Storage: by default the database lives in memory (ASSETS_DB=":memory:").
On first use it is built from schema.sql (the structure) and data/*.csv (the rows),
so no file is ever created. Changes last until the process stops; the next start
begins again from the CSVs. Set ASSETS_DB to a file path to keep changes instead.
"""

import csv
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).parent
SCHEMA_FILE = ROOT / "schema.sql"
DATA_DIR = ROOT / "data"
TABLES = ["employees", "assets", "transfer_history"]  # parents first (foreign keys)

# An in-memory SQLite database exists only inside the connection that created it:
# a second sqlite3.connect(":memory:") would be a different, empty database.
# So the whole app shares ONE connection, and a lock stops two threads
# (FastAPI requests, parallel tool calls) from using it at the same time.
_conn: sqlite3.Connection | None = None
_lock = threading.RLock()


class AssetError(Exception):
    """A business-rule failure (unknown code, retired asset, wrong holder, ...).

    The message is written for a person to read; tools.py passes it to the LLM as-is.
    """


# ---------------------------------------------------------------------------
# Setup: structure from schema.sql, rows from the CSVs
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict]:
    """Read a CSV into a list of dicts. Empty cells become None (-> SQL NULL)."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{col: (val.strip() or None) for col, val in row.items()} for row in csv.DictReader(f)]


def _load_seed_data(conn: sqlite3.Connection) -> None:
    """Create the tables from schema.sql and insert every CSV, in one transaction."""
    conn.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))
    conn.execute("PRAGMA foreign_keys = ON")
    with conn:  # all CSVs load, or none do
        # Check foreign keys at COMMIT, so row order inside a CSV doesn't matter.
        conn.execute("PRAGMA defer_foreign_keys = ON")
        for table in TABLES:
            rows = _read_csv(DATA_DIR / f"{table}.csv")
            if not rows:
                continue
            cols = list(rows[0])  # table/column names come from our own files, values go in as ?
            sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
            conn.executemany(sql, [tuple(r[c] for c in cols) for r in rows])


def init_db(path: str | Path | None = None) -> sqlite3.Connection:
    """(Re)build the shared connection. Called automatically on first use.

    path=":memory:" (default) -> fresh database from schema.sql + CSVs, no file.
    path=<file>               -> opens that file; builds it from the CSVs only if it doesn't exist yet.
    Tests call init_db() to start each test from clean seed data.
    """
    global _conn
    # `or` (not a getenv default) so an empty ASSETS_DB= in .env also means memory.
    path = str(path or os.getenv("ASSETS_DB") or ":memory:")
    with _lock:
        if _conn is not None:
            _conn.close()
        is_new = path == ":memory:" or not Path(path).exists()
        # check_same_thread=False: the connection is shared across threads; _lock keeps that safe.
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row            # row["asset_name"] instead of row[1]
        conn.execute("PRAGMA foreign_keys = ON")  # SQLite defaults to OFF
        if is_new:
            _load_seed_data(conn)
        _conn = conn
        return conn


def get_connection() -> sqlite3.Connection:
    """The shared connection, built on first use."""
    with _lock:
        return _conn if _conn is not None else init_db()


@contextmanager
def _reading():
    """Hold the lock while a read query runs."""
    with _lock:
        yield get_connection()


@contextmanager
def _transaction():
    """Hold the lock for a whole write: commit if the block finishes, roll back if it raises."""
    with _lock:
        conn = get_connection()
        conn.execute("BEGIN")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def table_counts() -> dict[str, int]:
    """Row count per table, e.g. for a startup message."""
    with _reading() as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}


# Shared by get_asset and search_assets so both return the same fields.
# LEFT JOIN (not JOIN) so unassigned assets are still returned, with a NULL holder name.
ASSET_SELECT = """
    SELECT a.asset_code, a.asset_name, a.category, a.city, a.location_detail,
           a.status, a.assigned_to, e.name AS assigned_to_name, a.purchase_date
    FROM assets a
    LEFT JOIN employees e ON e.employee_id = a.assigned_to
"""

# Same idea for employees: self-join to get the manager's name.
EMPLOYEE_SELECT = """
    SELECT e.employee_id, e.name, e.email, e.department, e.designation, e.city,
           e.manager_id, m.name AS manager_name
    FROM employees e
    LEFT JOIN employees m ON m.employee_id = e.manager_id
"""


# The _fetch helpers take an open connection, so the write functions can reuse
# them inside their own transaction (seeing their own uncommitted changes).
def _fetch_asset(conn: sqlite3.Connection, asset_code: str) -> dict | None:
    row = conn.execute(ASSET_SELECT + " WHERE a.asset_code = ?", (asset_code,)).fetchone()
    return dict(row) if row else None


def _fetch_employee(conn: sqlite3.Connection, employee_id: str) -> dict | None:
    row = conn.execute(EMPLOYEE_SELECT + " WHERE e.employee_id = ?", (employee_id,)).fetchone()
    return dict(row) if row else None


def get_asset(asset_code: str) -> dict | None:
    """Return one asset plus its holder's name, or None if the code doesn't exist.

    Expects a clean code like 'AST1002' (tools.py does the cleanup).
    """
    with _reading() as conn:
        return _fetch_asset(conn, asset_code)


def get_employee(employee_id: str) -> dict | None:
    """Return one employee plus their manager's name, or None if the ID doesn't exist."""
    with _reading() as conn:
        return _fetch_employee(conn, employee_id)


def find_employees(name: str) -> list[dict]:
    """Return every employee whose name contains `name` (case-insensitive).

    Returns a list because names aren't unique: 'Rahul' matches two people.
    """
    # Escape LIKE wildcards so a literal '%' or '_' in the input can't match everything.
    pattern = "%" + name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    sql = EMPLOYEE_SELECT + " WHERE e.name LIKE ? ESCAPE '\\' ORDER BY e.name"
    with _reading() as conn:
        return [dict(r) for r in conn.execute(sql, (pattern,))]


def search_assets(
    category: str | None = None,
    city: str | None = None,
    status: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Return assets matching every filter given. None means 'any'.

    Matching is exact but case-insensitive: 'available' matches 'Available'.
    Synonyms like 'notebook' -> 'Laptop' are mapped in tools.py, not here.
    """
    # Column names are fixed here in code; only the values come from outside, as ? params.
    filters = {"a.category": category, "a.city": city, "a.status": status}
    # COLLATE NOCASE on the comparison itself, because not every column has it
    # in the schema (status doesn't), and we want all three filters to behave the same.
    where = [f"{col} = ? COLLATE NOCASE" for col, val in filters.items() if val is not None]
    params = [val for val in filters.values() if val is not None]

    sql = ASSET_SELECT
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY a.asset_code LIMIT ?"
    params.append(limit)

    with _reading() as conn:
        return [dict(r) for r in conn.execute(sql, params)]


# ---------------------------------------------------------------------------
# Writes. Each one runs inside _transaction(): it fully happens or not at all,
# and the lock is held from the checks to the commit, so nobody can change the
# row between "check it's Ravi's" and "give it to Priya".
# ---------------------------------------------------------------------------

def next_asset_code(conn: sqlite3.Connection) -> str:
    """Return the code after the highest existing one: AST1024 -> AST1025."""
    highest = conn.execute("SELECT MAX(asset_code) FROM assets").fetchone()[0]
    number = int(highest[3:]) + 1 if highest else 1001
    return f"AST{number}"


# --- Rules, shared by the pre-check (before asking the user) and the write itself ---
# The write re-runs them inside its transaction, because the data may have changed
# while the user was reading the confirmation (e.g. someone else moved the asset).

def _check_add(conn: sqlite3.Connection, asset_code: str | None, assigned_to: str | None) -> str:
    """Raise AssetError if the add would break a rule; return the code it would get."""
    code = asset_code or next_asset_code(conn)
    if _fetch_asset(conn, code):
        raise AssetError(f"Asset code {code} already exists.")
    if assigned_to and not _fetch_employee(conn, assigned_to):
        raise AssetError(f"No employee found with ID {assigned_to}.")
    return code


def _check_transfer(conn: sqlite3.Connection, asset_code: str, to_employee_id: str,
                    from_employee_id: str | None) -> tuple[dict, dict]:
    """Raise AssetError if the transfer would break a rule; return (asset, target employee)."""
    asset = _fetch_asset(conn, asset_code)
    if not asset:
        raise AssetError(f"No asset found with code {asset_code}.")
    target = _fetch_employee(conn, to_employee_id)
    if not target:
        raise AssetError(f"No employee found with ID {to_employee_id}.")
    if asset["status"] == "Retired":
        raise AssetError(f"{asset_code} is Retired and cannot be transferred.")

    holder_id, holder_name = asset["assigned_to"], asset["assigned_to_name"]
    if from_employee_id and from_employee_id != holder_id:
        actual = f"{holder_name} ({holder_id})" if holder_id else "nobody (it is in stock)"
        raise AssetError(f"{asset_code} is held by {actual}, not {from_employee_id}.")
    if holder_id == to_employee_id:
        raise AssetError(f"{asset_code} is already assigned to {target['name']} ({to_employee_id}). Nothing to do.")
    return asset, target


def check_add(asset_code: str | None, assigned_to: str | None) -> str:
    """Read-only dry run of add_asset's rules. Returns the code the asset would get."""
    with _reading() as conn:
        return _check_add(conn, asset_code, assigned_to)


def check_transfer(asset_code: str, to_employee_id: str, from_employee_id: str | None = None) -> tuple[dict, dict]:
    """Read-only dry run of transfer_asset's rules. Returns (asset, target employee)."""
    with _reading() as conn:
        return _check_transfer(conn, asset_code, to_employee_id, from_employee_id)


def add_asset(
    asset_name: str,
    category: str,
    city: str,
    purchase_date: str,
    asset_code: str | None = None,
    location_detail: str | None = None,
    assigned_to: str | None = None,
) -> dict:
    """Insert a new asset and return it. Raises AssetError if a rule is broken.

    No asset_code -> the next free code is generated.
    assigned_to given -> status is 'Assigned' and a history row is logged.
    Inputs are expected to be cleaned already (tools.py): 'Laptop' not 'laptop',
    dates as YYYY-MM-DD.
    """
    with _transaction() as conn:
        code = _check_add(conn, asset_code, assigned_to)   # same rules as check_add(), now under the lock

        status = "Assigned" if assigned_to else "Available"
        try:
            conn.execute(
                """INSERT INTO assets (asset_code, asset_name, category, city,
                                       location_detail, status, assigned_to, purchase_date)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (code, asset_name, category, city, location_detail, status, assigned_to, purchase_date),
            )
        except sqlite3.IntegrityError as e:  # a schema CHECK caught a bad value
            raise AssetError(f"Invalid asset data: {e}") from e

        if assigned_to:
            conn.execute(
                "INSERT INTO transfer_history (asset_code, from_employee_id, to_employee_id, note) "
                "VALUES (?, NULL, ?, 'Assigned when the asset was added')",
                (code, assigned_to),
            )
        return _fetch_asset(conn, code)


def transfer_asset(
    asset_code: str,
    to_employee_id: str,
    from_employee_id: str | None = None,
    note: str | None = None,
) -> dict:
    """Move an asset to another employee and log it. Returns the updated asset
    plus 'previous_holder_id' / 'previous_holder_name'. Raises AssetError if a rule is broken.

    from_employee_id is optional: if given, it must be the current holder
    (catches "move AST1002 from Priya" when Ravi actually has it).
    """
    with _transaction() as conn:
        asset, target = _check_transfer(conn, asset_code, to_employee_id, from_employee_id)
        holder_id, holder_name = asset["assigned_to"], asset["assigned_to_name"]

        conn.execute(
            "UPDATE assets SET assigned_to = ?, status = 'Assigned' WHERE asset_code = ?",
            (to_employee_id, asset_code),
        )
        conn.execute(
            "INSERT INTO transfer_history (asset_code, from_employee_id, to_employee_id, note) "
            "VALUES (?, ?, ?, ?)",
            (asset_code, holder_id, to_employee_id, note),
        )
        updated = _fetch_asset(conn, asset_code)
        return {**updated, "previous_holder_id": holder_id, "previous_holder_name": holder_name}


def list_cities() -> list[str]:
    """Every city that has at least one asset, e.g. ['Bangalore', 'Chennai', ...]."""
    with _reading() as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT city FROM assets ORDER BY city")]


def all_tables() -> dict[str, list[dict]]:
    """Every row of every table, for the UI's live view.

    Read under one lock, so the three tables always agree with each other: you never
    see an asset that has moved without its transfer_history row (or the reverse).
    """
    with _reading() as conn:
        rows = lambda sql: [dict(r) for r in conn.execute(sql)]
        return {
            "assets": rows(ASSET_SELECT + " ORDER BY a.asset_code"),
            "employees": rows(EMPLOYEE_SELECT + " ORDER BY e.employee_id"),
            "transfer_history": rows("""
                SELECT h.id, h.asset_code, a.asset_name,
                       h.from_employee_id, f.name AS from_name,
                       h.to_employee_id, t.name AS to_name,
                       h.transferred_at, h.note
                FROM transfer_history h
                JOIN assets a ON a.asset_code = h.asset_code
                LEFT JOIN employees f ON f.employee_id = h.from_employee_id
                JOIN employees t ON t.employee_id = h.to_employee_id
                ORDER BY h.id DESC"""),
        }
