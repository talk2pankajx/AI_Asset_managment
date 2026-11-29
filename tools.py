"""The 5 tools the agent can call.

Each tool: clean the input -> call one db.py function -> return plain text.

Tool results are what the LLM reads, so they are short, readable text (not JSON),
and every failure starts with a fixed prefix the system prompt tells the model about:
    NOT_FOUND:        the thing doesn't exist   -> tell the user, don't retry
    INVALID_INPUT:    the input is malformed    -> ask the user / fix the format
    MULTIPLE_MATCHES: a name fits several people -> list them, ask the user which one
    ERROR:            a business rule said no   -> explain the reason to the user

The docstring of each @tool is sent to the model as the tool description,
so it is written for the model: what the tool does and when to use it.
"""

import inspect
import re
from datetime import date

from langchain_core.tools import tool

import db

# ---------------------------------------------------------------------------
# Input cleanup
# ---------------------------------------------------------------------------

# "AST1002", "ast1002", "AST 1002", "ast-1002", " AST1002 "  -> "AST1002"
_ASSET_CODE_RE = re.compile(r"^AST[\s\-_]*(\d{4})$")


def clean_asset_code(raw: str) -> str | None:
    """Normalise a user-typed asset code to 'AST1234', or None if it isn't one."""
    match = _ASSET_CODE_RE.match(raw.strip().upper())
    return f"AST{match.group(1)}" if match else None


# "EMP005", "emp5", "EMP 05", "emp-005"  -> "EMP005"
_EMPLOYEE_ID_RE = re.compile(r"^EMP[\s\-_]*(\d{1,3})$")


def clean_employee_id(raw: str) -> str | None:
    """Normalise a user-typed employee ID to 'EMP005', or None if it isn't one."""
    match = _EMPLOYEE_ID_RE.match(raw.strip().upper())
    return f"EMP{int(match.group(1)):03d}" if match else None


def resolve_employee(ref: str) -> tuple[dict | None, str | None]:
    """Turn an employee ID or name into exactly one employee.

    Returns (employee, None) on success, or (None, message) where message is a
    NOT_FOUND / INVALID_INPUT / MULTIPLE_MATCHES string ready to hand to the LLM.
    Used by get_employee, add_asset (assignee) and transfer_asset (from / to).
    """
    raw = ref.strip()
    if not raw:
        return None, "INVALID_INPUT: Please give an employee ID (e.g. EMP005) or a name."

    emp_id = clean_employee_id(raw)
    if emp_id:
        emp = db.get_employee(emp_id)
        return (emp, None) if emp else (None, f"NOT_FOUND: No employee found with ID {emp_id}.")

    matches = db.find_employees(raw)
    if not matches:
        return None, f"NOT_FOUND: No employee found with a name matching '{raw}'."
    if len(matches) > 1:
        lines = [f"- {m['employee_id']}: {m['name']}, {m['designation']}, {m['city']}" for m in matches]
        return None, (f"MULTIPLE_MATCHES: {len(matches)} employees match '{raw}'. "
                      "Ask the user which one they mean:\n" + "\n".join(lines))
    return matches[0], None


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_date(raw: str) -> tuple[str | None, str | None]:
    """Check a purchase date: must be YYYY-MM-DD, a real date, and not in the future.

    Returns (iso_date, None) or (None, INVALID_INPUT message).
    """
    raw = raw.strip()
    # The regex first: date.fromisoformat alone would also accept '20240115'.
    if not _ISO_DATE_RE.match(raw):
        return None, f"INVALID_INPUT: '{raw}' is not a date in YYYY-MM-DD format (e.g. 2025-01-15)."
    try:
        d = date.fromisoformat(raw)
    except ValueError:  # e.g. 2025-02-30
        return None, f"INVALID_INPUT: '{raw}' is not a real calendar date."
    if d > date.today():
        return None, f"INVALID_INPUT: Purchase date {raw} is in the future."
    return raw, None


def format_employee(emp: dict) -> str:
    """Turn an employee row into a few lines of text for the LLM."""
    if emp["manager_id"]:
        manager = f"{emp['manager_name']} (employee ID {emp['manager_id']})"
    else:
        manager = "none on record (top of the organisation)"
    return (
        f"{emp['employee_id']}: {emp['name']}\n"
        f"Role: {emp['designation']}, {emp['department']} department\n"
        f"City: {emp['city']}\n"
        f"Email: {emp['email']}\n"
        f"Manager: {manager}"
    )


# Words people use -> the exact values stored in the DB (keys are lower-case).
CATEGORY_ALIASES = {
    "laptop": "Laptop", "laptops": "Laptop", "notebook": "Laptop", "notebooks": "Laptop",
    "macbook": "Laptop",
    "desktop": "Desktop", "desktops": "Desktop", "pc": "Desktop", "workstation": "Desktop",
    "monitor": "Monitor", "monitors": "Monitor", "screen": "Monitor", "display": "Monitor",
    "phone": "Phone", "phones": "Phone", "mobile": "Phone", "smartphone": "Phone", "iphone": "Phone",
    "printer": "Printer", "printers": "Printer",
    "accessory": "Accessory", "accessories": "Accessory", "keyboard": "Accessory", "mouse": "Accessory",
}
CITY_ALIASES = {"bengaluru": "Bangalore", "blr": "Bangalore", "hyd": "Hyderabad",
                "madras": "Chennai", "poona": "Pune"}
STATUS_ALIASES = {
    "available": "Available", "free": "Available", "unassigned": "Available",
    "in stock": "Available", "spare": "Available",
    "assigned": "Assigned", "in use": "Assigned", "allocated": "Assigned",
    "retired": "Retired", "disposed": "Retired",
}
CATEGORIES = sorted(set(CATEGORY_ALIASES.values()))


def normalize_category(raw: str) -> str | None:
    """'notebooks' -> 'Laptop'. None if it isn't a known category."""
    return CATEGORY_ALIASES.get(raw.strip().lower())


def normalize_city(raw: str) -> str:
    """'bengaluru' -> 'Bangalore', 'pune' -> 'Pune'. Unknown cities are just title-cased."""
    key = raw.strip().lower()
    return CITY_ALIASES.get(key, key.title())


def normalize_status(raw: str) -> str | None:
    """'free' -> 'Available'. None if it isn't a known status."""
    return STATUS_ALIASES.get(raw.strip().lower())


def format_asset_line(asset: dict) -> str:
    """One-line version of an asset, for search result lists."""
    holder = f"assigned to {asset['assigned_to_name']}" if asset["assigned_to"] else asset["status"]
    where = ", ".join(p for p in (asset["location_detail"], asset["city"]) if p)
    return f"- {asset['asset_code']}: {asset['asset_name']} ({asset['category']}), {where}, {holder}"


def format_asset(asset: dict) -> str:
    """Turn an asset row into a few lines of text for the LLM."""
    if asset["status"] == "Assigned":
        status = f"Assigned to {asset['assigned_to_name']} (employee ID {asset['assigned_to']})"
    elif asset["status"] == "Available":
        status = "Available (not assigned to anyone)"
    else:
        status = asset["status"]

    location = ", ".join(p for p in (asset["location_detail"], asset["city"]) if p)
    return (
        f"{asset['asset_code']}: {asset['asset_name']} ({asset['category']})\n"
        f"Location: {location}\n"
        f"Status: {status}\n"
        f"Purchased: {asset['purchase_date']}"
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def get_asset(asset_code: str) -> str:
    """Look up one IT asset by its asset code, e.g. AST1002.

    Returns the asset's name, category, location (floor and city), status,
    current holder (name and employee ID) and purchase date.
    Use this for any question about a specific asset: details, where it is,
    who is using it. To find out more about the holder (e.g. their manager),
    call get_employee with the holder's employee ID.
    """
    code = clean_asset_code(asset_code)
    if code is None:
        return (f"INVALID_INPUT: '{asset_code}' is not a valid asset code. "
                "Asset codes look like AST followed by 4 digits, e.g. AST1002.")

    asset = db.get_asset(code)
    if asset is None:
        return f"NOT_FOUND: No asset found with code {code}."
    return format_asset(asset)


@tool
def get_employee(employee: str) -> str:
    """Look up an employee by employee ID (e.g. EMP005) or by name (e.g. Priya).

    Returns their ID, name, role, department, city, email and manager
    (manager's name and employee ID).
    Use this for questions about a person, e.g. who someone's manager is.
    Prefer the employee ID when you have one (get_asset gives the holder's ID).
    If a name matches several people, all matches are listed: ask the user
    which one they mean instead of guessing.
    """
    emp, problem = resolve_employee(employee)
    return problem or format_employee(emp)


SEARCH_LIMIT = 20


def _suggest_alternatives(category: str | None, city: str | None, status: str | None) -> str:
    """When a search finds nothing, look for near misses: same thing in another
    city, or something else in the same city. Returns '' if there's nothing useful."""
    tips = []
    if city and city not in db.list_cities():
        tips.append(f"There are no assets at all in {city}. "
                    f"Cities with assets: {', '.join(db.list_cities())}")
    if category and city:
        elsewhere = db.search_assets(category=category, status=status, limit=100)
        counts: dict[str, int] = {}
        for a in elsewhere:
            counts[a["city"]] = counts.get(a["city"], 0) + 1
        if counts:
            tips.append(f"Same category in other cities: "
                        + ", ".join(f"{c} ({n})" for c, n in sorted(counts.items())))
    if city and (category or status):
        here = db.search_assets(city=city, status=status, limit=100)
        cats = sorted({a["category"] for a in here} - {category})
        if cats:
            tips.append(f"Other categories in {city}: " + ", ".join(cats))
    return ("\nAlternatives you can offer:\n" + "\n".join(f"- {t}" for t in tips)) if tips else ""


@tool
def search_assets(category: str | None = None, city: str | None = None,
                  status: str | None = None) -> str:
    """Search IT assets by category, city and/or status. Leave a filter empty to mean "any".

    category: Laptop, Desktop, Monitor, Phone, Printer or Accessory.
    city: e.g. Bangalore, Hyderabad, Pune, Chennai.
    status: Available (free / unassigned), Assigned (in use) or Retired.
    Use this to recommend or list assets, e.g. "find an available laptop in
    Bangalore" -> category=Laptop, city=Bangalore, status=Available.
    If nothing matches, the result suggests alternatives you can offer the user.
    """
    cat = st = cty = None
    if category:
        cat = normalize_category(category)
        if cat is None:
            return (f"INVALID_INPUT: '{category}' is not a known category. "
                    f"Valid categories: {', '.join(CATEGORIES)}.")
    if status:
        st = normalize_status(status)
        if st is None:
            return f"INVALID_INPUT: '{status}' is not a known status. Use Available, Assigned or Retired."
    if city:
        cty = normalize_city(city)

    results = db.search_assets(category=cat, city=cty, status=st, limit=SEARCH_LIMIT)

    # e.g. "category=Laptop, city=Bangalore, status=Available" - repeats back what was searched
    filters = ", ".join(f"{k}={v}" for k, v in (("category", cat), ("city", cty), ("status", st)) if v)
    filters = filters or "no filters"
    if not results:
        return f"NOT_FOUND: No assets match {filters}." + _suggest_alternatives(cat, cty, st)

    header = f"Found {len(results)} asset(s) matching {filters}:"
    if len(results) == SEARCH_LIMIT:
        header += f" (showing the first {SEARCH_LIMIT}; narrow the search for more)"
    return header + "\n" + "\n".join(format_asset_line(a) for a in results)


# ---------------------------------------------------------------------------
# Write tools. agent.py routes these through a confirmation step first.
#
# Each one is split in two:
#   prepare_*  - clean the input, resolve names, and dry-run the database rules.
#                Changes nothing. Returns (plan, None) or (None, message for the LLM).
#   the @tool  - prepare, then do the write (which re-checks the rules under the lock).
# The confirm node calls precheck() -> prepare_* BEFORE asking the user, so the user
# is never asked to approve something that is going to be refused.
# ---------------------------------------------------------------------------

def prepare_add(asset_name: str, category: str, city: str,
                asset_code: str | None = None, location_detail: str | None = None,
                purchase_date: str | None = None, assigned_to: str | None = None
                ) -> tuple[dict | None, str | None]:
    code = None
    if asset_code:
        code = clean_asset_code(asset_code)
        if code is None:
            return None, (f"INVALID_INPUT: '{asset_code}' is not a valid asset code. "
                          "Use AST followed by 4 digits, or leave it empty to auto-generate.")
    if not (asset_name or "").strip():
        return None, "INVALID_INPUT: asset_name is required (e.g. 'Dell Latitude 5450')."
    cat = normalize_category(category or "")
    if cat is None:
        return None, (f"INVALID_INPUT: '{category}' is not a known category. "
                      f"Valid categories: {', '.join(CATEGORIES)}.")
    if not (city or "").strip():
        return None, "INVALID_INPUT: city is required."

    if purchase_date:
        bought, problem = validate_date(purchase_date)
        if problem:
            return None, problem
    else:
        bought = date.today().isoformat()

    holder = None
    if assigned_to:
        holder, problem = resolve_employee(assigned_to)
        if problem:
            return None, problem

    try:
        final_code = db.check_add(code, holder["employee_id"] if holder else None)
    except db.AssetError as e:
        return None, f"ERROR: {e}"

    db_args = {"asset_name": asset_name.strip(), "category": cat, "city": normalize_city(city),
               "purchase_date": bought, "asset_code": code,
               "location_detail": (location_detail or "").strip() or None,
               "assigned_to": holder["employee_id"] if holder else None}
    where = ", ".join(p for p in (db_args["location_detail"], db_args["city"]) if p)
    who = f", assigned to {holder['name']} ({holder['employee_id']})" if holder else ", available"
    summary = (f"Add {cat} '{db_args['asset_name']}' as {final_code}"
               f"{'' if code else ' (next free code)'} in {where}{who}, purchased {bought}")
    return {"db_args": db_args, "summary": summary}, None


def prepare_transfer(asset_code: str, to_employee: str, from_employee: str | None = None
                     ) -> tuple[dict | None, str | None]:
    code = clean_asset_code(asset_code or "")
    if code is None:
        return None, (f"INVALID_INPUT: '{asset_code}' is not a valid asset code. "
                      "Asset codes look like AST followed by 4 digits, e.g. AST1002.")
    target, problem = resolve_employee(to_employee or "")
    if problem:
        return None, problem
    from_id = None
    if from_employee:
        source, problem = resolve_employee(from_employee)
        if problem:
            return None, problem
        from_id = source["employee_id"]

    try:
        asset, _ = db.check_transfer(code, target["employee_id"], from_id)
    except db.AssetError as e:
        return None, f"ERROR: {e}"

    holder = (f"{asset['assigned_to_name']} ({asset['assigned_to']})"
              if asset["assigned_to"] else "stock")
    summary = (f"Transfer {code} ({asset['asset_name']}) from {holder} "
               f"to {target['name']} ({target['employee_id']})")
    return {"db_args": {"asset_code": code, "to_employee_id": target["employee_id"],
                        "from_employee_id": from_id},
            "summary": summary, "target": target}, None


_PREPARE = {"add_asset": prepare_add, "transfer_asset": prepare_transfer}


def precheck(tool_call: dict) -> tuple[str | None, str | None]:
    """Dry-run a write tool call. Returns (summary for the confirmation, None)
    or (None, the NOT_FOUND / INVALID_INPUT / MULTIPLE_MATCHES / ERROR message)."""
    try:
        plan, problem = _PREPARE[tool_call["name"]](**tool_call["args"])
    except TypeError as e:  # the model sent a wrong or missing argument
        return None, f"INVALID_INPUT: bad arguments for {tool_call['name']}: {e}"
    return (plan["summary"], None) if plan else (None, problem)


@tool
def add_asset(asset_name: str, category: str, city: str,
              asset_code: str | None = None, location_detail: str | None = None,
              purchase_date: str | None = None, assigned_to: str | None = None) -> str:
    """Add a new IT asset to the database. This changes data: the user is asked
    to confirm before it runs.

    asset_name: make and model, e.g. "Dell Latitude 5450" (required).
    category: Laptop, Desktop, Monitor, Phone, Printer or Accessory (required).
    city: office city, e.g. Pune (required).
    asset_code: e.g. AST1025. Leave empty to auto-generate the next free code.
    location_detail: e.g. "2nd Floor". Optional.
    purchase_date: YYYY-MM-DD. Leave empty for today.
    assigned_to: employee ID or name, if it is handed to someone right away.
    Only use values the user gave. If a required value is missing, ask the
    user for it instead of guessing.
    """
    plan, problem = prepare_add(asset_name, category, city, asset_code,
                                location_detail, purchase_date, assigned_to)
    if problem:
        return problem
    try:
        asset = db.add_asset(**plan["db_args"])
    except db.AssetError as e:  # the data changed after the pre-check
        return f"ERROR: {e}"
    return "Added new asset:\n" + format_asset(asset)


@tool
def transfer_asset(asset_code: str, to_employee: str, from_employee: str | None = None) -> str:
    """Transfer an asset to another employee (also used to hand out an
    available asset). This changes data: the user is asked to confirm before it runs.

    asset_code: e.g. AST1002.
    to_employee: the new holder, as employee ID or name.
    from_employee: the current holder as the user stated it (ID or name), if
    they said one. It is checked against the real holder. Leave empty otherwise.
    If a name matches several people, ask the user which one they mean.
    """
    plan, problem = prepare_transfer(asset_code, to_employee, from_employee)
    if problem:
        return problem
    try:
        result = db.transfer_asset(**plan["db_args"])
    except db.AssetError as e:  # the data changed after the pre-check
        return f"ERROR: {e}"

    target = plan["target"]
    source = (f"{result['previous_holder_name']} ({result['previous_holder_id']})"
              if result["previous_holder_id"] else "stock")
    return (f"Transferred {result['asset_code']} from {source} to {target['name']} "
            f"({target['employee_id']}).\n" + format_asset(result))


# The agent gets exactly these five. WRITE_TOOLS go through the confirm step.
ALL_TOOLS = [get_asset, get_employee, search_assets, add_asset, transfer_asset]
WRITE_TOOLS = {"add_asset", "transfer_asset"}

# @tool sends each docstring as written, Python indentation included. Dedent it:
# same text for the model, fewer tokens on every call (Groq's free tier counts them).
for _t in ALL_TOOLS:
    _t.description = inspect.cleandoc(_t.description)
