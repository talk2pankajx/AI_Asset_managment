-- Asset Management Assistant - database schema (SQLite)
-- Loaded by seed.py. Safe to re-run: tables are dropped and recreated.

PRAGMA foreign_keys = ON;   -- SQLite leaves this OFF by default; db.py also sets it on every connection

DROP TABLE IF EXISTS transfer_history;
DROP TABLE IF EXISTS assets;
DROP TABLE IF EXISTS employees;

-- People who can hold assets. manager_id points back into this same table.
CREATE TABLE employees (
  employee_id  TEXT PRIMARY KEY,                       -- e.g. EMP001
  name         TEXT NOT NULL COLLATE NOCASE,
  email        TEXT NOT NULL UNIQUE,
  department   TEXT NOT NULL,
  designation  TEXT NOT NULL,
  city         TEXT NOT NULL COLLATE NOCASE,
  manager_id   TEXT REFERENCES employees(employee_id)  -- NULL = top of org (CEO)
);

-- IT assets. status and assigned_to must always agree (last CHECK).
CREATE TABLE assets (
  asset_code      TEXT PRIMARY KEY
                  CHECK (asset_code GLOB 'AST[0-9][0-9][0-9][0-9]'),
  asset_name      TEXT NOT NULL,
  category        TEXT NOT NULL COLLATE NOCASE
                  CHECK (category IN ('Laptop','Desktop','Monitor','Phone','Printer','Accessory')),
  city            TEXT NOT NULL COLLATE NOCASE,
  location_detail TEXT,                                  -- e.g. '3rd Floor'
  status          TEXT NOT NULL DEFAULT 'Available'
                  CHECK (status IN ('Available','Assigned','Retired')),
  assigned_to     TEXT REFERENCES employees(employee_id),
  purchase_date   TEXT NOT NULL,                         -- ISO YYYY-MM-DD
  CHECK ((status = 'Assigned') = (assigned_to IS NOT NULL))
);

-- Audit log: one row per transfer or assignment.
CREATE TABLE transfer_history (
  id               INTEGER PRIMARY KEY AUTOINCREMENT,
  asset_code       TEXT NOT NULL REFERENCES assets(asset_code),
  from_employee_id TEXT REFERENCES employees(employee_id),  -- NULL = from stock
  to_employee_id   TEXT NOT NULL REFERENCES employees(employee_id),
  transferred_at   TEXT NOT NULL DEFAULT (datetime('now')),
  note             TEXT
);

-- "Find an available laptop in Bangalore" filters on exactly these three columns.
CREATE INDEX idx_assets_search  ON assets(category, city, status);
-- Name lookups for transfers ("move it to Priya").
CREATE INDEX idx_employees_name ON employees(name);
