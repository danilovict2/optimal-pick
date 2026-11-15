"""Saved leagues and the one in-progress draft for each owner.

Tiger Data (Postgres) when TIGERDATA_SERVICE_URL is set, otherwise JSON
files under leagues/{owner}/ so a local `uv run` still keeps drafts.
Picks store player ids. Pool indexes move when projections are refreshed.
"""

import json
import os
import re
from datetime import date
from pathlib import Path

LEAGUES_DIR = Path(__file__).parent / "leagues"
_OWNER_RE = re.compile(r"^[0-9a-f]{16}$")
_schema_ready = False


class StoreError(Exception):
    """Storage failed. The message is safe to show and never includes a DSN."""


def valid_owner(owner_id: str | None) -> bool:
    return bool(owner_id) and bool(_OWNER_RE.fullmatch(owner_id))


def service_url() -> str | None:
    """Connection string, or None when the file store should be used."""
    url = os.environ.get("TIGERDATA_SERVICE_URL", "").strip()
    if not url:
        url = _secrets_url()
    if not url:
        return None
    query = url.partition("?")[2]
    if "sslmode=" not in query:
        url = f"{url}{'&' if query else '?'}sslmode=require"
    return url


def using_db() -> bool:
    return service_url() is not None


def _secrets_url() -> str:
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx(suppress_warning=True) is None:
            return ""
        if "TIGERDATA_SERVICE_URL" not in st.secrets:
            return ""
        return str(st.secrets["TIGERDATA_SERVICE_URL"]).strip()
    except Exception:
        return ""


def _check_owner(owner_id: str) -> None:
    if not valid_owner(owner_id):
        raise StoreError("That league key isn't valid.")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", name.lower().replace(" ", "-")) or "league"


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _obj(value):
    if isinstance(value, str):
        return json.loads(value)
    return value


def _iso(value) -> str:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def resolve_picks(picks: list[dict], id_to_idx: dict[str, int],
                  order: list[tuple[int, int]]) -> list[int]:
    """Map saved picks onto the current pool.

    Raises ValueError when a player is gone or the saved (round, team)
    sequence does not match `order`, so the caller can refuse a restore
    instead of replaying picks onto the wrong slots.
    """
    indexes: list[int] = []
    seen: set[int] = set()
    for n, pick in enumerate(picks):
        if n >= len(order):
            raise ValueError("order")
        pid = str(pick.get("player_id", ""))
        if pid not in id_to_idx:
            raise ValueError("missing")
        rnd, team = order[n]
        if int(pick["round"]) != int(rnd) or int(pick["team"]) != int(team):
            raise ValueError("order")
        idx = int(id_to_idx[pid])
        if idx in seen:
            raise ValueError("duplicate")
        seen.add(idx)
        indexes.append(idx)
    return indexes


def _same(existing: dict, rosters, my_slot: int, teams: int, rounds: int) -> bool:
    return (
        _canon(existing.get("rosters")) == _canon(rosters)
        and int(existing.get("my_slot")) == int(my_slot)
        and int(existing.get("teams")) == int(teams)
        and int(existing.get("rounds")) == int(rounds)
    )


def _dedup(name: str, taken: set[str]) -> str:
    base = name.strip() or "League"
    final = base
    n = 2
    while _slug(final) in taken:
        final = f"{base} ({n})"
        n += 1
        if n > 500:
            raise StoreError("Too many leagues with that name.")
    return final


# ---------- files ----------

def _owner_dir(owner_id: str) -> Path:
    _check_owner(owner_id)
    return LEAGUES_DIR / owner_id


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def _league_files(owner_id: str) -> list[Path]:
    folder = _owner_dir(owner_id)
    if not folder.exists():
        return []
    files = [
        path for path in folder.glob("*.json")
        if not path.name.startswith("_") and not path.name.endswith(".tmp")
    ]
    return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)


def _read_league_file(path: Path) -> dict:
    return json.loads(path.read_text())


def _save_league_file(name, league, draft_season, my_slot, rosters, live,
                      league_key, owner_id) -> str:
    rosters = json.loads(json.dumps(rosters))
    for data in (_read_league_file(path) for path in _league_files(owner_id)):
        if data.get("league", "nfl") != league_key:
            continue
        if _same(data, rosters, my_slot, league["teams"], league["rounds"]):
            return data["name"]
    taken = {
        _slug(data["name"])
        for path in _league_files(owner_id)
        if (data := _read_league_file(path)).get("league", "nfl") == league_key
    }
    final = _dedup(name, taken)
    _write_json(_owner_dir(owner_id) / f"{_slug(final)}.json", {
        "name": final,
        "league": league_key,
        "created": date.today().isoformat(),
        "draft_season": int(draft_season),
        "teams": int(league["teams"]),
        "rounds": int(league["rounds"]),
        "my_slot": int(my_slot),
        "live": bool(live),
        "rosters": rosters,
    })
    return final


def _list_leagues_file(league_key: str | None, owner_id: str) -> list[str]:
    out = []
    for path in _league_files(owner_id):
        data = _read_league_file(path)
        if league_key is None or data.get("league", "nfl") == league_key:
            out.append(data["name"])
    return out


def _load_league_file(name: str, owner_id: str, league_key: str) -> dict:
    path = _owner_dir(owner_id) / f"{_slug(name)}.json"
    if not path.exists():
        raise StoreError("That league isn't saved.")
    data = _read_league_file(path)
    if data.get("league", "nfl") != league_key:
        raise StoreError("That league isn't saved.")
    return data


def _draft_path(owner_id: str) -> Path:
    return _owner_dir(owner_id) / "_draft.json"


def _save_draft_file(owner_id: str, payload: dict) -> None:
    _write_json(_draft_path(owner_id), payload)


def _load_draft_file(owner_id: str) -> dict | None:
    path = _draft_path(owner_id)
    if not path.exists():
        return None
    return json.loads(path.read_text())


# ---------- Tiger Data ----------

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS op_leagues (
        owner_id text NOT NULL,
        sport text NOT NULL,
        slug text NOT NULL,
        name text NOT NULL,
        created date NOT NULL,
        draft_season integer NOT NULL,
        teams integer NOT NULL,
        rounds integer NOT NULL,
        my_slot integer NOT NULL,
        live boolean NOT NULL,
        rosters jsonb NOT NULL,
        updated_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (owner_id, sport, slug)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS op_drafts (
        owner_id text PRIMARY KEY,
        sport text NOT NULL,
        name text NOT NULL,
        teams integer NOT NULL,
        slot integer NOT NULL,
        seed integer NOT NULL,
        live boolean NOT NULL,
        saved boolean NOT NULL,
        picks jsonb NOT NULL,
        updated_at timestamptz NOT NULL DEFAULT now()
    )
    """,
)


def _connect():
    import psycopg

    url = service_url()
    if not url:
        raise StoreError("Couldn't reach Tiger Data.")
    try:
        return psycopg.connect(url, autocommit=True, connect_timeout=8)
    except psycopg.Error:
        raise StoreError("Couldn't reach Tiger Data.") from None


def _ensure_schema(conn) -> None:
    global _schema_ready
    if _schema_ready:
        return
    for statement in _SCHEMA:
        conn.execute(statement)
    _schema_ready = True


def _with_db(fn):
    try:
        with _connect() as conn:
            _ensure_schema(conn)
            return fn(conn)
    except StoreError:
        raise
    except Exception:
        # Programming errors and server errors can echo the DSN.
        raise StoreError("Couldn't reach Tiger Data.") from None


def _row_league(row) -> dict:
    return {
        "name": row[0],
        "league": row[1],
        "created": _iso(row[2]),
        "draft_season": int(row[3]),
        "teams": int(row[4]),
        "rounds": int(row[5]),
        "my_slot": int(row[6]),
        "live": bool(row[7]),
        "rosters": _obj(row[8]),
    }


def _save_league_db(name, league, draft_season, my_slot, rosters, live,
                    league_key, owner_id) -> str:
    from psycopg.types.json import Jsonb

    rosters = json.loads(json.dumps(rosters))

    def run(conn):
        rows = conn.execute(
            """
            SELECT name, sport, created, draft_season, teams, rounds,
                   my_slot, live, rosters
            FROM op_leagues
            WHERE owner_id = %s AND sport = %s
            """,
            (owner_id, league_key),
        ).fetchall()
        taken = set()
        for row in rows:
            data = _row_league((row[0], row[1], row[2], row[3], row[4],
                                row[5], row[6], row[7], row[8]))
            if _same(data, rosters, my_slot, league["teams"], league["rounds"]):
                return data["name"]
            taken.add(_slug(data["name"]))
        final = _dedup(name, taken)
        conn.execute(
            """
            INSERT INTO op_leagues (
                owner_id, sport, slug, name, created, draft_season,
                teams, rounds, my_slot, live, rosters
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                owner_id, league_key, _slug(final), final, date.today(),
                int(draft_season), int(league["teams"]), int(league["rounds"]),
                int(my_slot), bool(live), Jsonb(rosters),
            ),
        )
        return final

    return _with_db(run)


def _list_leagues_db(league_key: str | None, owner_id: str) -> list[str]:
    def run(conn):
        if league_key is None:
            rows = conn.execute(
                """
                SELECT name FROM op_leagues
                WHERE owner_id = %s
                ORDER BY updated_at DESC, name DESC
                """,
                (owner_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT name FROM op_leagues
                WHERE owner_id = %s AND sport = %s
                ORDER BY updated_at DESC, name DESC
                """,
                (owner_id, league_key),
            ).fetchall()
        return [row[0] for row in rows]

    return _with_db(run)


def _load_league_db(name: str, owner_id: str, league_key: str) -> dict:
    def run(conn):
        row = conn.execute(
            """
            SELECT name, sport, created, draft_season, teams, rounds,
                   my_slot, live, rosters
            FROM op_leagues
            WHERE owner_id = %s AND sport = %s AND slug = %s
            """,
            (owner_id, league_key, _slug(name)),
        ).fetchone()
        if row is None:
            raise StoreError("That league isn't saved.")
        return _row_league(row)

    return _with_db(run)


def _draft_payload(payload: dict) -> dict:
    required = ("sport", "name", "teams", "slot", "seed", "live", "saved", "picks")
    if any(key not in payload for key in required):
        raise StoreError("Couldn't save this draft.")
    picks = []
    for pick in payload["picks"]:
        picks.append({
            "round": int(pick["round"]),
            "team": int(pick["team"]),
            "player_id": str(pick["player_id"]),
        })
    return {
        "sport": str(payload["sport"]),
        "name": str(payload["name"]),
        "teams": int(payload["teams"]),
        "slot": int(payload["slot"]),
        "seed": int(payload["seed"]),
        "live": bool(payload["live"]),
        "saved": bool(payload["saved"]),
        "picks": picks,
    }


def _save_draft_db(owner_id: str, payload: dict) -> None:
    from psycopg.types.json import Jsonb

    body = _draft_payload(payload)

    def run(conn):
        conn.execute(
            """
            INSERT INTO op_drafts (
                owner_id, sport, name, teams, slot, seed, live, saved, picks
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (owner_id) DO UPDATE SET
                sport = EXCLUDED.sport,
                name = EXCLUDED.name,
                teams = EXCLUDED.teams,
                slot = EXCLUDED.slot,
                seed = EXCLUDED.seed,
                live = EXCLUDED.live,
                saved = EXCLUDED.saved,
                picks = EXCLUDED.picks,
                updated_at = now()
            """,
            (
                owner_id, body["sport"], body["name"], body["teams"],
                body["slot"], body["seed"], body["live"], body["saved"],
                Jsonb(body["picks"]),
            ),
        )

    _with_db(run)


def _load_draft_db(owner_id: str) -> dict | None:
    def run(conn):
        row = conn.execute(
            """
            SELECT sport, name, teams, slot, seed, live, saved, picks
            FROM op_drafts WHERE owner_id = %s
            """,
            (owner_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "sport": row[0],
            "name": row[1],
            "teams": int(row[2]),
            "slot": int(row[3]),
            "seed": int(row[4]),
            "live": bool(row[5]),
            "saved": bool(row[6]),
            "picks": _obj(row[7]),
        }

    return _with_db(run)


# ---------- public ----------

def save_league(name: str, league: dict, draft_season: int, my_slot: int,
                rosters: list[list[dict]], live: bool,
                league_key: str = "nfl", *, owner_id: str) -> str:
    """Save a finished draft. Returns the stored name (deduped when needed).

    Saving the same rosters again returns the existing name.
    """
    _check_owner(owner_id)
    if using_db():
        return _save_league_db(
            name, league, draft_season, my_slot, rosters, live,
            league_key, owner_id)
    return _save_league_file(
        name, league, draft_season, my_slot, rosters, live,
        league_key, owner_id)


def list_leagues(league_key: str | None, owner_id: str) -> list[str]:
    """Saved league names for this owner, newest first."""
    _check_owner(owner_id)
    if using_db():
        return _list_leagues_db(league_key, owner_id)
    return _list_leagues_file(league_key, owner_id)


def load_league(name: str, owner_id: str, league_key: str) -> dict:
    _check_owner(owner_id)
    if using_db():
        return _load_league_db(name, owner_id, league_key)
    return _load_league_file(name, owner_id, league_key)


def save_draft(owner_id: str, payload: dict) -> None:
    """Replace this owner's in-progress draft. One draft per owner."""
    _check_owner(owner_id)
    body = _draft_payload(payload)
    if using_db():
        _save_draft_db(owner_id, body)
    else:
        _save_draft_file(owner_id, body)


def load_draft(owner_id: str) -> dict | None:
    _check_owner(owner_id)
    if using_db():
        return _load_draft_db(owner_id)
    return _load_draft_file(owner_id)
