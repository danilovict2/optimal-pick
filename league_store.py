"""Saved leagues and the one in-progress draft for each owner.

Stored as JSON files under leagues/{owner}/.
Picks store player ids. Pool indexes move when projections are refreshed.
"""

import json
import re
from datetime import date
from pathlib import Path

LEAGUES_DIR = Path(__file__).parent / "leagues"
_OWNER_RE = re.compile(r"^[0-9a-f]{16}$")


class StoreError(Exception):
    """Storage failed. The message is safe to show."""


def valid_owner(owner_id: str | None) -> bool:
    return bool(owner_id) and bool(_OWNER_RE.fullmatch(owner_id))


def _check_owner(owner_id: str) -> None:
    if not valid_owner(owner_id):
        raise StoreError("That league key isn't valid.")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", name.lower().replace(" ", "-")) or "league"


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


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


# ---------- public ----------

def save_league(name: str, league: dict, draft_season: int, my_slot: int,
                rosters: list[list[dict]], live: bool,
                league_key: str = "nfl", *, owner_id: str) -> str:
    """Save a finished draft. Returns the stored name (deduped when needed).

    Saving the same rosters again returns the existing name.
    """
    _check_owner(owner_id)
    return _save_league_file(
        name, league, draft_season, my_slot, rosters, live,
        league_key, owner_id)


def list_leagues(league_key: str | None, owner_id: str) -> list[str]:
    """Saved league names for this owner, newest first."""
    _check_owner(owner_id)
    return _list_leagues_file(league_key, owner_id)


def load_league(name: str, owner_id: str, league_key: str) -> dict:
    _check_owner(owner_id)
    return _load_league_file(name, owner_id, league_key)


def save_draft(owner_id: str, payload: dict) -> None:
    """Replace this owner's in-progress draft. One draft per owner."""
    _check_owner(owner_id)
    body = _draft_payload(payload)
    _save_draft_file(owner_id, body)


def load_draft(owner_id: str) -> dict | None:
    _check_owner(owner_id)
    return _load_draft_file(owner_id)
