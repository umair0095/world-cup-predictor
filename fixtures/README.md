# Fixtures

## `wc2026_matches.json`

World Cup 2026 group-stage schedule used by the API and CLI. Each match entry:

| Field | Description |
|-------|-------------|
| `match_id` | Unique ID (e.g. `wc2026-001`) |
| `group` | Group letter A–L |
| `date` | ISO date string |
| `home`, `away` | Team names (must match names in historical data) |
| `neutral` | Whether home advantage is suppressed in features |
| `stage` | e.g. `group` |

Update this file when FIFA publishes the official draw. Team names should match those in `team_names.json` / the processed match history.

## `team_names.json`

Maps alternate names in the source dataset to canonical names (e.g. `USA` → `United States`).
