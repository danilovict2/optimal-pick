# Optimal Pick

**A fantasy draft assistant for NFL, NBA, and the Premier League. It simulates the rest of your draft before every pick, and it was backtested on 1,000 drafts per strategy against real completed seasons.**

`Python` · `scikit-learn` · `PuLP (ILP)` · `NumPy` · `pandas` · `Streamlit` · `Monte Carlo simulation`

Most fantasy tools give you a ranked list of players. Drafting is really a planning problem: the right pick depends on your roster and on what the other managers will take next. Optimal Pick treats it that way. It combines ML projections, exact lineup optimization, and Monte Carlo rollouts of the rest of the draft, and measures the result against what players actually did.

## Results

All models were trained only on earlier seasons. Drafts were made as if before the 2025 (NFL) or 2025–26 (NBA, PL) season, then scored week by week with each roster's best legal lineup from **actual** points, so byes, injuries, and variance all count. The table shows average finish, plus top-3 rate (NFL, NBA) or 1st-place rate (PL).

| League | Monte Carlo planner | VOR bot (own baseline) | Best available (default) |
|---|---|---|---|
| NFL (12 teams) | 6.8 · top-3 22% | **6.5 · 26%** | 9.2 · 1.5% |
| NBA (10 teams) | 6.5 · 19% | **5.4 · 32%** | 6.6 · 16% |
| Premier League (8 teams) | 4.6 · 1st 13% | **4.4 · 13%** | 4.4 · 11% |

- In NFL, the planner finishes **2.4 places better** than the common "take the best projected player" approach, and makes the top 3 about 15 times as often.
- The VOR bot is a second strategy I built as a strong baseline. Comparing the two is itself a finding: simulation-based planning pays off most where positions are scarce and different from each other (NFL). Where rosters are uniform (NBA) or the format fixes the squad shape (FPL's 2/5/5/3 quotas), plain value-over-replacement is already close to optimal.

## Technical highlights

- **No data leakage.** Features for season *y* use only seasons before *y*. The backtest model is trained through 2024 and never sees 2025.
- **Exact optimization with a checked fast path.** Lineups are solved as an assignment-form integer linear program (PuLP/CBC), including flex slots and FPL formation limits. The simulation loop uses a NumPy greedy evaluator instead, and a test harness confirms it matches the ILP optimum on 200 of 200 random rosters per league. That harness found a real bug: FPL's formation limits made the "fill every slot" model infeasible, and the solver had been returning bad lineups silently.
- **Monte Carlo draft planning.** At each pick, about 8 candidates are shortlisted by value-over-replacement and by marginal value to your roster. For each candidate, the rest of the draft is simulated dozens of times against realistic opponents (noisy value-based picks, legal rosters, late-round K/D/ST habits). Every simulated roster is scored by the optimizer, and the pick with the highest expected value is recommended. This takes about a second per pick.
- **One engine for three sports.** The optimizer, simulator, and grader only see players (id, position, projection) and a league config. Adding a sport means writing one data module and adding one config entry. Sport-specific work stays in those modules: NFL kicker points are rebuilt from field-goal distances, D/ST scores come from team stats, and FPL players are keyed by stable IDs across seasons.
- **Scoring that reflects real seasons.** My first backtest scored season totals, which made every strategy look better than it was. I rebuilt it to score week by week with real lineup rules.

## Features

- **Three leagues:** NFL (PPR, full K/D/ST lineup), NBA (points league, G/F/C), and Premier League (official FPL Draft rules with exact squad quotas).
- **Draft recommendations:** a pick recommendation with an expected-value breakdown for each candidate.
- **Live draft mode:** enter the picks from your real draft as they happen and get a recommendation at each of your turns.
- **Pick and draft grades:** each pick is graded against thousands of simulated drafts, and the whole draft gets a letter grade.
- **Season management:** finished drafts are saved as leagues, with weekly start/sit lineups based on recent form, injuries, byes, and availability.
- **Saving:** leagues and in-progress drafts are saved under a key in the page URL, so you can close the tab mid-draft and pick up where you left off.

## How it works

1. **Projections:** per-game stats are rolled up into player-season rows. A `HistGradientBoostingRegressor` per league predicts season fantasy points from the previous two seasons. Validation MAE is about 15–20% of a starter's season total in every league.
2. **Lineup optimizer:** an ILP over each league's slots, flex spots, and formation limits, with the greedy evaluator used inside simulations.
3. **Draft bot:** Monte Carlo rollouts of the remaining draft for each shortlisted candidate.
4. **Backtest:** 1,000 seeded drafts per strategy from random draft slots, scored week by week against actual results.

| | NFL | NBA | Premier League |
|---|---|---|---|
| Format | PPR, 12-team | Points (Yahoo-style), 10-team | Official FPL Draft, 8-team |
| Lineup | QB, 2 RB, 2 WR, TE, FLEX, K, D/ST | 3 G, 3 F, C, 3 UTIL | XI: GKP + 3–5 DEF + 2–5 MID + 1–3 FWD |
| Roster | 15 | 13 | 15 (2 GKP / 5 DEF / 5 MID / 3 FWD) |
| Data | [nflverse](https://github.com/nflverse) via `nflreadpy` | stats.nba.com via `nba_api` | Official FPL API + [vaastav archive](https://github.com/vaastav/Fantasy-Premier-League) |

## Run it locally

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/danilovict2/optimal-pick.git
cd optimal-pick
uv sync
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), choose a league and draft slot in the sidebar, and click **Start new draft**. The first load of each league downloads its data and trains the model, which takes about a minute. After that, everything is cached.

Each stage also runs as a standalone CLI. The league argument is `nfl`, `nba`, or `fpl`:

| Command | What it does |
| --- | --- |
| `uv run python data_nfl.py` | Download and cache a league's data (also `data_nba.py`, `data_fpl.py`) |
| `uv run python projections.py nba` | Train the model, print validation MAE and top projections |
| `uv run python draft_sim.py fpl` | Simulate a full draft and time a Monte Carlo pick |
| `uv run python backtest.py nfl 1000` | Run the backtest (N drafts per strategy, in parallel) |
| `uv run python optimizer.py` | Check that the greedy evaluator matches the ILP in every league |
| `uv run python grades.py` | Grade a simulated draft end to end |

## Project layout

| File | Role |
|---|---|
| `config.py` | League rules: roster slots, flex, formation limits, team counts |
| `data_*.py` | Per-sport data pipelines and fantasy scoring |
| `projections.py` | Feature building and gradient-boosted projections |
| `optimizer.py` | ILP lineup solver and greedy evaluator |
| `draft_sim.py` | Opponent model, VOR bot, Monte Carlo planner |
| `grades.py` | Pick and draft grading |
| `backtest.py` | Season replay against actual weekly results |
| `league_store.py` | Saving leagues and in-progress drafts |
| `app.py` | Streamlit UI |
