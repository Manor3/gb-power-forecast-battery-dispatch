"""The contest lock: register, validate, freeze, test once. The database refuses rewrites."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

import contest
import store

NAME = "demand_q"
GRID = [0.1, 0.5, 0.9]
MEMBERS = ["qgbm_v1", "qr_v1"]
VAL_DAYS = ["2025-03-01", "2025-03-02"]
TEST_DAYS = ["2026-03-01", "2026-03-02"]


@pytest.fixture
def con():
    c = contest.connect(":memory:")
    yield c
    c.close()


def cfg(model, **changes):
    return {"version": model, "features": ["tod", "naive"], "code": {"backtest.py": "abc"}, **changes}


CONFIGS = {m: cfg(m) for m in MEMBERS}


def qframe(model, days, levels=GRID, sps=(1, 2), base=25_000.0, step=100.0):
    """Quantile forecasts per day and SP, rising across the levels, issued 09:30 UTC the day before."""
    rows = []
    for d in pd.to_datetime(list(days)):
        for sp in sps:
            row = {"model": model,
                   "issue_time": (d - pd.Timedelta(days=1)).tz_localize("UTC") + pd.Timedelta(hours=9, minutes=30),
                   "settlement_date": d, "settlement_period": sp}
            row.update({level: base + sp + step * k for k, level in enumerate(levels)})
            rows.append(row)
    return pd.DataFrame(rows)


def qframes(models=MEMBERS, days=TEST_DAYS):
    return pd.concat([qframe(m, days) for m in models], ignore_index=True)


def register(con, name=NAME, target="indo_mw", levels=GRID, year=2025, start="2026-01-01", end="2026-12-31"):
    contest.register(con, name, target, levels, year, start, end)


def validate(con, name=NAME, models=MEMBERS):
    for m in models:
        contest.save_validation(con, name, m, cfg(m), qframe(m, VAL_DAYS))


def frozen(con, **period):
    register(con, **period)
    validate(con)
    contest.freeze(con, NAME, MEMBERS)


def scored(con, days=TEST_DAYS, **period):
    frozen(con, **period)
    contest.save_test(con, NAME, CONFIGS, qframes(days=days))


def point_forecasts(model, day):
    """A Session 2 point forecast, as store.save_run takes it."""
    return pd.DataFrame({"model": model, "issue_time": pd.Timestamp(day, tz="UTC") - pd.Timedelta(hours=14),
                         "settlement_date": pd.Timestamp(day), "settlement_period": [1, 2],
                         "forecast_mw": [100.0, 110.0], "source_time": pd.NaT})


# --- the existing store ---

def test_connect_adds_the_contest_tables_to_an_existing_store_and_changes_nothing_else(tmp_path):
    path = tmp_path / "session2.db"
    old = store.connect(path)
    store.save_run(old, "gbm_v1", 2024, {"v": 1}, point_forecasts("gbm_v1", "2024-03-01"))
    store.save_run(old, "gbm_v1", 2025, {"v": 1}, point_forecasts("gbm_v1", "2025-03-01"))
    store.save_run(old, "gbm_v9", 2024, {"v": 9}, point_forecasts("gbm_v9", "2024-03-02"))
    before = {t: old.execute(f"SELECT * FROM {t} ORDER BY 1, 2, 3").fetchall() for t in ("runs", "forecasts")}
    old.close()

    con = contest.connect(path)
    contest.connect(path).close()  # connecting again only re-checks the schema
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
    assert {"contests", "contest_runs", "contest_members", "quantile_forecasts", "quantile_long"} <= names
    assert {t: con.execute(f"SELECT * FROM {t} ORDER BY 1, 2, 3").fetchall() for t in before} == before
    with pytest.raises(ValueError, match="already scored by gbm_v1"):  # the Session 2 lock still holds
        store.check_protocol(con, "gbm_v9", 2025, {"v": 9}, 2024, 2025)
    con.close()


# --- registering ---

def test_register_then_record_shows_an_open_contest(con):
    register(con)
    r = contest.record(con, NAME)
    assert (r["target"], r["levels"], r["validation_year"]) == ("indo_mw", GRID, 2025)
    assert (r["test_start"], r["test_end"]) == ("2026-01-01", "2026-12-31")
    assert r["frozen_utc"] is None and r["scored_utc"] is None
    assert r["members"] == {} and r["runs"].empty


def test_a_contest_name_is_used_once(con):
    register(con)
    with pytest.raises(ValueError, match="already exists"):
        register(con, levels=[0.5])


def test_float_noise_in_the_grid_is_canonicalised(con):
    register(con, "a", levels=np.linspace(0.01, 0.99, 99))
    register(con, "b", levels=np.arange(1, 100) / 100)
    register(con, "c", levels=[0.025, 0.5, 0.975])
    a, b = contest.record(con, "a")["levels"], contest.record(con, "b")["levels"]
    assert a == b and a[6] == 0.07 and len(a) == 99
    assert contest.record(con, "c")["levels"] == [0.025, 0.5, 0.975]


@pytest.mark.parametrize("levels, message", [
    ([], "at least one level"),
    ([0.0, 0.5], "outside"),
    ([0.5, 1.0], "outside"),
    ([0.5, 0.5], "strictly increasing"),
    ([0.6, 0.4], "strictly increasing"),
    ([0.12345], "4-decimal"),
    ([float("nan")], "4-decimal"),
])
def test_bad_grids_are_refused(con, levels, message):
    with pytest.raises(ValueError, match=message):
        register(con, levels=levels)


def test_the_test_period_must_follow_the_validation_year(con):
    with pytest.raises(ValueError, match="after the validation year"):
        register(con, start="2025-12-31")
    with pytest.raises(ValueError, match="ends"):
        register(con, start="2026-06-01", end="2026-05-31")
    register(con, start="2026-01-01", end="2026-01-01")  # one day is a period


def test_years_the_session2_lock_ran_on_are_closed(con):
    store.save_run(con, "gbm_v1", 2025, {"v": 1}, point_forecasts("gbm_v1", "2025-03-01"))
    with pytest.raises(ValueError, match="Session 2 lock"):
        register(con, year=2024, start="2025-06-01", end="2025-12-31")
    register(con)  # 2025 can still be the validation year


def test_a_scored_test_period_is_closed_to_overlapping_contests_on_the_same_target(con):
    scored(con)
    with pytest.raises(ValueError, match="looked at once"):
        register(con, "demand_q2", start="2026-06-01", end="2027-03-31")
    register(con, "price_q", target="mid_gbp_mwh")  # another target may use 2026


def test_overlap_counts_a_single_shared_day(con):
    scored(con, end="2026-11-30")
    with pytest.raises(ValueError, match="looked at once"):
        register(con, "late", start="2026-11-30", end="2026-12-31")
    register(con, "december", start="2026-12-01", end="2026-12-31")


# --- validation runs ---

def test_an_unknown_contest_is_refused(con):
    with pytest.raises(ValueError, match="register it first"):
        contest.save_validation(con, "nope", "m", cfg("m"), qframe("m", VAL_DAYS))


def test_the_round_trip_is_exact(con):
    register(con)
    f = qframe("qr_v1", VAL_DAYS)
    f[0.5] += 1 / 3
    f[0.9] += np.pi + 1e-7
    contest.save_validation(con, NAME, "qr_v1", cfg("qr_v1"), f)
    back = contest.read_quantiles(con, NAME)
    assert list(back.columns) == ["model", "issue_time", "settlement_date", "settlement_period", "actual", *GRID]
    np.testing.assert_array_equal(back[GRID].to_numpy(), f[GRID].to_numpy())  # equal, not close
    assert (back["issue_time"] == f["issue_time"]).all()
    assert (back["settlement_date"] == f["settlement_date"]).all()


def test_level_columns_may_be_strings_after_a_csv(con):
    register(con)
    f = qframe("m", VAL_DAYS).rename(columns={0.1: "0.1", 0.5: "0.5", 0.9: "0.9"})
    contest.save_validation(con, NAME, "m", cfg("m"), f)
    assert list(contest.read_quantiles(con, NAME).columns[-3:]) == GRID


def test_each_model_validates_once_per_contest(con):
    register(con)
    contest.save_validation(con, NAME, "qr_v1", cfg("qr_v1"), qframe("qr_v1", VAL_DAYS))
    with pytest.raises(ValueError, match="its own name"):
        contest.save_validation(con, NAME, "qr_v1", cfg("qr_v1"), qframe("qr_v1", ["2025-04-01"]))


def test_validation_rows_must_lie_in_the_validation_year(con):
    register(con)
    contest.save_validation(con, NAME, "edges", cfg("edges"), qframe("edges", ["2025-01-01", "2025-12-31"]))
    with pytest.raises(ValueError, match="outside 2025-01-01 to 2025-12-31"):
        contest.save_validation(con, NAME, "late", cfg("late"), qframe("late", ["2025-12-31", "2026-01-01"]))


def test_rows_must_carry_exactly_the_contest_grid(con):
    register(con)
    f = qframe("m", VAL_DAYS)
    with pytest.raises(ValueError, match=r"missing \[0.9\]"):
        contest.save_validation(con, NAME, "m", cfg("m"), f.drop(columns=0.9))
    extra = f.copy()
    extra[0.95] = extra[0.9] + 1
    with pytest.raises(ValueError, match=r"extra \[0.95\]"):
        contest.save_validation(con, NAME, "m", cfg("m"), extra)
    with pytest.raises(ValueError, match="unexpected columns"):
        contest.save_validation(con, NAME, "m", cfg("m"), f.assign(source_time=pd.NaT))
    twice = f.copy()
    twice["0.1"] = twice[0.1]
    with pytest.raises(ValueError, match="same level"):
        contest.save_validation(con, NAME, "m", cfg("m"), twice)


def test_crossed_quantiles_are_refused_with_a_count(con):
    register(con)
    f = qframe("m", VAL_DAYS)
    f.loc[[0, 3], 0.5] = f.loc[[0, 3], 0.9] + 1
    with pytest.raises(ValueError, match="2 rows have quantiles that fall"):
        contest.save_validation(con, NAME, "m", cfg("m"), f)


def test_a_point_forecast_stored_as_equal_quantiles_is_accepted(con):
    register(con)
    contest.save_validation(con, NAME, "neso_point", cfg("neso_point"), qframe("neso_point", VAL_DAYS, step=0.0))
    back = contest.read_quantiles(con, NAME)
    assert (back[0.1] == back[0.9]).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_refused(con, bad):
    register(con)
    f = qframe("m", VAL_DAYS)
    f.loc[1, 0.5] = bad
    with pytest.raises(ValueError, match="finite"):
        contest.save_validation(con, NAME, "m", cfg("m"), f)


def test_duplicate_settlement_periods_are_refused(con):
    register(con)
    f = qframe("m", VAL_DAYS)
    with pytest.raises(ValueError, match="1 duplicate"):
        contest.save_validation(con, NAME, "m", cfg("m"), pd.concat([f, f.iloc[[0]]], ignore_index=True))


def test_rows_from_another_model_are_refused(con):
    register(con)
    f = qframe("m", VAL_DAYS)
    f.loc[0, "model"] = "other"
    with pytest.raises(ValueError, match="doesn't cover"):
        contest.save_validation(con, NAME, "m", cfg("m"), f)


@pytest.mark.parametrize("sp", [0, 51, 1.5])
def test_bad_settlement_periods_are_refused(con, sp):
    register(con)
    f = qframe("m", VAL_DAYS)
    f["settlement_period"] = f["settlement_period"].astype(float)
    f.loc[0, "settlement_period"] = sp
    with pytest.raises(ValueError, match="settlement period"):
        contest.save_validation(con, NAME, "m", cfg("m"), f)


@pytest.mark.parametrize("day, issued, ok", [
    ("2025-01-15", "2025-01-14 09:30", True),   # winter: 09:30 the day before
    ("2025-01-15", "2025-01-15 00:30", False),  # winter: during delivery
    ("2025-07-15", "2025-07-14 08:30", True),   # summer: 09:30 BST the day before
    ("2025-07-15", "2025-07-14 23:30", False),  # summer: already 00:30 BST on the day
    ("2025-07-15", "2025-07-14 23:00", False),  # the floor itself is refused
])
def test_no_forecast_is_issued_once_delivery_could_have_started(con, day, issued, ok):
    register(con)
    f = qframe("m", [day])
    f["issue_time"] = pd.Timestamp(issued, tz="UTC")
    if ok:
        contest.save_validation(con, NAME, "m", cfg("m"), f)
    else:
        with pytest.raises(ValueError, match="issued at or after"):
            contest.save_validation(con, NAME, "m", cfg("m"), f)


def test_naive_issue_times_are_refused(con):
    register(con)
    f = qframe("m", VAL_DAYS)
    f["issue_time"] = f["issue_time"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        contest.save_validation(con, NAME, "m", cfg("m"), f)


def test_a_refused_save_leaves_nothing_behind(con):
    register(con)
    f = qframe("m", VAL_DAYS)
    f.loc[2, 0.1] = f.loc[2, 0.9] + 1
    with pytest.raises(ValueError):
        contest.save_validation(con, NAME, "m", cfg("m"), f)
    assert contest.record(con, NAME)["runs"].empty
    assert con.execute("SELECT COUNT(*) FROM quantile_forecasts").fetchone()[0] == 0
    contest.save_validation(con, NAME, "m", cfg("m"), qframe("m", VAL_DAYS))  # the name is still free


def test_no_validation_after_the_freeze(con):
    frozen(con)
    with pytest.raises(ValueError, match="validation attempts end at the freeze"):
        contest.save_validation(con, NAME, "late_idea", cfg("late_idea"), qframe("late_idea", VAL_DAYS))


# --- the freeze ---

def test_freeze_copies_each_members_validation_config(con):
    frozen(con)
    r = contest.record(con, NAME)
    assert r["frozen_utc"] is not None
    assert {m: json.loads(c) for m, c in r["members"].items()} == CONFIGS


@pytest.mark.parametrize("members, message", [
    (["qr_v1", "never_ran"], "never ran on validation"),
    ([], "at least one member"),
    (["qr_v1", "qr_v1"], "listed twice"),
])
def test_only_validated_models_can_be_frozen_in(con, members, message):
    register(con)
    validate(con)
    with pytest.raises(ValueError, match=message):
        contest.freeze(con, NAME, members)
    assert contest.record(con, NAME)["frozen_utc"] is None


def test_a_contest_freezes_once(con):
    register(con)
    validate(con)
    contest.freeze(con, NAME, ["qr_v1"])
    with pytest.raises(ValueError, match="already froze"):
        contest.freeze(con, NAME, MEMBERS)
    assert list(contest.record(con, NAME)["members"]) == ["qr_v1"]


def test_freezing_into_a_period_scored_meanwhile_is_refused(con):
    register(con, "rival")
    validate(con, "rival", ["m"])
    scored(con)
    with pytest.raises(ValueError, match="looked at once"):
        contest.freeze(con, "rival", ["m"])


# --- the test ---

def test_the_test_needs_a_freeze(con):
    register(con)
    validate(con)
    with pytest.raises(ValueError, match="isn't frozen"):
        contest.check_test(con, NAME, CONFIGS)


def test_the_test_scores_every_member_at_once(con):
    frozen(con)
    with pytest.raises(ValueError, match=r"no config for \['qr_v1'\]"):
        contest.check_test(con, NAME, {"qgbm_v1": cfg("qgbm_v1")})
    with pytest.raises(ValueError, match="aren't members"):
        contest.check_test(con, NAME, {**CONFIGS, "sneaky": cfg("sneaky")})


def test_the_test_refuses_any_config_change_and_names_it(con):
    frozen(con)
    changed = {**CONFIGS, "qgbm_v1": cfg("qgbm_v1", code={"backtest.py": "def"})}
    with pytest.raises(ValueError, match=r"qgbm_v1 differs from its frozen validation run in code: backtest.py"):
        contest.check_test(con, NAME, changed)


def test_test_rows_must_lie_in_the_period_and_cover_every_member(con):
    frozen(con)
    with pytest.raises(ValueError, match="outside 2026-01-01 to 2026-12-31"):
        contest.save_test(con, NAME, CONFIGS, qframes(days=["2026-03-01", "2027-01-01"]))
    with pytest.raises(ValueError, match=r"no rows for \['qr_v1'\]"):
        contest.save_test(con, NAME, CONFIGS, qframes(models=["qgbm_v1"]))
    with pytest.raises(ValueError, match="doesn't cover"):
        contest.save_test(con, NAME, CONFIGS, qframes(models=[*MEMBERS, "sneaky"]))
    contest.save_test(con, NAME, CONFIGS, qframes())  # none of those left a trace


def test_the_test_period_is_looked_at_once(con):
    scored(con)
    with pytest.raises(ValueError, match="looked at once"):
        contest.save_test(con, NAME, CONFIGS, qframes(days=["2026-04-01"]))
    r = contest.record(con, NAME)
    assert r["scored_utc"] is not None
    assert sorted(r["runs"].query("stage == 'test'")["model"]) == MEMBERS


def test_after_the_freeze_a_session2_run_on_the_test_year_does_not_block_the_test(con):
    frozen(con)
    # Once members are frozen, looking can't change them, so a later Session 2 run on 2026
    # (a live job, say) doesn't close the period. Before the freeze it would have.
    store.save_run(con, "live_v1", 2026, {"v": 1}, point_forecasts("live_v1", "2026-03-01"))
    contest.save_test(con, NAME, CONFIGS, qframes())
    assert contest.record(con, NAME)["scored_utc"] is not None


def test_a_failed_test_write_is_all_or_nothing(con):
    frozen(con)
    # Plant a row the test will collide with, so the database fails midway through the write.
    con.execute("INSERT INTO quantile_forecasts VALUES (?, 'qr_v1', '2026-02-28T09:30:00Z', '2026-03-02', 2, "
                "'[1, 2, 3]')", (NAME,))
    con.commit()
    with pytest.raises(sqlite3.IntegrityError):
        contest.save_test(con, NAME, CONFIGS, qframes())
    r = contest.record(con, NAME)
    assert r["scored_utc"] is None
    assert r["runs"].query("stage == 'test'").empty
    assert con.execute("SELECT COUNT(*) FROM quantile_forecasts WHERE settlement_date >= '2026-01-01'").fetchone()[0] == 1


# --- the database itself ---

def test_the_database_refuses_rewrites(con):
    scored(con)
    before = {t: con.execute(f"SELECT * FROM {t}").fetchall()
              for t in ("contests", "contest_runs", "contest_members", "quantile_forecasts")}
    for sql in ["UPDATE quantile_forecasts SET quantiles_mw = '[0, 0, 0]'",
                "DELETE FROM quantile_forecasts",
                "UPDATE contest_runs SET config = '{}'",
                "DELETE FROM contest_runs",
                "UPDATE contest_members SET config = '{}'",
                "DELETE FROM contest_members",
                "UPDATE contests SET levels = '[0.5]'",
                "UPDATE contests SET test_end = '2026-06-30'",
                "UPDATE contests SET frozen_utc = '2000-01-01T00:00:00+00:00'",
                "UPDATE contests SET scored_utc = NULL",
                f"DELETE FROM contests WHERE contest = '{NAME}'"]:
        with pytest.raises(sqlite3.IntegrityError):
            con.execute(sql)
    assert {t: con.execute(f"SELECT * FROM {t}").fetchall() for t in before} == before


def test_an_unused_registration_can_be_deleted_but_not_scored_early(con):
    register(con, "typo")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE contests SET scored_utc = '2026-12-01T00:00:00+00:00' WHERE contest = 'typo'")
    con.execute("DELETE FROM contests WHERE contest = 'typo'")
    assert con.execute("SELECT COUNT(*) FROM contests").fetchone()[0] == 0


# --- reading ---

def test_read_quantiles_filters_and_joins_the_outturn(con):
    register(con)
    validate(con, models=["a", "b"])
    store.upsert_outturn(con, pd.DataFrame({
        "settlement_date": [pd.Timestamp("2025-03-01")], "settlement_period": [1],
        "demand_mw": [25_050.0], "publish_time": [pd.Timestamp("2025-03-01 00:45", tz="UTC")]}))
    full = contest.read_quantiles(con, NAME)
    assert len(full) == 8 and full["actual"].notna().sum() == 2  # SP 1 on 1 March, for a and for b
    some = contest.read_quantiles(con, NAME, models=["b"], start="2025-03-02", end="2025-03-02")
    assert set(some["model"]) == {"b"} and set(some["settlement_date"]) == {pd.Timestamp("2025-03-02")}
    with pytest.raises(ValueError, match="empty"):
        contest.read_quantiles(con, NAME, models=[])


def test_the_long_view_unnests_one_row_per_level_for_sql(con):
    register(con)
    validate(con, models=["m"])
    assert con.execute("SELECT COUNT(*) FROM quantile_long").fetchone()[0] == 4 * len(GRID)
    rows = con.execute("SELECT level, forecast_mw FROM quantile_long WHERE settlement_date = '2025-03-01' "
                       "AND settlement_period = 2 ORDER BY level").fetchall()
    assert rows == [(0.1, 25_002.0), (0.5, 25_102.0), (0.9, 25_202.0)]
    # coverage per level in SQL: the share of outturns at or below each quantile
    store.upsert_outturn(con, pd.DataFrame({
        "settlement_date": pd.to_datetime(["2025-03-01"] * 2 + ["2025-03-02"] * 2), "settlement_period": [1, 2] * 2,
        "demand_mw": [25_050.0, 25_150.0, 25_250.0, 24_000.0], "publish_time": pd.Timestamp("2025-03-03", tz="UTC")}))
    cover = con.execute("SELECT q.level, AVG(o.demand_mw <= q.forecast_mw) FROM quantile_long AS q "
                        "JOIN outturn AS o USING (settlement_date, settlement_period) "
                        "GROUP BY q.level ORDER BY q.level").fetchall()
    assert cover == [(0.1, 0.25), (0.5, 0.5), (0.9, 0.75)]
