"""The rehearsal, offline: the synthetic contest of test_test_stage.py, validated on December 2023 and rehearsed
before or after the freeze.

One validated world is built for the file and copied for each test. The rehearsal runs the test's checks and cqr's
replay of the validation days, reads the store read-only and the cache only, and writes nothing but its record.
"""
import hashlib
import importlib.metadata
import json
import os
import shutil
import sqlite3
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

import contest
import cqr
import elexon
import loaders
import run_contest as rc
import run_session2 as rs
import store
import test_test_stage as tts
import weather
from weather import fetch_sites as bound_fetch_sites   # bound before any patch, as a from-import binds it

VALIDATION_END = tts.VALIDATION_DAYS[-1]
NINE = tts.NINE
STORED_CQR_ROWS = len(tts.VALIDATION_DAYS) * 48
GUARDED = [(elexon, "fetch_indo"), (elexon, "fetch_ndf_vintages"), (weather, "fetch_sites"),
           (requests.Session, "request"), (loaders, "load_indo"), (loaders, "load_weather"),
           (loaders, "load_ndf"), (loaders, "read_cached"), (cqr, "forecast")]


@pytest.fixture(scope="module")
def validated_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("validated")
    tts.build(root, freeze=False)
    return root / "data"


@pytest.fixture
def validated(validated_world, tmp_path, monkeypatch):
    """A fresh copy of the validated, unfrozen contest, with the world's settings."""
    shutil.copytree(validated_world, tmp_path / "data")
    tts.world(monkeypatch, tmp_path)
    return monkeypatch


def attributes():
    return {(obj, attr): getattr(obj, attr) for obj, attr in GUARDED}


def dump(db):
    """Everything in the store, and its bytes."""
    con = sqlite3.connect(db)
    try:
        rows = list(con.iterdump())
    finally:
        con.close()
    return rows, hashlib.sha256(Path(db).read_bytes()).hexdigest()


def record(number, data=None):
    return json.loads(rc.rehearsal_stem(number, data).with_suffix(".json").read_text(encoding="utf-8"))


def spy_on_reads(mp):
    """Every cached file opened, by loaders or as bytes, and every load's dates, seen from outside the rehearsal."""
    seen = SimpleNamespace(files=[], loads=[])
    real = SimpleNamespace(read_cached=loaders.read_cached, read_bytes=Path.read_bytes, indo=loaders.load_indo,
                           weather=loaders.load_weather, ndf=loaders.load_ndf)

    def read_cached(path, kind):
        seen.files.append(Path(path).as_posix())
        return real.read_cached(path, kind)

    def read_bytes(self):
        seen.files.append(self.as_posix())
        return real.read_bytes(self)

    def load(name, fn, kinded):
        def spy(*args, **kwargs):
            kind, (start, end) = (args[0], args[1:3]) if kinded else (None, args[:2])
            seen.loads.append({"load": name, "kind": kind, "start": str(pd.Timestamp(start).date()),
                               "end": str(pd.Timestamp(end).date())})
            return fn(*args, **kwargs)
        return spy

    mp.setattr(loaders, "read_cached", read_cached)
    mp.setattr(Path, "read_bytes", read_bytes)
    mp.setattr(loaders, "load_indo", load("indo", real.indo, False))
    mp.setattr(loaders, "load_weather", load("weather", real.weather, True))
    mp.setattr(loaders, "load_ndf", load("ndf", real.ndf, False))
    return seen


def in_test_period(path):
    name = Path(path).name
    return name.endswith(".csv") and name[-11:-4] >= f"{tts.TEST_START:%Y-%m}" and name[-11:-4][:2] == "20"


# --- one rehearsal that passes ---

@pytest.fixture(scope="module")
def rehearsed(validated_world, tmp_path_factory):
    root = tmp_path_factory.mktemp("rehearsed")
    shutil.copytree(validated_world, root / "data")
    db = root / "data" / "session2.db"
    out = SimpleNamespace(before=dump(db), connections=[])
    with pytest.MonkeyPatch.context() as mp:
        tts.world(mp, root)
        out.seen = spy_on_reads(mp)
        real_connect = rc.connect_read_only

        def connect(path):
            out.connections.append(real_connect(path))
            return out.connections[-1]

        mp.setattr(rc, "connect_read_only", connect)
        out.attributes_before = attributes()
        out.returned = rc.main("rehearsal")          # the argument, not the STAGE line
        out.attributes_after = attributes()
        out.files = sorted(p.name for p in (root / "data").iterdir() if p.is_file())
        out.record = record(1)
        out.shown = rc.rehearsal_stem(1).with_suffix(".txt").read_text(encoding="utf-8")
        out.next_test_log = rc._next_test_log()
        out.data = root / "data"
    out.after = dump(db)
    return out


def test_the_rehearsal_replays_every_stored_row_and_passes(rehearsed):
    r = rehearsed.record
    assert r["outcome"] == "pass" and r["replayed_rows"] == STORED_CQR_ROWS
    assert r["chosen"] == NINE                                     # clarification 9's pick, one per family
    assert f"the replay gives back all {STORED_CQR_ROWS:,} stored rows exactly" in rehearsed.shown
    assert "not frozen" in rehearsed.shown and "PASS" in rehearsed.shown
    assert rc.STAGE == "validation"                                # the argument left the STAGE line alone
    assert rehearsed.returned["outcome"] == "pass" and rehearsed.returned["chosen"] == NINE


def test_the_rehearsal_stores_nothing(rehearsed):
    assert rehearsed.after == rehearsed.before                      # every table, and the store's bytes
    assert rehearsed.record["data_changes"] == []
    own = {f"log_contest_rehearsal_1{s}" for s in (".csv", ".txt", ".json")}
    new = set(rehearsed.files) - set(Path(p).name for p in rehearsed.record["data_before"])
    assert new == own
    assert set(rehearsed.record["data_after"]) - set(rehearsed.record["data_before"]) == own - {"log_contest_rehearsal_1.json"}


def test_the_rehearsal_reads_nothing_after_the_validation_days(rehearsed):
    loads = rehearsed.seen.loads
    assert loads and max(pd.Timestamp(x["end"]) for x in loads) <= pd.Timestamp(VALIDATION_END)
    assert [(x["load"], x["kind"], x["start"], x["end"]) for x in rehearsed.record["loads"]] == [
        (x["load"], x["kind"], x["start"], x["end"]) for x in loads]       # the record lists every load
    late = [f for f in rehearsed.seen.files if in_test_period(f)]
    assert all("/weather/" in f for f in late)                     # at most the weather the last days interpolate into
    cache = rehearsed.record["cache"]
    test_period = [k for k in cache if in_test_period(k)]
    assert test_period and all(cache[k].startswith("not read: ") for k in test_period)


def test_the_record_holds_what_the_rehearsal_ran_on(rehearsed):
    r = rehearsed.record
    assert r["code"] == rc.code_blobs() and r["code"]["cqr.py"] == store.blob_id(store.REPO / "cqr.py")
    assert "run_contest.py" in r["code"] and "test_rehearsal.py" in r["code"]
    assert r["packages"]["lightgbm"] == importlib.metadata.version("lightgbm")
    assert set(r["packages"]) >= {"pandas", "numpy", "scikit-learn", "common-support"}
    data = rehearsed.data
    cached = sorted(p.relative_to(data).as_posix() for d in rc.CACHE_DIRS for p in (data / d).rglob("*") if p.is_file())
    assert sorted(r["cache"]) == cached
    some = next(k for k in cached if not in_test_period(k))
    assert r["cache"][some] == "sha256 " + hashlib.sha256((data / some).read_bytes()).hexdigest()
    assert "session2.db" in r["data_before"] and r["python"]


def test_the_rehearsal_puts_every_guard_back_and_closes_the_store(rehearsed):
    assert rehearsed.attributes_after == rehearsed.attributes_before
    assert len(rehearsed.connections) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        rehearsed.connections[0].execute("SELECT 1")


def test_the_preview_vouches_for_every_line_of_the_replay(rehearsed):
    assert rehearsed.record["preview_unvouched"] == []


def test_the_rehearsal_keeps_its_own_numbering(rehearsed):
    assert not any(f.startswith("log_contest_test_") for f in rehearsed.files)
    assert rehearsed.next_test_log.name == "log_contest_test_1"    # test run 1 stays number 1


# --- rehearsals that stop ---

def test_a_replay_that_differs_stops_with_the_tests_message_and_says_where(validated):
    real_cqr, planted = cqr.forecast, {}

    def a_hair_off(*args, **kwargs):
        rows, path = real_cqr(*args, **kwargs)
        i = rows.index[-1]
        rows.loc[i, 0.95] += 1e-6                                    # one quantile, a millionth of a MW
        planted["date"] = str(pd.Timestamp(rows.loc[i, "settlement_date"]).date())
        return rows, path

    touched = rs.DATA / "indo" / "2023-10.csv"
    os.utime(touched, ns=(touched.stat().st_atime_ns, touched.stat().st_mtime_ns + 10**18))   # modified after cqr ran
    validated.setattr(cqr, "forecast", a_hair_off)
    with pytest.raises(ValueError, match=r"the replay of cqr_v1's validation run doesn't give back its stored rows: "
                                         r"1 of [\d,]+ rows differ"):
        rc.main("rehearsal")
    r = record(1)
    assert r["outcome"].startswith("stopped: ValueError: the replay of cqr_v1's validation run")
    d = r["diagnostics"]
    assert d["first_date"] == planted["date"] and (d["values_differ"], d["rows_differ"], d["days_differ"]) == (1, 1, 1)
    assert d["largest_abs_mw"] == pytest.approx(1e-6, rel=1e-3)
    assert d["pairs_differ"] == ["0.05/0.95"] and d["other_levels_differ"] == []
    assert d["cache_modified_since"] == ["indo/2023-10.csv"]
    assert r["data_changes"] == []
    assert r["preview_unvouched"] == []                              # the diagnostics aren't the test's lines
    assert "Where the replay differs" in rc.rehearsal_stem(1).with_suffix(".txt").read_text(encoding="utf-8")


def test_the_diagnostics_say_which_pairs_and_whether_the_warm_up_explains_it(validated, monkeypatch):
    monkeypatch.setitem(rc.ATTEMPTS, "cqr_v1", {**rc.ATTEMPTS["cqr_v1"], "window_days": 10})   # pools reach back 11 days
    con = rc.connect_read_only(rs.DB_PATH)
    try:
        rows = contest.read_quantiles(con, rc.CONTEST, models=["cqr_v1"]).drop(columns=["model", "actual"])
        assert rc.replay_diagnostics(con, "cqr_v1", rows)["values_differ"] == 0
        early = rows.copy()
        first = early.index[early["settlement_date"] == pd.Timestamp("2023-12-05")]
        early.loc[first[0], 0.25] -= 3.0
        early.loc[first[1], 0.5] += 0.5
        d = rc.replay_diagnostics(con, "cqr_v1", early)
        assert d["first_date"] == "2023-12-05" and (d["values_differ"], d["days_differ"]) == (2, 1)
        assert d["largest_abs_mw"] == pytest.approx(3.0) and d["pairs_differ"] == ["0.25/0.75"] and d["other_levels_differ"] == ["0.5"]
        assert d["warm_up_pool_days"] == "2023-12-01 to 2023-12-11" and d["all_within_warm_up_pool_days"]
        late = early.drop(index=early.index[-1])                     # and a row missing on the last day
        d = rc.replay_diagnostics(con, "cqr_v1", late)
        assert d["rows_in_one_only"] == 1 and d["days_differ"] == 2 and not d["all_within_warm_up_pool_days"]
    finally:
        con.close()


def test_on_2025_the_warm_up_reaches_the_pools_of_1_january_to_26_february():
    days = rc.warm_up_pool_days("cqr_v1", rs.year_days(2025))
    assert (days[0], days[-1]) == (date(2025, 1, 1), date(2025, 2, 26))


def test_a_rehearsal_that_writes_into_data_fails_and_says_what(validated):
    real = rc.attempt_table

    def writes(*args, **kwargs):
        (rs.DATA / "indo" / "stray.csv").write_text("x\n")
        existing = rs.DATA / "indo" / "2023-08.csv"
        os.utime(existing, ns=(existing.stat().st_atime_ns, existing.stat().st_mtime_ns + 10**9))
        return real(*args, **kwargs)

    validated.setattr(rc, "attempt_table", writes)
    with pytest.raises(ValueError, match="the rehearsal changed data/ beyond its own record: added indo/stray.csv; "
                                         "changed indo/2023-08.csv"):
        rc.main("rehearsal")
    r = record(1)
    assert r["outcome"].startswith("failed") and r["data_changes"] == ["added indo/stray.csv", "changed indo/2023-08.csv"]


@pytest.mark.parametrize("missing, fetcher", [("weather/reanalysis_2023-08.csv", "weather.fetch_sites"),
                                              ("indo/2023-08.csv", "elexon.fetch_indo")])
def test_a_missing_cache_file_is_refused_not_fetched(validated, missing, fetcher):
    """Through the real lookup: loaders finds each fetcher on its module, and the guard is there."""
    gone = rs.DATA / missing
    gone.unlink()
    before = attributes()
    with pytest.raises(rc.CacheOnly, match=fetcher.replace(".", r"\.") + " was called"):
        rc.main("rehearsal")
    assert not gone.exists()
    assert attributes() == before
    r = record(1)
    assert r["outcome"].startswith("stopped: CacheOnly") and r["data_changes"] == []


@pytest.mark.parametrize("load, fetcher", [
    (lambda d: loaders.load_indo(date(2023, 8, 1), date(2023, 8, 2), [], d), "elexon.fetch_indo"),
    (lambda d: loaders.load_ndf(date(2023, 8, 1), date(2023, 8, 2), [], d), "elexon.fetch_ndf_vintages"),
    (lambda d: loaders.load_weather("forecast", date(2023, 8, 1), date(2023, 8, 2), [], d), "weather.fetch_sites")])
def test_every_fetcher_is_refused_where_loaders_looks_it_up(tmp_path, load, fetcher):
    before = attributes()
    with rc._patched(rc._guards({"loads": []}, [])):
        with pytest.raises(rc.CacheOnly, match=fetcher.replace(".", r"\.") + " was called"):
            load(tmp_path)                                           # an empty cache
    assert attributes() == before and not any(tmp_path.iterdir())


def test_a_download_through_any_other_binding_is_refused_too(validated):
    """A fetcher bound before the guard escapes the guard on its module; requests itself still refuses."""
    def reached(*args, **kwargs):
        raise AssertionError("reached the network")

    session_request = requests.Session.request
    validated.setattr(requests.adapters.HTTPAdapter, "send", reached)   # no real request, whatever happens
    validated.setattr(loaders, "load_weather",
                      lambda *args, **kwargs: bound_fetch_sites("reanalysis", date(2023, 8, 1), date(2023, 8, 31)))
    with pytest.raises(rc.CacheOnly, match="requests was called"):
        rc.main("rehearsal")
    assert requests.Session.request is session_request and record(1)["outcome"].startswith("stopped: CacheOnly")


def drifted(mp):
    mp.setattr(rc, "code_drift", lambda con: [("qra_v1", "qra.py")])
    return "changed since these members' validation runs: qra_v1: qra.py"


def config_changed(mp):
    real = rc.member_config
    mp.setattr(rc, "member_config", lambda m: {**real(m), "planted": 1} if m == "qra_v1" else real(m))
    return "qra_v1 differs from its validation run in planted: the test would refuse it"


def base_moved(mp):
    real = rc.choose
    mp.setattr(rc, "choose", lambda a: "qgbm_v1b" if a["family"].iloc[0] == "qgbm_v1" else real(a))
    return "cqr_v1's base is qgbm_v1, but clarification 9 picks qgbm_v1b"


def registration_changed(mp):
    mp.setattr(rc, "VALIDATION_YEAR", 2022)
    return "demand_q1 was registered with different validation_year"


@pytest.mark.parametrize("plant", [registration_changed, drifted, config_changed, base_moved])
def test_each_check_refuses_before_any_work_and_keeps_a_record(validated, plant):
    message = plant(validated)
    for name in ("load_indo", "load_weather", "load_ndf"):
        validated.setattr(loaders, name, tts.explode)
    validated.setattr(cqr, "forecast", tts.explode)
    for number in (1, 2):                                            # a second run never overwrites the first
        with pytest.raises(ValueError, match=message):
            rc.main("rehearsal")
        r = record(number)
        assert r["outcome"].startswith(f"stopped: ValueError: {message}") and r["data_changes"] == []
        assert "preview_unvouched" not in r and "loads" in r
        assert rc.rehearsal_stem(number).with_suffix(".csv").exists()
        assert message in rc.rehearsal_stem(number).with_suffix(".txt").read_text(encoding="utf-8")


def test_after_a_freeze_the_same_rehearsal_runs_and_the_test_still_fetches_and_completes(validated):
    """Norman, 4 December 2026: no switch after the freeze, but the rehearsal must still run unchanged, so it can be
    repeated if code changes. And whether a rehearsal passes or stops, the test in the same process still works."""
    fetched, real_fetch = [], elexon.fetch_indo

    def fetch_indo(*args, **kwargs):
        fetched.append(args)
        return real_fetch(*args, **kwargs)

    validated.setattr(elexon, "fetch_indo", fetch_indo)
    session_request = requests.Session.request
    rc.main("freeze")
    assert rc.main("rehearsal")["outcome"] == "pass"
    con = rc.connect_read_only(rs.DB_PATH)
    try:
        frozen = sorted(contest.record(con, rc.CONTEST)["members"], key=lambda m: NINE.index(rc.family(m)))
    finally:
        con.close()
    assert record(1)["chosen"] == frozen
    assert "frozen at" in rc.rehearsal_stem(1).with_suffix(".txt").read_text(encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        message = drifted(mp)
        with pytest.raises(ValueError, match=message):
            rc.main("rehearsal")
    assert requests.Session.request is session_request and elexon.fetch_indo is fetch_indo
    assert not fetched
    rc.main("test")
    assert fetched                                                   # the test period's INDO, downloaded
    scored, rows, outturn = tts.counts(rs.DB_PATH)
    assert scored is not None and rows == len(NINE) * len(tts.TEST_DAYS) * 48 and outturn > 0


# --- compare_rehearsal: read-only, every difference ---

@pytest.fixture
def small(tmp_path, monkeypatch):
    """A tiny repo and cache, and a record of them."""
    monkeypatch.setattr(rc, "TEST_START", tts.TEST_START)
    repo, data = tmp_path / "repo", tmp_path / "data"
    for path, text in {"a.py": "x = 1\n", "sub/b.py": "y = 2\n", "__pycache__/c.py": "",
                       "requirements.txt": "# pins\npandas==3.0.3\n\ncommon-support @ git+https://x@abc\n",
                       }.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    for path in ("indo/2023-12.csv", "ndf/2023-12.csv", "weather/reanalysis_2023-12.csv",
                 "weather/reanalysis_2024-01.csv", "session2.db"):
        (data / path).parent.mkdir(parents=True, exist_ok=True)
        (data / path).write_text(f"{path}\n")
    rc.rehearsal_stem(1, data).with_suffix(".json").write_text(json.dumps(rc.what_it_ran_on(data, repo)))
    return repo, data


def test_compare_finds_nothing_when_nothing_changed(small):
    repo, data = small
    assert rc.compare_rehearsal(1, data, repo) == []


def test_compare_lists_every_change_to_code_libraries_and_the_cache(small, monkeypatch):
    repo, data = small
    (repo / "a.py").write_text("x = 2\n")
    (repo / "sub" / "b.py").unlink()
    (repo / "d.py").write_text("")
    (data / "indo" / "2023-12.csv").write_text("changed\n")
    (data / "ndf" / "2023-11.csv").write_text("new\n")
    (data / "weather" / "reanalysis_2023-12.csv").unlink()
    (data / "weather" / "reanalysis_2024-01.csv").write_text("a different size\n")
    (data / "session2.db").write_text("not a cached input\n")
    real_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda n: "9.9" if n == "pandas" else real_version(n))
    assert rc.compare_rehearsal(1, data, repo) == [
        "code: d.py added", "code: sub/b.py removed", "code: a.py changed",
        "packages: pandas changed",
        "cache: ndf/2023-11.csv added", "cache: weather/reanalysis_2023-12.csv removed",
        "cache: indo/2023-12.csv changed", "cache: weather/reanalysis_2024-01.csv changed"]


def test_compare_changes_nothing_and_never_opens_a_in_test_period(small, monkeypatch):
    repo, data = small
    before, opened, real = rc.data_listing(data), [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: opened.append(self.name) or real(self))
    rc.compare_rehearsal(1, data, repo)
    assert rc.data_listing(data) == before
    assert "reanalysis_2023-12.csv" in opened and "reanalysis_2024-01.csv" not in opened


# --- the command line and the read-only store ---

def test_the_command_line_picks_the_stage_or_the_compare(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(rc, "run_rehearsal", lambda: calls.append("rehearsal"))
    monkeypatch.setattr(rc, "run_freeze", lambda: calls.append("freeze"))
    monkeypatch.setattr(rc, "compare_rehearsal", lambda n: [f"code: x.py changed since {n}"])
    monkeypatch.setattr(rc, "STAGE", "freeze")
    rc.cli(["rehearsal"])
    rc.cli([])
    assert calls == ["rehearsal", "freeze"]
    assert rc.cli(["compare", "3"]) == ["code: x.py changed since 3"]
    assert "1 differences" in capsys.readouterr().out
    for bad in (["compare"], ["compare", "x"], ["test", "now"]):
        with pytest.raises(SystemExit):
            rc.cli(bad)


@pytest.mark.parametrize("stage", ["rehearsal", "freeze", "test", "score"])
def test_every_stage_runs_from_the_command_line_without_editing_the_file(monkeypatch, stage):
    calls = []
    for s in ("rehearsal", "freeze", "test", "score"):
        monkeypatch.setattr(rc, f"run_{s}", lambda s=s: calls.append(s))
    rc.cli([stage])
    assert calls == [stage] and rc.STAGE == "validation"


def test_an_unknown_stage_names_the_rehearsal_too():
    with pytest.raises(ValueError, match="or 'rehearsal'; not 'tset'"):
        rc.main("tset")


def test_the_read_only_store_refuses_every_write(tmp_path):
    db = tmp_path / "a folder" / "s.db"
    db.parent.mkdir()
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (x)")
    con.commit()
    con.close()
    ro = rc.connect_read_only(db)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro.execute("INSERT INTO t VALUES (1)")
    finally:
        ro.close()
    with pytest.raises(ValueError, match="no store"):
        rc.connect_read_only(tmp_path / "none.db")
