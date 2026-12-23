"""Command line interface: next, log, quiz, stats, review, export, reset, migrate."""

from __future__ import annotations

import argparse
import csv
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone

from . import bandit, mastery, problems, state as st

BLOCKS = ["\u2591", "\u2592", "\u2593", "\u2588"]  # light to full: mastery shading


def _now() -> float:
    return time.time()


def _topic_last(state: dict, topic: str):
    return state.get("topics", {}).get(topic, {}).get("last_ts")


# Minimum time between two attempts on the same problem, solved or not.
ATTEMPT_COOLDOWN_SECONDS = 86400.0


def assess_eligibility(bank: list[dict], state: dict, now: float) -> list[dict]:
    """Classify every problem in the bank under the eligibility policy.

    Returns one entry per problem, in bank order, with keys
    problem_id, eligible, class and reason. Two classes are eligible:

    - new_practice: not solved yet, and not attempted within the
      one-day attempt cooldown.
    - due_review: solved before, and the review interval
      (bandit.review_interval_days, default 7 days) has elapsed since
      the last attempt. Solved problems resurface on this schedule
      instead of never returning. The interval is a configurable
      heuristic starting point, not a validated optimum.

    The other two classes are not eligible: cooldown_new_practice
    (unsolved but attempted within the cooldown) and review_cooldown
    (solved, but the cooldown or the review interval has not elapsed;
    the reason names the gate that binds). Every problem gets a reason,
    and the whole assessment is a pure function of (bank, state, now),
    so the reasons are deterministic.
    """
    probs = state.get("problems", {})
    interval = bandit.review_interval_days(state)
    cooldown_days = ATTEMPT_COOLDOWN_SECONDS / 86400.0
    entries = []
    for p in bank:
        rec = probs.get(str(p["id"]), {})
        last = rec.get("last_ts")
        age = None if last is None else (now - last) / 86400.0
        if rec.get("ever_solved"):
            if age is not None and age < cooldown_days:
                cls, ok = "review_cooldown", False
                reason = (f"solved and attempted {age:.1f} days ago; the "
                          f"{cooldown_days:g}-day attempt cooldown applies "
                          f"before the {interval:g}-day review interval")
            elif age is not None and age < interval:
                cls, ok = "review_cooldown", False
                reason = (f"solved {age:.1f} days ago; review comes due at "
                          f"{interval:g} days since the last attempt")
            elif age is None:
                cls, ok = "due_review", True
                reason = ("solved, with no attempt timestamp recorded; "
                          "treated as due for review")
            else:
                cls, ok = "due_review", True
                reason = (f"solved {age:.1f} days ago; the {interval:g}-day "
                          f"review interval has elapsed, so it is due "
                          f"for review")
        elif age is not None and age < cooldown_days:
            cls, ok = "cooldown_new_practice", False
            reason = (f"attempted {age:.1f} days ago; {cooldown_days:g}-day "
                      f"attempt cooldown")
        else:
            cls, ok = "new_practice", True
            reason = ("never attempted" if age is None else
                      f"last attempted {age:.1f} days ago; unsolved new "
                      f"practice")
        entries.append({"problem_id": p["id"], "eligible": ok,
                        "class": cls, "reason": reason})
    return entries


def select_candidates(bank: list[dict], state: dict, now: float):
    """Problems eligible under the eligibility policy, in bank order.

    Returns (candidates, has_due_review), where has_due_review says
    whether any candidate is a due review. It does not say the pick
    will be a review: the selected problem's own eligibility class
    decides that. The candidate set can be empty;
    callers handle that explicitly instead of falling back to the full
    bank, which would fabricate a pick and misreport an empty eligible
    set as everything solved.
    """
    entries = assess_eligibility(bank, state, now)
    by_id = {e["problem_id"]: e for e in entries}
    cands = [p for p in bank if by_id[p["id"]]["eligible"]]
    has_due_review = any(
        by_id[p["id"]]["class"] == "due_review" for p in cands)
    return cands, has_due_review


def cmd_next(args) -> None:
    with st.locked_state() as (state, save):
        bank = problems.load()
        now = _now()
        cands, has_due_review = select_candidates(bank, state, now)
        if not cands:
            # Explicit empty-set response: every problem is inside its
            # attempt cooldown or its review interval. No pick is made and
            # no recommendation record is appended, so the log never
            # carries a fabricated recommendation.
            print("No problem is eligible right now: every problem was "
                  "attempted within the last day or solved within its "
                  "review interval. Nothing was logged.")
            return
        # Record the seed that drives the draw. When the user does not pass
        # one, generate it here so the logged recommendation still carries
        # the exact seed and can be reconstructed later.
        seed = args.seed if args.seed is not None else secrets.randbits(63)
        policy = {
            "review_interval_days": bandit.review_interval_days(state),
            "attempt_cooldown_days": ATTEMPT_COOLDOWN_SECONDS / 86400.0,
            "feature_version": bandit.FEATURE_VERSION,
            "eligibility": assess_eligibility(bank, state, now),
        }
        record = bandit.build_recommendation(
            state, cands, now, seed=seed, review_mode=has_due_review,
            policy=policy
        )
        st.append_recommendation(state, record)
        save()
        p = problems.by_id(bank, record["selected_problem_id"])
        print(f"#{p['id']} {p['title']} ({p['difficulty']})")
        print(problems.url(p))
        print(f"Topics: {', '.join(p['topics'])}")
        if record["review_mode"]:
            print("Note: this pick is a review. It was solved before and "
                  "its review interval has elapsed.")
        print("Why this one:")
        for line in record["explanation"]["lines"]:
            print(f"  * {line}")


def cmd_log(args) -> None:
    with st.locked_state() as (state, save):
        bank = problems.load()
        p = problems.by_id(bank, args.problem_id)
        if p is None:
            print(f"unknown problem id: {args.problem_id}", file=sys.stderr)
            raise SystemExit(1)
        solved = args.result == "solved"
        now = _now()
        # Resolve the recommendation link before anything mutates, so a
        # rejected id leaves the state untouched. An explicit id must name
        # the latest unconsumed pick and must have selected this problem.
        # Without one, the link is only inferred when the globally latest
        # recommendation is recent, unconsumed, and selected this problem;
        # anything else means the user chose the problem themselves and the
        # attempt stays unlinked rather than claiming a lineage it does
        # not have.
        rec_id = None
        linkage = None
        rec_status = None
        if args.recommendation_id is not None:
            try:
                st.validate_recommendation_link(state, args.recommendation_id,
                                                p["id"])
            except ValueError as e:
                print(f"cannot link recommendation: {e}", file=sys.stderr)
                raise SystemExit(1)
            rec_id = args.recommendation_id
            linkage = "explicit"
            rec_status = {"exposed": True, "accepted": True}
        else:
            rec = st.infer_recommendation_link(state, p["id"], now)
            if rec is not None:
                rec_id = rec["id"]
                linkage = "inferred"
                rec_status = {"exposed": True, "accepted": True}
        x = bandit.context(p, state, now)
        tm = {t: mastery.mean(state, t, now) for t in p["topics"]}
        weak = bandit.weakest_topic(p, tm)
        before = tm[weak]
        mastery.update(state, p["topics"], solved, now)
        after = mastery.mean(state, weak, now)
        reward = max(-1.0, min(1.0, after - before))
        bandit.observe(state, x, reward)
        entry = st.record_attempt(state, p, solved, args.minutes, reward, now,
                                  recommendation_id=rec_id,
                                  linkage_method=linkage,
                                  recommendation_status=rec_status)
        quiz = st.schedule_delayed_quiz(state, bank, p, weak, now,
                                        recommendation_id=rec_id,
                                        source_attempt_id=entry["attempt_id"])
        save()
        print(f"logged #{p['id']} {p['title']}: {args.result} ({args.minutes} min)")
        print(f"model-derived reward: {reward:+.3f} (change in modeled mastery "
              f"of {weak}; computed by the model, not a measured learning gain)")
        if rec_id is not None and linkage == "explicit":
            print(f"linked to recommendation {rec_id} (id given explicitly)")
        elif rec_id is not None:
            print(f"linked to recommendation {rec_id} (inferred: it is the "
                  f"latest unconsumed pick and selected this problem)")
        if quiz is not None:
            due = datetime.fromtimestamp(quiz["due_ts"], tz=timezone.utc).strftime("%Y-%m-%d")
            print(f"delayed transfer quiz scheduled for {due}: "
                  f"#{quiz['quiz_problem_id']} {quiz['quiz_title']} ({weak}). "
                  f"Its outcome is recorded separately and never feeds the model.")
            if quiz.get("assignment", {}).get("pool_exhausted"):
                print(f"note: no unused problem remains on {weak} (every "
                      f"alternative has been attempted or already assigned "
                      f"as a quiz), so this quiz reuses "
                      f"#{quiz['quiz_problem_id']}.")


def cmd_quiz(args) -> None:
    with st.locked_state() as (state, save):
        quiz = st.find_delayed_quiz(state, args.quiz_id)
        if quiz is None:
            print(f"unknown quiz id: {args.quiz_id}", file=sys.stderr)
            raise SystemExit(1)
        if quiz["status"] != "pending":
            print(f"quiz {args.quiz_id} already has a recorded outcome", file=sys.stderr)
            raise SystemExit(1)
        try:
            done = st.record_delayed_outcome(
                state, args.quiz_id, args.result == "solved", _now(),
                allow_early=args.early,
            )
        except ValueError:
            due = datetime.fromtimestamp(quiz["due_ts"], tz=timezone.utc).strftime("%Y-%m-%d")
            print(f"quiz {args.quiz_id} is not due until {due}; an outcome "
                  f"recorded early does not measure retention after the "
                  f"delay. If the quiz was taken early on purpose, rerun "
                  f"with --early.", file=sys.stderr)
            raise SystemExit(1)
        save()
        print(f"recorded delayed quiz {args.quiz_id}: {args.result}")
        oc = done["outcome"]
        timing_label = {"early": "early", "on_time": "on time", "late": "late"}[oc["timing"]]
        if oc["delay_seconds"] is not None:
            print(f"outcome timing: {timing_label} "
                  f"({oc['delay_seconds'] / 86400.0:.1f} days after the quiz "
                  f"was scheduled)")
        else:
            print(f"outcome timing: {timing_label}")
        print("stored as an observational outcome only: it does not change "
              "mastery, the bandit posterior, or any reward")


def _heatmap(state: dict, bank: list[dict], now: float) -> list[str]:
    topics = problems.all_topics(bank)
    cols = 4
    width = 22
    lines = []
    for i in range(0, len(topics), cols):
        row = topics[i : i + cols]
        lines.append("+" + "+".join(["-" * width] * len(row)) + "+")
        lines.append(
            "|" + "|".join(f" {t:<{width - 2}} " for t in row) + "|"
        )
        cells = []
        for t in row:
            m = mastery.mean(state, t, now)
            shade = BLOCKS[min(3, int(m * 4))]
            cells.append(f" {shade * 8} {m:>4.0%}      ")
        lines.append("|" + "|".join(cells) + "|")
    lines.append("+" + "+".join(["-" * width] * cols) + "+")
    return lines


def cmd_stats(args) -> None:
    state = st.load()
    bank = problems.load()
    now = _now()
    print("Mastery heatmap (darker blocks mean stronger mastery):")
    for line in _heatmap(state, bank, now):
        print(line)
    print()
    print(f"{'topic':<18}{'mastery':<9}{'tried':<8}{'solved':<9}{'last practiced'}")
    tm = mastery.mastery_map(state, now)
    topics = state.get("topics", {})
    for t in sorted(topics, key=lambda t: mastery.mean(state, t, now)):
        m = mastery.mean(state, t, now)
        info = topics[t]
        last = info.get("last_ts")
        if last is None:
            ago = "never"
        else:
            d = (now - last) / 86400.0
            ago = "today" if d < 1 else f"{int(d)}d ago"
        rate = info["solved"] / info["attempts"] if info["attempts"] else 0.0
        bar = "\u2588" * int(m * 10) + "\u2591" * (10 - int(m * 10))
        print(f"{t:<18}{bar} {m:<4.0%}{info['attempts']:<8}{rate:<9.0%}{ago}")
    pending = st.pending_delayed_quizzes(state)
    if pending:
        print()
        print("Delayed transfer quizzes pending (outcomes are observational "
              "and kept separate from the model):")
        for q in sorted(pending, key=lambda q: q["due_ts"]):
            due = datetime.fromtimestamp(q["due_ts"], tz=timezone.utc).strftime("%Y-%m-%d")
            tag = "due now" if q["due_ts"] <= now else f"due {due}"
            print(f"  {q['id']}: #{q['quiz_problem_id']} {q['quiz_title']} "
                  f"({q['topic']}, {tag})")
            print(f"    record with: grind-bandit quiz {q['id']} solved|failed")
    completed = [q for q in state.get("delayed_quizzes", [])
                 if q.get("status") == "completed"]
    if completed:
        print()
        print("Delayed transfer quiz outcomes (observational, kept "
              "separate from the model):")
        for q in sorted(completed,
                        key=lambda q: (q.get("outcome") or {}).get("recorded_ts") or 0):
            oc = q.get("outcome") or {}
            result = "solved" if oc.get("solved") else "failed"
            timing = oc.get("timing")
            if timing is None:
                # Recorded before timing was tracked.
                detail = "timing not recorded"
            else:
                detail = {"early": "early", "on_time": "on time",
                          "late": "late"}[timing]
                if oc.get("delay_seconds") is not None:
                    detail += f", {oc['delay_seconds'] / 86400.0:.1f} days after scheduling"
            print(f"  {q['id']}: #{q['quiz_problem_id']} {q['quiz_title']} "
                  f"({q['topic']}, {result}, {detail})")


def cmd_review(args) -> None:
    state = st.load()
    log = state.get("log", [])
    if not log:
        print("nothing logged yet. Log some attempts first.")
        return
    now = _now()
    weeks = args.weeks
    hl = mastery.half_life_days(state)
    print(f"Weekly review: last {weeks} week(s)")
    for w in range(weeks):
        end = now - w * 7 * 86400.0
        start = end - 7 * 86400.0
        entries = [e for e in log if start < e["ts"] <= end]
        if not entries:
            continue
        label = datetime.fromtimestamp(end, tz=timezone.utc).strftime("%Y-%m-%d")
        n = len(entries)
        solved = sum(1 for e in entries if e["solved"])
        minutes = sum(e["minutes"] for e in entries)
        print(f"\nweek ending {label}: {n} attempts, {solved} solved ({solved / n:.0%}), {minutes} min")
        before = mastery.replay(log, start, hl)
        after = mastery.replay(log, end, hl)
        deltas = {
            t: after.get(t, 0.5) - before.get(t, 0.5)
            for t in set(after) | set(before)
        }
        movers = sorted(deltas.items(), key=lambda kv: -kv[1])
        if movers:
            t, d = movers[0]
            print(f"  most improved: {t} ({before.get(t, 0.5):.0%} -> {after.get(t, 0.5):.0%})")
        weak = min(after, key=lambda t: after[t])
        print(f"  weakest now: {weak} ({after[weak]:.0%})")


def _is_state_path(out: str) -> bool:
    """True when an export destination is the live state file itself.

    Compared after resolving both paths, so a relative spelling, a
    `.` segment, or a symlink to the state file is caught, and the
    check holds before the state file exists: a CSV written to that
    path would sit where the state belongs and break every later
    load. A hard link to the state file resolves to a different
    path, so existing files are also compared by identity.
    """
    state_path = st.default_path()
    if os.path.realpath(out) == os.path.realpath(state_path):
        return True
    return (os.path.exists(out) and os.path.exists(state_path)
            and os.path.samefile(out, state_path))


def cmd_export(args) -> None:
    fmt = args.format
    out = args.out
    if _is_state_path(out):
        # Exporting over the state file destroys it: a CSV export
        # replaces the JSON state outright, and a JSON export
        # rewrites the live state outside the locked, atomic save
        # path, so an interrupted write corrupts it. Refuse before
        # anything is read or written.
        print(f"refusing to export over the state file {out}: "
              f"choose a different --out path", file=sys.stderr)
        raise SystemExit(1)
    state = st.load()
    if fmt == "json":
        with open(out, "w") as f:
            json.dump(state, f, indent=1)
    else:
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts", "date", "problem_id", "title", "difficulty",
                        "topics", "solved", "minutes", "reward"])
            for e in state.get("log", []):
                w.writerow([
                    e["ts"],
                    datetime.fromtimestamp(e["ts"], tz=timezone.utc).strftime("%Y-%m-%d"),
                    e["problem_id"], e["title"], e["difficulty"],
                    ";".join(e["topics"]), e["solved"], e["minutes"],
                    f"{e['reward']:.4f}",
                ])
    print(f"exported {len(state.get('log', []))} attempts to {out}")


def cmd_reset(args) -> None:
    if not args.yes:
        ans = input("wipe all progress? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            print("aborted")
            return
    st.save({"topics": {}, "problems": {}, "log": [], "bandit": {},
             "recommendations": [], "delayed_quizzes": []})
    print("progress wiped")


def cmd_migrate(args) -> None:
    path = args.path or st.default_path()
    try:
        result = st.migrate_file(path)
    except FileNotFoundError:
        print(f"no state file at {path}; nothing to migrate")
        return
    if result["backup_path"] is None:
        print(f"state file {path} is already at schema version "
              f"{result['to_version']}; nothing to do")
    else:
        print(f"migrated state file {path} from schema version "
              f"{result['from_version']} to schema version "
              f"{result['to_version']}; backup written to "
              f"{result['backup_path']}")


def _positive_int(text: str) -> int:
    """Argparse type for durations that must be at least 1.

    An attempt cannot take zero or negative minutes and a review
    cannot span zero or negative weeks. Refusing at parse time keeps
    impossible values out of the attempt log and its totals, and out
    of a review that would otherwise print an empty window as if it
    were a real one.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="grind-bandit",
                                 description="Your LeetCode grind as a contextual bandit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("next", help="recommend the next problem")
    n.add_argument("--seed", type=int, default=None, help="RNG seed for reproducibility")
    n.set_defaults(func=cmd_next)

    lg = sub.add_parser("log", help="log an attempt")
    lg.add_argument("problem_id", type=int)
    lg.add_argument("result", choices=["solved", "failed"])
    lg.add_argument("--minutes", type=_positive_int, default=30,
                    help="attempt length in minutes (at least 1)")
    lg.add_argument("--recommendation-id", default=None,
                    help="id of the recommendation this attempt answers; "
                         "must be the latest unconsumed pick and must have "
                         "selected this problem, otherwise the log is "
                         "rejected. Without it, a link is only inferred "
                         "from a recent latest pick and is marked inferred")
    lg.set_defaults(func=cmd_log)

    qz = sub.add_parser("quiz", help="record the outcome of a delayed transfer quiz")
    qz.add_argument("quiz_id")
    qz.add_argument("result", choices=["solved", "failed"])
    qz.add_argument("--early", action="store_true",
                    help="record the outcome before the quiz is due "
                         "(explicit override; the outcome is marked early)")
    qz.set_defaults(func=cmd_quiz)

    st_ = sub.add_parser("stats", help="mastery dashboard")
    st_.set_defaults(func=cmd_stats)

    rv = sub.add_parser("review", help="weekly mastery review")
    rv.add_argument("--weeks", type=_positive_int, default=4,
                    help="weeks of history to review (at least 1)")
    rv.set_defaults(func=cmd_review)

    ex = sub.add_parser("export", help="dump history to CSV or JSON")
    ex.add_argument("--format", choices=["csv", "json"], default="csv")
    ex.add_argument("--out", required=True)
    ex.set_defaults(func=cmd_export)

    rs = sub.add_parser("reset", help="wipe all progress")
    rs.add_argument("--yes", action="store_true")
    rs.set_defaults(func=cmd_reset)

    mg = sub.add_parser("migrate", help="migrate the state file to the "
                        "current schema, keeping a backup of the original")
    mg.add_argument("--path", default=None,
                    help="state file to migrate (default: the usual "
                         "state file)")
    mg.set_defaults(func=cmd_migrate)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
