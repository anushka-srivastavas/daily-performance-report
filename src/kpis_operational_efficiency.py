"""Dimension 4: Operational Efficiency
Covers KPI 4.1 (Pending Approvals), 4.2 (Unallocated Tasks),
4.3 (Delayed Engagements), 4.4 (Missing Timesheets),
4.5 (Bottleneck Stage), 4.6 (Attendance Exceptions),
4.7 (Attendance Penalties).

IMPORTANT: attendance_records.time_in is stored in UTC. The office runs
on IST (UTC+5:30), so every time comparison below converts to IST first.
"""
import pandas as pd
from sqlalchemy import text

IST_OFFSET = pd.Timedelta(hours=5, minutes=30)


def kpi_pending_approvals(engine, as_of_date):
    """KPI 4.1: count of all items still waiting for a decision across
    6 request types, with the oldest wait time in days."""
    as_of = pd.Timestamp(as_of_date)
    queries = {
        "timesheet_entries": "SELECT created_at FROM timesheet_entries WHERE status = 'DRAFT'",
        "leave_requests": "SELECT created_at FROM leave_requests WHERE status = 'PENDING'",
        "attendance_requests": "SELECT created_at FROM attendance_requests WHERE status = 'PENDING'",
        "advance_requests": "SELECT created_at FROM advance_requests WHERE LOWER(status) = 'pending'",
        "conveyance_claims": "SELECT created_at FROM conveyance_claims WHERE LOWER(status) = 'pending'",
        "clients": "SELECT submitted_at AS created_at FROM clients WHERE status = 'SUBMITTED' AND approved_at IS NULL",
        "employees": "SELECT created_at FROM employees WHERE approval_status = 'PENDING' AND approved_at IS NULL",
    }

    total = 0
    oldest_days = 0
    with engine.connect() as conn:
        for name, q in queries.items():
            try:
                df = pd.read_sql(text(q), conn)
            except Exception:
                continue
            df = df.dropna(subset=["created_at"])
            if df.empty:
                continue
            df["created_at"] = pd.to_datetime(df["created_at"]).dt.tz_localize(None)
            total += len(df)
            age_days = (as_of - df["created_at"]).dt.days
            if len(age_days) and age_days.max() > oldest_days:
                oldest_days = int(age_days.max())

    return {"total_pending_approvals": total, "oldest_pending_days": oldest_days}


def kpi_unallocated_tasks(engine):
    """KPI 4.2: open tasks with no maker and no active assignment."""
    with engine.connect() as conn:
        tasks = pd.read_sql(text(
            "SELECT id AS task_id, maker_employee_id FROM tasks "
            "WHERE status NOT IN ('COMPLETED', 'CANCELLED')"
        ), conn)
        assignments = pd.read_sql(text(
            "SELECT task_id FROM task_assignments WHERE removed_at IS NULL"
        ), conn)

    assigned_task_ids = set(assignments["task_id"])
    unallocated = tasks[tasks["maker_employee_id"].isna() & ~tasks["task_id"].isin(assigned_task_ids)]
    return len(unallocated)


def kpi_delayed_engagements(engine, as_of_date):
    """KPI 4.3: client_services past due_date and not completed, with
    Delay Rate = Delayed / Active x 100."""
    with engine.connect() as conn:
        df = pd.read_sql(text(
            "SELECT id, client_id, due_date, status FROM client_services "
            "WHERE status != 'CANCELLED'"
        ), conn)

    active = df[df["status"] != "COMPLETED"]
    delayed = active[active["due_date"].notna() & (pd.to_datetime(active["due_date"]) < pd.Timestamp(as_of_date))]

    delay_rate = round(len(delayed) / len(active) * 100, 2) if len(active) else 0.0
    return {"delayed_count": len(delayed), "delay_rate_pct": delay_rate}


def kpi_missing_timesheets(engine, start_date, end_date):
    """KPI 4.4: days marked PRESENT/HALF_DAY in attendance_records with
    no matching timesheet_entries row for that employee+date."""
    with engine.connect() as conn:
        attendance = pd.read_sql(text(
            "SELECT employee_id, attendance_date FROM attendance_records "
            "WHERE attendance_date BETWEEN :start AND :end "
            "AND status IN ('PRESENT', 'HALF_DAY')"
        ), conn, params={"start": start_date, "end": end_date})

        timesheets = pd.read_sql(text(
            "SELECT DISTINCT employee_id, work_date FROM timesheet_entries "
            "WHERE work_date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

    ts_set = set(zip(timesheets["employee_id"], timesheets["work_date"]))
    attendance["has_timesheet"] = attendance.apply(
        lambda r: (r["employee_id"], r["attendance_date"]) in ts_set, axis=1
    )
    missing = attendance[~attendance["has_timesheet"]]

    missing_rate = round(len(missing) / len(attendance) * 100, 2) if len(attendance) else 0.0
    return {"missing_days_count": len(missing), "missing_rate_pct": missing_rate}


def kpi_bottleneck_stage(engine):
    """KPI 4.5: among open tasks, which workflow stage has the most
    tasks waiting (grouped by maker_status / checker_status)."""
    with engine.connect() as conn:
        tasks = pd.read_sql(text(
            "SELECT maker_status, checker_status FROM tasks "
            "WHERE status NOT IN ('COMPLETED', 'CANCELLED')"
        ), conn)

    if tasks.empty:
        return {"stage": "None", "count": 0}

    stage_counts = {
        "Maker: Not Started": int((tasks["maker_status"] == "NOT_STARTED").sum()),
        "Maker: In Progress": int((tasks["maker_status"] == "IN_PROGRESS").sum()),
        "Checker: Not Started": int((tasks["checker_status"] == "NOT_STARTED").sum()),
        "Checker: In Review": int((tasks["checker_status"] == "IN_REVIEW").sum()),
        "Checker: Changes Requested": int((tasks["checker_status"] == "CHANGES_REQUESTED").sum()),
    }
    top_stage = max(stage_counts, key=stage_counts.get)
    return {"stage": top_stage, "count": stage_counts[top_stage], "all_stages": stage_counts}


def _time_in_to_ist_hhmm(ts):
    """Convert a UTC-aware timestamp to an 'HH:MM' string in IST."""
    if pd.isna(ts):
        return None
    ist = ts + IST_OFFSET
    return ist.strftime("%H:%M")


def kpi_attendance_exceptions(engine, start_date, end_date):
    """KPI 4.6: Late Arrivals (in-time after office_start + grace, in IST)
    and Absent Days (status ABSENT)."""
    with engine.connect() as conn:
        attendance = pd.read_sql(text(
            "SELECT employee_id, attendance_date, time_in, status, organization_id "
            "FROM attendance_records "
            "WHERE attendance_date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

        policies = pd.read_sql(text(
            "SELECT organization_id, office_start, reporting_grace_until "
            "FROM attendance_policies"
        ), conn)

    absent_days = int((attendance["status"] == "ABSENT").sum())

    merged = attendance.merge(policies, on="organization_id", how="left")
    merged["time_in_ist"] = merged["time_in"].apply(_time_in_to_ist_hhmm)

    def is_late(row):
        if pd.isna(row["time_in_ist"]) or pd.isna(row["reporting_grace_until"]):
            return False
        return row["time_in_ist"] > row["reporting_grace_until"]

    merged["is_late"] = merged.apply(is_late, axis=1)
    late_count = int(merged["is_late"].sum())

    return {"late_arrivals_count": late_count, "absent_days_count": absent_days}


def kpi_attendance_penalties(engine, start_date, end_date):
    """KPI 4.7: estimated penalty rupees from policy rules -- late
    arrivals beyond the free limit, missed EOD reports.
    This is an ESTIMATE from policy rules since no table stores the
    actual penalty charged (flagged in the framework itself)."""
    with engine.connect() as conn:
        attendance = pd.read_sql(text(
            "SELECT employee_id, attendance_date, time_in, status, organization_id "
            "FROM attendance_records "
            "WHERE attendance_date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

        policies = pd.read_sql(text(
            "SELECT organization_id, reporting_grace_until, late_arrivals_per_half_day, "
            "eod_penalty_rupees, lead_penalty_rupees "
            "FROM attendance_policies"
        ), conn)

        daily_plans = pd.read_sql(text(
            "SELECT employee_id, plan_date, eod_submitted_at FROM daily_plans "
            "WHERE plan_date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

    merged = attendance.merge(policies, on="organization_id", how="left")
    merged["time_in_ist"] = merged["time_in"].apply(_time_in_to_ist_hhmm)

    def is_late(row):
        if pd.isna(row["time_in_ist"]) or pd.isna(row["reporting_grace_until"]):
            return False
        return row["time_in_ist"] > row["reporting_grace_until"]

    merged["is_late"] = merged.apply(is_late, axis=1)
    late_by_employee = merged.groupby("employee_id")["is_late"].sum()

    eod_penalty_rate = policies["eod_penalty_rupees"].iloc[0] if not policies.empty else 0
    free_late_limit = policies["late_arrivals_per_half_day"].iloc[0] if not policies.empty else 0

    late_penalty_total = 0
    for emp_id, late_count in late_by_employee.items():
        excess = max(0, late_count - (free_late_limit or 0))
        emp_eod_rate = policies.loc[
            policies["organization_id"] == merged.loc[merged["employee_id"] == emp_id, "organization_id"].iloc[0],
            "eod_penalty_rupees"
        ]
        rate = emp_eod_rate.iloc[0] if not emp_eod_rate.empty else 0
        late_penalty_total += excess * (rate or 0)

    missed_eod = daily_plans[daily_plans["eod_submitted_at"].isna()]
    missed_eod_penalty = len(missed_eod) * (eod_penalty_rate or 0)

    total_penalty = late_penalty_total + missed_eod_penalty
    return {"total_estimated_penalty_rupees": round(float(total_penalty), 2)}


if __name__ == "__main__":
    import os
    from sqlalchemy import create_engine
    from dotenv import load_dotenv
    import datetime

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    engine = create_engine(os.environ["DATABASE_URL"])

    today = datetime.date.today()
    start = today.replace(day=1)

    print("KPI 4.1 Pending Approvals:", kpi_pending_approvals(engine, today))
    print("KPI 4.2 Unallocated Tasks:", kpi_unallocated_tasks(engine))
    print("KPI 4.3 Delayed Engagements:", kpi_delayed_engagements(engine, today))
    print("KPI 4.4 Missing Timesheets:", kpi_missing_timesheets(engine, start, today))
    print("KPI 4.5 Bottleneck Stage:", kpi_bottleneck_stage(engine))
    print("KPI 4.6 Attendance Exceptions:", kpi_attendance_exceptions(engine, start, today))
    print("KPI 4.7 Attendance Penalties:", kpi_attendance_penalties(engine, start, today))

def kpi_task_reassignment_rate(engine, start_date, end_date):
    """KPI 4.NEW: % of tasks assigned in the period that were reassigned
    at least once (more than one row in task_assignments for that task)."""
    with engine.connect() as conn:
        assignments = pd.read_sql(text(
            "SELECT task_id FROM task_assignments "
            "WHERE assigned_at::date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

    if assignments.empty:
        return {"reassigned_count": 0, "total_assigned_tasks": 0, "reassignment_rate_pct": 0.0}

    counts = assignments.groupby("task_id").size()
    total_assigned_tasks = len(counts)
    reassigned_count = int((counts > 1).sum())
    reassignment_rate_pct = round(reassigned_count / total_assigned_tasks * 100, 2) if total_assigned_tasks else 0.0

    return {
        "reassigned_count": reassigned_count,
        "total_assigned_tasks": total_assigned_tasks,
        "reassignment_rate_pct": reassignment_rate_pct,
    }
