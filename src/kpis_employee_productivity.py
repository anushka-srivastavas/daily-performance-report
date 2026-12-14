"""Dimension 2: Employee Productivity
Covers KPI 2.1 (Task Completion Rate), 2.2 (On-time Completion Rate),
2.3 (Average Time per Task), 2.4 (Overdue Tasks + Rate),
2.5 (Team Average On-time Completion Rate).

A task is counted against its 'maker' (tasks.maker_employee_id), per the
framework's note that a task has a maker and a checker and should be
counted against the maker.
'Completed' = tasks.status = 'COMPLETED'.
'Open' (not finished) = status not in ('COMPLETED', 'CANCELLED').
"""
import pandas as pd
from sqlalchemy import text


def get_tasks(engine, start_date, end_date):
    """All tasks created up to end_date, with maker, status, due/completed
    dates. We don't filter by created_at start because an overdue/open
    task from before the period is still relevant 'as of today'."""
    with engine.connect() as conn:
        tasks = pd.read_sql(text(
            "SELECT id AS task_id, maker_employee_id, status, priority, "
            "due_at, completed_at, created_at, client_service_id "
            "FROM tasks "
            "WHERE created_at <= :end"
        ), conn, params={"end": end_date})

        timesheets = pd.read_sql(text(
            "SELECT task_id, approx_minutes "
            "FROM timesheet_entries "
            "WHERE task_id IS NOT NULL "
            "AND work_date BETWEEN :start AND :end "
            "AND status IN ('SUBMITTED', 'REVIEWED')"
        ), conn, params={"start": start_date, "end": end_date})

        employees = pd.read_sql(text(
            "SELECT id AS employee_id, first_name, last_name "
            "FROM employees"
        ), conn)

    return tasks, timesheets, employees


def kpi_task_completion_rate(tasks):
    """KPI 2.1: Completed / Assigned x 100, overall and per employee."""
    assigned = tasks[tasks["maker_employee_id"].notna()]
    total_assigned = len(assigned)
    total_completed = (assigned["status"] == "COMPLETED").sum()
    overall_pct = round(total_completed / total_assigned * 100, 2) if total_assigned else 0.0

    per_employee = assigned.groupby("maker_employee_id").agg(
        assigned=("task_id", "count"),
        completed=("status", lambda s: (s == "COMPLETED").sum()),
    ).reset_index()
    per_employee["completion_pct"] = per_employee.apply(
        lambda r: round(r["completed"] / r["assigned"] * 100, 2) if r["assigned"] else 0.0,
        axis=1,
    )
    return overall_pct, per_employee


def kpi_on_time_completion_rate(tasks):
    """KPI 2.2: of completed tasks with a due date, how many finished
    on or before it. On-time % = on-time / completed x 100."""
    completed = tasks[(tasks["status"] == "COMPLETED") & tasks["due_at"].notna()]
    if completed.empty:
        return 0.0, completed
    on_time = completed["completed_at"] <= completed["due_at"]
    pct = round(on_time.sum() / len(completed) * 100, 2)
    completed = completed.copy()
    completed["on_time"] = on_time
    return pct, completed


def kpi_average_time_per_task(tasks, timesheets):
    """KPI 2.3: total timesheet hours booked against tasks / number of
    distinct tasks that have at least one timesheet entry."""
    if timesheets.empty:
        return 0.0, pd.DataFrame()
    hours_per_task = timesheets.groupby("task_id")["approx_minutes"].sum() / 60
    overall_avg = round(hours_per_task.mean(), 2)

    task_priority = tasks.set_index("task_id")["priority"]
    by_priority = hours_per_task.to_frame("hours").join(task_priority, how="left")
    by_priority_avg = by_priority.groupby("priority")["hours"].mean().round(2)
    return overall_avg, by_priority_avg


def kpi_overdue_tasks(tasks, as_of_date):
    """KPI 2.4: open tasks (not completed/cancelled) whose due date has
    passed, with ageing buckets, plus Overdue Rate = Overdue / Open x 100."""
    open_tasks = tasks[~tasks["status"].isin(["COMPLETED", "CANCELLED"])]
    open_tasks = open_tasks[open_tasks["due_at"].notna()].copy()
    overdue = open_tasks[open_tasks["due_at"] < pd.Timestamp(as_of_date, tz="UTC")].copy()

    total_open = len(tasks[~tasks["status"].isin(["COMPLETED", "CANCELLED"])])
    overdue_count = len(overdue)
    overdue_rate = round(overdue_count / total_open * 100, 2) if total_open else 0.0

    if not overdue.empty:
        days_late = (pd.Timestamp(as_of_date, tz="UTC") - overdue["due_at"]).dt.days
        overdue["days_late"] = days_late
        bucket_0_7 = (days_late <= 7).sum()
        bucket_8_15 = ((days_late > 7) & (days_late <= 15)).sum()
        bucket_15_plus = (days_late > 15).sum()
    else:
        bucket_0_7 = bucket_8_15 = bucket_15_plus = 0

    ageing = {"0-7 days": int(bucket_0_7), "8-15 days": int(bucket_8_15), "15+ days": int(bucket_15_plus)}
    return overdue_count, overdue_rate, ageing


def kpi_team_average_on_time_rate(tasks):
    """KPI 2.5: average of each employee's own on-time completion %
    (not the pooled rate -- each maker counts equally)."""
    completed = tasks[(tasks["status"] == "COMPLETED") & tasks["due_at"].notna() & tasks["maker_employee_id"].notna()].copy()
    if completed.empty:
        return 0.0
    completed["on_time"] = completed["completed_at"] <= completed["due_at"]
    per_employee_pct = completed.groupby("maker_employee_id")["on_time"].mean() * 100
    return round(per_employee_pct.mean(), 2)


if __name__ == "__main__":
    import os
    from sqlalchemy import create_engine
    from dotenv import load_dotenv
    import datetime

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    engine = create_engine(os.environ["DATABASE_URL"])

    today = datetime.date.today()
    start = today.replace(day=1)

    tasks, timesheets, employees = get_tasks(engine, start, today)
    print(f"Total tasks fetched: {len(tasks)}")
    print(f"Total timesheet entries linked to tasks: {len(timesheets)}")
    print()

    overall_pct, per_employee = kpi_task_completion_rate(tasks)
    print("KPI 2.1 Task Completion Rate (%) overall:", overall_pct)
    print(per_employee.merge(employees, left_on="maker_employee_id", right_on="employee_id", how="left")
          [["first_name", "last_name", "assigned", "completed", "completion_pct"]].to_string(index=False))
    print()

    on_time_pct, _ = kpi_on_time_completion_rate(tasks)
    print("KPI 2.2 On-time Completion Rate (%):", on_time_pct)
    print()

    avg_hours, by_priority = kpi_average_time_per_task(tasks, timesheets)
    print("KPI 2.3 Average Time per Task (Hours):", avg_hours)
    print("  By priority:")
    print(by_priority.to_string())
    print()

    overdue_count, overdue_rate, ageing = kpi_overdue_tasks(tasks, today)
    print("KPI 2.4 Overdue Tasks (Count):", overdue_count)
    print("KPI 2.4 Overdue Rate (%):", overdue_rate)
    print("  Ageing buckets:", ageing)
    print()

    team_avg = kpi_team_average_on_time_rate(tasks)
    print("KPI 2.5 Team Average On-time Completion Rate (%):", team_avg)


def kpi_review_changes_requested_rate(engine, start_date, end_date):
    """KPI 2.NEW: % of task reviews in the period where the reviewer
    requested changes (decision = CHANGES_REQUESTED) instead of approving."""
    with engine.connect() as conn:
        reviews = pd.read_sql(text(
            "SELECT decision FROM task_reviews "
            "WHERE created_at::date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

    total_reviews = len(reviews)
    changes_requested_count = int((reviews["decision"] == "CHANGES_REQUESTED").sum()) if total_reviews else 0
    changes_requested_rate_pct = round(changes_requested_count / total_reviews * 100, 2) if total_reviews else 0.0

    return {
        "total_reviews": total_reviews,
        "changes_requested_count": changes_requested_count,
        "changes_requested_rate_pct": changes_requested_rate_pct,
    }
