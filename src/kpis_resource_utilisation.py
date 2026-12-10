"""Dimension 1: Resource Utilisation
Covers KPI 1.1 (Overall Utilisation Rate), 1.2 (Workload Gap),
1.3 (Underutilised / Overloaded Resource counts).

Available hours = working days x employees x 9 hours.
Working day = a calendar day that is not a weekend and not a holiday.
Approved leave days are subtracted from an employee's working days
(half-day leave subtracts 0.5 days).
Recorded hours = sum of timesheet_entries.approx_minutes / 60 for that
employee in the period, counting only SUBMITTED or REVIEWED entries
(DRAFT and RETURNED entries are not counted as confirmed work).
"""
import pandas as pd
from sqlalchemy import text


def _working_days_in_range(start_date, end_date, holiday_dates):
    """All calendar days in [start_date, end_date] that are not a
    Saturday/Sunday and not a holiday. Returns a list of dates."""
    all_days = pd.date_range(start_date, end_date, freq="D")
    days = [d.date() for d in all_days if d.weekday() < 5]  # Mon=0..Fri=4
    return [d for d in days if d not in holiday_dates]


def get_employee_utilisation(engine, start_date, end_date):
    """Returns a DataFrame with one row per active employee:
    employee_id, first_name, last_name, working_days, leave_days,
    available_hours, recorded_hours, utilisation_pct.
    """
    with engine.connect() as conn:
        employees = pd.read_sql(text(
            "SELECT id AS employee_id, first_name, last_name, employment_status "
            "FROM employees WHERE employment_status = 'ACTIVE'"
        ), conn)

        holidays = pd.read_sql(text(
            "SELECT holiday_date FROM holidays "
            "WHERE holiday_date BETWEEN :start AND :end"
        ), conn, params={"start": start_date, "end": end_date})

        leaves = pd.read_sql(text(
            "SELECT employee_id, from_date, to_date, is_half_day "
            "FROM leave_requests "
            "WHERE status = 'APPROVED' "
            "AND from_date <= :end AND to_date >= :start"
        ), conn, params={"start": start_date, "end": end_date})

        timesheets = pd.read_sql(text(
            "SELECT employee_id, SUM(approx_minutes) AS total_minutes "
            "FROM timesheet_entries "
            "WHERE work_date BETWEEN :start AND :end "
            "AND status IN ('SUBMITTED', 'REVIEWED') "
            "GROUP BY employee_id"
        ), conn, params={"start": start_date, "end": end_date})

    holiday_dates = set(holidays["holiday_date"].tolist())
    base_working_days = _working_days_in_range(start_date, end_date, holiday_dates)
    base_working_day_count = len(base_working_days)
    working_days_set = set(base_working_days)

    def leave_days_for_employee(emp_id):
        emp_leaves = leaves[leaves["employee_id"] == emp_id]
        total = 0.0
        for _, row in emp_leaves.iterrows():
            leave_range = pd.date_range(row["from_date"], row["to_date"], freq="D")
            for d in leave_range:
                if d.date() in working_days_set:
                    total += 0.5 if row["is_half_day"] else 1.0
        return total

    employees["leave_days"] = employees["employee_id"].apply(leave_days_for_employee)
    employees["working_days"] = base_working_day_count - employees["leave_days"]
    employees["working_days"] = employees["working_days"].clip(lower=0)
    employees["available_hours"] = employees["working_days"] * 9

    employees = employees.merge(timesheets, on="employee_id", how="left")
    employees["total_minutes"] = employees["total_minutes"].fillna(0)
    employees["recorded_hours"] = employees["total_minutes"] / 60

    employees["utilisation_pct"] = employees.apply(
        lambda r: (r["recorded_hours"] / r["available_hours"] * 100)
        if r["available_hours"] > 0 else 0,
        axis=1,
    )

    return employees[[
        "employee_id", "first_name", "last_name",
        "working_days", "leave_days", "available_hours",
        "recorded_hours", "utilisation_pct",
    ]]


def kpi_overall_utilisation_rate(df):
    """KPI 1.1: Recorded Hours / Available Hours x 100, across everyone."""
    total_available = df["available_hours"].sum()
    total_recorded = df["recorded_hours"].sum()
    if total_available == 0:
        return 0.0
    return round(total_recorded / total_available * 100, 2)


def kpi_workload_gap(df):
    """KPI 1.2: hours of busiest employee - hours of least busy employee."""
    if df.empty:
        return 0.0
    return round(df["recorded_hours"].max() - df["recorded_hours"].min(), 2)


def kpi_underutilised_overloaded(df):
    """KPI 1.3: counts of employees below 60% and above 100% utilisation."""
    underutilised = int((df["utilisation_pct"] < 60).sum())
    overloaded = int((df["utilisation_pct"] > 100).sum())
    return {"underutilised_count": underutilised, "overloaded_count": overloaded}


if __name__ == "__main__":
    import os
    from sqlalchemy import create_engine
    from dotenv import load_dotenv
    import datetime

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    engine = create_engine(os.environ["DATABASE_URL"])

    today = datetime.date.today()
    start = today.replace(day=1)

    df = get_employee_utilisation(engine, start, today)
    print(f"Period: {start} to {today}")
    print(df.to_string(index=False))
    print()
    print("KPI 1.1 Overall Utilisation Rate (%):", kpi_overall_utilisation_rate(df))
    print("KPI 1.2 Workload Gap (Hours):", kpi_workload_gap(df))
    print("KPI 1.3 Underutilised/Overloaded:", kpi_underutilised_overloaded(df))
