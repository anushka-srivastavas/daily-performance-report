"""Dimension 3: Client & Engagement Productivity
Covers KPI 3.1 (Total/Top Client Hours), 3.2 (Top Service Time Share),
3.3 (Average Completion Time + Within-estimate Rate),
3.4 (Open Pending Items + Average Pending Age).
"""
import pandas as pd
from sqlalchemy import text


def get_client_hours(engine, start_date, end_date):
    """KPI 3.1: timesheet hours grouped by client and by employee within
    each client. Entries with no client_id are labelled 'Internal work'."""
    with engine.connect() as conn:
        df = pd.read_sql(text(
            "SELECT t.employee_id, t.client_id, c.trade_name, t.approx_minutes "
            "FROM timesheet_entries t "
            "LEFT JOIN clients c ON t.client_id = c.id "
            "WHERE t.work_date BETWEEN :start AND :end "
            "AND t.status IN ('SUBMITTED', 'REVIEWED')"
        ), conn, params={"start": start_date, "end": end_date})

    df["trade_name"] = df["trade_name"].fillna("Internal work")
    df["hours"] = df["approx_minutes"] / 60

    by_client = df.groupby("trade_name")["hours"].sum().sort_values(ascending=False)
    by_client_employee = df.groupby(["trade_name", "employee_id"])["hours"].sum().reset_index()

    total_client_hours = by_client.sum()
    top_client_hours = by_client.iloc[0] if not by_client.empty else 0.0

    return {
        "by_client": by_client,
        "by_client_employee": by_client_employee,
        "total_client_hours": round(total_client_hours, 2),
        "top_client_hours": round(top_client_hours, 2),
    }


def get_service_time_share(engine, start_date, end_date):
    """KPI 3.2: timesheet hours grouped by service and by work type,
    each shown as a % of total."""
    with engine.connect() as conn:
        df = pd.read_sql(text(
            "SELECT t.client_service_id, t.work_type_id, t.approx_minutes, "
            "s.name AS service_name, wt.name AS work_type_name "
            "FROM timesheet_entries t "
            "LEFT JOIN client_services cs ON t.client_service_id = cs.id "
            "LEFT JOIN services s ON cs.service_id = s.id "
            "LEFT JOIN work_types wt ON t.work_type_id = wt.id "
            "WHERE t.work_date BETWEEN :start AND :end "
            "AND t.status IN ('SUBMITTED', 'REVIEWED')"
        ), conn, params={"start": start_date, "end": end_date})

    df["service_name"] = df["service_name"].fillna("Not linked to a service")
    df["work_type_name"] = df["work_type_name"].fillna("Not specified")
    df["hours"] = df["approx_minutes"] / 60

    total_hours = df["hours"].sum()
    by_service = df.groupby("service_name")["hours"].sum().sort_values(ascending=False)
    by_work_type = df.groupby("work_type_name")["hours"].sum().sort_values(ascending=False)

    by_service_pct = (by_service / total_hours * 100).round(2) if total_hours else by_service
    by_work_type_pct = (by_work_type / total_hours * 100).round(2) if total_hours else by_work_type

    top_service_share = by_service_pct.iloc[0] if not by_service_pct.empty else 0.0

    return {
        "by_service_pct": by_service_pct,
        "by_work_type_pct": by_work_type_pct,
        "top_service_share_pct": top_service_share,
    }


def get_engagement_completion_time(engine):
    """KPI 3.3: for completed client_services, days taken = completed_at
    - start_date, compared with services.estimated_duration_days.
    Only closed engagements with both dates filled are counted."""
    with engine.connect() as conn:
        df = pd.read_sql(text(
            "SELECT cs.id AS client_service_id, cs.start_date, cs.completed_at, "
            "s.name AS service_name, s.estimated_duration_days "
            "FROM client_services cs "
            "JOIN services s ON cs.service_id = s.id "
            "WHERE cs.status = 'COMPLETED' "
            "AND cs.start_date IS NOT NULL AND cs.completed_at IS NOT NULL"
        ), conn)

    if df.empty:
        return {"average_days": 0.0, "within_estimate_rate_pct": 0.0, "count": 0}

    df["start_date"] = pd.to_datetime(df["start_date"])
    df["completed_at"] = pd.to_datetime(df["completed_at"]).dt.tz_localize(None)
    df["days_taken"] = (df["completed_at"] - df["start_date"]).dt.days

    average_days = round(df["days_taken"].mean(), 2)

    with_estimate = df[df["estimated_duration_days"].notna()]
    if not with_estimate.empty:
        within = with_estimate["days_taken"] <= with_estimate["estimated_duration_days"]
        within_rate = round(within.sum() / len(with_estimate) * 100, 2)
    else:
        within_rate = 0.0

    return {
        "average_days": average_days,
        "within_estimate_rate_pct": within_rate,
        "count": len(df),
    }


def get_pending_work(engine, as_of_date):
    """KPI 3.4: open pending items (status not CLOSED), grouped by
    pending_with (CLIENT vs TEAM_MEMBER), with age = today - requested_on."""
    with engine.connect() as conn:
        df = pd.read_sql(text(
            "SELECT id, category, pending_with, status, client_id, "
            "requested_on, due_by "
            "FROM pending_items WHERE status != 'CLOSED'"
        ), conn)

    if df.empty:
        return {"open_count": 0, "average_age_days": 0.0, "by_pending_with": {}}

    df["requested_on"] = pd.to_datetime(df["requested_on"])
    as_of = pd.Timestamp(as_of_date)
    df["age_days"] = (as_of - df["requested_on"]).dt.days

    open_count = len(df)
    average_age = round(df["age_days"].mean(), 2)
    by_pending_with = df["pending_with"].value_counts().to_dict()

    return {
        "open_count": open_count,
        "average_age_days": average_age,
        "by_pending_with": by_pending_with,
    }


if __name__ == "__main__":
    import os
    from sqlalchemy import create_engine
    from dotenv import load_dotenv
    import datetime

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    engine = create_engine(os.environ["DATABASE_URL"])

    today = datetime.date.today()
    start = today.replace(day=1)

    print("--- KPI 3.1 Client Hours ---")
    ch = get_client_hours(engine, start, today)
    print("Total Client Hours:", ch["total_client_hours"])
    print("Top Client Hours:", ch["top_client_hours"])
    print(ch["by_client"].to_string())
    print()

    print("--- KPI 3.2 Service Time Share ---")
    sts = get_service_time_share(engine, start, today)
    print("Top Service Time Share (%):", sts["top_service_share_pct"])
    print(sts["by_service_pct"].to_string())
    print()

    print("--- KPI 3.3 Engagement Completion Time ---")
    ect = get_engagement_completion_time(engine)
    print(ect)
    print()

    print("--- KPI 3.4 Pending Work and Delays ---")
    pw = get_pending_work(engine, today)
    print(pw)
