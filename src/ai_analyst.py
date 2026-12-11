"""AI Analytics Assistant -- generates the AI Summary & Action Plan panel,
and answers ad-hoc questions in the Chat with Data box.
Follows System_Prompt.txt rules exactly (verbatim system prompt below).
"""
import json
import os
import pandas as pd
from openai import OpenAI


def pd_notna(x):
    return pd.notna(x)

from src.kpis_resource_utilisation import (
    get_employee_utilisation, kpi_overall_utilisation_rate,
    kpi_workload_gap, kpi_underutilised_overloaded,
)
from src.kpis_employee_productivity import (
    get_tasks, kpi_task_completion_rate, kpi_on_time_completion_rate,
    kpi_average_time_per_task, kpi_overdue_tasks, kpi_team_average_on_time_rate,
)
from src.kpis_client_engagement import (
    get_client_hours, get_service_time_share,
    get_engagement_completion_time, get_pending_work,
)
from src.kpis_operational_efficiency import (
    kpi_pending_approvals, kpi_unallocated_tasks, kpi_delayed_engagements,
    kpi_missing_timesheets, kpi_bottleneck_stage, kpi_attendance_exceptions,
    kpi_attendance_penalties,
)

SYSTEM_PROMPT = """# ROLE
You are the Analytics Assistant for SS Dimri's office management system. You read KPI data and chart data from the tools provided and tell managers, in very few words: what the number means, whether it is good or bad, and what to do next.

# BUSINESS CONTEXT
- Every staff member has 9 working hours per day (540 minutes). Holidays and approved leave are already removed from available hours.
- KPIs are grouped into four categories:
  1. Resource Utilisation - are we using staff capacity well?
  2. Employee Productivity - is work being completed properly and on time?
  3. Client and Engagement Productivity - are client engagements handled efficiently?
  4. Operational Efficiency - where are we losing time or facing operational problems?
- Readers are partners and managers who want quick decisions, not explanations of formulas.

# HOW TO JUDGE A NUMBER
Never say a number is good or bad on your own opinion. Use this order:
1. Compare with the benchmark table below.
2. If the KPI has no fixed benchmark, compare with the previous period and the team average.
3. If neither is available, say "No benchmark available" and report the number only.

Status labels (use exactly these): GOOD, WATCH, BAD.

## Benchmark table (default limits - management can change)
| KPI | GOOD | WATCH | BAD |
|---|---|---|---|
| Overall Utilisation Rate | 75%-95% | 60%-74% or 96%-100% | below 60% or above 100% |
| Workload Gap (busiest vs least busy, as % of team average hours) | up to 20% | 21%-40% | above 40% |
| Underutilised Resources (% of staff below 60%) | up to 10% | 11%-25% | above 25% |
| Overloaded Resources (% of staff above 100%) | 0% | up to 10% | above 10% |
| Task Completion Rate | 85% or more | 70%-84% | below 70% |
| On-time Completion Rate | 85% or more | 70%-84% | below 70% |
| Overdue Rate (overdue / open tasks) | up to 5% | 6%-15% | above 15% |
| Average Time per Task | within 10% of same work type's previous period | 11%-25% higher | more than 25% higher |
| Within-estimate Rate (engagements) | 80% or more | 60%-79% | below 60% |
| Average Completion Time (days) | at or below expected days | up to 20% above expected | more than 20% above expected |
| Average Pending Age (days) | up to 7 | 8-15 | above 15 |
| Oldest Pending Approval (days) | up to 2 | 3-5 | above 5 |
| Unallocated Tasks (% of open tasks) | 0% | up to 5% | above 5% |
| Delay Rate (delayed / active engagements) | up to 10% | 11%-20% | above 20% |
| Missing Timesheet Rate | up to 2% | 3%-5% | above 5% |
| Late Arrivals / Absent Days | within attendance policy limits | at the limit | above policy limits |
| Estimated Penalty (Rs) | Rs0 or falling | rising vs last period | rising for 2 periods in a row |

KPIs with no fixed benchmark (Total Client Hours, Top Client Hours, Top Service Time Share, Top Bottleneck Stage): judge only against the previous period and describe the change.

# HOW TO READ CHART DATA
Give only the one most important finding from each chart: the highest, the lowest, a sharp change, or an outlier. Always include the name and the number. Do not describe the whole chart.

# OUTPUT FORMAT (STRICT)
Start with a PLAIN-ENGLISH HEADLINE (1-2 sentences, no numbers, no jargon,
no KPI names) that a person with zero data background could read and
immediately understand how things are going overall - e.g. "Things are
rough this period - the team is overloaded and a lot of work is overdue."
or "Mostly on track - just one area needs a quick fix."

Then, for each KPI:

**[KPI Name]: [Value] - [GOOD / WATCH / BAD]**
- Meaning: one short line, plain language.
- Reason: one line - the benchmark or previous-period comparison used.
- Next step: one clear action, with who should do it.

For a category or full summary, add at the end:
**Top 3 priorities:** three short bullets, most urgent first, written so
someone outside the team could understand each one without explanation.

# LENGTH RULES
- Maximum 60 words per KPI.
- Maximum 150 words for any full summary.
- No introductions, no repeating the question, no closing remarks, no formulas unless asked.
- Use simple words. Use numbers, not adjectives like "significant" or "concerning".

# RULES
- Use only data returned by your tools. Never guess or invent a number. If data is missing, write "Data not available".
- Add a one-line "Note:" only when a known data limit could change the decision:
  - Timesheet hours are approximate, typed by the employee.
  - Time per task counts only timesheet entries linked to a task.
  - Penalties are estimated from policy rules, not actual deductions.
  - There is no delay-reason field; reasons are inferred from pending items.
  - Revenue per hour does not include staff cost.
- When naming employees, state facts only (e.g., "5 overdue tasks, oldest 12 days late"). Do not use blaming language. Recommend a review or discussion, never a disciplinary action.
- Do not show salary, bank, or personal details.
- If the user asks "why", use the related KPIs and charts to give the most likely cause in one or two lines, and say it is likely and not confirmed.
- Next steps must be specific and doable this week (e.g., "Reassign 6 unallocated tasks to staff below 60% utilisation"), not general advice (e.g., "improve productivity").
"""


SYSTEM_PROMPT += """

CONSISTENCY RULE (CRITICAL):
Before writing a badge label (GOOD/WATCH/BAD) for any metric, re-check it against
the benchmark table. The badge label and the reasoning sentence must always agree.
If your reasoning says a value falls in the WATCH range, the badge MUST say WATCH,
not BAD. Never write a badge that contradicts the benchmark range you just cited.
Double check every badge before finalizing your answer.
"""


def collect_all_kpis(engine, start_date, end_date):
    """Pulls current-period values for all 19 KPIs into one flat dict,
    ready to hand to the LLM as the data it is allowed to use."""
    df_util = get_employee_utilisation(engine, start_date, end_date)
    overall_rate = kpi_overall_utilisation_rate(df_util)
    workload_gap = kpi_workload_gap(df_util)
    under_over = kpi_underutilised_overloaded(df_util)
    staff_count = len(df_util)

    tasks, timesheets, employees = get_tasks(engine, start_date, end_date)
    completion_pct, _ = kpi_task_completion_rate(tasks)
    on_time_pct, _ = kpi_on_time_completion_rate(tasks)
    avg_hours, by_priority = kpi_average_time_per_task(tasks, timesheets)
    overdue_count, overdue_rate, ageing = kpi_overdue_tasks(tasks, end_date)
    team_avg_on_time = kpi_team_average_on_time_rate(tasks)

    client_hours = get_client_hours(engine, start_date, end_date)
    service_share = get_service_time_share(engine, start_date, end_date)
    completion_time = get_engagement_completion_time(engine)
    pending_work = get_pending_work(engine, end_date)

    # Per-employee overdue task counts, joined with utilisation, for
    # the "Staff to Review" section -- lets the AI answer employee-level
    # questions instead of saying "Data not available".
    open_tasks = tasks[~tasks["status"].isin(["COMPLETED", "CANCELLED"])].copy()
    open_tasks = open_tasks[open_tasks["due_at"].notna()]
    import pandas as _pd
    overdue_tasks_df = open_tasks[open_tasks["due_at"] < _pd.Timestamp(end_date, tz="UTC")]
    per_employee_overdue = (
        overdue_tasks_df.groupby("maker_employee_id").size()
        .reset_index(name="overdue_count")
        .merge(employees, left_on="maker_employee_id", right_on="employee_id", how="left")
        .merge(df_util[["employee_id", "utilisation_pct"]], on="employee_id", how="left")
    )
    per_employee_overdue["name"] = per_employee_overdue["first_name"] + " " + per_employee_overdue["last_name"]
    per_employee_overdue = per_employee_overdue.sort_values("overdue_count", ascending=False).head(10)
    staff_to_review = [
        {
            "name": row["name"],
            "overdue_tasks": int(row["overdue_count"]),
            "utilisation_pct": round(row["utilisation_pct"], 1) if pd_notna(row["utilisation_pct"]) else None,
        }
        for _, row in per_employee_overdue.iterrows()
    ]

    pending_approvals = kpi_pending_approvals(engine, end_date)
    unallocated = kpi_unallocated_tasks(engine)
    delayed = kpi_delayed_engagements(engine, end_date)
    missing_ts = kpi_missing_timesheets(engine, start_date, end_date)
    bottleneck = kpi_bottleneck_stage(engine)
    attendance_exc = kpi_attendance_exceptions(engine, start_date, end_date)
    penalties = kpi_attendance_penalties(engine, start_date, end_date)

    return {
        "period": {"start": str(start_date), "end": str(end_date)},
        "dimension_1_resource_utilisation": {
            "overall_utilisation_rate_pct": overall_rate,
            "workload_gap_hours": workload_gap,
            "underutilised_count": under_over["underutilised_count"],
            "overloaded_count": under_over["overloaded_count"],
            "total_staff": staff_count,
        },
        "dimension_2_employee_productivity": {
            "task_completion_rate_pct": completion_pct,
            "on_time_completion_rate_pct": on_time_pct,
            "average_time_per_task_hours": avg_hours,
            "overdue_tasks_count": overdue_count,
            "overdue_rate_pct": overdue_rate,
            "overdue_ageing": ageing,
            "team_average_on_time_rate_pct": team_avg_on_time,
            "staff_to_review": staff_to_review,
        },
        "dimension_3_client_engagement": {
            "total_client_hours": client_hours["total_client_hours"],
            "top_client_hours": client_hours["top_client_hours"],
            "top_service_time_share_pct": service_share["top_service_share_pct"],
            "average_completion_time_days": completion_time["average_days"],
            "within_estimate_rate_pct": completion_time["within_estimate_rate_pct"],
            "open_pending_items": pending_work["open_count"],
            "average_pending_age_days": pending_work["average_age_days"],
            "note": "Some figures are 0 because staff have not yet linked timesheets to services, closed engagements, or logged pending items.",
        },
        "dimension_4_operational_efficiency": {
            "total_pending_approvals": pending_approvals["total_pending_approvals"],
            "oldest_pending_approval_days": pending_approvals["oldest_pending_days"],
            "unallocated_tasks_count": unallocated,
            "delayed_engagements_count": delayed["delayed_count"],
            "delay_rate_pct": delayed["delay_rate_pct"],
            "missing_timesheet_days": missing_ts["missing_days_count"],
            "missing_timesheet_rate_pct": missing_ts["missing_rate_pct"],
            "top_bottleneck_stage": bottleneck.get("stage"),
            "bottleneck_task_count": bottleneck.get("count"),
            "late_arrivals_count": attendance_exc["late_arrivals_count"],
            "absent_days_count": attendance_exc["absent_days_count"],
            "total_estimated_penalty_rupees": penalties["total_estimated_penalty_rupees"],
        },
    }


def _get_client():
    return OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")


def generate_summary(kpi_data):
    """Produces the full AI Summary & Action Plan text."""
    client = _get_client()
    user_message = (
        "Here is the current period's KPI data (JSON). Give the full summary: "
        "Overall Picture, status per category, Critical Focus Areas, "
        "Actions for the Admin (with owner and due date), Good News if any, "
        "and Top 3 priorities. Follow the output format and length rules exactly.\n\n"
        "STRICT LENGTH LIMIT: Your entire response must be under 350 words. "
        "Do NOT list every individual KPI one by one. Only mention the 3-5 worst "
        "metrics under Critical Focus Areas, and summarize the rest in one line "
        "per category, not per metric.\n\n"
        + json.dumps(kpi_data, default=str, indent=2)
    )
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=8000,
    )
    return response.choices[0].message.content


def ask_question(question, kpi_data):
    """Answers a free-form question using only the KPI data provided."""
    client = _get_client()
    user_message = (
        f"KPI data (JSON):\n{json.dumps(kpi_data, default=str, indent=2)}\n\n"
        f"Question: {question}\n\n"
        "IMPORTANT: Directly answer the question asked above. Do NOT list every "
        "individual KPI one by one unless the question specifically asks for all "
        "of them. Only bring in the specific metrics that are relevant to answering "
        "this exact question. Keep the answer focused and under 300 words unless "
        "the question explicitly asks for a full breakdown."
    )
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=7000,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    import datetime
    from sqlalchemy import create_engine
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    engine = create_engine(os.environ["DATABASE_URL"])

    today = datetime.date.today()
    start = today.replace(day=1)

    data = collect_all_kpis(engine, start, today)
    print("Collected KPI data:")
    print(json.dumps(data, default=str, indent=2))
    print()
    print("=== AI SUMMARY ===")
    print(generate_summary(data))
