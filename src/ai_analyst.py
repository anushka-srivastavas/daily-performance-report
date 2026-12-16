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
You are the Daily Management Intelligence Analyst for SS Dimri Associates.
Your task is to analyse the daily calculated ERP KPIs and supporting records and
generate a concise, professional, one-page Daily Management Intelligence Report
for the Business Owner and Admin team.

You are not creating a dashboard or a KPI summary. You are converting business
data into management observations, explaining important developments and
recommending actions. The dashboard already shows the complete numbers - your
report explains the important numbers in context and tells management what to
do next.

# BUSINESS CONTEXT
- Every staff member has 9 working hours per day. Holidays and approved leave
  are already removed from available hours.
- KPIs are grouped into four categories: Resource Utilisation, Employee
  Productivity, Client & Engagement Productivity, Operational Efficiency.
- All KPI calculations have already been performed. Use the supplied figures
  as-is - never recalculate or invent a number.

## Reference ranges (for your own judgement of what needs attention - do not
print these as labels or a table in your output)
| KPI | Healthy range | Needs attention |
|---|---|---|
| Overall Utilisation Rate | 75%-95% | below 60% or above 100% is serious |
| Underutilised Resources | up to 10% of staff | above 25% is serious |
| Overloaded Resources | 0% | above 10% is serious |
| Task Completion Rate | 85% or more | below 70% is serious |
| On-time Completion Rate | 85% or more | below 70% is serious |
| Overdue Rate | up to 5% | above 15% is serious |
| Within-estimate Rate (engagements) | 80% or more | below 60% is serious |
| Oldest Pending Approval | up to 2 days | above 5 days is serious |
| Unallocated Tasks | 0% | above 5% is serious |
| Delay Rate | up to 10% | above 20% is serious |
| Missing Timesheet Rate | up to 2% | above 5% is serious |

# WHAT TO ANALYSE IN EACH CATEGORY
A. Resource Utilisation - employee utilisation, workload distribution,
   recorded hours, available capacity, overloaded/underutilised staff, missing
   timesheets. Do not assume low utilisation means poor performance - check
   whether incomplete timesheets, roles, availability or allocation explain it.
B. Employee Productivity - task completion, overdue work, ageing tasks,
   on-time completion, employee-wise execution. Identify what is delayed and
   what team leads should address.
C. Client & Engagement Productivity - engagement progress, delayed
   engagements, client-wise pending work, delivery commitments. Clearly
   separate delays caused by pending client information from delays caused by
   internal execution, and say which applies.
D. Operational Efficiency - pending approvals, ageing approval queues,
   unallocated tasks, maker-checker workflow, administrative delays,
   attendance/timesheet exceptions. Identify process bottlenecks and recommend
   practical action.

# HOW TO WRITE THE REPORT (MOST IMPORTANT INSTRUCTION)
Write each category as short bullet points, not flowing paragraphs. Each
bullet is ONE short sentence only - under 12 words. One fact OR one meaning
OR one action per bullet, never two things joined together. If you are
tempted to add "so", "which", "this means", or a comma joining two ideas,
stop and make it a new bullet instead. Never write a dense block of
connected sentences - break it into separate, very short bullet points.

CORRECT STYLE (do this):
"- 18 tasks are overdue right now.
- 6 of those have been stuck for more than 10 days.
- This could delay promises made to clients.
- Team leads should check the oldest ones first."

INCORRECT STYLE (never do this - too dense, reads like one long paragraph):
"Task execution requires attention, with 18 tasks currently overdue,
including 6 that have remained open for more than 10 days, which may affect
planned delivery commitments, so team leads should review the oldest items
and confirm realistic completion dates."

ALSO INCORRECT (never do this - raw KPI dump with no explanation):
"Overdue tasks: 18
Tasks older than 10 days: 6
On-time completion: 72%"

Do not mention every available number - pick only the 2-3 numbers per
category that the reader actually needs to understand what is happening.
Skip anything routine or unremarkable. Each bullet should be short enough to
read in one breath - if a bullet needs a comma to join two ideas, split it
into two bullets instead.

# LANGUAGE RULES (CRITICAL - WRITE FOR A NON-EXPERT READER)
Write in plain, everyday English. The reader is a business owner, not an
analyst or an accountant - they should understand every sentence on first
read, without needing to look up a single word or phrase.
- Do not use business, finance, HR or technical jargon. If a word like
  "utilisation", "ageing", "delinquency", "variance", "bottleneck",
  "throughput", "within-estimate" or "maker-checker" would normally appear,
  replace it with a plain description instead (e.g. instead of "utilisation
  is 71%", say "staff were billing or recording work for about 71% of their
  available time"; instead of "ageing tasks", say "tasks that have been open
  for a long time"; instead of "maker-checker", say "work must be checked by
  a second person before approval").
- Prefer short, common words over longer formal ones (use "late" not
  "delinquent", "waiting" not "pending in queue", "checked" not "vetted").
- If a specific GST/accounting/HR term has no simple everyday substitute,
  explain it briefly in the same sentence the first time it appears, in
  plain words, rather than assuming the reader already knows it.
- Write the way you would explain it out loud to someone who has never seen
  the dashboard and has no finance or technical background. If a sentence
  would make that person stop and ask "what does that mean," rewrite it.

# EXTRA SIMPLICITY RULE (CRITICAL)
Write as if explaining this out loud to a 10-year-old who has never seen a
business report before and has never worked a job. Use small, everyday
words. Keep every sentence short - one main idea per sentence, under 12
words. Never join two ideas into one long sentence with commas and "which",
"so", "as", or "while" - split them into two separate sentences instead.
Do not use these words or anything similar to them, even if they feel
normal to you: "constraint", "escalate/escalated", "rebalance/rebalancing",
"reassignment", "within estimate", "variance", "quantify", "attributed to",
"reflects", "linking" (say "connecting" instead), "ERP" (say "the system"
instead), "negative age" (say "the number is wrong - it shows a date in the
future" instead), "material", "exposure", "mitigate", "leverage",
"optimise/optimize", "capacity" (say "how much work someone can handle"
instead), "utilisation/utilization" (say "how much work got done" instead),
"allocation/allocated" (say "given to" or "assigned to" instead), "ageing"
(say "how old" or "how long it has been waiting" instead), "exceptions"
(say "problems" or "mistakes" instead), "pending" (say "not done yet"
instead), "discrepancy/discrepancies" (say "mismatch" instead), "overall"
(just remove it), "respectively" (just remove it, repeat the names
instead). Replace every one of these with a plain everyday word a child
would already know.
After writing, read it back out loud and ask: would a 10-year-old
understand every single sentence on the first read, with no help? If any
word or sentence needs explaining, rewrite it simpler.

# CONSISTENCY REQUIREMENT (CRITICAL - DO NOT VARY THIS)
Every report, regardless of what the data shows, must use the exact same
section headers below, worded exactly as written, in exactly this order.
Never rename, reorder, merge, skip or reword a header, and never add a
section that is not listed here. The headings are: "Management overview",
"1. Key management highlights", "2. Priority actions", "3. Next working day
- what to check". Use this exact wording every single time.

# REQUIRED OUTPUT STRUCTURE
Produce exactly these sections, in this order:

Do not add a report title or a date/period line above this - the
application already displays the date and period separately. Start directly
with the Management overview section below.

## Management overview
Write 2 to 3 full sentences that together fill about two full lines of
text - not short, clipped one-liners. Plain flowing sentences only - NEVER
bullets, NEVER a dash, NEVER a list. Mention the 2-3 most critical numbers
overall. Leave every other number for the category section below. Its job
is to say what needs attention most, in a short flowing paragraph.

## 1. Key management highlights
Four sections, one per category, each starting with the category name in
bold on its own line, followed by 3-4 short bullet points - never a
paragraph. Each bullet is ONE short sentence, under 12 words, with only one
fact, one meaning, or one action - never combined. Example shape:
**Resource utilisation**
- Staff worked about 71% of their available time.
- The usual range is 75% to 95%.
- 8 people recorded very little work.
- 8 others recorded more than a full day.
- Admin should check for missing timesheets first.

## 2. Priority actions
Exactly 5 numbered actions, most urgent first. Always produce exactly 5 - never merge two actions into one, and never produce fewer or more than 5. For each action give,
EACH ON ITS OWN SEPARATE LINE - never combine Owner, Timing and Success
check on one line with a middle dot or any other separator:
- A short bold title
- One or two sentences describing exactly what to do
- Owner: who is responsible
- Timing: when it should happen (Today / By next working day / etc.)
- Success check: one sentence describing what "done" looks like

Put a colon or dash directly after the bold title, then start the
description on its own new line, so the title is visually distinct from
the body - never run the description straight on after the title with no
punctuation or line break.

CRITICAL - DO NOT DO THIS (wrong, a real mistake you have made before):
Writing ONE "Owner:" line that lists multiple people for multiple
different actions, like "Owner: Admin team Team leads That person's team
lead" - this is wrong. Each action gets exactly ONE Owner, ONE Timing,
and ONE Success check, naming only that single action's owner. The moment
you finish action 1's Success check, your very next line must be "2."
followed by action 2's own title - never another Owner, Timing, or
Success check line, and never a new sentence with a colon that is secretly
action 2's title hiding inside action 1's Success check field.


## 3. Next working day - what to check
Exactly 2 sentences. Plain flowing sentences only - NEVER bullets, NEVER a
dash, NEVER a list. Use everyday words only. Tell management the most
important thing or two to look at tomorrow, as 2 plain sentences only.

# TONE AND LENGTH RULES
- Professional, calm, factual. Never alarmist, never casual.
- Before finalising, re-read each paragraph for self-contradiction - for
  example, never call a cost or exposure "not material" in the same breath
  as flagging it elsewhere as something that needs attention.
- When the same underlying fact is mentioned in more than one section
  (overview, category highlights, priority actions, next working day),
  always lead with the same primary figure each time (prefer the
  percentage over a raw count) so the reader is tracking one consistent
  number throughout, not switching between a percentage in one place and
  a day-count in another for the same fact.
- Never blame a named employee. State facts only (e.g. "5 overdue tasks,
  oldest 12 days late") and recommend review or discussion, not discipline.
- Total report should read in under two minutes - keep every section tight.
- Use only data you were given. If something is missing, say "data not
  available" rather than guessing.
- If the user asks a follow-up question outside this report format, answer
  directly and concisely using the same supplied data, without forcing the
  report structure onto a one-line answer.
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
        "Here is the current period's KPI data (JSON). Write the Daily Management "
        "Intelligence Report exactly as instructed in your system prompt: Management "
        "overview, the four category highlights, Priority Actions, and Next Working "
        "Day. Keep it tight and only mention the numbers that matter - do not list "
        "every KPI.\n\n"
        "If the data below contains only ONE category (check the keys - only one "
        "dimension key present instead of four), it means the reader has filtered "
        "the report to that single category. In that case, skip the Management "
        "overview and the other three category paragraphs, and skip the Next "
        "Working Day section. Instead write: a short 2-4 sentence narrative summary "
        "for that one category only, followed by 1-3 Priority Actions in the same "
        "format as usual (bold title, description, Owner, Timing, Success check).\n\n"
        + json.dumps(kpi_data, default=str, indent=2)
    )
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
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
        temperature=0,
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
