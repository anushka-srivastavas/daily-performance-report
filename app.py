"""SS Dimri Office ERP -- Daily Performance Report & AI Analytics Assistant
Streamlit dashboard. Run with: streamlit run app.py
"""
import datetime
import os

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

from src.kpis_resource_utilisation import (
    get_employee_utilisation, kpi_overall_utilisation_rate,
    kpi_workload_gap, kpi_underutilised_overloaded,
)
from src.kpis_employee_productivity import (
    get_tasks, kpi_task_completion_rate, kpi_on_time_completion_rate,
    kpi_average_time_per_task, kpi_overdue_tasks, kpi_team_average_on_time_rate,
    kpi_review_changes_requested_rate,
)
from src.kpis_client_engagement import (
    get_client_hours, get_service_time_share,
    get_engagement_completion_time, get_pending_work,
)
from src.kpis_operational_efficiency import (
    kpi_pending_approvals, kpi_unallocated_tasks, kpi_delayed_engagements,
    kpi_missing_timesheets, kpi_bottleneck_stage, kpi_attendance_exceptions,
    kpi_attendance_penalties, kpi_task_reassignment_rate,
)
from src.ai_analyst import collect_all_kpis, generate_summary, ask_question

@st.cache_data(ttl=14400, show_spinner=False)  # 4 hours -> ~6 calls/day max
def cached_generate_summary(scoped_data, _dim_choice, _start_d, _end_d):
    return generate_summary(scoped_data)

load_dotenv(os.path.join(os.getcwd(), ".env"))

# On Streamlit Cloud, secrets live in st.secrets, not os.environ.
# Copy them over so the rest of the code (which reads os.environ) works
# the same way locally and when deployed.
try:
    for key in ["DATABASE_URL", "GROQ_API_KEY", "JWT_SECRET"]:
        if key in st.secrets and key not in os.environ:
            os.environ[key] = st.secrets[key]
except Exception:
    pass  # no secrets.toml locally -- that's fine, .env already loaded

st.set_page_config(page_title="Daily Performance Report", layout="wide")

NAVY = "#0a1f44"
GOOD = "#BFE6CB"
WATCH = "#FCE2A8"
BAD = "#F4B8B8"
TREND = "#D7D9DD"
BADGE_COLORS = {"GOOD": GOOD, "WATCH": WATCH, "BAD": BAD, "TREND": TREND}

SHOW_CHAT = False  # flip to True to bring the chat box back
SHOW_GLANCE = False  # flip to True to bring the GOOD/WATCH/BAD strip back

SHOW_CHAT = False  # flip to True to bring the chat box back
SHOW_GLANCE = False  # flip to True to bring the GOOD/WATCH/BAD strip back
DIM_COLORS = {1: "#1e88a8", 2: "#2e7d4f", 3: "#c9741f", 4: "#6c4fa1"}

st.markdown(
    f"""
    <style>
    .block-container {{ padding-top: 1rem; max-width: 100%; }}
    .header-bar {{
        background-color: {NAVY}; padding: 30px 26px; border-radius: 8px;
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        text-align: center; margin-bottom: 18px;
    }}
    .header-bar h1 {{ color: white; margin:0; font-size: 34px; font-weight: 800; line-height: 1.1; }}
    .header-bar .date-line {{ color:#c3cbe0; font-size: 13px; margin-top: 2px; }}
    .filter-label {{ font-size: 12px; color: #888; font-weight: 600; margin-bottom: 2px; margin-top: 10px; }}
    .dim-header {{
        border-left: 6px solid var(--dim-color); background: #f7f8fb;
        padding: 8px 14px; border-radius: 4px; margin: 20px 0 10px 0;
        display: flex; justify-content: space-between; align-items: center;
    }}
    .dim-header h3 {{ margin: 0; font-size: 15px; color: #111; }}
    .dim-header span.q {{ font-size: 11px; color: #666; }}
    .kpi-card {{
        background: white; border-radius: 10px; padding: 14px 16px;
        border: 1px solid #e5e7eb; border-left: 5px solid var(--card-color, #0a1f44);
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        margin-bottom: 14px; height: 145px; overflow: hidden;
        display: flex; flex-direction: column; justify-content: space-between;
        transition: box-shadow 0.15s ease;
    }}
    .kpi-card:hover {{ box-shadow: 0 4px 10px rgba(0,0,0,0.10); }}
    .kpi-name {{ font-size: 12px; color: #555; font-weight: 600; display:flex; justify-content:space-between; align-items:flex-start; gap: 6px; line-height: 1.3; }}
    .kpi-name span:first-child {{ flex: 1; }}
    .kpi-value {{
        font-size: 26px; font-weight: 800; line-height: 1.2;
        background: linear-gradient(135deg, #0a1f44 0%, #2d4a8a 50%, #0a1f44 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; letter-spacing: 0.2px;
    }}
    .kpi-sub {{ font-size: 11px; color: #888; line-height: 1.3; }}
    .badge {{ font-size: 9.5px; font-weight: 700; padding: 2px 8px; border-radius: 10px; color: #2b2b2b; letter-spacing: 0.3px; }}
    .chart-card {{
        background: white; border-radius: 6px; padding: 8px 10px 2px 10px;
        border: 1px solid #e5e7eb; margin-bottom: 10px;
    }}
    .chart-title {{ font-size: 12px; font-weight: 600; color: #222; margin-bottom: 2px; }}
    .ai-panel {{ background-color: {NAVY}; border-radius: 8px; padding: 16px; color: white; max-height: 720px; overflow-y: auto; position: sticky; top: 16px; }}
    .ai-panel h3 {{ color: white; font-size: 15px; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        max-width: 820px; margin-left: auto; margin-right: auto;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(name, value, badge, sub_text="", accent_color="#0a1f44", delta=None):
    color = BADGE_COLORS.get(badge, TREND)
    delta_html = ""
    if delta is not None:
        arrow = "\u25b2" if delta > 0 else ("\u25bc" if delta < 0 else "\u2014")
        delta_html = f'<span style="font-size:12px; font-weight:800; color:#555; margin-left:8px;">{arrow} {abs(delta)}% vs last period</span>'
    st.markdown(
        f"""<div class="kpi-card" style="--card-color:{accent_color};">
            <div class="kpi-name"><span>{name}</span><span class="badge" style="background-color:{color};">{badge}</span></div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub_text}{delta_html}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_kpi_cards(cards, per_row=4):
    """cards is a list of dicts with keys: name, value, badge, sub_text (optional), delta (optional)."""
    for i in range(0, len(cards), per_row):
        row = cards[i:i + per_row]
        cols = st.columns(per_row)
        for col, card in zip(cols, row):
            with col:
                kpi_card(card["name"], card["value"], card["badge"], card.get("sub_text", ""), card["color"], card.get("delta"))


def chart_card(title, fig, height=230):
    fig.update_layout(height=height, margin=dict(t=10, b=10, l=10, r=10))
    st.markdown(f'<div class="chart-card"><div class="chart-title">{title}</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)


def dim_header(number, name, question, status, color):
    st.markdown(
        f"""<div class="dim-header" style="--dim-color:{color}; border-left-color:{color};">
            <h3>{number} {name} <span class="q">&nbsp;&nbsp;{question}</span></h3>
            <span class="badge" style="background-color:{BADGE_COLORS.get(status, TREND)};">Status: {status}</span>
        </div>""",
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_engine():
    return create_engine(os.environ["DATABASE_URL"])


today = datetime.date.today()
st.markdown(
    f"""<div class="header-bar">
        <h1>Daily Performance Report</h1>
        <div class="date-line">{today.strftime('%A, %d %B %Y')}</div>
    </div>""",
    unsafe_allow_html=True,
)

if "view" not in st.session_state:
    st.session_state["view"] = "report"

nav_col1, nav_col2, nav_spacer = st.columns([1.3, 1.3, 5.4])
with nav_col1:
    if st.button("AI Report", width='stretch', type=("primary" if st.session_state["view"] == "report" else "secondary")):
        st.session_state["view"] = "report"
        st.rerun()
with nav_col2:
    if st.button("Dashboard", width='stretch', type=("primary" if st.session_state["view"] == "dashboard" else "secondary")):
        st.session_state["view"] = "dashboard"
        st.rerun()

period_col, dim_col = st.columns([5, 2])
with period_col:
    st.markdown('<div class="filter-label">PERIOD</div>', unsafe_allow_html=True)
    period_choice = st.radio("Period", ["Today", "Yesterday", "This Week", "This Month", "Custom"], horizontal=True, label_visibility="collapsed")
with dim_col:
    st.markdown('<div class="filter-label">CATEGORY</div>', unsafe_allow_html=True)
    dimension_choice = st.selectbox(
        "",
        ["All", "Resource Utilisation", "Employee Productivity", "Client & Engagement", "Operational Efficiency"],
        label_visibility="collapsed",
    )

if period_choice == "Today":
    start_date, end_date = today, today
elif period_choice == "Yesterday":
    y = today - datetime.timedelta(days=1)
    start_date, end_date = y, y
elif period_choice == "This Week":
    start_date, end_date = today - datetime.timedelta(days=today.weekday()), today
elif period_choice == "This Month":
    start_date, end_date = today.replace(day=1), today
else:
    date_range = st.date_input("Custom range", value=(today.replace(day=1), today))
    start_date, end_date = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (today.replace(day=1), today)

_period_len_days = (end_date - start_date).days + 1
prev_end_date = start_date - datetime.timedelta(days=1)
prev_start_date = prev_end_date - datetime.timedelta(days=_period_len_days - 1)

def _pct_change(curr, prev):
    if prev in (None, 0) or curr is None:
        return None
    return round((curr - prev) / prev * 100, 1)

show_dim1 = dimension_choice in ["All", "Resource Utilisation"]
show_dim2 = dimension_choice in ["All", "Employee Productivity"]
show_dim3 = dimension_choice in ["All", "Client & Engagement"]
show_dim4 = dimension_choice in ["All", "Operational Efficiency"]

engine = get_engine()
def render_dashboard():
    # ================= Dimension 1 (4 KPIs) =================
    if show_dim1:
        df_util = get_employee_utilisation(engine, start_date, end_date)
        overall_rate = kpi_overall_utilisation_rate(df_util)
        workload_gap = kpi_workload_gap(df_util)
        under_over = kpi_underutilised_overloaded(df_util)
        staff_n = max(len(df_util), 1)
        under_pct = under_over["underutilised_count"] / staff_n * 100
        over_pct = under_over["overloaded_count"] / staff_n * 100
        dim1_status = "BAD" if under_pct > 25 or overall_rate < 60 else ("WATCH" if under_pct > 10 or overall_rate < 75 else "GOOD")

        df_util_prev = get_employee_utilisation(engine, prev_start_date, prev_end_date)
        overall_rate_prev = kpi_overall_utilisation_rate(df_util_prev) if len(df_util_prev) else None
        overall_rate_delta = _pct_change(overall_rate, overall_rate_prev)

        dim_header("1", "Resource Utilisation", "Are we using available employee capacity effectively?", dim1_status, DIM_COLORS[1])
        render_kpi_cards([
            {"name": "Overall Utilisation Rate", "value": f"{overall_rate}%", "badge": "WATCH" if not (75 <= overall_rate <= 95) else "GOOD", "sub_text": "of 9 hrs available", "color": DIM_COLORS[1], "delta": overall_rate_delta},
            {"name": "Workload Gap", "value": f"{workload_gap} hrs", "badge": "WATCH", "sub_text": "busiest vs least", "color": DIM_COLORS[1]},
            {"name": "Underutilised Resources", "value": f"{under_over['underutilised_count']} of {staff_n}", "badge": "BAD" if under_pct > 25 else "WATCH", "sub_text": f"{under_pct:.0f}% of staff", "color": DIM_COLORS[1]},
            {"name": "Overloaded Resources", "value": f"{under_over['overloaded_count']} of {staff_n}", "badge": "WATCH" if under_over['overloaded_count'] else "GOOD", "sub_text": f"{over_pct:.0f}% of staff", "color": DIM_COLORS[1]},
        ])

        c1, c2 = st.columns(2)
        with c1:
            df_plot = df_util.copy()
            df_plot["employee"] = df_plot["first_name"] + " " + df_plot["last_name"]
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Available", x=df_plot["employee"], y=df_plot["available_hours"], marker_color="#c9d4e8"))
            fig.add_trace(go.Bar(name="Recorded", x=df_plot["employee"], y=df_plot["recorded_hours"], marker_color=DIM_COLORS[1]))
            fig.update_layout(barmode="group", xaxis_tickangle=-45)
            chart_card("Available vs Recorded Hours", fig)
        with c2:
            fig = px.bar(df_plot, x="employee", y="utilisation_pct", color_discrete_sequence=[DIM_COLORS[1]])
            fig.add_hline(y=60, line_dash="dash", line_color=WATCH)
            fig.add_hline(y=100, line_dash="dash", line_color=BAD)
            fig.update_layout(xaxis_tickangle=-45)
            chart_card("Utilisation Rate vs Capacity Limits (%)", fig)

    # ================= Dimension 2 (6 KPIs) =================
    if show_dim2:
        tasks, timesheets, employees = get_tasks(engine, start_date, end_date)
        overall_completion, per_emp_completion = kpi_task_completion_rate(tasks)
        on_time_pct, _ = kpi_on_time_completion_rate(tasks)
        avg_hours, by_priority = kpi_average_time_per_task(tasks, timesheets)
        overdue_count, overdue_rate, ageing = kpi_overdue_tasks(tasks, end_date)
        team_avg_on_time = kpi_team_average_on_time_rate(tasks)
        review_stats = kpi_review_changes_requested_rate(engine, start_date, end_date)
        dim2_status = "BAD" if on_time_pct < 70 or overdue_rate > 15 else ("WATCH" if on_time_pct < 85 or overdue_rate > 5 else "GOOD")

        dim_header("2", "Employee Productivity", "Are employees completing their work effectively?", dim2_status, DIM_COLORS[2])
        render_kpi_cards([
            {"name": "Task Completion Rate", "value": f"{overall_completion}%", "badge": "WATCH" if overall_completion < 85 else "GOOD", "sub_text": "completed / assigned", "color": DIM_COLORS[2]},
            {"name": "On-time Completion Rate", "value": f"{on_time_pct}%", "badge": "BAD" if on_time_pct < 70 else ("WATCH" if on_time_pct < 85 else "GOOD"), "sub_text": "of finished tasks", "color": DIM_COLORS[2]},
            {"name": "Average Time per Task", "value": f"{avg_hours} hrs", "badge": "GOOD", "color": DIM_COLORS[2]},
            {"name": "Overdue Tasks", "value": overdue_count, "badge": "BAD" if overdue_rate > 15 else "WATCH", "sub_text": f"{overdue_rate}% of open tasks", "color": DIM_COLORS[2]},
            {"name": "Overdue Rate", "value": f"{overdue_rate}%", "badge": "BAD" if overdue_rate > 15 else ("WATCH" if overdue_rate > 5 else "GOOD"), "sub_text": "of open tasks", "color": DIM_COLORS[2]},
            {"name": "Team Avg On-time Rate", "value": f"{team_avg_on_time}%", "badge": "BAD" if team_avg_on_time < 70 else ("WATCH" if team_avg_on_time < 85 else "GOOD"), "color": DIM_COLORS[2]},
            {"name": "Review Changes-Requested Rate", "value": f"{review_stats['changes_requested_rate_pct']}%", "badge": "BAD" if review_stats["changes_requested_rate_pct"] > 30 else ("WATCH" if review_stats["changes_requested_rate_pct"] > 15 else "GOOD"), "sub_text": f"{review_stats['changes_requested_count']} of {review_stats['total_reviews']} reviews", "color": DIM_COLORS[2]},
        ])

        c1, c2 = st.columns(2)
        with c1:
            merged = per_emp_completion.merge(employees, left_on="maker_employee_id", right_on="employee_id", how="left")
            merged["employee"] = merged["first_name"] + " " + merged["last_name"]
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Assigned", x=merged["employee"], y=merged["assigned"], marker_color="#bcdfc9"))
            fig.add_trace(go.Bar(name="Completed", x=merged["employee"], y=merged["completed"], marker_color=DIM_COLORS[2]))
            fig.update_layout(barmode="group", xaxis_tickangle=-45)
            chart_card("Tasks Assigned vs Completed", fig)
        with c2:
            fig = px.bar(x=list(ageing.keys()), y=list(ageing.values()), color_discrete_sequence=[BAD])
            chart_card("Overdue Tasks by Ageing", fig)

    # ================= Dimension 3 (7 KPIs) =================
    if show_dim3:
        client_hours = get_client_hours(engine, start_date, end_date)
        service_share = get_service_time_share(engine, start_date, end_date)
        completion_time = get_engagement_completion_time(engine)
        pending_work = get_pending_work(engine, end_date)
        dim3_status = "WATCH"

        dim_header("3", "Client & Engagement Productivity", "Are client engagements being handled efficiently?", dim3_status, DIM_COLORS[3])
        render_kpi_cards([
            {"name": "Total Client Hours", "value": f"{client_hours['total_client_hours']} hrs", "badge": "TREND", "color": DIM_COLORS[3]},
            {"name": "Top Client Hours", "value": f"{client_hours['top_client_hours']} hrs", "badge": "TREND", "color": DIM_COLORS[3]},
            {"name": "Top Service Time Share", "value": f"{service_share['top_service_share_pct']}%", "badge": "TREND", "color": DIM_COLORS[3]},
            {"name": "Avg Completion Time", "value": f"{completion_time['average_days']} days", "badge": "TREND" if completion_time['count'] == 0 else "WATCH", "color": DIM_COLORS[3]},
            {"name": "Within-estimate Rate", "value": f"{completion_time['within_estimate_rate_pct']}%", "badge": "TREND" if completion_time['count'] == 0 else ("GOOD" if completion_time['within_estimate_rate_pct'] >= 80 else "WATCH"), "sub_text": "of closed engagements", "color": DIM_COLORS[3]},
            {"name": "Open Pending Items", "value": pending_work["open_count"], "badge": "TREND", "color": DIM_COLORS[3]},
            {"name": "Avg Pending Age", "value": f"{pending_work['average_age_days']} days", "badge": "WATCH", "color": DIM_COLORS[3]},
        ])

        c1, c2 = st.columns(2)
        with c1:
            top5 = client_hours["by_client"].head(5)
            top5_df = pd.DataFrame({"client": top5.index.astype(str), "hours": top5.values})
            fig = px.bar(top5_df, x="hours", y="client", orientation="h", color_discrete_sequence=[DIM_COLORS[3]])
            fig.update_layout(yaxis=dict(autorange="reversed"))
            chart_card("Top 5 Clients by Hours Spent", fig)
        with c2:
            if not service_share["by_service_pct"].empty:
                fig = px.pie(values=service_share["by_service_pct"].values, names=service_share["by_service_pct"].index, hole=0.55)
                chart_card("Time Spent by Service Type", fig)
            else:
                st.caption("No service-linked timesheet data yet.")

    # ================= Dimension 4 (11 KPIs) =================
    if show_dim4:
        pending_approvals = kpi_pending_approvals(engine, end_date)
        unallocated = kpi_unallocated_tasks(engine)
        delayed = kpi_delayed_engagements(engine, end_date)
        missing_ts = kpi_missing_timesheets(engine, start_date, end_date)
        missing_ts_prev = kpi_missing_timesheets(engine, prev_start_date, prev_end_date)
        missing_ts_delta = _pct_change(missing_ts["missing_rate_pct"], missing_ts_prev["missing_rate_pct"])
        bottleneck = kpi_bottleneck_stage(engine)
        attendance_exc = kpi_attendance_exceptions(engine, start_date, end_date)
        penalties = kpi_attendance_penalties(engine, start_date, end_date)
        reassignment = kpi_task_reassignment_rate(engine, start_date, end_date)
        dim4_status = "BAD" if missing_ts["missing_rate_pct"] > 5 or pending_approvals["oldest_pending_days"] > 5 else "WATCH"

        dim_header("4", "Operational Efficiency", "Where is the practice losing time or facing problems?", dim4_status, DIM_COLORS[4])
        render_kpi_cards([
            {"name": "Total Pending Approvals", "value": pending_approvals["total_pending_approvals"], "badge": "BAD" if pending_approvals["oldest_pending_days"] > 5 else "WATCH", "color": DIM_COLORS[4]},
            {"name": "Oldest Pending Approval", "value": f"{pending_approvals['oldest_pending_days']} days", "badge": "BAD" if pending_approvals['oldest_pending_days'] > 5 else ("WATCH" if pending_approvals['oldest_pending_days'] > 2 else "GOOD"), "color": DIM_COLORS[4]},
            {"name": "Unallocated Tasks", "value": unallocated, "badge": "BAD" if unallocated else "GOOD", "color": DIM_COLORS[4]},
            {"name": "Delayed Engagements", "value": delayed["delayed_count"], "badge": "WATCH" if delayed["delayed_count"] else "GOOD", "color": DIM_COLORS[4]},
            {"name": "Delay Rate", "value": f"{delayed['delay_rate_pct']}%", "badge": "BAD" if delayed['delay_rate_pct'] > 20 else ("WATCH" if delayed['delay_rate_pct'] > 10 else "GOOD"), "sub_text": "of active engagements", "color": DIM_COLORS[4]},
            {"name": "Missing Timesheet Days", "value": missing_ts["missing_days_count"], "badge": "BAD" if missing_ts["missing_rate_pct"] > 5 else "WATCH", "color": DIM_COLORS[4]},
            {"name": "Missing Timesheet Rate", "value": f"{missing_ts['missing_rate_pct']}%", "badge": "BAD" if missing_ts["missing_rate_pct"] > 5 else "WATCH", "color": DIM_COLORS[4], "delta": missing_ts_delta},
            {"name": "Task Reassignment Rate", "value": f"{reassignment['reassignment_rate_pct']}%", "badge": "BAD" if reassignment["reassignment_rate_pct"] > 20 else ("WATCH" if reassignment["reassignment_rate_pct"] > 10 else "GOOD"), "sub_text": f"{reassignment['reassigned_count']} of {reassignment['total_assigned_tasks']} tasks", "color": DIM_COLORS[4]},
            {"name": "Top Bottleneck Stage", "value": bottleneck.get("stage", "None"), "badge": "TREND", "sub_text": f"{bottleneck.get('count', 0)} tasks", "color": DIM_COLORS[4]},
            {"name": "Late Arrivals", "value": attendance_exc["late_arrivals_count"], "badge": "WATCH", "color": DIM_COLORS[4]},
            {"name": "Absent Days", "value": attendance_exc["absent_days_count"], "badge": "TREND", "color": DIM_COLORS[4]},
            {"name": "Total Estimated Penalty", "value": f"Rs {penalties['total_estimated_penalty_rupees']:,.0f}", "badge": "WATCH", "color": DIM_COLORS[4]},
        ])

        c1, c2 = st.columns(2)
        with c1:
            if "all_stages" in bottleneck:
                fig = px.bar(x=list(bottleneck["all_stages"].values()), y=list(bottleneck["all_stages"].keys()), orientation="h", color_discrete_sequence=[DIM_COLORS[4]])
                chart_card("Open Tasks by Workflow Stage", fig)
        with c2:
            fig = px.bar(x=["Late", "Absent"], y=[attendance_exc["late_arrivals_count"], attendance_exc["absent_days_count"]], color_discrete_sequence=[DIM_COLORS[4]])
            chart_card("Attendance Exceptions Summary", fig)


def render_ai_report():
    import re as _re

    st.markdown("## AI Summary & Action Plan")
    st.caption(f"Period: {start_date} to {end_date}  |  Category: {dimension_choice}")

    DIMENSION_KEY_MAP = {
        "Resource Utilisation": "dimension_1_resource_utilisation",
        "Employee Productivity": "dimension_2_employee_productivity",
        "Client & Engagement": "dimension_3_client_engagement",
        "Operational Efficiency": "dimension_4_operational_efficiency",
    }

    def filtered_for_summary(full_kpi_data, dim_choice):
        key = DIMENSION_KEY_MAP.get(dim_choice)
        if key is None:
            return full_kpi_data
        return {"period": full_kpi_data["period"], key: full_kpi_data[key]}

    cache_key = (str(start_date), str(end_date), dimension_choice)
    if st.session_state.get("kpi_cache_key") != cache_key:
        with st.spinner("Collecting KPI data..."):
            st.session_state["kpi_data_cache"] = collect_all_kpis(engine, start_date, end_date)
            st.session_state["kpi_cache_key"] = cache_key
        with st.spinner("AI is analysing..."):
            scoped_data = filtered_for_summary(st.session_state["kpi_data_cache"], dimension_choice)
            st.session_state["ai_summary_text"] = cached_generate_summary(scoped_data, dimension_choice, str(start_date), str(end_date))
            st.session_state["ai_summary_generated_at"] = datetime.datetime.now().strftime("%I:%M %p, %d %b %Y")

    kpi_data = st.session_state["kpi_data_cache"]

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    top_row = st.columns([1, 1, 2])
    with top_row[0]:
        if st.button("Regenerate AI Summary", width='stretch'):
            with st.spinner("AI is analysing..."):
                scoped_data = filtered_for_summary(kpi_data, dimension_choice)
                st.session_state["ai_summary_text"] = generate_summary(scoped_data)
                st.session_state["ai_summary_generated_at"] = datetime.datetime.now().strftime("%I:%M %p, %d %b %Y")
    with top_row[1]:
        if "ai_summary_text" in st.session_state:
            st.download_button(
                "Download Report",
                data=st.session_state["ai_summary_text"],
                file_name=f"AI_Report_{start_date}_to_{end_date}.txt",
                mime="text/plain",
                width='stretch',
            )
    with top_row[2]:
        if "ai_summary_generated_at" in st.session_state:
            st.caption(f"Last generated: {st.session_state['ai_summary_generated_at']}")

    if "ai_summary_text" in st.session_state:
        summary_text = st.session_state["ai_summary_text"]
        good_count = len(_re.findall(r"\bGOOD\b", summary_text))
        watch_count = len(_re.findall(r"\bWATCH\b", summary_text))
        bad_count = len(_re.findall(r"\bBAD\b", summary_text))

        if bad_count > 0:
            _banner_txt = "Overall: Needs urgent attention"
        elif watch_count > 0:
            _banner_txt = "Overall: Keep an eye on a few areas"
        else:
            _banner_txt = "Overall: On track"

        if SHOW_GLANCE:
            glance1, glance2, glance3 = st.columns(3)
            with glance1:
                st.markdown(
                    f'<div style="background-color:#BFE6CB; border-radius:10px; padding:14px; text-align:center;">'
                    f'<div style="font-size:32px; font-weight:900; color:#1a1a1a; letter-spacing:0.3px;">{good_count}</div>'
                    f'<div style="color:#1a1a1a; font-size:13px;">GOOD</div></div>',
                    unsafe_allow_html=True,
                )
            with glance2:
                st.markdown(
                    f'<div style="background-color:#FCE2A8; border-radius:10px; padding:14px; text-align:center;">'
                    f'<div style="font-size:32px; font-weight:900; color:#1a1a1a; letter-spacing:0.3px;">{watch_count}</div>'
                    f'<div style="color:#1a1a1a; font-size:13px;">WATCH</div></div>',
                    unsafe_allow_html=True,
                )
            with glance3:
                st.markdown(
                    f'<div style="background-color:#F4B8B8; border-radius:10px; padding:14px; text-align:center;">'
                    f'<div style="font-size:32px; font-weight:900; color:#1a1a1a; letter-spacing:0.3px;">{bad_count}</div>'
                    f'<div style="color:#1a1a1a; font-size:13px;">BAD</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("")

    st.markdown(
        '<style>'
        'div[data-testid="stVerticalBlockBorderWrapper"] h2 { margin-top:8px !important; margin-bottom:4px !important; }'
        'div[data-testid="stVerticalBlockBorderWrapper"] h3 { margin-top:4px !important; margin-bottom:4px !important; }'
        'div[data-testid="stVerticalBlockBorderWrapper"] p { margin-top:2px !important; margin-bottom:10px !important; }'
        '</style>',
        unsafe_allow_html=True,
    )
    report_box = st.container(border=True)
    with report_box:
        if "ai_summary_text" in st.session_state:
            def _highlight_numbers(text):
                num_style = 'font-weight:800; color:#0a1f44; background-color:#eef1fa; padding:0px 3px; border-radius:4px;'
                date_style = 'font-weight:800; color:#7a4b00; background-color:#fdf0d8; padding:0px 3px; border-radius:4px;'

                # Collapse any run of 3+ blank lines the AI leaves behind down to one blank line
                text = _re.sub(r'\n{3,}', '\n\n', text)

                # Safety net: if the AI still invents its own title/date line at the
                # top despite being told not to, strip it - the app already shows the
                # real period above the report.
                text = _re.sub(r'^#+\s*Daily Management Intelligence Report\s*\n+', '', text)
                text = _re.sub(r'^\*{0,2}Period:.*\n+', '', text, flags=_re.IGNORECASE)

                # Safety net: force a line break before Owner:/Timing:/Success
                # check: wherever they appear, however the AI punctuates around them.
                text = _re.sub(r'(?<!\n)\s*(Owner:)', r'\n\1', text)
                text = _re.sub(r'(?<!\n)\s*(Timing:)', r'\n\1', text)
                text = _re.sub(r'(?<!\n)\s*(Success check:)', r'\n\1', text)

                # Cleanup: collapse any double colon left behind by the title
                # separator above, regardless of which side added the extra one.
                text = _re.sub(r':{2,}', ':', text)

                # Force the action title onto its own line, separated from its body,
                # for numbered priority actions like "1. **Title** Body text..."
                text = _re.sub(r'(^\d+\.\s*\*\*[^*\n]+\*\*)\s*(?!:|-|\n)', r'\1:\n', text, flags=_re.MULTILINE)


                # If the AI wrote a category name as its own markdown heading
                # (### Resource utilisation) instead of bold inline text,
                # normalise it to plain "Label:" so the pill-box regex below catches it.
                category_names = (
                    "Resource utilisation|Resource Utilisation|"
                    "Employee productivity|Employee Productivity|"
                    "Client & engagement productivity|Client & Engagement Productivity|"
                    "Operational efficiency|Operational Efficiency"
                )
                text = _re.sub(
                    rf'^#{{1,6}}\s*\*{{0,2}}({category_names})\*{{0,2}}\s*:?\s*$',
                    r'**\1:**',
                    text,
                    flags=_re.MULTILINE,
                )

                # Full numeric ranges first (e.g. "75-95%" or "75\u201395%"), so we never
                # split a range into one highlighted number and one bare number.
                text = _re.sub(r'(\d+\.?\d*\s*[-\u2013]\s*\d+\.?\d*%)', rf'<span style="{num_style}">\1</span>', text)
                text = _re.sub(r'(\d+\.?\d*%)', rf'<span style="{num_style}">\1</span>', text)
                text = _re.sub(r'(\b\d+/\d+\b)', rf'<span style="{num_style}">\1</span>', text)
                text = _re.sub(r'(Rs\.?\s?[\d,]+(?:\.\d+)?|\u20b9\s?[\d,]+(?:\.\d+)?)', rf'<span style="{num_style}">\1</span>', text)
                text = _re.sub(r'(\b\d{4}-\d{2}-\d{2}\b)', rf'<span style="{date_style}">\1</span>', text)

                # Match each category loosely (DeepSeek varies "&" vs "and", and casing,
                # run to run) and always print it back with the same canonical label.
                category_patterns = [
                    (r'Resource utilisation', 'Resource utilisation'),
                    (r'Employee productivity', 'Employee productivity'),
                    (r'Client\s*(?:&|and)\s*engagement productivity', 'Client & engagement productivity'),
                    (r'Operational efficiency', 'Operational efficiency'),
                ]
                for pattern, canonical_label in category_patterns:
                    def _header_repl(m, canonical_label=canonical_label):
                        return (
                            f'<span style="font-weight:800; font-style:italic; color:#1565C0;">'
                            f'{canonical_label}:</span> '
                        )
                    text = _re.sub(
                        rf'\*{{0,2}}{pattern}\*{{0,2}}( \([^)]*\))?:',
                        _header_repl,
                        text,
                        flags=_re.IGNORECASE,
                    )

                # DeepSeek sometimes adds bold ** markers without closing them properly,
                # which shows up as literal stray asterisks. We do our own highlighting
                # above, so we don't need the model's bold markers at all - strip them.
                text = text.replace('**', '')

                # Tighten the gap right under the "## 1. Key management highlights" heading
                text = _re.sub(r'(## 1\. Key management highlights)\n+', r'\1\n', text)

                # Final cleanup, run last so nothing added above can reintroduce
                # a double colon: collapse any "::" down to one ":".
                text = _re.sub(r':{2,}', ':', text)

                return text
            st.markdown(_highlight_numbers(st.session_state["ai_summary_text"]), unsafe_allow_html=True)

        if SHOW_CHAT:
            st.markdown("---")
            st.markdown("**Chat with Data**")

            for turn in st.session_state["chat_history"]:
                st.chat_message("user").markdown(turn["question"])
                st.chat_message("assistant").markdown(turn["answer"])

            with st.form(key="chat_form", clear_on_submit=True):
                user_q = st.text_input("Ask AI", placeholder='e.g. "Why is utilisation low today?"', label_visibility="collapsed")
                submitted = st.form_submit_button("Ask")

            if submitted and user_q.strip():
                with st.spinner("Thinking..."):
                    answer = ask_question(user_q, kpi_data)
                st.session_state["chat_history"].append({"question": user_q, "answer": answer})
                st.rerun()


if st.session_state["view"] == "dashboard":
    render_dashboard()
else:
    render_ai_report()
