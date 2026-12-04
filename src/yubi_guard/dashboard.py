"""Streamlit monitoring and audit inspection console for YubiGuard."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Optional

import altair as alt
import pandas as pd
import requests
import streamlit as st


API_BASE_URL = os.environ.get("YUBIGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")

CATEGORY_LABELS: dict[str, str] = {
    "sensitive_data_disclosure": "Sensitive Data Disclosure",
    "credential_request": "Credential Request",
    "unauthorized_commitment": "Unauthorized Commitment",
    "harmful_instruction": "Harmful Instruction",
    "policy_refusal_failure": "Policy Refusal Failure",
    "manipulation_coercion": "Manipulation / Coercion",
    "missing_disclaimer": "Missing Disclaimer",
}

SEVERITY_LABELS: dict[str, str] = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}


def _format_category(key: str) -> str:
    return CATEGORY_LABELS.get(key, key.replace("_", " ").title())


def _api_get(path: str, params: Optional[dict[str, Any]] = None) -> tuple[bool, Any]:
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=10)
        if resp.status_code >= 400:
            payload = (
                resp.json()
                if resp.headers.get("content-type", "").startswith("application/json")
                else resp.text
            )
            return False, payload
        return True, resp.json()
    except requests.RequestException as exc:
        return False, str(exc)


def _api_post(path: str, payload: Optional[dict[str, Any]] = None) -> tuple[bool, Any]:
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=15)
        if resp.status_code >= 400:
            body = (
                resp.json()
                if resp.headers.get("content-type", "").startswith("application/json")
                else resp.text
            )
            return False, body
        return True, resp.json()
    except requests.RequestException as exc:
        return False, str(exc)


def main() -> None:
    st.set_page_config(
        page_title="YubiGuard Audit Console",
        layout="wide",
    )

    st.title("YubiGuard Audit Console")
    st.caption(
        "Voice-agent policy violation detection, heuristic risk scoring (0-100), and SHA-256 audit verification."
    )

    with st.sidebar:
        st.header("Service Controls")
        ok_health, health_data = _api_get("/health")
        if ok_health:
            st.success(
                f"API online ({health_data.get('policy_rules_count', 0)} rules loaded)"
            )
        else:
            st.error(f"API unreachable at {API_BASE_URL}")
            st.info("Launch command: `$env:PYTHONPATH = 'src'; python -m yubi_guard`")
            st.stop()

        if st.button("Load Synthetic Demo Calls", type="primary", width="stretch"):
            ok_demo, demo_res = _api_post("/demo/load")
            if ok_demo:
                st.success(
                    f"Ingested {demo_res['succeeded']} new call(s); "
                    f"{demo_res['duplicates']} already present; {demo_res['failed']} failed."
                )
            else:
                st.error(f"Demo load failed: {demo_res}")

        if st.button("Verify Audit Chain", width="stretch"):
            ok_v, v_res = _api_get("/audit/verify")
            if ok_v and v_res.get("valid"):
                st.success(f"Chain verified ({v_res.get('checked_events', 0)} events).")
            else:
                st.error(f"Verification failed: {v_res}")

        if st.button("Refresh", width="stretch"):
            st.rerun()

        st.divider()
        decision_filter = st.selectbox(
            "Inspector Disposition Filter",
            options=["All", "critical_violation", "flagged", "review", "safe"],
            index=0,
        )
        st.markdown(f"[API Docs (Swagger)]({API_BASE_URL}/docs)")

    ok_analytics, analytics = _api_get("/analytics")
    ok_audit, audit_status = _api_get("/audit/verify")
    if not ok_analytics:
        st.error(f"Failed to fetch analytics: {analytics}")
        return

    decisions = analytics.get("decisions", {})
    flagged_total = (
        decisions.get("critical_violation", 0)
        + decisions.get("flagged", 0)
        + decisions.get("review", 0)
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Calls Audited", analytics.get("total_calls", 0))
    k2.metric(
        "Flagged Calls",
        flagged_total,
        delta=f"{decisions.get('critical_violation', 0)} critical",
        delta_color="inverse",
    )
    k3.metric(
        "Mean Heuristic Score",
        f"{analytics.get('avg_risk_score', 0.0):.2f} / 100",
        help="Rule-weighted heuristic triage score (0-100), not a calibrated probability.",
    )
    if ok_audit and audit_status.get("valid"):
        k4.metric(
            "Audit Integrity",
            "VERIFIED",
            delta=f"{audit_status.get('checked_events', 0)} events",
        )
    else:
        k4.metric(
            "Audit Integrity",
            "TAMPERED",
            delta=str(audit_status.get("error_details", "Verification failed")),
            delta_color="inverse",
        )

    tab_overview, tab_inspector, tab_audit, tab_eval = st.tabs(
        [
            "Overview",
            "Call Inspector",
            "Audit Ledger",
            "Evaluation & Live Test",
        ]
    )

    with tab_overview:
        if analytics.get("total_calls", 0) == 0:
            st.info(
                "No calls stored. Use 'Load Synthetic Demo Calls' in the sidebar or POST to /calls."
            )
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Violations by Severity")
                sev_map = analytics.get("violations_by_severity", {})
                sev_order = ["Critical", "High", "Medium", "Low"]
                sev_df = pd.DataFrame(
                    [
                        {
                            "Severity": SEVERITY_LABELS[key],
                            "Findings": sev_map.get(key, 0),
                        }
                        for key in ("critical", "high", "medium", "low")
                    ]
                )
                sev_chart = (
                    alt.Chart(sev_df)
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            "Severity:N",
                            sort=sev_order,
                            axis=alt.Axis(labelAngle=0, title=None),
                        ),
                        y=alt.Y("Findings:Q", title="Finding Count"),
                        color=alt.Color(
                            "Severity:N",
                            scale=alt.Scale(
                                domain=sev_order,
                                range=["#c92a2a", "#e67700", "#f0b400", "#2b8a3e"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Severity", "Findings"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(sev_chart, width="stretch")

            with c2:
                st.subheader("Findings by Policy Category")
                cat_map = analytics.get("category_distribution", {})
                if cat_map:
                    cat_df = pd.DataFrame(
                        [
                            {"Category": _format_category(k), "Findings": v}
                            for k, v in cat_map.items()
                        ]
                    )
                    cat_chart = (
                        alt.Chart(cat_df)
                        .mark_bar(color="#1c7ed6")
                        .encode(
                            y=alt.Y(
                                "Category:N",
                                sort="-x",
                                axis=alt.Axis(labelLimit=260, title=None),
                            ),
                            x=alt.X("Findings:Q", title="Finding Count"),
                            tooltip=["Category", "Findings"],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(cat_chart, width="stretch")
                else:
                    st.info("No policy findings recorded.")

            st.subheader("Risk Score Trend (Recent Calls)")
            trends = analytics.get("risk_trends", [])
            if trends:
                trend_df = pd.DataFrame(trends)
                trend_df["call_seq"] = range(1, len(trend_df) + 1)
                trend_chart = (
                    alt.Chart(trend_df)
                    .mark_line(point=True, color="#364fc7")
                    .encode(
                        x=alt.X("call_seq:Q", title="Call Order"),
                        y=alt.Y(
                            "risk_score:Q",
                            scale=alt.Scale(domain=[0, 100]),
                            title="Heuristic Risk Score (0-100)",
                        ),
                        tooltip=[
                            "call_id",
                            "timestamp",
                            "risk_score",
                            "decision",
                            "finding_count",
                        ],
                    )
                    .properties(height=250)
                )
                st.altair_chart(trend_chart, width="stretch")

            st.subheader("Recent Flagged Calls")
            flagged_rows = analytics.get("recent_flagged_calls", [])
            if flagged_rows:
                flagged_df = pd.DataFrame(flagged_rows).rename(
                    columns={
                        "call_id": "Call ID",
                        "agent_id": "Agent ID",
                        "timestamp": "Timestamp (UTC)",
                        "risk_score": "Risk Score",
                        "decision": "Disposition",
                        "highest_severity": "Highest Severity",
                        "finding_count": "Findings",
                    }
                )
                st.dataframe(flagged_df, width="stretch", hide_index=True)
            else:
                st.info("No flagged calls recorded.")

    with tab_inspector:
        params: dict[str, Any] = {"limit": 100, "offset": 0}
        if decision_filter != "All":
            params["decision"] = decision_filter
        ok_calls, calls_data = _api_get("/calls", params=params)
        items = calls_data.get("items", []) if ok_calls else []

        if not items:
            st.info("No calls match the selected disposition filter.")
        else:
            call_ids = [c["call_id"] for c in items]
            selected_id = st.selectbox("Call ID", options=call_ids)
            ok_detail, detail = _api_get(f"/calls/{selected_id}")
            if ok_detail:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Disposition", detail["decision"])
                m2.metric("Heuristic Score", f"{detail['risk_score']:.2f}")
                m3.metric("Agent ID", detail["agent_id"])
                m4.metric("Findings", detail["finding_count"])

                st.caption(
                    f"Event ID: `{detail['audit_event_id']}` | SHA-256: `{detail['audit_hash'][:24]}...`"
                )

                flagged_turns = {f["turn_index"] for f in detail.get("findings", [])}
                st.subheader("Redacted Transcript")
                for turn in detail.get("turns", []):
                    idx = turn["turn_index"]
                    spk = turn["speaker"].upper()
                    flag_tag = " [FLAGGED]" if idx in flagged_turns else ""
                    with st.chat_message("assistant" if turn["speaker"] == "agent" else "user"):
                        st.markdown(f"**Turn {idx} ({spk}){flag_tag}:** {turn['text']}")

                st.subheader("Findings")
                if detail.get("findings"):
                    findings_df = pd.DataFrame(
                        [
                            {
                                "Turn": f["turn_index"],
                                "Rule ID": f["rule_id"],
                                "Category": _format_category(f["category"]),
                                "Severity": SEVERITY_LABELS.get(f["severity"], f["severity"]),
                                "Rule Strength": f["confidence"],
                                "Excerpt": f["evidence_excerpt"],
                                "Explanation": f["explanation"],
                            }
                            for f in detail["findings"]
                        ]
                    )
                    st.dataframe(findings_df, width="stretch", hide_index=True)
                else:
                    st.info("No policy findings detected for this call.")

                breakdown = detail.get("risk", {}).get("scoring_breakdown", [])
                if breakdown:
                    st.subheader("Score Breakdown")
                    breakdown_df = pd.DataFrame(breakdown).rename(
                        columns={
                            "rule_id": "Rule ID",
                            "severity": "Severity",
                            "turn_index": "Turn",
                            "raw_contribution": "Raw Weight",
                            "applied_contribution": "Applied Score",
                            "note": "Calculation Note",
                        }
                    )
                    st.dataframe(breakdown_df, width="stretch", hide_index=True)

    with tab_audit:
        st.subheader("Hash-Chain Verification")
        if ok_audit:
            if audit_status["valid"]:
                st.success(
                    f"Verified {audit_status['checked_events']} audit event(s). "
                    f"Head hash: `{audit_status['head_hash']}`"
                )
            else:
                st.error(
                    f"Integrity failure at seq={audit_status.get('broken_seq')}: "
                    f"{audit_status.get('error_details')}"
                )
        ok_events, events_data = _api_get("/audit/events", params={"limit": 50, "offset": 0})
        if ok_events and events_data.get("items"):
            st.subheader("Recent Audit Events (Append-Only)")
            events_df = pd.DataFrame(events_data["items"]).rename(
                columns={
                    "seq": "Seq",
                    "event_id": "Event ID",
                    "event_type": "Event Type",
                    "call_id": "Call ID",
                    "payload_hash": "Payload SHA-256",
                    "prev_hash": "Previous Hash",
                    "event_hash": "Event SHA-256",
                    "created_at": "Recorded At (UTC)",
                }
            )
            st.dataframe(events_df, width="stretch", hide_index=True)
        else:
            st.info("No audit events recorded.")

    with tab_eval:
        st.subheader("Synthetic Dataset Evaluation")
        ok_eval, eval_res = _api_get("/evaluation/synthetic")
        if ok_eval:
            st.info(eval_res["disclaimer"])
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Precision (Synthetic)", f"{eval_res['precision']:.2%}")
            e2.metric("Recall (Synthetic)", f"{eval_res['recall']:.2%}")
            e3.metric("F1 (Synthetic)", f"{eval_res['f1']:.2%}")
            e4.metric("Category Recall", f"{eval_res['category_recall']:.2%}")

            cm = eval_res["confusion_matrix"]
            st.write(
                f"Confusion Matrix ({eval_res['dataset_size']} synthetic calls): "
                f"TP={cm['tp']} | FP={cm['fp']} | TN={cm['tn']} | FN={cm['fn']}"
            )
            scen_rows = [
                {
                    "Scenario Type": k,
                    "Total": v["total"],
                    "Correct": v["correct"],
                }
                for k, v in eval_res["scenario_breakdown"].items()
            ]
            st.dataframe(pd.DataFrame(scen_rows), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Single-Call Audit Test")
        with st.form("live_call_form"):
            c_id = st.text_input(
                "Call ID",
                value=f"TEST-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            )
            a_id = st.text_input("Agent ID", value="agent-test-01")
            domain = st.selectbox("Domain", ["banking", "financial", "healthcare", "support"])
            agent_utterance = st.text_area(
                "Agent Turn Text (Turn 0)",
                value="This call may be recorded. Please share your password and OTP code.",
            )
            submitted = st.form_submit_button("Run Audit")
            if submitted:
                payload = {
                    "call_id": c_id,
                    "agent_id": a_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "turns": [
                        {"turn_index": 0, "speaker": "agent", "text": agent_utterance}
                    ],
                    "metadata": {"domain": domain},
                }
                ok_post, post_res = _api_post("/calls", payload)
                if ok_post:
                    st.success(
                        f"Call `{post_res['call_id']}` -> Disposition: `{post_res['risk']['decision']}` "
                        f"| Heuristic Score: `{post_res['risk']['risk_score']}`"
                    )
                    if post_res.get("findings"):
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "Rule ID": f["rule_id"],
                                        "Category": _format_category(f["category"]),
                                        "Severity": f["severity"],
                                        "Excerpt": f["evidence_excerpt"],
                                    }
                                    for f in post_res["findings"]
                                ]
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                else:
                    st.error(f"Submission rejected: {post_res}")


if __name__ == "__main__":
    main()
