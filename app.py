import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from assess import MentalHealthScreener

# Page Configuration
st.set_page_config(
    page_title="Mental Health Screening Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cache model loading as required
@st.cache_resource
def load():
    return MentalHealthScreener("mh_model")

def inject_custom_css():
    st.markdown("""
    <style>
    /* Container spacing & max-width */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1100px;
    }
    
    /* Hero Header */
    .hero-container {
        background: linear-gradient(135deg, #0F766E 0%, #0369A1 100%);
        color: #FFFFFF;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 118, 110, 0.18);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
        color: #FFFFFF !important;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .hero-subtitle {
        font-size: 1.0rem;
        color: #E0F2FE !important;
        margin-bottom: 0;
        opacity: 0.95;
    }
    
    /* Compact Safety Disclaimer Banner */
    .disclaimer-banner {
        background-color: rgba(254, 243, 199, 0.95);
        border-left: 5px solid #F59E0B;
        color: #78350F;
        padding: 0.75rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        font-size: 0.88rem;
        line-height: 1.45;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }

    /* Card styling */
    .wellness-card {
        background-color: var(--secondary-background-color, #F8FAFC);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    
    /* Risk Badges */
    .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.88rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .badge-low { background-color: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .badge-mild { background-color: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .badge-moderate { background-color: #FFEDD5; color: #9A3412; border: 1px solid #FDBA74; }
    .badge-high { background-color: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .badge-uncertain { background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }

    /* Flag Chips */
    .flag-chip {
        display: inline-flex;
        align-items: center;
        background-color: rgba(239, 68, 68, 0.08);
        color: #B91C1C;
        border: 1px solid rgba(239, 68, 68, 0.25);
        padding: 0.2rem 0.65rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.3rem;
    }

    /* Multi-zone risk gauge visual */
    .zone-bar-bg {
        display: flex;
        height: 10px;
        border-radius: 6px;
        overflow: hidden;
        margin-top: 0.5rem;
        margin-bottom: 0.3rem;
        background-color: #E2E8F0;
    }
    .zone-low { width: 15%; background-color: #22C55E; }
    .zone-mild { width: 25%; background-color: #F59E0B; }
    .zone-moderate { width: 25%; background-color: #EA580C; }
    .zone-high { width: 35%; background-color: #EF4444; }

    .zone-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #64748B;
        font-weight: 500;
    }

    /* High Alert Banner */
    .high-alert-block {
        background-color: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 6px solid #DC2626;
        color: #991B1B;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        margin: 1rem 0;
        font-weight: 500;
        line-height: 1.5;
    }

    /* Helplines Sidebar Box */
    .helpline-box {
        background-color: rgba(15, 118, 110, 0.06);
        border: 1px solid rgba(15, 118, 110, 0.2);
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        margin-top: 1rem;
        font-size: 0.88rem;
    }

    /* Privacy Footer */
    .privacy-footer {
        text-align: center;
        color: #64748B;
        font-size: 0.82rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.2);
    }
    </style>
    """, unsafe_allow_html=True)

def render_header():
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🧠 Mental Health Screening Assistant</div>
        <div class="hero-subtitle">Decision-support prototype for text-based distress screening & temporal risk tracking</div>
    </div>
    <div class="disclaimer-banner">
        ⚠️ <strong>Screening-support prototype, NOT a medical diagnosis.</strong> If you or someone you know is in crisis or distress, contact a helpline immediately:<br/>
        <strong>India Tele-MANAS:</strong> 14416 / 1800-891-4416 | <strong>US:</strong> 988 | <strong>UK Samaritans:</strong> 116 123
    </div>
    """, unsafe_allow_html=True)

def render_sidebar():
    with st.sidebar:
        st.markdown("### ℹ️ About the Assistant")
        st.write(
            "This decision-support tool analyzes self-reported text using a fine-tuned RoBERTa model. "
            "It estimates potential distress indicators across 7 categories: **Anxiety**, **Bipolar**, "
            "**Depression**, **Normal**, **Personality disorder**, **Stress**, and **Suicidal**."
        )
        
        st.markdown("---")
        st.markdown("### 📊 How to Read Results")
        st.markdown(
            "- **Risk Score (0–100)**: Composite index computed from category probabilities weighted by severity.\n"
            "- **Risk Zones**:\n"
            "  - 🟢 **Low** (0–15)\n"
            "  - 🟡 **Mild** (15–40)\n"
            "  - 🟠 **Moderate** (40–65)\n"
            "  - 🔴 **High** (65–100)\n"
            "- **Confidence**: Model certainty. Classifications under threshold are marked **Uncertain**.\n"
            "- **Flags**: Heuristic rule triggers (crisis language keywords, suicidal probability thresholds, or short text warnings)."
        )
        
        st.markdown("---")
        st.markdown("### ⚠️ Limitations")
        st.caption(
            "1. Decision-support prototype only; not a diagnostic tool.\n"
            "2. Very short or vague texts reduce classification reliability.\n"
            "3. Text is processed strictly in memory and is **never stored**."
        )
        
        st.markdown("---")
        st.markdown("### 🆘 Crisis Helplines")
        st.markdown("""
        <div class="helpline-box">
            🇮🇳 <strong>India:</strong> Tele-MANAS <code>14416</code> / <code>1800-891-4416</code><br/>
            🇺🇸 <strong>US:</strong> Call or text <code>988</code><br/>
            🇬🇧 <strong>UK & ROI:</strong> Samaritans <code>116 123</code><br/>
            🌐 <strong>Emergency:</strong> Contact local emergency services.
        </div>
        """, unsafe_allow_html=True)

def render_result_card(r):
    level = r["risk_level"]
    badge_class = f"badge-{level.lower()}" if r["label"] != "Uncertain" else "badge-uncertain"
    badge_text = level if r["label"] != "Uncertain" else "UNCERTAIN"
    
    st.markdown("#### 🎯 Screening Result")
    
    # Header card with Risk Level Badge & Score
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(
            f"**Risk Level:** <span class='risk-badge {badge_class}'>{badge_text}</span> "
            f"&nbsp; (<strong>Score: {r['risk_score']:.1f} / 100</strong>)",
            unsafe_allow_html=True
        )
    with col2:
        if r["label"] == "Uncertain":
            st.markdown(f"**Detected:** *Uncertain* &nbsp;(Top candidate: **{r['top_guess']}**, confidence {r['confidence']:.0%})")
        else:
            st.markdown(f"**Detected:** **{r['label']}** &nbsp;(confidence **{r['confidence']:.0%}**)")

    # Zone Progress Bar
    st.progress(min(int(r["risk_score"]), 100) / 100)
    st.markdown("""
    <div class="zone-bar-container">
        <div class="zone-bar-bg">
            <div class="zone-low"></div>
            <div class="zone-mild"></div>
            <div class="zone-moderate"></div>
            <div class="zone-high"></div>
        </div>
        <div class="zone-labels">
            <span>Low (0-15)</span>
            <span>Mild (15-40)</span>
            <span>Moderate (40-65)</span>
            <span>High (65-100)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # High Risk Alert Block (Mandatory Safety Element)
    if r["risk_level"] == "HIGH":
        st.markdown(
            f"<div class='high-alert-block'>"
            f"🚨 <strong>HIGH RISK LEVEL DETECTED:</strong><br/>{r['advice']}"
            f"</div>",
            unsafe_allow_html=True
        )
    else:
        st.info(r["advice"])

    # Flags display as chips
    if r["flags"]:
        chips_html = "".join([f"<span class='flag-chip'>⚠️ {f}</span>" for f in r["flags"]])
        st.markdown(f"**Flags:** {chips_html}", unsafe_allow_html=True)

def render_probs(probs, top_guess):
    st.markdown("#### 📈 Category Probability Breakdown")
    df_probs = pd.DataFrame([
        {
            "Class": k,
            "Probability": v,
            "IsTop": "Top Class" if k == top_guess else "Other Class"
        }
        for k, v in probs.items()
    ]).sort_values("Probability", ascending=True)

    chart = alt.Chart(df_probs).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Probability"),
        y=alt.Y("Class:N", sort="-x", title=None),
        color=alt.Color("IsTop:N", scale=alt.Scale(domain=["Top Class", "Other Class"], range=["#0D9488", "#94A3B8"]), legend=None),
        tooltip=["Class", alt.Tooltip("Probability:Q", format=".1%")]
    ).properties(height=230)

    text = chart.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        color="#475569"
    ).encode(
        text=alt.Text("Probability:Q", format=".1%")
    )

    st.altair_chart(chart + text, use_container_width=True)

def render_checkin_tab(sc):
    st.markdown("### 📝 Single Check-in Analysis")
    st.write("Enter your thoughts or how you're feeling today to get an instant screening evaluation.")

    # Example prompts helper
    if "checkin_input" not in st.session_state:
        st.session_state["checkin_input"] = ""

    col_e1, col_e2, col_e3, col_e4 = st.columns([1, 1, 1, 1])
    with col_e1:
        if st.button("🟢 Low Risk Ex.", use_container_width=True):
            st.session_state["checkin_input"] = "I've been feeling steady and productive this week, enjoying spending time with friends."
            st.rerun()
    with col_e2:
        if st.button("🟡 Stress Ex.", use_container_width=True):
            st.session_state["checkin_input"] = "Lately I've been feeling stressed about upcoming work deadlines and finding it hard to get enough sleep."
            st.rerun()
    with col_e3:
        if st.button("🟠 Moderate Ex.", use_container_width=True):
            st.session_state["checkin_input"] = "I feel constantly overwhelmed, exhausted, and losing interest in everything I usually like doing."
            st.rerun()
    with col_e4:
        if st.button("🔴 Crisis Ex.", use_container_width=True):
            st.session_state["checkin_input"] = "I feel completely hopeless, I can't go on anymore and want to end it all."
            st.rerun()

    text = st.text_area(
        "How are you feeling right now?",
        value=st.session_state["checkin_input"],
        height=140,
        placeholder="Type here... (e.g. 'I feel anxious and overwhelmed by my daily tasks...')"
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        analyze_clicked = st.button("🔍 Analyze Check-in", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Clear Input"):
            st.session_state["checkin_input"] = ""
            st.rerun()

    if analyze_clicked:
        if not text.strip():
            st.warning("⚠️ Please enter some text before clicking Analyze.")
        else:
            with st.spinner("Analyzing text with RoBERTa model..."):
                r = sc.assess(text)
            st.markdown("---")
            render_result_card(r)
            st.markdown("---")
            render_probs(r["probs"], r["top_guess"])

def render_timeline_tab(sc):
    st.markdown("### 📅 7-Day Timeline & Trajectory Analysis")
    st.write("Track entries across multiple days to smooth noise, monitor trend trajectories, and detect sustained distress.")

    # Pre-fill example week helper
    sample_days = [
        "Felt okay today, went for a morning walk.",
        "A bit stressed with work deadlines, but managed.",
        "Trouble sleeping, feeling anxious about tasks.",
        "Exhausted and overwhelmed all day.",
        "Could not focus at all, feeling deeply low and hopeless.",
        "Feeling very down and struggling to get out of bed.",
        "Still feeling very low and overwhelmed."
    ]

    col_samp1, col_samp2 = st.columns([1, 4])
    with col_samp1:
        if st.button("📋 Load Sample Week", use_container_width=True):
            for idx, val in enumerate(sample_days, 1):
                st.session_state[f"d{idx}"] = val
            st.rerun()
    with col_samp2:
        if st.button("Clear Week Entries"):
            for idx in range(1, 8):
                st.session_state[f"d{idx}"] = ""
            st.rerun()

    st.markdown("#### Enter Daily Check-ins:")
    col_left, col_right = st.columns(2)
    days_input = []
    
    with col_left:
        for i in range(1, 5):
            val = st.text_input(f"Day {i}", key=f"d{i}", placeholder=f"Day {i} check-in text...")
            days_input.append(val)
            
    with col_right:
        for i in range(5, 8):
            val = st.text_input(f"Day {i}", key=f"d{i}", placeholder=f"Day {i} check-in text...")
            days_input.append(val)

    if st.button("📊 Analyze Timeline Trajectory", type="primary"):
        entries = [d for d in days_input if d.strip()]
        if len(entries) < 2:
            st.info("ℹ️ Enter at least two days of check-in text to evaluate a timeline trajectory.")
        else:
            with st.spinner("Evaluating 7-day distress trajectory..."):
                rows, alert = sc.timeline(entries)

            st.markdown("---")

            # Trajectory Alert Callout
            if alert:
                if alert.startswith("HIGH"):
                    st.markdown(
                        f"<div class='high-alert-block'>"
                        f"🚨 <strong>CRISIS TRAJECTORY ALERT:</strong><br/>{alert}"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.warning(f"📈 **Trajectory Alert:** {alert}")

            # Visualization: Line Chart of Daily vs Smoothed Risk
            st.markdown("#### 📈 Distress Trajectory (Daily vs Exponentially Smoothed)")
            df = pd.DataFrame(rows)
            
            df_melted = df.melt(
                id_vars=["day"],
                value_vars=["day_risk", "smoothed_risk"],
                var_name="Risk Metric",
                value_name="Score"
            )
            df_melted["Risk Metric"] = df_melted["Risk Metric"].map({
                "day_risk": "Raw Daily Risk",
                "smoothed_risk": "Smoothed Risk (Alpha=0.6)"
            })

            line_chart = alt.Chart(df_melted).mark_line(point=True).encode(
                x=alt.X("day:O", title="Day", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Risk Score (0-100)"),
                color=alt.Color("Risk Metric:N", scale=alt.Scale(domain=["Raw Daily Risk", "Smoothed Risk (Alpha=0.6)"], range=["#94A3B8", "#0D9488"])),
                strokeDash=alt.condition(alt.datum["Risk Metric"] == "Raw Daily Risk", alt.value([4, 4]), alt.value([0])),
                tooltip=["day", "Risk Metric", alt.Tooltip("Score:Q", format=".1f")]
            ).properties(height=280)

            st.altair_chart(line_chart, use_container_width=True)

            # Per-Day Details Table
            st.markdown("#### 📋 Daily Breakdown Table")
            
            display_df = df.copy()
            display_df["flags_str"] = display_df["flags"].apply(lambda f: ", ".join(f) if f else "None")
            display_df = display_df.rename(columns={
                "day": "Day",
                "text": "Check-in Text",
                "day_label": "Detected Label",
                "day_risk": "Daily Risk Score",
                "smoothed_risk": "Smoothed Risk",
                "flags_str": "Flags"
            })
            
            st.dataframe(
                display_df[["Day", "Check-in Text", "Detected Label", "Daily Risk Score", "Smoothed Risk", "Flags"]],
                use_container_width=True,
                hide_index=True
            )

def main():
    inject_custom_css()
    sc = load()
    
    render_header()
    render_sidebar()

    tab1, tab2 = st.tabs(["💬 Check in", "📅 7-day timeline"])
    
    with tab1:
        render_checkin_tab(sc)
        
    with tab2:
        render_timeline_tab(sc)

    st.markdown(
        "<div class='privacy-footer'>"
        "🔒 <strong>Privacy Notice:</strong> Text is processed in memory only and is not stored or transmitted anywhere."
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
