import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib
import json
import os
import numpy as np
from datetime import datetime

# Set matplotlib to use non-interactive backend
matplotlib.use('Agg')

# Set page config with light theme
st.set_page_config(
    page_title="Ethical AI Auditor Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FIXED CSS FOR VISIBILITY AND CONTRAST (LIGHT THEME) ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #f8f9fa; /* Light Gray Background */
        color: #333333; /* Default dark text */
    }
    
    /* Headers */
    .main-header {
        font-size: 2.5rem;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
        padding: 1.5rem;
        /* High contrast header: Dark blue background, white/light text */
        background: linear-gradient(135deg, #007bff 0%, #0056b3 100%);
        color: white; /* Changed from yellow */
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .sub-header {
        font-size: 1.5rem;
        color: #007bff; /* Blue text for visibility */
        margin: 1.5rem 0 1rem 0;
        font-weight: 600;
        padding: 0.75rem;
        background: #e9ecef; /* Light gray background */
        border-radius: 10px;
        border-left: 5px solid #007bff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    /* Metric Cards - FIX: Ensure text color is dark on light backgrounds */
    .metric-card {
        /* FIX: Changed background to white/light gray and text to dark blue/black */
        background: white; 
        padding: 1.5rem;
        border-radius: 12px;
        color: #2c3e50; /* Dark text for visibility */
        border: 1px solid #ced4da;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        transition: transform 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        color: black; 
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    }
    
    .risk-high {
        border-top: 4px solid #dc3545; /* Red border */
        color: #333333; /* Dark text */
        background: linear-gradient(135deg, white 0%, #f8d7da 100%); /* Light pink gradient */
    }
    
    .risk-medium {
        border-top: 4px solid #ffc107; /* Orange border */
        color: #333333; /* Dark text */
        background: linear-gradient(135deg, white 0%, #fff3cd 100%); /* Light yellow gradient */
    }
    
    .risk-low {
        border-top: 4px solid #28a745; /* Green border */
        color: #333333; /* Dark text */
        background: linear-gradient(135deg, white 0%, #d4edda 100%); /* Light green gradient */
    }
    
    /* Recommendation boxes - FIX: Changed background/text color for visibility */
    .recommendation-box {
        background: #e9f7ff; /* Very light blue background */
        color: #333333; /* Dark text */
        padding: 1.25rem;
        border-radius: 10px;
        border-left: 4px solid #007bff; /* Blue border */
        margin: 0.75rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Section boxes - FIX: Changed background to light gray, text to dark */
    .section-box {
        background: #e9ecef; /* Light gray background */
        color: #333333; /* Dark text */
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #ced4da;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #d4edda 0%, #28a745 100%); /* Light to Dark Green */
    }
    
    /* Custom metric styling */
    [data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        font-weight: bold !important;
        color: #007bff !important; /* Blue value for prominence */
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1rem !important;
        font-weight: 600 !important;
        color: #6c757d !important; /* Gray label */
    }
</style>
""", unsafe_allow_html=True)

# --- (The rest of the Python functions remain unchanged) ---

def load_audit_data():
    """Load the latest audit data from saved files."""
    try:
        # NOTE: Using a placeholder path since the actual main.py isn't provided here
        report_path = "audit_reports/full_audit_report.txt"
        if os.path.exists(report_path):
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return content
        else:
            # Fallback to a mock structure if file is missing (for demo purposes)
            st.warning("No audit report file found. Displaying mock data for demonstration.")
            return """
OVERALL COMPLIANCE SCORE: 85.5/100
FINAL ETHICAL RISK CATEGORY: Low Risk (Compliant)
**Domain:** Financial Services
AUDITOR RECOMMENDATION: APPROVAL WITH CONTINUOUS MONITORING
Generated on: 2024-10-03

--- METRICS ---
{
    "Gender": {"DI": 0.85, "EOD": 0.05, "SPD": 0.1},
    "Age": {"DI": 0.75, "EOD": 0.1, "SPD": 0.15},
    "Race": {"DI": 0.98, "EOD": 0.01, "SPD": 0.02}
}
--- COMPLIANCE ---
{
    "Fairness Compliance": {"Score Contribution": 45, "Status": "PASS"},
    "Transparency Compliance": {"Score Contribution": 25, "Status": "PASS"},
    "Accountability Compliance": {"Score Contribution": 15.5, "Status": "PASS"}
}
--- VISUALIZATIONS ---
"""
    except Exception as e:
        st.error(f"❌ Error loading audit data: {e}")
        return None

def parse_audit_data(content):
    """Parse the audit report content into structured data."""
    data = {
        "compliance_score": 0,
        "risk_category": "",
        "bias_metrics": {},
        "compliance_report": {},
        "domain": "",
        "recommendation": "",
        "audit_date": ""
    }
    
    try:
        # Extract compliance score
        score_match = next((line for line in content.split('\n') if "OVERALL COMPLIANCE SCORE:" in line), None)
        if score_match:
            data["compliance_score"] = float(score_match.split(":")[1].split("/")[0].strip())
        
        # Extract risk category
        risk_match = next((line for line in content.split('\n') if "FINAL ETHICAL RISK CATEGORY:" in line), None)
        if risk_match:
            data["risk_category"] = risk_match.split(":")[1].strip()
        
        # Extract domain
        domain_match = next((line for line in content.split('\n') if "**Domain:" in line), None)
        if domain_match:
            data["domain"] = domain_match.split("**")[2].strip()
        
        # Extract recommendation
        rec_match = next((line for line in content.split('\n') if "AUDITOR RECOMMENDATION:" in line), None)
        if rec_match:
            data["recommendation"] = rec_match.split(":")[1].strip()
        
        # Extract audit date
        date_match = next((line for line in content.split('\n') if "Generated on:" in line), None)
        if date_match:
            data["audit_date"] = date_match.split(":")[1].strip()
        
        # Try to load from JSON sections
        if "--- METRICS ---" in content and "--- COMPLIANCE ---" in content:
            try:
                metrics_section = content.split("--- METRICS ---")[1].split("--- COMPLIANCE ---")[0]
                compliance_section = content.split("--- COMPLIANCE ---")[1].split("--- VISUALIZATIONS ---")[0]
                
                # Simple fix for potential extra characters before/after JSON
                data["bias_metrics"] = json.loads(metrics_section.strip())
                data["compliance_report"] = json.loads(compliance_section.strip())
            except Exception as e:
                # Mock fallback for essential metrics if JSON parsing fails
                if not data["bias_metrics"]:
                    data["bias_metrics"] = {"Gender": {"DI": 0.75}} 
                if not data["compliance_report"]:
                    data["compliance_report"] = {"Fairness Compliance": {"Score Contribution": 40}}
                st.warning(f"Note: Some JSON data parsing issues occurred, using limited data: {e}")
                
    except Exception as e:
        st.warning(f"Could not fully parse audit data: {e}")
    
    return data

def create_compliance_gauge(score, risk_category):
    """Create a compliance score gauge chart."""
    if "High Risk" in risk_category:
        gauge_color = "#dc3545"
    elif "Medium Risk" in risk_category:
        gauge_color = "#ffc107"
    else:
        gauge_color = "#28a745"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={
            'text': f"ETHICAL COMPLIANCE SCORE<br><span style='font-size:0.8em;color:#6c757d'>{risk_category}</span>", 
            'font': {'size': 20, 'color': '#2c3e50'}
        },
        delta={'reference': 80, 'increasing': {'color': "green"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#333333"},
            'bar': {'color': gauge_color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#ced4da",
            'steps': [
                {'range': [0, 60], 'color': "#f8d7da"}, # Light Red
                {'range': [60, 80], 'color': "#fff3cd"}, # Light Yellow
                {'range': [80, 100], 'color': "#d4edda"}], # Light Green
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80}
        }
    ))
    
    fig.update_layout(
        height=300, 
        margin=dict(l=20, r=20, t=80, b=20),
        font={'color': "#2c3e50", 'family': "Arial"},
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    return fig

def create_matplotlib_bias_chart(bias_metrics):
    """Create bias chart using matplotlib."""
    if not bias_metrics:
        return None
    
    attributes = []
    di_values = []
    colors = []
    
    for attr, metrics in bias_metrics.items():
        if isinstance(metrics, dict) and "DI" in metrics:
            di_value = metrics["DI"]
            attributes.append(attr.upper())
            di_values.append(di_value)
            
            # Color based on compliance
            if di_value >= 0.8 and di_value <= 1.25:
                colors.append('#28a745')  # Green for compliant
            else:
                colors.append('#dc3545')  # Red for non-compliant

    if not attributes:
        return None
    
    # Create matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(attributes, di_values, color=colors, alpha=0.9, edgecolor='#333333', linewidth=1)
    
    # Add value labels on bars
    for bar, value in zip(bars, di_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold', color='#333333')
    
    # Add compliance thresholds
    ax.axhline(y=0.8, color='#007bff', linestyle='--', alpha=0.7, label='4/5ths Lower Limit')
    ax.axhline(y=1.25, color='#007bff', linestyle='--', alpha=0.7, label='4/5ths Upper Limit')
    ax.axhline(y=1.0, color='#28a745', linestyle='-', alpha=0.8, label='Perfect Fairness')
    
    ax.set_ylabel('Disparate Impact Ratio', fontweight='bold', fontsize=12, color='#333333')
    ax.set_xlabel('Protected Attributes', fontweight='bold', fontsize=12, color='#333333')
    ax.set_title('Bias Analysis: Disparate Impact Ratio\n(Matplotlib Version)', 
                  fontweight='bold', fontsize=14, pad=20, color='#333333')
    
    # Ensure axes labels and ticks are dark
    ax.tick_params(colors='#333333')
    
    ax.legend(facecolor='white', framealpha=0.7)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f9fa')
    
    plt.tight_layout()
    return fig

def create_matplotlib_compliance_breakdown(compliance_report):
    """Create compliance breakdown using matplotlib."""
    if not compliance_report:
        return None
    
    categories = []
    scores = []
    max_scores = []
    
    for category, data in compliance_report.items():
        if isinstance(data, dict) and "Score Contribution" in data:
            score = data["Score Contribution"]
            # Placeholder max scores for visualization
            max_score = 50 if "Fairness" in category else 30 if "Transparency" in category else 20
            
            categories.append(category.replace(" Compliance", ""))
            scores.append(score)
            max_scores.append(max_score)
    
    if not categories:
        return None
    
    # Create matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_pos = np.arange(len(categories))
    colors = ['#007bff', '#ffc107', '#28a745']  # Blue, Yellow, Green

    bars = ax.barh(x_pos, scores, color=colors[:len(categories)], alpha=0.9, edgecolor='#333333')
    
    # Add value labels
    for i, (bar, score, max_score) in enumerate(zip(bars, scores, max_scores)):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                f'{score}/{max_score}', ha='left', va='center', fontweight='bold', color='#333333')
    
    ax.set_yticks(x_pos)
    ax.set_yticklabels(categories, fontweight='bold', color='#333333')
    ax.set_xlabel('Score Points', fontweight='bold', fontsize=12, color='#333333')
    ax.set_title('Compliance Score Breakdown\n(Matplotlib Version)', 
                  fontweight='bold', fontsize=14, pad=20, color='#333333')
    
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_facecolor('#f8f9fa')
    ax.tick_params(colors='#333333')
    
    plt.tight_layout()
    return fig

def create_plotly_bias_chart(bias_metrics):
    """Create bias distribution chart using Plotly."""
    if not bias_metrics:
        return None
    
    bias_data = []
    for attr, metrics in bias_metrics.items():
        if isinstance(metrics, dict) and "DI" in metrics:
            di_value = metrics["DI"]
            is_compliant = (di_value >= 0.8 and di_value <= 1.25)
            
            bias_data.append({
                "Attribute": attr.upper(),
                "Disparate Impact Ratio": di_value,
                "Status": "Compliant" if is_compliant else "Non-Compliant",
            })
    
    if not bias_data:
        return None
    
    df = pd.DataFrame(bias_data)
    
    fig = px.bar(
        df, 
        x='Attribute', 
        y='Disparate Impact Ratio', 
        color='Status',
        color_discrete_map={'Compliant': '#28a745', 'Non-Compliant': '#dc3545'},
        title="<b>Bias Analysis: Disparate Impact Ratio</b>",
        text='Disparate Impact Ratio'
    )
    
    # Add compliance threshold lines
    fig.add_hline(y=0.8, line_dash="dash", line_color="#007bff", annotation_text="4/5ths Lower Limit (0.8)")
    fig.add_hline(y=1.25, line_dash="dash", line_color="#007bff", annotation_text="4/5ths Upper Limit (1.25)")
    fig.add_hline(y=1.0, line_dash="solid", line_color="#28a745", annotation_text="Perfect Fairness (1.0)")
    
    fig.update_traces(
        texttemplate='%{text:.3f}',
        textposition='outside',
        marker_line_color='#333333',
        marker_line_width=1
    )
    
    fig.update_layout(
        xaxis_title="<b>Protected Attribute</b>",
        yaxis_title="<b>Disparate Impact Ratio</b>",
        showlegend=True,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color="#2c3e50", size=12),
        height=400
    )
    
    return fig

def get_risk_color_class(risk_category):
    """Get color class based on risk category."""
    if "High Risk" in risk_category:
        return "risk-high"
    elif "Medium Risk" in risk_category:
        return "risk-medium"
    elif "Low Risk" in risk_category:
        return "risk-low"
    else:
        return "metric-card"

def get_recommendations(risk_category, compliance_score, domain):
    """Generate recommendations based on risk and score."""
    recommendations = []
    
    if compliance_score < 60:
        recommendations.extend([
            "🚨 **IMMEDIATE ACTION REQUIRED**: Conduct comprehensive bias audit with external reviewers",
            "🔄 **Model Retraining**: Implement debiasing techniques (reweighting, adversarial debiasing)",
            "📊 **Monitoring**: Set up real-time bias monitoring and alert system",
            "👥 **Governance**: Establish diverse stakeholder review committee"
        ])
    elif compliance_score < 80:
        recommendations.extend([
            "⚡ **Priority Improvements**: Address identified bias issues in next model iteration",
            "📝 **Documentation**: Enhance transparency documentation and user explanations",
            "🔍 **Testing**: Implement regular fairness testing protocols",
            "📈 **Dashboard**: Establish continuous monitoring dashboard"
        ])
    else:
        recommendations.extend([
            "✅ **Maintenance**: Continue current compliance monitoring standards",
            "📋 **Audits**: Schedule regular ethical audits and reviews",
            "📚 **Documentation**: Maintain detailed change logs and impact assessments",
            "🔔 **Updates**: Stay current with evolving AI ethics regulations"
        ])
    
    # Domain-specific recommendations
    if "Financial" in domain:
        recommendations.append("💰 **Compliance**: Ensure adherence to fair lending regulations (ECOA, FHA)")
    elif "Healthcare" in domain:
        recommendations.append("🏥 **Validation**: Conduct clinical safety validation and HIPAA compliance checks")
    elif "Employment" in domain:
        recommendations.append("👔 **Guidelines**: Comply with EEOC guidelines and equal employment opportunity laws")
    
    return recommendations

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<div class="main-header">🤖 ETHICAL AI AUDITOR DASHBOARD</div>', unsafe_allow_html=True)
    
    # Load audit data
    audit_content = load_audit_data()
    
    if audit_content is None:
        # Show demo/instructions - Fallback will only happen if file is missing AND mock data fails
        return
    
    # Parse audit data
    data = parse_audit_data(audit_content)
    
    # Overview Section
    st.markdown('<div class="sub-header">📊 AUDIT OVERVIEW</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        risk_class = get_risk_color_class(data["risk_category"])
        st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
        # Check for valid score to avoid error
        score = data['compliance_score'] if isinstance(data['compliance_score'], (int, float)) else 0
        delta_val = score - 80
        st.metric(
            "Overall Compliance Score", 
            f"{score}/100",
            delta=f"{delta_val:+.1f}" if delta_val != 0 else "0",
            delta_color="inverse" if score < 80 else "normal"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
        st.metric("Risk Category", data["risk_category"])
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
        domain = data["domain"] if data["domain"] else "General AI System"
        st.metric("Domain", domain)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown(f'<div class="metric-card {risk_class}">', unsafe_allow_html=True)
        audit_date = data["audit_date"] if data["audit_date"] else "Recent Audit"
        st.metric("Audit Date", audit_date)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Visualizations Section
    st.markdown('<div class="sub-header">📈 COMPLIANCE VISUALIZATIONS</div>', unsafe_allow_html=True)
    
    # Gauge Chart
    col1, col2 = st.columns(2)
    
    with col1:
        gauge_fig = create_compliance_gauge(data["compliance_score"], data["risk_category"])
        st.plotly_chart(gauge_fig, use_container_width=True)
    
    with col2:
        # Matplotlib compliance breakdown
        matplotlib_fig = create_matplotlib_compliance_breakdown(data["compliance_report"])
        if matplotlib_fig:
            st.pyplot(matplotlib_fig)
        else:
            st.info("No compliance breakdown data available")
    
    # Bias Analysis Section
    st.markdown('<div class="sub-header">🎯 BIAS & FAIRNESS ANALYSIS</div>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📊 Plotly Charts", "📈 Matplotlib Charts"])
    
    with tab1:
        plotly_fig = create_plotly_bias_chart(data["bias_metrics"])
        if plotly_fig:
            st.plotly_chart(plotly_fig, use_container_width=True)
        else:
            st.warning("No bias metrics available for visualization")
    
    with tab2:
        matplotlib_bias_fig = create_matplotlib_bias_chart(data["bias_metrics"])
        if matplotlib_bias_fig:
            st.pyplot(matplotlib_bias_fig)
        else:
            st.warning("No bias metrics available for visualization")
    
    # Recommendations Section
    st.markdown('<div class="sub-header">🚀 RECOMMENDATIONS & ACTION PLAN</div>', unsafe_allow_html=True)
    
    recommendations = get_recommendations(
        data["risk_category"], 
        data["compliance_score"], 
        data["domain"]
    )
    
    for i, recommendation in enumerate(recommendations, 1):
        st.markdown(f"""
        <div class="recommendation-box">
            <strong>Step {i}:</strong> {recommendation}
        </div>
        """, unsafe_allow_html=True)
    
    # Final Recommendation
    st.markdown('<div class="sub-header">📋 FINAL AUDITOR RECOMMENDATION</div>', unsafe_allow_html=True)

    rec_color = "#dc3545" if "REJECTION" in data["recommendation"] else "#ffc107" if "CONDITIONAL" in data["recommendation"] else "#28a745"

    st.markdown(f"""
    <div class="section-box" style="border-left: 6px solid {rec_color};">
        <h3 style="color: {rec_color}; margin-top: 0;">{data['recommendation']}</h3>
        <p style="font-size: 1.1rem; color: #333333;">
            <strong>Next Steps:</strong> Based on the <strong>{data['risk_category']}</strong> classification, 
            {'🚨 <strong>immediate remediation is required</strong> before deployment' if 'High Risk' in data['risk_category'] else 
            '⚠️ <strong>specific improvements should be implemented</strong> with ongoing monitoring' if 'Medium Risk' in data['risk_category'] else 
            '✅ <strong>the system meets ethical standards</strong> for deployment with continued monitoring'}.
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()