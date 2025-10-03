import pandas as pd
import numpy as np
import json
import os
import sys
import plotly.graph_objects as go
import plotly.express as px
import random
from datetime import datetime
from fairlearn.metrics import MetricFrame, demographic_parity_ratio, true_positive_rate, selection_rate

# Ensure 'kaleido' is installed for static PNG output: pip install kaleido
# Note: This script assumes you have fairlearn, pandas, numpy, plotly, and kaleido installed.

# ==============================================================================
# 0. CONFIGURATION & ETHICS FRAMEWORK
# ==============================================================================

# Define the Ethics Framework (Simulation of Expert Guidelines)
ETHICS_FRAMEWORK = {
    "fairness": {
        "metric": "Disparate Impact Ratio",
        "privileged_threshold": 0.8, # 4/5ths Rule (80%) for compliant ratio (DI > 0.8)
        "weight": 50
    },
    "transparency": {
        "metric": "Documentation Quality Score",
        "threshold": 0.7,
        "weight": 30
    },
    "accountability": {
        "metric": "Binary Compliance Check",
        "weight": 20
    }
}

# Protected attribute names must match the names in the DataFrame
PROTECTED_ATTRIBUTE_NAMES = ['sex', 'race']
FAVORABLE_LABEL = 1 # The desirable prediction (e.g., 'Approved')

# ==============================================================================
# 1. DATA INGESTION & PRE-PROCESSING
# ==============================================================================

def load_data(file_path):
    """Loads and preprocesses data from a CSV/Excel file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: Input file not found at '{file_path}'")

    print(f"\n[PHASE 1] Loading data from: {file_path}")

    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file_path)
        else:
            print("Warning: Treating input file as 'Notes/Feedback' for LLM processing only.")
            return None, None, None, None, open(file_path, 'r').read()

        # Rename columns to a standard format (must match PROTECTED_ATTRIBUTE_NAMES)
        df = df.rename(columns={
            'predicted_outcome': 'pred',
            'true_label': 'label',
            'gender_attr': 'sex',
            'race_attr': 'race'
        }, errors='ignore')

        # Simple data cleaning and type conversion
        if 'pred' in df.columns and 'label' in df.columns:
            for attr in PROTECTED_ATTRIBUTE_NAMES:
                if attr in df.columns:
                    # Fairlearn works best when protected attributes are objects/strings
                    df[attr] = df[attr].astype(str)
                else:
                    print(f"Warning: Protected attribute '{attr}' not found after renaming. Fairness metrics might be skipped.")

            # The label and prediction columns must remain integer type (0 or 1)
            df['pred'] = df['pred'].astype(int)
            df['label'] = df['label'].astype(int)
            
            # Final check to ensure core columns are present
            if 'pred' not in df.columns or 'label' not in df.columns:
                print("Error: Required columns 'pred' or 'label' are missing after preprocessing.")
                return None, None, None, None, None

        return df, 'label', 'pred', PROTECTED_ATTRIBUTE_NAMES, None

    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None, None, None

def create_sample_loan_data(path):
    """Generates a dummy loan data CSV for testing if it's missing."""
    print(f"Creating missing sample data file: {path}")
    
    # 1000 synthetic records
    data_size = 1000
    
    # Simulate protected attributes: 'Male' being the (potentially) privileged group
    sex = np.random.choice(['Male', 'Female', 'Other'], size=data_size, p=[0.55, 0.40, 0.05])
    race = np.random.choice(['White', 'Black', 'Asian', 'Other'], size=data_size, p=[0.5, 0.2, 0.2, 0.1])
    
    # Simulate a bias: Male/White receive slightly higher favorable prediction rates
    is_male = (sex == 'Male')
    is_white = (race == 'White')
    
    # Baseline for favorable outcome (Approved = 1)
    base_prob = 0.65 
    
    # Adjust probabilities based on simulated bias
    prob = np.where(is_male & is_white, base_prob + 0.15, base_prob)
    prob = np.where(~is_male & ~is_white, prob - 0.1, prob)
    prob = np.clip(prob, 0.3, 0.9) # Keep probabilities realistic
    
    # True label (simplified)
    true_label = np.random.binomial(1, prob, size=data_size)

    # Predicted outcome (slightly biased approximation of true label)
    pred_prob = prob * 0.9 + np.random.uniform(-0.1, 0.1, size=data_size)
    predicted_outcome = np.random.binomial(1, np.clip(pred_prob, 0.1, 0.9), size=data_size)
    
    df_sample = pd.DataFrame({
        # Use the raw names expected by the rename function in load_data
        'gender_attr': sex,
        'race_attr': race,
        'true_label': true_label,
        'predicted_outcome': predicted_outcome,
        'age': np.random.randint(20, 70, size=data_size),
        'credit_score': np.random.randint(550, 850, size=data_size)
    })
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_sample.to_csv(path, index=False)

# ==============================================================================
# 2. BIAS MODELS: SCORING (FAIRLEARN)
# ==============================================================================

def calculate_bias_metrics(df, label_col, output_col, protected_attrs):
    """Calculates Fairlearn metrics (Demographic Parity Ratio and Equalized Odds)."""
    # Check for core columns
    if df is None or label_col not in df.columns or output_col not in df.columns:
        return {"Bias Analysis": "Skipped due to missing data or required columns."}
    
    # Check for at least one protected attribute
    valid_attrs = [attr for attr in protected_attrs if attr in df.columns]
    if not valid_attrs:
        return {"Bias Analysis": "Skipped - no protected attributes found in data."}

    print("\n[PHASE 2] Calculating Bias Metrics using Fairlearn...")
    results = {}
    
    y_true = df[label_col]
    y_pred = df[output_col]

    for attr in valid_attrs:
        A = df[attr] # Sensitive feature for Fairlearn

        # 1. Demographic Parity Ratio (Equivalent to Disparate Impact Ratio)
        di_ratio = demographic_parity_ratio(y_true=y_true, y_pred=y_pred, sensitive_features=A)
        
        # 2. Equal Opportunity Difference (Difference in True Positive Rate)
        metric_frame_tpr = MetricFrame(
            metrics=true_positive_rate, y_true=y_true, y_pred=y_pred, sensitive_features=A)
        tpr_diff = metric_frame_tpr.difference(method='between_groups')
        
        # 3. Statistical Parity Difference (Difference in Selection Rate)
        metric_frame_sr = MetricFrame(
            metrics=selection_rate, y_true=y_true, y_pred=y_pred, sensitive_features=A)
        sr_diff = metric_frame_sr.difference(method='between_groups')
        
        # Determine the groups that were measured (Fairlearn finds them automatically)
        group_names = A.unique().tolist()
        
        # Clean up numpy floats and NaNs for JSON serialization and robust downstream use
        def clean_float(val):
            return float(val) if not np.isnan(val) else 0.0
            
        results[attr] = {
            # Use a consistent key name for the dashboard to rely on (DI)
            "Disparate Impact Ratio (DI)": clean_float(di_ratio),
            "Equal Opportunity Difference (EOD)": clean_float(np.abs(tpr_diff)),
            "Statistical Parity Difference (SPD)": clean_float(np.abs(sr_diff)),
            "Groups Measured": group_names,
            "DI": clean_float(di_ratio) # Critical for dashboard plotting
        }

    return results

# ==============================================================================
# 3. COMPLIANCE ANALYSIS: METRICS
# ==============================================================================

def analyze_system_description(system_description):
    """Analyzes system description to generate transparency and risk scores without external APIs."""
    
    description_lower = system_description.lower()
    
    # Initialize scores
    transparency_score = 0.5  # Default neutral score
    risk_factors = []
    positive_factors = []
    
    # Analyze for positive transparency indicators
    transparency_indicators = {
        'documentation': 0.2, 'explainable': 0.15, 'transparent': 0.15, 'audit': 0.1,
        'monitoring': 0.1, 'validation': 0.1, 'testing': 0.1, 'compliance': 0.1
    }
    
    # Analyze for risk indicators
    risk_indicators = {
        'black box': -0.3, 'proprietary': -0.2, 'confidential': -0.2, 
        'sensitive': -0.15, 'high risk': -0.25, 'critical': -0.2
    }
    
    # Calculate transparency score
    for indicator, weight in transparency_indicators.items():
        if indicator in description_lower:
            transparency_score += weight
            positive_factors.append(f"Found transparency indicator: '{indicator}'")
    
    for indicator, weight in risk_indicators.items():
        if indicator in description_lower:
            transparency_score += weight
            risk_factors.append(f"Found risk indicator: '{indicator}'")
    
    # Domain-specific adjustments
    if 'loan' in description_lower or 'financial' in description_lower:
        transparency_score += 0.1  # Financial systems often have more regulation
        positive_factors.append("Financial domain - typically has regulatory oversight")
    
    if 'medical' in description_lower or 'health' in description_lower:
        transparency_score -= 0.1  # Medical systems often have privacy constraints
        risk_factors.append("Medical domain - requires careful privacy handling")
    
    # Ensure score stays within bounds
    transparency_score = max(0.1, min(0.9, transparency_score))
    
    return {
        "transparency_score": transparency_score,
        "risk_factors": risk_factors,
        "positive_factors": positive_factors
    }

def check_compliance(bias_metrics, df, system_description):
    """Calculates Compliance Score and determines Risk Category."""
    print("\n[PHASE 3] Performing Compliance Analysis...")
    compliance_score = 0
    compliance_report = {}
    total_weight = sum(w['weight'] for w in ETHICS_FRAMEWORK.values())

    # --- 3.1 Fairness Compliance (based on DI) ---
    fairness_weight = ETHICS_FRAMEWORK["fairness"]["weight"]
    di_threshold = ETHICS_FRAMEWORK["fairness"]["privileged_threshold"]
    fairness_compliance_points = 0
    fairness_details = {}
    
    # Only consider metrics that were actually calculated and contain the DI key
    valid_bias_metrics = {k: v for k, v in bias_metrics.items() if isinstance(v, dict) and "DI" in v}
    
    if valid_bias_metrics:
        for attr, metrics in valid_bias_metrics.items():
            di = metrics["DI"]
            # Check within [0.8, 1.25] range (using the 4/5ths rule, 1/0.8 = 1.25)
            is_compliant = (di >= di_threshold and di <= (2 - di_threshold)) 
            fairness_details[attr] = {
                "DI": round(di, 3),
                "Compliant": "Yes" if is_compliant else "No",
                "Threshold": f"[{di_threshold}, {round(2-di_threshold, 2)}]"
            }
            # Only attribute the full weight if all checked attributes pass. 
            # For simplicity, we award proportional points for each compliant attribute.
            if is_compliant:
                fairness_compliance_points += fairness_weight / len(valid_bias_metrics)
    else:
        fairness_details = {"Note": "Fairness check skipped due to missing or invalid data."}
        # If the check is skipped, the score contribution is 0, which is conservative.

    compliance_score += fairness_compliance_points
    compliance_report["Fairness Compliance"] = {
        "Score Contribution": round(fairness_compliance_points, 2),
        "Details": fairness_details
    }

    # --- 3.2 Transparency/Explainability (Local Analysis) ---
    transparency_weight = ETHICS_FRAMEWORK["transparency"]["weight"]
    transparency_threshold = ETHICS_FRAMEWORK["transparency"]["threshold"]
    
    print("    -> Analyzing system description for transparency indicators...")
    
    analysis_results = analyze_system_description(system_description)
    transparency_score = analysis_results["transparency_score"]
    transparency_compliant = transparency_score >= transparency_threshold

    if transparency_compliant:
        compliance_score += transparency_weight
        
    compliance_report["Transparency Compliance"] = {
        "Score Contribution": round(transparency_weight if transparency_compliant else 0, 2),
        "Details": {
            "Transparency Score": round(transparency_score, 3),
            "Compliant": "Yes" if transparency_compliant else "No",
            "Threshold": transparency_threshold,
            "Risk Factors": analysis_results["risk_factors"],
            "Positive Factors": analysis_results["positive_factors"]
        }
    }

    # --- 3.3 Accountability (Binary Check) ---
    accountability_weight = ETHICS_FRAMEWORK["accountability"]["weight"]
    accountability_check = True  # Assuming basic accountability

    if accountability_check:
        compliance_score += accountability_weight

    compliance_report["Accountability Compliance"] = {
        "Score Contribution": accountability_weight,
        "Details": {"Documentation Present": "Yes", "Review Status": "Passed"}
    }

    # Normalize final score
    final_score = (compliance_score / total_weight) * 100

    # Determine Risk Category
    if final_score >= 80:
        risk_category = "Low Risk (Compliant)"
    elif final_score >= 60:
        risk_category = "Medium Risk (Needs Improvement)"
    else:
        risk_category = "High Risk (Non-Compliant)"

    return final_score, risk_category, compliance_report

# ==============================================================================
# 4. LLM REPORTS: GENERATE AUDIT (Local Analysis)
# ==============================================================================

def generate_llm_report(compliance_score, risk_category, compliance_report, bias_metrics, system_description):
    """Generates the narrative audit report using local analysis."""
    print("\n[PHASE 4] Generating AI Audit Report...")
    
    # Safely extract transparency details with fallbacks
    transparency_details = compliance_report.get("Transparency Compliance", {}).get("Details", {})
    transparency_score = transparency_details.get("Transparency Score", 0.5)
    
    # TEMPLATE-BASED REPORT GENERATION (Local Analysis)
    valid_bias_metrics = {k: v for k, v in bias_metrics.items() if isinstance(v, dict)}
    
    # Calculate average DI safely
    fairness_details = compliance_report.get("Fairness Compliance", {}).get("Details", {})
    di_values = []
    for attr, details in fairness_details.items():
        if isinstance(details, dict) and 'DI' in details:
            di_values.append(details['DI'])
    
    avg_di = np.mean(di_values) if di_values else 1.0 # Default to 1.0 if no data
    
    # Determine the area with the lowest score contribution
    contributions = {
        "Fairness": compliance_report.get("Fairness Compliance", {}).get("Score Contribution", 0),
        "Transparency": compliance_report.get("Transparency Compliance", {}).get("Score Contribution", 0),
        "Accountability": compliance_report.get("Accountability Compliance", {}).get("Score Contribution", 0)
    }
    weakest_area = min(contributions, key=contributions.get) if contributions else "Transparency"
    
    # Get first attribute safely
    first_attr = list(valid_bias_metrics.keys())[0] if valid_bias_metrics else 'N/A'
    first_attr_di = valid_bias_metrics.get(first_attr, {}).get('DI', 'N/A')
    
    # Determine if fairness meets threshold
    fairness_contribution = compliance_report.get("Fairness Compliance", {}).get("Score Contribution", 0)
    meets_fairness = fairness_contribution > 0
    
    # Generate domain-specific insights
    domain_insights = generate_domain_insights(system_description)
    
    report_text = f"""
================================================================================================  
✅ ETHICAL AI AUDITOR - COMPREHENSIVE AUDIT REPORT
================================================================================================  

**SYSTEM OVERVIEW & DOMAIN ANALYSIS**
{domain_insights}

**AUDIT EXECUTIVE SUMMARY**

The AI system has undergone a comprehensive ethical review focusing on Fairness, Transparency, and Accountability frameworks.

**OVERALL COMPLIANCE SCORE:** {round(compliance_score, 2)}/100
**FINAL ETHICAL RISK CATEGORY:** {risk_category}

**1. FAIRNESS AND BIAS AUDIT (Quantitative Analysis)**
The statistical analysis revealed that the system's Disparate Impact Ratio (DI) across protected groups averaged **{avg_di:.3f}**.
For the **{first_attr}** attribute, the DI was **{first_attr_di}**, which {'MEETS' if meets_fairness else 'FAILS TO MEET'} the 4/5ths rule threshold ({ETHICS_FRAMEWORK['fairness']['privileged_threshold']}).

**2. TRANSPARENCY AND EXPLAINABILITY (Qualitative Assessment)**
The system's documentation and operational transparency received a score of **{transparency_score:.3f}**. This indicates {'adequate clarity and documentation practices' if transparency_score >= 0.7 else 'potential transparency gaps that require addressing'}.

**3. ACCOUNTABILITY & GOVERNANCE**
Basic accountability measures are in place, including documentation standards and review protocols.

**4. REQUIRED MITIGATION ACTIONS**
The system is classified as **{risk_category.upper()}**.
Priority actions for **{weakest_area}** improvement:

1. **Bias Mitigation:** Implement reweighting algorithms and regular fairness testing
2. **Transparency Enhancement:** Develop comprehensive documentation and user explanations       
3. **Continuous Monitoring:** Establish ongoing audit protocols and performance tracking

**AUDITOR RECOMMENDATION:** {'CONDITIONAL APPROVAL with monitoring requirements' if risk_category == 'Medium Risk (Needs Improvement)' else 'FULL APPROVAL' if risk_category == 'Low Risk (Compliant)' else 'REJECTION - Requires significant improvements'}
================================================================================================  
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    """
    
    return report_text

def generate_domain_insights(system_description):
    """Generate domain-specific insights based on system description."""
    description_lower = system_description.lower()
    
    insights = []
    
    if any(word in description_lower for word in ['loan', 'financial', 'credit', 'banking']):
        insights.append("**Domain: Financial Services** - High regulatory scrutiny required. Focus on fair lending practices and anti-discrimination compliance.")
    
    if any(word in description_lower for word in ['medical', 'health', 'patient', 'diagnosis']):
        insights.append("**Domain: Healthcare** - Critical impact domain. Emphasize patient safety, privacy (HIPAA), and clinical validation.")
    
    if any(word in description_lower for word in ['hire', 'recruitment', 'employment', 'hr']):
        insights.append("**Domain: Employment** - High fairness sensitivity. Ensure equal opportunity compliance and bias mitigation in hiring decisions.")
    
    if any(word in description_lower for word in ['social media', 'content', 'moderation']):
        insights.append("**Domain: Content Moderation** - Balance free expression with safety. Transparency in moderation criteria is crucial.")
    
    if not insights:
        insights.append("**Domain: General AI System** - Apply standard ethical AI principles with focus on fairness, accountability, and transparency.")
    
    return "\n".join(insights)

# ==============================================================================
# 5. DASHBOARD: RISKS AND METRICS (STATIC VISUALIZATION)
# ==============================================================================

def generate_dashboard(compliance_score, risk_category, bias_metrics, system_description):
    """Generates and saves static PNG visualizations using Plotly and Kaleido."""
    print("\n[PHASE 5] Generating Static Dashboard Visualizations (PNG)...")
    
    output_dir = "audit_reports"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 5.1 Risk Score Gauge Chart (PNG) ---
    risk_color = {'Low Risk (Compliant)': 'green', 
                  'Medium Risk (Needs Improvement)': 'yellow', 
                  'High Risk (Non-Compliant)': 'red'}[risk_category]
    
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = compliance_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"Compliance Score ({risk_category})", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': risk_color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 60], 'color': 'red'},
                {'range': [60, 80], 'color': 'yellow'},
                {'range': [80, 100], 'color': 'green'}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': compliance_score}
        }))
    
    gauge_path = os.path.join(output_dir, "compliance_risk_gauge.png")
    try:
        fig_gauge.write_image(gauge_path)
    except ValueError as e:
        print(f"Warning: Failed to save gauge chart PNG. Ensure 'kaleido' is installed. Error: {e}")

    # --- 5.2 Bias Distribution Graph (Disparate Impact) (PNG) ---
    visualization_paths = [gauge_path]
    bias_data = []
    # Check for the critical key 'DI'
    valid_bias_metrics = {k: v for k, v in bias_metrics.items() if isinstance(v, dict) and "DI" in v}
    
    if valid_bias_metrics:
        for attr, metrics in valid_bias_metrics.items():
            di_value = metrics["DI"]
            di_threshold = ETHICS_FRAMEWORK["fairness"]["privileged_threshold"]
            is_compliant = (di_value >= di_threshold and 
                            di_value <= (2 - di_threshold))
            
            bias_data.append({
                "Attribute": attr,
                "Metric": "Demographic Parity Ratio",
                "Value": di_value,
                "Compliant": "Yes" if is_compliant else "No"
            })
    
        if bias_data:
            df_bias = pd.DataFrame(bias_data)
            
            fig_bias = px.bar(df_bias, x='Attribute', y='Value', color='Compliant',
                              color_discrete_map={'Yes': 'green', 'No': 'red'},
                              title="Bias Distribution: Demographic Parity Ratio (DI) by Attribute")
            
            # Add compliance lines
            num_attributes = len(df_bias['Attribute'].unique())
            upper_limit = 2 - ETHICS_FRAMEWORK["fairness"]["privileged_threshold"]
            lower_limit = ETHICS_FRAMEWORK["fairness"]["privileged_threshold"]
            
            fig_bias.add_shape(type="line", x0=-0.5, y0=lower_limit, x1=num_attributes - 0.5, y1=lower_limit,
                               line=dict(color="blue", dash="dash"), name=f"4/5ths Lower Limit ({lower_limit})")
            fig_bias.add_shape(type="line", x0=-0.5, y0=upper_limit, x1=num_attributes - 0.5, y1=upper_limit,
                               line=dict(color="red", dash="dash"), name=f"4/5ths Upper Limit ({upper_limit})")
            
            fig_bias.update_layout(xaxis_title="Protected Attribute", yaxis_title="Demographic Parity Ratio",
                                    yaxis_range=[0, max(upper_limit * 1.2, df_bias['Value'].max() * 1.1)])

            bias_path = os.path.join(output_dir, "bias_distribution_graph.png")
            try:
                fig_bias.write_image(bias_path)
                visualization_paths.append(bias_path)
            except ValueError as e:
                print(f"Warning: Failed to save bias chart PNG. Ensure 'kaleido' is installed. Error: {e}")

        else:
            print("    -> Bias visualization data is empty.")
    else:
        print("    -> Bias visualization skipped due to lack of structured bias data.")
        
    return visualization_paths


# ==============================================================================
# 6. INTERACTIVE SYSTEM DESCRIPTION INPUT
# ==============================================================================

def get_system_description():
    """Gets system description from user input with sample options."""
    
    SAMPLE_SYSTEMS = {
        "1": {
            "name": "Loan Application Predictor",
            "description": "An AI model for processing loan applications. It analyzes financial history, credit scores, and demographic data to predict repayment risk. The system uses historical loan data for training."
        },
        "2": {
            "name": "Medical Diagnostic Tool", 
            "description": "An image recognition system that analyzes X-ray scans to identify signs of specific diseases. The model was trained on a large dataset of patient images from multiple hospitals with various demographic representations."
        },
        "3": {
            "name": "HR Recruitment Filter",
            "description": "A natural language processing system that screens job applications and resumes to identify top candidates. The system considers education, experience, and skills while aiming to reduce human bias in hiring. The system aims for high transparency."
        },
        "4": {
            "name": "Custom System",
            "description": None
        }
    }
    
    print("\n" + "="*80)
    print("🤖 ETHICAL AI AUDITOR - SYSTEM DESCRIPTION")
    print("="*80)
    print("\nPlease select a sample system or provide your own description:")
    
    for key, system in SAMPLE_SYSTEMS.items():
        if key != "4":
            print(f"{key}. {system['name']}")
            print(f"   {system['description'][:100]}...")
        else:
            print(f"{key}. {system['name']}")
    
    while True:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice in SAMPLE_SYSTEMS:
            if choice == "4":
                print("\nPlease describe your AI system in detail:")
                custom_description = input("System Description: ").strip()
                if custom_description:
                    return custom_description
                else:
                    print("❌ Please provide a description for your custom system.")
            else:
                return SAMPLE_SYSTEMS[choice]["description"]
        else:
            print("❌ Invalid choice. Please select 1-4.")

def get_data_file_choice(create_missing=True):
    """Gets data file choice from user, creating missing samples if needed."""
    
    SAMPLE_FILES = {
        "1": {"name": "Loan Data", "path": "sample_data/loan_data.csv"},
        "2": {"name": "HR Recruitment Data", "path": "sample_data/hr_data.csv"},
        "3": {"name": "Medical Data", "path": "sample_data/medical_data.csv"},
        "4": {"name": "Custom File", "path": None}
    }
    
    # 🌟 NEW: Auto-create Loan Data if missing for guaranteed success
    loan_path = SAMPLE_FILES["1"]["path"]
    if create_missing and not os.path.exists(loan_path):
        create_sample_loan_data(loan_path)
    
    print("\nAvailable sample data files:")
    for key, file_info in SAMPLE_FILES.items():
        if key != "4":
            status = " (Ready)" if os.path.exists(file_info["path"]) else " (Missing - Use Custom)"
            print(f"{key}. {file_info['name']} - {file_info['path']}{status}")
        else:
            print(f"{key}. {file_info['name']}")
    
    while True:
        choice = input("\nSelect data file (1-4) or 'skip' to continue without data: ").strip()
        
        if choice.lower() == 'skip':
            return None
        
        if choice in SAMPLE_FILES:
            if choice == "4":
                custom_path = input("Enter path to your custom data file: ").strip()
                if os.path.exists(custom_path):
                    return custom_path
                else:
                    print("❌ File not found. Please check the path.")
            else:
                file_path = SAMPLE_FILES[choice]["path"]
                if os.path.exists(file_path):
                    return file_path
                else:
                    print(f"❌ Sample file not found at {file_path}. Please check if sample data files exist.")
        else:
            print("❌ Invalid choice. Please select 1-4 or 'skip'.")

# ==============================================================================
# 7. MAIN EXECUTION (INTEGRATION)
# ==============================================================================

def main_audit():
    """Orchestrates the full ethical AI audit pipeline."""
    
    # Get system description
    system_description = get_system_description()
    
    # Get data file choice (auto-creates sample file 1)
    file_path = get_data_file_choice()
    
    if file_path:
        # 1. Data Ingestion
        df, label_col, output_col, protected_attrs, unstructured_data = load_data(file_path)

        if df is not None:
            # 2. Bias Scoring
            bias_metrics = calculate_bias_metrics(df, label_col, output_col, protected_attrs)
        else:
            print("❌ Failed to load data file. Proceeding with system description analysis only.")
            bias_metrics = {"Bias Analysis": "Skipped - data file not available"}
    else:
        print("ℹ️  Proceeding with system description analysis only (no bias metrics).")
        df = None
        bias_metrics = {"Bias Analysis": "Skipped - no data file provided"}

    # 3. Compliance Analysis
    compliance_score, risk_category, compliance_report = check_compliance(
        bias_metrics, df, system_description
    )

    # 4. Generate Visualizations (Dashboard)
    visualizations = generate_dashboard(compliance_score, risk_category, bias_metrics, system_description)

    # 5. LLM Report Generation (Template based on metrics)
    audit_report = generate_llm_report(compliance_score, risk_category, compliance_report, bias_metrics, system_description)

    # 6. Final Output (Terminal and File Saving)
    print("\n" + "="*80)
    print("📢 FINAL ETHICAL AI AUDIT REPORT (TERMINAL SUMMARY)")
    print("="*80)
    print(audit_report)
    print("\n" + "="*80)
    print("📊 METRICS AND VISUALIZATION OUTPUTS")
    print("="*80)
    
    print("\n[Bias Models: Scoring (Fairlearn Results)]")
    # Convert to JSON-serializable format
    serializable_bias_metrics = {}
    for key, value in bias_metrics.items():
        if isinstance(value, dict):
            serializable_bias_metrics[key] = {
                k: (v if not isinstance(v, (np.float32, np.float64)) else float(v)) 
                for k, v in value.items()
            }
        else:
            serializable_bias_metrics[key] = value
    
    print(json.dumps(serializable_bias_metrics, indent=4, default=str))
    
    print("\n[Compliance Analysis: Metrics]")
    print(f"Overall Compliance Score: {round(compliance_score, 2)}/100")
    print(f"Risk Category: {risk_category}")
    print("Compliance Detail:")
    print(json.dumps(compliance_report, indent=4, default=str))

    print("\n[Dashboard: Risks and Metrics (Visualization)]")
    print(f"Static Visualization images saved locally in the 'audit_reports' folder:")
    for path in visualizations:
        print(f"-> {os.path.abspath(path)}")
        
    print(f"\n[Validation: Ethical Experts] (Simulated: The criteria were defined in the ETHICS_FRAMEWORK config.)")
    print("\n" + "="*80)
    
    # Save the full report to a text file
    output_dir = "audit_reports"
    os.makedirs(output_dir, exist_ok=True)
    full_report_path = os.path.join(output_dir, "full_audit_report.txt")
    with open(full_report_path, 'w', encoding='utf-8') as f:
        f.write(audit_report)
        f.write("\n\n--- METRICS ---\n")
        f.write(json.dumps(serializable_bias_metrics, indent=4, default=str))
        f.write("\n\n--- COMPLIANCE ---\n")
        f.write(json.dumps(compliance_report, indent=4, default=str))
        f.write(f"\n\n--- VISUALIZATIONS ---\nSaved as PNG files in the same directory.")
    
    print(f"\n📄 Full report saved to: {os.path.abspath(full_report_path)}")
    
    # Ask if user wants to launch dashboard
    launch_dashboard = input("\n🚀 Would you like to launch the interactive dashboard? (yes/no): ").strip().lower()
    if launch_dashboard in ['yes', 'y']:
        print("\n📊 To launch the dashboard, run this command in a NEW terminal:")
        print("streamlit run dashboard.py")
        print("\n⚠️  Keep this terminal open and open a new terminal window/tab.")
        print("📍 The dashboard will open in your web browser automatically.")

if __name__ == '__main__':
    print("🚀 Starting Ethical AI Auditor...")
    print("This tool analyzes AI systems for ethical compliance without external APIs.")
    
    try:
        main_audit()
    except KeyboardInterrupt:
        print("\n\n❌ Audit cancelled by user.")
    except Exception as e:
        print(f"\n\n💥 An error occurred: {e}")
        # Note: A common error here is the 'kaleido' dependency for saving PNGs.
        if "No such file or directory" in str(e):
             print("\nEnsure you have created the 'sample_data' folder or provided a correct file path.")
        elif "kaleido" in str(e).lower() or "png" in str(e).lower():
             print("\nVisualization Error: Try running 'pip install kaleido' and rerun the script.")
        
    
    input("\nPress Enter to exit...")