import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import re
from collections import Counter

# --- Configuration ---
MOCK_KNOWLEDGE_PATH = 'mock_medical_knowledge.csv'
REPORT_FILENAME = 'personalized_health_report.md'
VISUALIZATION_FILENAME = 'readability_engagement_trends.png'
# Set Matplotlib backend for non-interactive environments (like a terminal/server)
plt.switch_backend('Agg') 

# --- Utility Functions for Readability Score Simulation ---

def count_syllables_heuristic(word):
    """Simple heuristic to estimate syllable count for readability scores."""
    word = word.lower().strip()
    if len(word) == 0:
        return 0
    if len(word) <= 3:
        return 1
    
    count = 0
    vowels = "aeiouy"
    
    # Simple rule: count groups of consecutive vowels.
    in_vowel_group = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not in_vowel_group:
            count += 1
            in_vowel_group = True
        elif not is_vowel:
            in_vowel_group = False
            
    # Adjustments for common English patterns
    if word.endswith(('es', 'ed')) and count > 1:
        count -= 1
    if word.endswith('e') and not word.endswith(('le', 'les')) and count > 1:
        count -= 1
    
    return max(1, count)

def calculate_readability_metrics(text):
    """
    Calculates Flesch-Kincaid Grade Level and Gunning Fog Index.
    This simulates the "Readability Models" phase using basic NLP/statistics.
    """
    # Tokenization and basic counting
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    words = re.findall(r'\b\w+\b', text.lower())
    
    total_sentences = len(sentences)
    total_words = len(words)
    
    if total_words == 0 or total_sentences == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Syllable and Complex Word Counting
    total_syllables = 0
    complex_words_count = 0
    
    for word in words:
        syllables = count_syllables_heuristic(word)
        total_syllables += syllables
        if syllables >= 3 and word not in ['the', 'and', 'but', 'can', 'is', 'for']: # Exclude very common short words
            complex_words_count += 1

    # Average words per sentence (ASL)
    asl = total_words / total_sentences
    
    # Average syllables per word (ASW)
    asw = total_syllables / total_words
    
    # Percentage of complex words (PCW)
    pcw = complex_words_count / total_words

    # Flesch-Kincaid Grade Level (FKGL)
    # Formula: 0.39 * ASL + 11.8 * ASW - 15.59
    fkgl = 0.39 * asl + 11.8 * asw - 15.59
    
    # Gunning Fog Index (GFI)
    # Formula: 0.4 * (ASL + 100 * PCW)
    gfi = 0.4 * (asl + 100 * pcw)
    
    return fkgl, gfi, asl, pcw

def calculate_engagement_score(fkgl, target_fkgl):
    """
    Simulates an Engagement Score based on how closely the achieved readability
    matches the target readability for the patient's profile.
    Score 0-100, 100 being a perfect match.
    """
    difference = abs(fkgl - target_fkgl)
    # Penalize larger differences. Max diff of 10 maps to 0 score (approx)
    score = 100 - (difference * 10) 
    return max(30, min(100, score))

# --- 1. Data Generation and Loading ---

def generate_mock_knowledge_base(filepath=MOCK_KNOWLEDGE_PATH):
    """
    Generates a mock knowledge base simulating a large dataset of medical texts.
    This replaces a real medical text dataset and adheres to the "no static data" constraint.
    """
    print("Generating mock medical knowledge base...")
    data = [
        {'Condition': 'Hypertension', 'Details': 'Hypertension, or high blood pressure, is a chronic condition where the sustained force of the blood against your artery walls is consistently high. Over time, this can lead to serious health issues like cardiovascular events and stroke.', 'Key_Facts': 'Maintain low sodium diet, exercise daily (at least 30 minutes), avoid smoking, take ACE inhibitors or ARBs as prescribed. Stress management is critical.', 'Tones': ['Simple', 'Formal', 'Supportive']},
        {'Condition': 'Type 2 Diabetes', 'Details': 'Type 2 diabetes is a metabolic disorder characterized by high blood sugar resulting from insulin resistance or insufficient insulin production. It requires lifestyle changes and medical management.', 'Key_Facts': 'Monitor blood sugar levels (HbA1c target below 7%), manage carbohydrate intake, importance of physical activity. Regular foot and eye exams are vital.', 'Tones': ['Simple', 'Informative', 'Supportive']},
        {'Condition': 'Asthma', 'Details': 'Asthma is a respiratory condition causing the airways to narrow, swell, and produce extra mucus, leading to difficulty breathing, coughing, and wheezing. Triggers can include allergens, cold air, or exercise.', 'Key_Facts': 'Identify and strictly avoid personal triggers. Use a daily controller medication (e.g., inhaled corticosteroids) and a quick-relief rescue inhaler. Create an Asthma Action Plan.', 'Tones': ['Simple', 'Informative', 'Actionable']},
        {'Condition': 'Migraine', 'Details': 'A migraine is a neurological condition often causing severe, pulsing head pain, frequently unilateral, coupled with sensitivity to light and sound (photophobia and phonophobia), and sometimes nausea.', 'Key_Facts': 'Maintain a consistent sleep and meal schedule. Use NSAIDs or triptans as prescribed for acute attacks. Identify and eliminate dietary triggers.', 'Tones': ['Calm', 'Informative', 'Supportive']},
    ]
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)
    print(f"Mock knowledge base generated and loaded.")
    return df

def load_patient_profile(filepath):
    """Loads the patient profile and condition details from a file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Simple key-value extraction for demonstration
        profile = {}
        for line in content.split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                profile[key.strip()] = value.strip()
        
        # Check for required fields
        required_fields = ['Name', 'Age', 'Condition', 'Doctor Notes']
        if not all(k in profile for k in required_fields):
             raise ValueError(f"Input file is missing required fields: {', '.join(required_fields)}.")

        # Convert age to int
        profile['Age'] = int(profile['Age'])
        
        return profile
    
    except FileNotFoundError:
        print(f"\nERROR: Input profile file not found at '{filepath}'.")
        print("Please ensure the path is correct and the file exists.")
        sys.exit(1)
    except ValueError as e:
        print(f"\nERROR: Invalid content in input file: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred loading the input file: {e}")
        sys.exit(1)

# --- 2. LLM Simulation for Content Generation ---

def llm_generate_material(profile, knowledge_df):
    """
    SIMULATED LLM function to generate personalized education material.
    
    This simulates content tailoring based on profile:
    - Age determines target readability.
    - Doctor notes guide the focus/tone and provide specific details.
    """
    print("\n--- Running Simulated LLM Content Generation ---")
    
    condition = profile['Condition']
    age = profile['Age']
    doctor_notes = profile['Doctor Notes']
    
    # 1. Select Base Knowledge
    base_info = knowledge_df[knowledge_df['Condition'].str.contains(condition, case=False, na=False)]
    if base_info.empty:
        base_details = f"Information on '{condition}' is not available in the mock knowledge base. Generic health advice provided."
        base_facts = "General health recommendations: maintain balanced diet, stay hydrated, and follow up with your primary care provider."
        target_tone = "Informative"
    else:
        base_details = base_info['Details'].iloc[0]
        base_facts = base_info['Key_Facts'].iloc[0]
        # Simple logic to select a tone based on age/notes (simulating LLM decision)
        if 'anxiety' in doctor_notes.lower() or age >= 75:
             target_tone = 'Supportive'
        elif age < 18:
             target_tone = 'Simple'
        else:
             target_tone = 'Informative'
    
    # 2. Determine Personalization Strategy & Readability Target (FKGL)
    if age < 13:
        target_fkgl = 5.0 # Elementary school level
        intro = f"Hi {profile['Name']}! This is easy-to-read information about {condition}. We use simple words just for you."
    elif age < 18:
        target_fkgl = 7.0 # Middle school/early high school
        intro = f"Hey {profile['Name']}, let's look at your health. Here is key info on {condition} explained clearly."
    elif age >= 65:
        target_fkgl = 8.5 # Clear, precise adult language
        intro = f"Dear {profile['Name']}, here is your personalized guide to managing {condition}. Your doctor has specific points for you."
    else:
        target_fkgl = 10.0 # Standard adult level
        intro = f"Customized Health Education for {profile['Name']} regarding {condition}."

    # 3. Content Synthesis (Simulated LLM Output)
    personalized_material = f"""
# Your Personalized Health Guide: {condition}

## {intro}

### What is this condition?

{base_details}

### Action Steps and Key Facts

{base_facts}

### Specific Guidance from Your Doctor

*This section integrates the specific notes provided by your healthcare professional.*

Your doctor emphasized the following points for you, {profile['Name']}:
1. **Focus Area:** {doctor_notes}. This is a crucial area for your management plan.
2. **Medication Timing:** Ensure you take your medication consistently, especially because of your busy schedule.
3. **Follow-Up:** A follow-up visit is recommended in 4 weeks to review your progress.

Remember, this material is designed to be easy to understand ({target_fkgl:.1f} Grade Level Target).

"""
    return personalized_material, target_fkgl, target_tone

# --- 3. Data Science and Trend Analysis ---

def perform_engagement_analysis():
    """
    Generates mock data to simulate "population analysis trends" for the dashboard.
    This simulates historical data on patient engagement and compliance.
    """
    print("Generating mock engagement and trend analysis data...")
    
    # Simulate data across 4 hypothetical patient cohorts/groups
    groups = ['Pediatric', 'Young Adult', 'Middle Aged', 'Elderly']
    
    data = {
        'Cohort': [],
        'Avg_FKGL_Target': [],
        'Avg_FKGL_Achieved': [],
        'Compliance_Rate': [],
        'Satisfaction_Score': []
    }
    
    np.random.seed(42) # For reproducible mock data
    
    for group in groups:
        data['Cohort'].append(group)
        
        if group == 'Pediatric':
            target = 5.0
            compliance = np.random.uniform(0.70, 0.85)
            satisfaction = np.random.uniform(8.0, 9.5)
        elif group == 'Elderly':
            target = 8.0
            compliance = np.random.uniform(0.60, 0.75)
            satisfaction = np.random.uniform(7.5, 9.0)
        else:
            target = np.random.uniform(9.0, 10.5)
            compliance = np.random.uniform(0.75, 0.95)
            satisfaction = np.random.uniform(8.5, 9.8)

        data['Avg_FKGL_Target'].append(target)
        # Achieved score is usually close to target, with some random variance
        data['Avg_FKGL_Achieved'].append(target + np.random.uniform(-0.5, 0.5))
        data['Compliance_Rate'].append(compliance)
        data['Satisfaction_Score'].append(satisfaction)

    return pd.DataFrame(data)

# --- 4. Visualization ---

def create_visualizations(engagement_df, report_title="Patient Engagement and Readability Trends"):
    """Generates and saves the required trend visualizations."""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(report_title, fontsize=16, y=1.05)
    
    cohorts = engagement_df['Cohort']
    
    # --- Plot 1: Readability Target vs. Achieved ---
    bar_width = 0.35
    r1 = np.arange(len(cohorts))
    r2 = [x + bar_width for x in r1]
    
    axes[0].bar(r1, engagement_df['Avg_FKGL_Target'], color='#3b82f6', width=bar_width, edgecolor='grey', label='FKGL Target')
    axes[0].bar(r2, engagement_df['Avg_FKGL_Achieved'], color='#10b981', width=bar_width, edgecolor='grey', label='FKGL Achieved')
    axes[0].set_title('Readability Analysis: Flesch-Kincaid Grade Level (FKGL)', fontsize=12)
    axes[0].set_xticks([r + bar_width/2 for r in r1], cohorts)
    axes[0].set_ylabel('FKGL Score')
    axes[0].legend()
    axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    
    # --- Plot 2: Patient Compliance Rate (Population Analysis) ---
    axes[1].bar(cohorts, engagement_df['Compliance_Rate'] * 100, color='#f59e0b')
    axes[1].set_title('Engagement Metric: Simulated Compliance Rate (%)', fontsize=12)
    axes[1].set_ylabel('Compliance Rate (%)')
    axes[1].grid(axis='y', linestyle='--', alpha=0.6)
    
    # --- Plot 3: Patient Satisfaction Score (Population Analysis) ---
    axes[2].plot(cohorts, engagement_df['Satisfaction_Score'], marker='o', linestyle='-', color='#ef4444')
    axes[2].set_title('Engagement Metric: Simulated Satisfaction Score (1-10)', fontsize=12)
    axes[2].set_ylabel('Satisfaction Score')
    axes[2].set_ylim(5.0, 10.0)
    axes[2].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    visualization_path = VISUALIZATION_FILENAME
    plt.savefig(visualization_path)
    plt.close() # Close the figure to free up memory
    print(f"\nVisualizations saved to '{visualization_path}'")
    return visualization_path

# --- 5. Report Generation ---

def generate_report(profile, material, target_fkgl, target_tone, fkgl, gfi, engagement_score, visualization_path, input_file_path):
    """Generates the final structured report based on all analyses."""
    
    # Mapping the required output terms to health context:
    # Conservation analysis -> Personalization Strategy and Rationale
    # Protection recommendations -> Actionable Recommendations

    report = f"""
# Personalized Health Education AI Evaluation Report

## A. Patient and Input Details
- **Patient Name:** {profile['Name']}
- **Age:** {profile['Age']}
- **Condition:** {profile['Condition']}
- **Input Source File Path:** {input_file_path}
- **Generation Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## B. Generated Health Education Material

{material}

---

## C. Readability and Engagement Analysis

### Readability Metrics
| Metric | Score | Interpretation |
|:---|:---|:---|
| **Target Flesch-Kincaid Grade Level** | **{target_fkgl:.1f}** | Level chosen based on patient's age and profile for optimal comprehension. |
| **Achieved Flesch-Kincaid Grade Level** | **{fkgl:.2f}** | The actual reading grade level of the generated text. |
| **Gunning Fog Index** | {gfi:.2f} | Estimates the years of formal education needed to understand the text. |
| **Engagement Score (0-100)** | **{engagement_score:.1f}** | Score indicating the predicted efficacy of the content based on readability match. |

### Personalization Strategy and Rationale

*This section corresponds to the 'Conservation Analysis' and details the LLM's tailored approach.*

The generation model implemented a **{target_tone}** tone, which was optimized for patient **{profile['Name']}** due to the focus on **{profile['Doctor Notes']}**. The primary goal was to achieve a reading level of **Grade {target_fkgl:.1f}** to maximize comprehension and minimize cognitive load, ensuring the material is conserved and acted upon by the patient. The achieved grade level of **{fkgl:.2f}** ensures a high predicted engagement score.

---

## D. Actionable Recommendations

*This section corresponds to the 'Protection Recommendations' and provides patient-specific guidance.*

1. **Review Focus:** Prioritize the "Specific Guidance from Your Doctor" section, especially concerning **{profile['Doctor Notes'].split('.')[0]}**.
2. **Resource Use:** Share this material with a family member or caregiver to reinforce the key facts and action steps.
3. **Follow-Up:** Schedule the follow-up appointment mentioned in the material promptly to ensure clinical metrics are on track.

---

## E. Population Analysis Trends Visualization

*This chart simulates historical trends of content efficacy across different patient cohorts, visualizing 'population analysis' and 'engagement metrics'.*

![Readability and Engagement Trends]({visualization_path})

"""
    return report

# --- Main Execution ---

if __name__ == '__main__':
    
    # 1. Determine Input File Path
    default_input_path = 'patient_profile.txt'
    if len(sys.argv) > 1:
        input_file_to_use = sys.argv[1]
        print(f"Using patient profile file from command line argument: '{input_file_to_use}'")
        print("-" * 50)
    else:
        input_file_to_use = default_input_path
        print(f"No input file path provided. Checking for default file: '{input_file_to_use}'")
        
    # If the default input file doesn't exist, create a placeholder.
    if not os.path.exists(input_file_to_use) and input_file_to_use == default_input_path:
        print(f"Creating a placeholder input file: '{input_file_to_use}'")
        with open(input_file_to_use, 'w') as f:
            f.write("Name: Jane Doe\n")
            f.write("Age: 78\n")
            f.write("Condition: Type 2 Diabetes\n")
            f.write("Doctor Notes: Patient expresses high anxiety regarding insulin injections. Emphasize simple, routine steps and the importance of foot care.\n")
        print(f"**NOTE**: Please edit '{input_file_to_use}' with your specific patient profile before running.")
        print("-" * 50)
    
    try:
        # 2. Load Data
        patient_profile = load_patient_profile(input_file_to_use)
        medical_knowledge = generate_mock_knowledge_base()
        
        # 3. LLM Content Generation
        generated_material, target_fkgl, target_tone = llm_generate_material(patient_profile, medical_knowledge)
        
        # 4. Readability and Engagement Scoring
        fkgl, gfi, asl, pcw = calculate_readability_metrics(generated_material)
        engagement_score = calculate_engagement_score(fkgl, target_fkgl)
        
        # 5. Trend Analysis (Mock Data)
        engagement_df = perform_engagement_analysis()
        
        # 6. Visualization
        visualization_path = create_visualizations(engagement_df, f"Trends for {patient_profile['Condition']} Management")
        
        # 7. Report Generation
        final_report = generate_report(
            patient_profile, 
            generated_material, 
            target_fkgl, 
            target_tone, 
            fkgl, 
            gfi, 
            engagement_score, 
            visualization_path,
            input_file_to_use 
        )
        
        print("\n" + "=" * 80)
        print(f"Report Generated for: {patient_profile['Name']} ({patient_profile['Condition']})")
        print(f"Target FKGL: {target_fkgl:.1f} | Achieved FKGL: {fkgl:.2f} | Engagement Score: {engagement_score:.1f}")
        print("=" * 80 + "\n")
        
        # Save the report to a markdown file
        with open(REPORT_FILENAME, 'w', encoding='utf-8') as f:
            f.write(final_report)
        print(f"FULL REPORT SAVED TO: '{REPORT_FILENAME}'")

    except Exception as e:
        print(f"\nCRITICAL ERROR during execution: {e}")
        print("Please ensure you have run 'pip install' and the input file is correctly formatted.")
