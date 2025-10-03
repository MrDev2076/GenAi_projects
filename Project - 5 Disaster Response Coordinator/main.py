import os
import re
import random
import json
from datetime import datetime
import pandas as pd
import numpy as np

# --- Dependencies Note ---
# This script requires the following standard data science/geospatial libraries:
# pip install pandas numpy folium

# --- 1. Configuration and Utility Functions ---

# Simulated global resources available for allocation
AVAILABLE_RESOURCES = {
    "Medical Teams": {"quantity": 15, "cost": 1000},
    "Search & Rescue": {"quantity": 10, "cost": 1500},
    "Water & Food Supplies": {"quantity": 50, "cost": 200},
    "Shelter Kits": {"quantity": 25, "cost": 500},
    "Engineering Support": {"quantity": 8, "cost": 2000}
}

# Keywords for Urgency Scoring (simulating LLM analysis)
URGENCY_KEYWORDS = {
    "critical": 5, "immediate": 4, "life-threatening": 5, "collapse": 4,
    "urgent": 3, "trapped": 5, "injured": 3, "no water": 3, "displaced": 2
}

# Default simulated location (used if location cannot be parsed)
DEFAULT_LOCATION = {"lat": 34.0522, "lon": -118.2437, "name": "Simulated Disaster Zone"} # Los Angeles

def load_data(file_path):
    """Loads data from the given file path (TXT, CSV, or XLSX)."""
    try:
        _, ext = os.path.splitext(file_path)
        if ext.lower() in ['.csv']:
            df = pd.read_csv(file_path)
        elif ext.lower() in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif ext.lower() in ['.txt']:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            print(f"Unsupported file format: {ext}. Treating as raw text.")
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()

        # If it's a dataframe, try to concatenate relevant text fields to one string
        if isinstance(df, pd.DataFrame):
            # Try to combine common report fields (simulating an LLM reading structured data)
            text_columns = [col for col in df.columns if any(keyword in col.lower() for keyword in ['report', 'desc', 'note', 'summary', 'details'])]
            if text_columns:
                return " ".join(df[text_columns].astype(str).agg(' '.join, axis=1).tolist())
            else:
                return " ".join(df.astype(str).agg(' '.join, axis=1).tolist())

    except FileNotFoundError:
        print(f"\n[ERROR] File not found at path: {file_path}")
        return None
    except Exception as e:
        print(f"\n[ERROR] An error occurred during data loading: {e}")
        return None

def analyze_report(report_text):
    """
    Simulates LLM-based analysis to extract needs, sentiment, and location.
    Uses basic regex and string matching (Rule-based NLP).
    """
    print("\n[PHASE 1] Simulating LLM analysis of report data...")

    analysis = {
        "needs": {},
        "sentiment_score": 0.0, # Placeholder for TextBlob/NLTK analysis
        "extracted_location": DEFAULT_LOCATION,
        "keywords": []
    }

    lower_text = report_text.lower()
    
    # 1. Extract Needs (Rule-based)
    if 'medical' in lower_text or 'injured' in lower_text or 'triage' in lower_text:
        analysis['needs']['Medical Teams'] = random.randint(5, 15)
    if 'search' in lower_text or 'trapped' in lower_text or 'wreakage' in lower_text or 'recover victims' in lower_text:
        analysis['needs']['Search & Rescue'] = random.randint(3, 10)
    if 'water' in lower_text or 'food' in lower_text or 'hungry' in lower_text:
        analysis['needs']['Water & Food Supplies'] = random.randint(10, 40)
    if 'shelter' in lower_text or 'displaced' in lower_text:
        analysis['needs']['Shelter Kits'] = random.randint(5, 20)
    if 'road' in lower_text or 'bridge' in lower_text or 'collapse' in lower_text or 'unstable' in lower_text or 'stabilization' in lower_text:
        analysis['needs']['Engineering Support'] = random.randint(2, 8)
        
    # Ensure some default needs if none were strongly detected
    if not analysis['needs']:
         analysis['needs']['Water & Food Supplies'] = 10
         analysis['needs']['Medical Teams'] = 5

    # 2. Extract Keywords and Simulate Sentiment (Sentiment Score via simple weighting)
    score_sum = 0
    keyword_count = 0
    for keyword, weight in URGENCY_KEYWORDS.items():
        if keyword in lower_text:
            # Count occurrences (simulating weighted keyword frequency)
            count = lower_text.count(keyword)
            score_sum += count * weight
            keyword_count += count
            analysis['keywords'].append(keyword)

    # Simple sentiment derived from keyword weight
    analysis['sentiment_score'] = score_sum / (keyword_count + 1) if keyword_count > 0 else 1.0

    # 3. Simulate Location Extraction (Mock Lat/Lon based on keywords)
    lat_match = re.search(r'Lat:\s*([0-9.-]+)', report_text)
    lon_match = re.search(r'Lon:\s*([0-9.-]+)', report_text)
    
    if lat_match and lon_match:
        # Check for location keywords in the text to provide a better name
        if 'gujarat' in lower_text or 'ahmedabad' in lower_text:
            location_name = "Gujarat Flight Crash Zone"
        elif 'coastal region' in lower_text:
            location_name = "Coastal Hurricane Zone"
        else:
            location_name = "Extracted Coordinates Zone"

        analysis['extracted_location'] = {
            "lat": float(lat_match.group(1)), 
            "lon": float(lon_match.group(1)), 
            "name": location_name
        }
    else:
         analysis['extracted_location'] = DEFAULT_LOCATION # Fallback

    
    print(f"   -> Detected Needs: {analysis['needs']}")
    print(f"   -> Key Urgency Keywords: {', '.join(analysis['keywords'])}")
    print(f"   -> Estimated Location: {analysis['extracted_location']['name']}")

    return analysis

def calculate_urgency(analysis):
    """
    [PHASE 2] Urgency Scoring: Calculates a composite priority score (0-100).
    """
    # Base score on simulated sentiment/keyword weight (normalized)
    base_score = min(analysis['sentiment_score'] * 10, 50) # Scale sentiment to max 50

    # Add score based on magnitude of needs (normalized)
    total_needed = sum(analysis['needs'].values())
    magnitude_score = min(total_needed * 1.5, 50) # Scale magnitude to max 50

    urgency_score = int(base_score + magnitude_score)
    
    # Final clamping for 0-100 scale
    urgency_score = max(0, min(100, urgency_score))

    print(f"\n[PHASE 2] Urgency Scoring Complete.")
    print(f"   -> Final Urgency Score: {urgency_score}/100")
    
    return urgency_score

def allocate_resources(needs, urgency_score):
    """
    [PHASE 3] Optimization: Allocates resources based on prioritized needs and available stock.
    (Simulated Resource Allocation Model)
    """
    print("\n[PHASE 3] Generating Coordination Plan and Resource Allocation (Optimization)...")
    
    allocation_plan = {}
    total_cost = 0
    
    # Sort needs by assumed importance (higher importance first for optimization)
    # Priority order: Medical > S&R > Engineering > Shelter > Supplies
    priority_map = {"Medical Teams": 5, "Search & Rescue": 4, "Engineering Support": 3, "Shelter Kits": 2, "Water & Food Supplies": 1}
    
    sorted_needs = sorted(needs.items(), key=lambda item: priority_map.get(item[0], 0), reverse=True)

    for resource_type, quantity_needed in sorted_needs:
        available = AVAILABLE_RESOURCES.get(resource_type, {"quantity": 0, "cost": 0})
        
        # Calculate maximum possible allocation (optimization constraint: stock)
        allocated_quantity = min(quantity_needed, available["quantity"])
        
        # Introduce a slight scaling factor based on urgency (higher urgency means less withholding)
        urgency_factor = urgency_score / 100.0
        
        # Scale allocation based on urgency (if score is low, allocate less than needed/available)
        # We ensure that if a resource is critical (Medical/S&R) and the score is high, we prioritize full allocation
        if resource_type in ["Medical Teams", "Search & Rescue"] and urgency_factor > 0.8:
            final_allocation = allocated_quantity
        else:
            final_allocation = int(allocated_quantity * (0.5 + 0.5 * urgency_factor))
        
        final_allocation = max(1, min(final_allocation, allocated_quantity)) if quantity_needed > 0 else 0

        if final_allocation > 0:
            cost = final_allocation * available["cost"]
            allocation_plan[resource_type] = {
                "allocated": final_allocation,
                "needed": quantity_needed,
                "cost": cost,
                "status": "Fully Met" if final_allocation >= quantity_needed else "Partially Met"
            }
            total_cost += cost
            
    print(f"   -> Total Estimated Response Cost: ${total_cost:,.2f}")
    
    return allocation_plan, total_cost

def simulate_response(plan, urgency_score):
    """
    [PHASE 4] Simulation Testing: Predicts outcome based on plan completeness and initial urgency.
    (Simple stochastic simulation)
    """
    print("\n[PHASE 4] Running Simulation Testing: Scenario Analysis...")
    
    sim_metrics = {
        "lives_saved_estimate": 0,
        "infrastructure_recovery_rate": 0.0,
        "resource_sufficiency_rating": 0.0,
        "post_event_feedback": ""
    }
    
    # 1. Calculate Sufficiency (0 to 1)
    total_allocated = sum(item['allocated'] for item in plan.values())
    total_needed = sum(item['needed'] for item in plan.values())
    
    if total_needed > 0:
        sim_metrics["resource_sufficiency_rating"] = round(min(total_allocated / total_needed, 1.0) * 100, 1)
    else:
        sim_metrics["resource_sufficiency_rating"] = 100.0
        
    # 2. Lives Saved Estimate (Higher urgency + higher sufficiency = better outcome)
    # The expected lives lost (simulated initial risk) is proportional to the urgency score
    initial_risk = urgency_score * 5 # Max 500 potential lives at risk
    
    # Success probability: 
    success_prob = (sim_metrics["resource_sufficiency_rating"] / 100) * (1 - (urgency_score / 200)) # e.g., if sufficiency is 100% and urgency is 50, success prob is 0.75
    
    # Estimated lives saved = Initial Risk * Success Probability (plus a random factor)
    sim_metrics["lives_saved_estimate"] = int(initial_risk * success_prob * random.uniform(0.9, 1.1))
    
    # 3. Infrastructure Recovery Rate (Related to Engineering allocation)
    engineering_allocated = plan.get("Engineering Support", {}).get("allocated", 0)
    sim_metrics["infrastructure_recovery_rate"] = round(min(engineering_allocated * 5, 100), 1)

    # 4. Post-Event Feedback (Text generation based on sufficiency)
    if sim_metrics["resource_sufficiency_rating"] < 50:
        sim_metrics["post_event_feedback"] = "Critical gaps in resource deployment led to delayed stabilization. Focus on pre-staging resources for next response."
    elif sim_metrics["resource_sufficiency_rating"] < 90:
        sim_metrics["post_event_feedback"] = "Response was adequate but strained. Partial resource shortages impacted speed in non-critical areas. Good overall coordination."
    else:
        sim_metrics["post_event_feedback"] = "Highly effective and efficient deployment. Coordination plan proved robust, meeting nearly all primary needs on schedule."
        
    print(f"   -> Estimated Lives Saved: {sim_metrics['lives_saved_estimate']}")
    print(f"   -> Infrastructure Recovery Rate: {sim_metrics['infrastructure_recovery_rate']}%")
    print(f"   -> Sufficiency Rating: {sim_metrics['resource_sufficiency_rating']}%")

    return sim_metrics

def generate_html_dashboard(location, sim_metrics, urgency_score, allocation_plan, input_file_path):
    """
    [PHASE 5] Dashboard/Map: Generates a self-contained HTML file with map and metrics.
    Uses Folium for the map visualization.
    """
    try:
        import folium
    except ImportError:
        print("\n[ERROR] Folium library not found. Cannot generate map dashboard.")
        print("Please install it: pip install folium")
        return

    # --- Filename Generation (Dynamic Naming) ---
    base_name = os.path.basename(input_file_path)
    # Remove extension and append "_dashboard.html"
    file_title, _ = os.path.splitext(base_name)
    html_filepath = f"{file_title}_dashboard.html"
    
    print(f"\n[PHASE 5] Generating interactive visualization ({html_filepath})...")
    
    # Initialize Map centered on the disaster location
    m = folium.Map(
        location=[location['lat'], location['lon']], 
        zoom_start=10, 
        tiles="CartoDB positron"
    )

    # Add Marker
    folium.Marker(
        [location['lat'], location['lon']],
        popup=f"Disaster Zone: {location['name']} (Urgency: {urgency_score}/100)",
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(m)

    # Convert allocation data to HTML table for inclusion in the map popup/dashboard
    allocation_html = "<h3 class='text-lg font-semibold mb-2 text-gray-800'>Resource Allocation</h3>"
    allocation_html += "<table class='min-w-full divide-y divide-gray-200'><thead><tr><th class='px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase tracking-wider'>Resource</th><th class='px-4 py-2 text-center text-xs font-medium text-gray-500 uppercase tracking-wider'>Allocated</th><th class='px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase tracking-wider'>Status</th></tr></thead><tbody>"
    
    for resource, data in allocation_plan.items():
        status_color = 'bg-green-100 text-green-800' if data['status'] == 'Fully Met' else 'bg-yellow-100 text-yellow-800'
        allocation_html += f"""
        <tr class="hover:bg-gray-50">
            <td class='px-4 py-2 whitespace-nowrap text-sm font-medium text-gray-900'>{resource}</td>
            <td class='px-4 py-2 whitespace-nowrap text-center font-mono text-sm text-gray-600'>{data['allocated']}</td>
            <td class='px-4 py-2 whitespace-nowrap'><span class='text-xs font-medium px-2.5 py-0.5 rounded-full {status_color}'>{data['status']}</span></td>
        </tr>
        """
    allocation_html += "</tbody></table>"

    # --- Create a comprehensive HTML content with Tailwind CSS classes (simulated) ---
    dashboard_metrics = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Disaster Dashboard - {file_title}</title>
        <!-- Simulation: Using Tailwind CSS utility classes for modern visualization -->
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@100..900&display=swap');
            body {{ font-family: 'Inter', sans-serif; margin: 0; padding: 0; background-color: #f7fafc; }}
            .container {{ max-width: 1200px; margin: 20px auto; padding: 20px; background: white; border-radius: 12px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1); }}
            h1 {{ font-size: 2rem; font-weight: 700; color: #1a202c; border-bottom: 2px solid #4299e1; padding-bottom: 10px; margin-bottom: 20px; }}
            .grid-metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-bottom: 30px; }}
            .metric-card {{ background: #ebf8ff; padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05); border-left: 5px solid #4299e1; }}
            .metric-value {{ font-size: 2.5rem; font-weight: 800; color: #2b6cb0; }}
            .metric-label {{ font-size: 0.9rem; font-weight: 600; color: #4a5568; margin-top: 5px; }}
            #map {{ height: 500px; width: 100%; border-radius: 8px; margin-bottom: 30px; border: 1px solid #e2e8f0; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
            th, td {{ padding: 12px; }}
            th {{ background-color: #e2e8f0; font-weight: 600; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Disaster Response Coordination Dashboard</h1>
            <p class="text-gray-500 mb-6">Visualization for Report: <span class="font-semibold text-gray-800">{file_title}</span></p>
            
            <!-- Metrics Section (Cards) -->
            <div class="grid-metrics">
                <div class="metric-card">
                    <div class="metric-value text-red-600">{urgency_score}/100</div>
                    <div class="metric-label">Urgency Score (Priority Analysis)</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{sim_metrics['lives_saved_estimate']}</div>
                    <div class="metric-label">Estimated Lives Saved (Simulation)</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{sim_metrics['resource_sufficiency_rating']}%</div>
                    <div class="metric-label">Resource Sufficiency Rating</div>
                </div>
            </div>

            <!-- Map Visualization -->
            <h2 class='text-xl font-semibold mb-3 border-b pb-2 text-gray-700'>Response Visualization (Map of Location)</h2>
            <div id="map">
                {m._repr_html_()}
            </div>

            <!-- Allocation Table -->
            <h2 class='text-xl font-semibold mb-3 border-b pb-2 mt-6 text-gray-700'>Resource Allocation Overview</h2>
            {allocation_html}
            
            <!-- Post-Event Feedback -->
            <h2 class='text-xl font-semibold mb-3 border-b pb-2 mt-6 text-gray-700'>Feedback & Real-Time Assessment (Post-Event)</h2>
            <div class='p-4 rounded-lg bg-gray-100 border border-gray-300'>
                <p class='text-gray-700 font-medium'>Assessment:</p>
                <p class='text-gray-800 italic'>"{sim_metrics['post_event_feedback']}"</p>
            </div>
            
        </div>
    </body>
    </html>
    """
    
    # Save the file
    with open(html_filepath, "w", encoding="utf-8") as f:
        f.write(dashboard_metrics)
        
    print(f"   -> Dashboard saved successfully to: {os.path.abspath(html_filepath)}")

def main():
    """Main execution block for the Disaster Response Coordinator."""
    
    print("--- AI Coordinator for Disaster Response Planning ---")
    print(f"Current Time (Simulated Real-Time): {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    file_path = input("\nEnter the full path to the disaster report file (e.g., reports/report.txt or report.csv): ")
    
    if not file_path:
        print("\nNo file path provided. Exiting.")
        return

    # 1. Load Data
    report_data = load_data(file_path)
    if not report_data:
        return
        
    # 2. LLM Simulation / NLP Analysis
    analysis = analyze_report(report_data)
    
    # 3. Urgency Scoring
    urgency_score = calculate_urgency(analysis)
    
    # 4. Resource Optimization & Integration (Full Plans)
    allocation_plan, total_cost = allocate_resources(analysis['needs'], urgency_score)
    
    # 5. Simulation Testing (Scenarios)
    sim_metrics = simulate_response(allocation_plan, urgency_score)
    
    # 6. Generated Report (Terminal Output)
    print("\n" + "="*80)
    print("                 GENERATED DISASTER RESPONSE COORDINATION REPORT")
    print("="*80)
    print(f"// Incident Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (Real-Time Integration)")
    print(f"// Location: {analysis['extracted_location']['name']} (Lat: {analysis['extracted_location']['lat']}, Lon: {analysis['extracted_location']['lon']})")
    print(f"// Urgency Score: {urgency_score}/100 (Priority Analysis)")
    print("-" * 80)
    
    # INTEGRATION: FULL PLAN DETAILS
    print("\n[SECTION 1] FULL COORDINATION PLAN & RESOURCE INTEGRATION:")
    print("---------------------------------------------------------")
    
    for index, (resource, data) in enumerate(allocation_plan.items()):
        priority = index + 1 
        status_symbol = "✓" if data['status'] == 'Fully Met' else "~"
        print(f"  {status_symbol} P{priority}: Deploy {data['allocated']} x {resource} (Cost: ${data['cost']:,.0f})")
        print(f"     > Rationale: Addressing {resource} need ({data['needed']} units needed). Status: {data['status']}")
    print(f"\nTotal Estimated Deployment Cost: ${total_cost:,.2f}")

    # SIMULATION TESTING: SCENARIOS
    print("\n[SECTION 2] POST-PLAN SIMULATION & SCENARIO TESTING:")
    print("--------------------------------------------------")
    print(f"  - Lives Saved Estimate: {sim_metrics['lives_saved_estimate']} (Based on urgency and sufficiency)")
    print(f"  - Resource Sufficiency Rating: {sim_metrics['resource_sufficiency_rating']}%")
    print(f"  - Infrastructure Recovery Rate: {sim_metrics['infrastructure_recovery_rate']}%")
    
    # FEEDBACK: POST-EVENT
    print("\n[SECTION 3] POST-EVENT FEEDBACK (Assessment):")
    print("--------------------------------------------------")
    print(f"  - Assessment: {sim_metrics['post_event_feedback']}")

    # 7. Dashboard/Map Visualization (Pass file_path here)
    generate_html_dashboard(analysis['extracted_location'], sim_metrics, urgency_score, allocation_plan, file_path)
    
    print("\n" + "="*80)
    print(f"Response coordinator finished. Check the newly created **_{os.path.splitext(os.path.basename(file_path))[0]}_dashboard.html** file for map and visualization.")
    print("="*80)


if __name__ == "__main__":
    main()
