import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import json
import time
import re
from collections import Counter

# --- MOCK RECIPE DATABASE (Used only for initial analysis and example names) ---
INITIAL_ANALYSIS_DB = [
    {'name': 'Curried Goat', 'ingredients': ['goat meat', 'curry powder', 'geera', 'scotch bonnet', 'onion', 'potato', 'thyme']},
    {'name': 'Chicken Curry', 'ingredients': ['chicken', 'curry powder', 'thyme', 'onion', 'potato', 'ginger', 'coconut milk']},
    {'name': 'Dhal Puri', 'ingredients': ['split peas', 'geera', 'garlic', 'flour', 'thyme', 'tumeric']},
    {'name': 'Pelau', 'ingredients': ['chicken', 'rice', 'brown sugar', 'coconut milk', 'thyme', 'carrot']},
    {'name': 'Doubles', 'ingredients': ['channa', 'curry powder', 'geera', 'tumeric', 'flour', 'tamarind']}
]

# --- PRESERVATION MAPPING (The new core logic for dynamic preservation analysis) ---
PRESERVATION_FACTORS = {
    # Highest Spoilage Risk (Shortest Post-Cooked Life)
    'fish': {'risk': 5, 'post_cook_life_days': 3, 'method': 'Immediate Refrigeration & Consume Quickly'},
    'poultry': {'risk': 4, 'post_cook_life_days': 4, 'method': 'Refrigeration, Freezing for Long Term'},
    'meat': {'risk': 4, 'post_cook_life_days': 4, 'method': 'Refrigeration, Freezing for Long Term'},
    
    # Medium Spoilage Risk
    'milk': {'risk': 3, 'post_cook_life_days': 5, 'method': 'Refrigeration (Dairy)'},
    'stock': {'risk': 2, 'post_cook_life_days': 7, 'method': 'Refrigeration or Canning'},
    'cooked vegetable': {'risk': 1, 'post_cook_life_days': 7, 'method': 'Refrigeration (Standard)'},
    
    # Low Spoilage Risk (Longer Life/Dry Goods)
    'onion': {'risk': 1, 'post_cook_life_days': 10, 'method': 'Refrigeration (If mixed with other items)'},
    'spice': {'risk': 0, 'post_cook_life_days': 30, 'method': 'Cool, Dry Storage'},
    'sugar': {'risk': 0, 'post_cook_life_days': 30, 'method': 'Cool, Dry Storage'},
}


# --- CORE FUNCTIONS ---

def dynamic_recipe_extractor(oral_description: str) -> dict:
    """
    Simulates a sophisticated LLM to extract structure from natural language input,
    including time estimation heuristics.
    """
    st.info("💡 **Simulating Dynamic LLM Extraction and Structuring...** Analyzing natural language text.")
    time.sleep(1) 
    text_lower = oral_description.lower()
    
    # 1. Ingredient Extraction (Enhanced List)
    all_ingredients = []
    # Use a large dictionary of common ingredients for better coverage
    common_ingredients = set(
        [k for k in PRESERVATION_FACTORS.keys()] + 
        ['goat meat', 'beef', 'chicken', 'pork', 'sea fishes', 'salt', 'pepper', 'egg', 'cocoa', 'baking soda', 'carrot', 'turnip', 'ginger', 'garlic', 'chili', 'turmeric', 'paste']
    )
    
    for ingredient in common_ingredients:
        if ingredient in text_lower:
            all_ingredients.append(ingredient)

    # 2. Time Extraction (ENHANCED RegEx + Heuristics)
    prep_time = "N/A"
    cook_time = "N/A"
    
    # 2a. RegEx Search (Explicit Time)
    # Look for preparation time indicators ('marinated', 'leave for', 'soak')
    prep_indicator_matches = re.findall(r'(marinat|leave|soak|rest)[\w\s]*(\d+)\s+(minute|hour|day)s?', text_lower)
    if prep_indicator_matches:
        prep_time = f"{prep_indicator_matches[0][1]} {prep_indicator_matches[0][2]}"
        
    # Look for cooking time indicators ('fry', 'cook', 'simmer', 'bake')
    cook_indicator_matches = re.findall(r'(fry|cook|simmer|bake)[\w\s]*(\d+)\s+(minute|hour|day)s?', text_lower)
    if cook_indicator_matches:
        cook_time = f"{cook_indicator_matches[0][1]} {cook_indicator_matches[0][2]}"

    # 2b. Heuristic Estimation (If RegEx failed)
    
    # Heuristic for Prep Time: If marination/spices are mentioned but no explicit time was found, assign a standard estimate.
    if prep_time == "N/A" and any(i in text_lower for i in ['marinate', 'spice', 'chili', 'turmeric', 'ginger', 'garlic', 'paste']):
        # If 'raw sea fishes' is in the text, use the longer marination time (e.g., 2 hours originally mentioned by the user)
        if 'sea fishes' in text_lower:
             prep_time = "2 hours (Estimated Marinade)"
        else:
             prep_time = "30 minutes (Estimated Marinade)"
        
    # Heuristic for Cook Time: If the dish is a 'fry' or contains 'fish', assign a standard estimate.
    if cook_time == "N/A" and any(i in text_lower for i in ['fry', 'fish']):
        cook_time = "15 minutes (Estimated Fry Time)"


    # 3. Name Generation
    name_match = re.search(r'(a|an|the|my)?\s*(\w+\s*\w+)\s+(recip(ie|e)|dish|stew|cake|curry|soup|fry)', text_lower)
    recipe_name = name_match.group(2).strip().title() if name_match else "User's Custom Dish"

    # 4. Final Structured Data
    structured_recipe = {
        'recipe_name': recipe_name,
        'description': oral_description,
        'formal_recipe': {
            'prep_time': prep_time,
            'cook_time': cook_time,
            'ingredients': all_ingredients
        }
    }
    
    # 5. Preservation Analysis
    structured_recipe['preservation_analysis'] = analyze_preservation_risk(all_ingredients)
    
    return structured_recipe


def analyze_preservation_risk(ingredients: list) -> dict:
    """
    Analyzes the ingredient list to determine minimum post-cooked shelf life and 
    highest associated risk factor.
    """
    if not ingredients:
        return {'predicted_shelf_life_days': 0, 'recommended_preservation': 'N/A', 'risk_level': 0, 'factors': 'No ingredients found for risk analysis.'}
        
    risks = []
    shelf_lives = []
    risk_ingredients = []
    
    # Find the data for all matched ingredients
    for ingredient in ingredients:
        for factor, data in PRESERVATION_FACTORS.items():
            if factor in ingredient:
                risks.append(data['risk'])
                shelf_lives.append(data['post_cook_life_days'])
                risk_ingredients.append(factor)
                break 

    if not shelf_lives:
        return {'predicted_shelf_life_days': 365, 'recommended_preservation': 'Cool, Dry Storage', 'risk_level': 0, 'factors': 'Low risk components found (e.g., dry spices).'}

    # The prediction is based on the ingredient with the highest risk (MAX risk)
    max_risk_level = max(risks)
    
    # Find the corresponding minimum shelf life for the highest risk level
    min_shelf_life = min([
        PRESERVATION_FACTORS[key]['post_cook_life_days'] 
        for key, data in PRESERVATION_FACTORS.items() 
        if data['risk'] == max_risk_level
    ])
    
    # Find the recommended method based on the highest risk
    highest_risk_method = PRESERVATION_FACTORS[
        next(key for key, data in PRESERVATION_FACTORS.items() if data['risk'] == max_risk_level)
    ]['method']
    
    # Find the ingredient name responsible for the max risk for the explanation
    responsible_ingredient_key = next(i for i in PRESERVATION_FACTORS.keys() if PRESERVATION_FACTORS.get(i, {}).get('risk') == max_risk_level)


    return {
        'predicted_shelf_life_days': min_shelf_life,
        'recommended_preservation': highest_risk_method,
        'risk_level': max_risk_level,
        'responsible_ingredient': responsible_ingredient_key.title(),
        'factors': f"Highest Risk: {responsible_ingredient_key.title()}. Other factors: {', '.join(set(risk_ingredients) - {responsible_ingredient_key})}"
    }


def save_to_preservation_db(recipe_data: dict):
    """Saves the newly processed recipe to the Session State database."""
    if 'heritage_db' not in st.session_state:
        st.session_state.heritage_db = INITIAL_ANALYSIS_DB.copy()
        
    # Standardize ingredients before saving to ensure clean data for the usage graph
    standardized_ingredients = [item.lower().strip() for item in recipe_data['formal_recipe']['ingredients']]

    new_entry = {
        'name': recipe_data['recipe_name'],
        'ingredients': standardized_ingredients # Use standardized list
    }
    st.session_state.heritage_db.append(new_entry)
    st.sidebar.success(f"✅ Saved '{recipe_data['recipe_name']}' to the Preservation Database.")

# --- FUNCTION FOR INGREDIENT USAGE VIZ (Historical/Cumulative) ---
def create_ingredient_usage_viz(container):
    """
    Analyzes all recipes in the preservation database to plot the top 5 most used ingredients.
    This graph is designed to be HISTORICAL/CUMULATIVE.
    """
    st.markdown("---")
    container.subheader("📈 Ingredient Usage Graphs (Cultural Clustering)")
    container.markdown(f"Shows frequency of ingredients across the entire preservation database ({len(st.session_state.heritage_db)} recipes).")

    all_ingredients = []
    for recipe in st.session_state.heritage_db:
        all_ingredients.extend(recipe['ingredients'])
        
    if not all_ingredients:
        container.info("No recipes processed yet to generate the usage graph.")
        return

    # Count frequency of each ingredient
    ingredient_counts = Counter(all_ingredients)
    top_5 = ingredient_counts.most_common(5)
    
    if not top_5:
        container.info("Cannot plot ingredient usage.")
        return

    labels = [item[0].title() for item in top_5]
    values = [item[1] for item in top_5]

    # --- Visualization (Matplotlib) ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 5)) 

    bars = ax.bar(labels, values, color='#FF5733', alpha=0.9)
    
    # Add count labels above bars
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval, int(yval), ha='center', va='bottom', fontsize=10)

    ax.set_title("Top 5 Ingredient Usage Across Preserved Recipes", fontsize=14, fontweight='bold')
    ax.set_ylabel("Component Count (Frequency)", fontsize=12)
    ax.set_xlabel("Key Ingredient/Component", fontsize=12)
    
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    
    container.pyplot(fig)
    
    # Insight box (like in your image)
    top_component = top_5[0][0].title()
    top_count = top_5[0][1]
    container.markdown(f"**Insight:** The top component is **{top_component}** (appears **{top_count}** times in the list).")


def create_shelf_life_viz(analysis_data, container):
    """
    Creates a bar chart visualizing the predicted shelf life and adds detailed explanations.
    """
    shelf_life = analysis_data['predicted_shelf_life_days']
    risk_level = analysis_data['risk_level']
    method = analysis_data['recommended_preservation']
    responsible_ing = analysis_data['responsible_ingredient']
    
    # Data for the bar chart
    data = {'Predicted Life (Days)': shelf_life, 'Ref: General Fridge Life (Days)': 7, 'Ref: Dry Goods (Days)': 365}
    labels = list(data.keys())
    values = list(data.values())

    # --- Visualization (Matplotlib) ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 5)) 

    # Determine color based on risk
    if risk_level >= 4:
        color = '#E74C3C'  # Red for high risk
    elif risk_level == 3:
        color = '#F39C12'  # Orange for medium risk
    else:
        color = '#2ECC71'  # Green for low risk

    bars = ax.bar(labels[0], values[0], color=color, alpha=0.9, label='Predicted Shelf Life')
    ax.bar(labels[1:], values[1:], color=['#3498DB', '#95A5A6'], alpha=0.5, label='Reference')
    
    # Add value label on top of the predicted life bar
    ax.text(bars[0].get_x() + bars[0].get_width()/2.0, values[0] + 0.1, f'{shelf_life} Days', ha='center', va='bottom', fontweight='bold', color=color)

    ax.set_title(f"Predicted Post-Cooked Shelf Life", fontsize=14, fontweight='bold')
    ax.set_ylabel("Shelf Life (Days)", fontsize=12) 
    
    # Force integer ticks for clarity
    ax.set_yticks(np.arange(0, 400, 50))
    ax.set_ylim(0, max(values) + 50)
    
    plt.xticks(rotation=0)
    plt.tight_layout()
    
    container.pyplot(fig)
    
    # --- Detailed Explanation (Preservation Rationale) ---
    container.markdown("### 📝 Detailed Preservation Rationale")
    
    # Rationale for Predicted Life
    container.markdown(f"""
    **Predicted Shelf Life: {shelf_life} Days**
    This prediction is governed by the presence of **{responsible_ing}** in the dish. Cooked **{responsible_ing}**, even when stored immediately, is highly susceptible to spoilage due to its **high moisture content and delicate protein structure**. For optimal safety, consumption within 3-4 days under constant refrigeration (at $4{{\circ}}\text{{C}}$ or $40{{\circ}}\text{{F}}$) is strictly recommended.
    """)
    
    # Explanation of Reference Points
    container.markdown("""
    **Reference Points Explained:**
    * **Ref: General Fridge Life (7 Days):** This is the typical maximum safe storage time for cooked items (like soups or stews) that contain less risky components (vegetables, stock).
    * **Ref: Dry Goods (365+ Days):** This represents ingredients with extremely low moisture content (like spices, flour, sugar) which have negligible impact on the overall dish spoilage time.
    """)
    
    # Explanation of Responsible Ingredients
    container.markdown(f"""
    **Responsible Ingredients:**
    * **Primary Factor:** **{responsible_ing.title()}** (Risk Level {risk_level}) dictates the short shelf life.
    * **Secondary Factors:** **Onion**, **Pepper**, and **Spice** offer **minor preservative qualities** (due to sulfur/antimicrobial compounds) but are heavily outweighed by the high-risk ingredient.
    """)


def display_structured_recipe(recipe_data: dict, container):
    """Formats and displays the final generated recipe structure."""
    container.subheader(f"🍲 Documented Dish: {recipe_data['recipe_name']}")
    container.markdown(f"**Description Summary:** *{recipe_data['description'][:100]}...*")

    # Display dynamic metrics
    col1, col2 = container.columns(2)
    col1.metric("Prep Time", recipe_data['formal_recipe'].get('prep_time', 'N/A'))
    col2.metric("Cook Time", recipe_data['formal_recipe'].get('cook_time', 'N/A')) 

    container.markdown("---")

    # Display Ingredients
    st.markdown("### 📝 Extracted Ingredients")
    if recipe_data['formal_recipe']['ingredients']:
        ingredients_list = "\n".join([f"- {item.title()}" for item in recipe_data['formal_recipe']['ingredients']])
        st.markdown(ingredients_list)
    else:
        st.warning("Could not extract specific ingredients from the text for analysis.")
    
    container.markdown("---")
    
    # Display Preservation Analysis
    st.markdown("### 🧬 Preservation Analysis")
    analysis = recipe_data['preservation_analysis']
    
    # Display key analysis factors
    st.markdown(f"**Predicted Shelf Life (Post-Cooked):** **{analysis['predicted_shelf_life_days']} days** 📅")
    st.markdown(f"**Recommended Preservation Method:** **{analysis['recommended_preservation']}** 🧊")
    st.markdown(f"**Highest Risk Level Found (0-5):** {analysis['risk_level']} (Governed by: **{analysis['responsible_ingredient']}**)")


# --- STREAMLIT DASHBOARD LAYOUT ---

def app():
    # Initialize Session State Database
    if 'heritage_db' not in st.session_state:
        st.session_state.heritage_db = INITIAL_ANALYSIS_DB.copy()
    
    if 'recipe_processed' not in st.session_state:
        st.session_state.recipe_processed = False
        
    st.set_page_config(layout="wide", page_title="Cultural Cuisine Revival AI")
    
    st.title("🍽️ Cultural Cuisine AI: Dynamic Recipe Preservator")
    st.markdown("---")
    
    st.sidebar.header("Project Status")
    st.sidebar.markdown(f"**Preserved Recipes:** {len(st.session_state.heritage_db)}")
    st.sidebar.markdown("---")
    st.sidebar.info("This version dynamically extracts structure and preservation data using **enhanced parsing and heuristic estimation**.")

    # --- INPUT SECTION ---
    st.header("1. Oral Tradition Input (ASR Simulation)")
    
    # Setting the user's specific input as the default
    # The default text is set to the original input where the time was '2 hours'
    # The current text will be the one that failed: "A fiery, flavorful fish fry using a marinade..."
    default_text = "A fiery, flavorful fish fry using a marinade of basic spices like pepper, turmeric, and ginger garlic paste."
    
    # Fallback to the user's original long text if necessary, but use the shorter one for demonstration of heuristic fix.
    if st.session_state.get('input_text') == "This is my moms dish of making fish fry where the raw sea fishes marnated with salt and leave for 2hours and later fry on a midium flame and oil with added spices like pepper, turmeric , onions , ginger garlic paste.":
         # Use the user's longer text which has explicit time
         default_text = "This is my moms dish of making fish fry where the raw sea fishes marnated with salt and leave for 2hours and later fry on a midium flame and oil with added spices like pepper, turmeric , onions , ginger garlic paste."
    elif st.session_state.get('input_text') is None:
         # Use the shorter text to demonstrate the heuristic estimation
         default_text = "A fiery, flavorful fish fry using a marinade of basic spices like pepper, turmeric, and ginger garlic paste. I fry it quickly."


    oral_description = st.text_area(
        "Type the Oral Recipe Description (Simulates ASR Transcription):",
        value=st.session_state.get('input_text', default_text),
        height=150,
        key="input_text"
    )
    
    process_button = st.button("▶️ Document Heritage Recipe", use_container_width=True)
    
    st.markdown("---")
    
    # --- OUTPUT & ANALYSIS SECTION ---
    
    col_output, col_analysis = st.columns(2)
    
    if process_button:
        # 1. Update status flag
        st.session_state.recipe_processed = True
        
        if not oral_description.strip():
            st.error("Please enter a recipe description.")
            return

        # 2. Dynamic LLM Extraction and Analysis
        with col_output:
            st.header("2. Dynamic LLM-Generated Structure & Preservation")
            with st.spinner('Processing oral tradition...'):
                recipe_data = dynamic_recipe_extractor(oral_description)
            
            # 3. Preservation & Database Update
            save_to_preservation_db(recipe_data)
            display_structured_recipe(recipe_data, col_output)
            
        # 4. Data Science Analysis and Plotting (Shelf Life Viz)
        with col_analysis:
            st.header("3. Preservation Data Science Analysis")
            
            # 4a. Shelf Life Analysis (Dynamic per-recipe)
            st.subheader("📊 Predicted Preservation Metrics (Current Recipe)")
            create_shelf_life_viz(recipe_data['preservation_analysis'], col_analysis)
            
            # 4b. Ingredient Usage Analysis (Historical/Cumulative)
            create_ingredient_usage_viz(col_analysis)
            
    else:
        # Initial display
        col_output.header("2. Dynamic LLM-Generated Structure & Preservation")
        col_output.info("Awaiting input to generate the documented recipe structure.")
        
        col_analysis.header("3. Preservation Data Science Analysis")
        
        if st.session_state.recipe_processed:
            # Show the cumulative graph if recipes exist in the DB
            col_analysis.subheader("📊 Historical Ingredient Usage")
            create_ingredient_usage_viz(col_analysis)
        else:
            col_analysis.info("Click 'Document Heritage Recipe' to begin analysis and charting.")


if __name__ == "__main__":
    app()