import re
import matplotlib.pyplot as plt
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import numpy as np
import datetime
import os

# Install necessary libraries if not already present.
# This is a good practice for self-contained scripts in environments like Jupyter or Colab.
# The `sentencepiece` library is a key dependency for the T5 tokenizer.
#pip install sentencepiece
#pip install transformers torch

# --- AI Model Setup ---
# Using a small, open-source model for local execution.
# This model will be downloaded to your local cache (~100MB).
# No API key is needed.
print("Loading the AI model...")
model_name = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)
print("Model loaded successfully.")

# --- Recipe Adaptation with AI ---
def adapt_recipe_with_ai(original_recipe, preferences):
    """
    Adapts a recipe based on dietary preferences using a pre-trained AI model.
    The prompt is designed to elicit a specific format for easier parsing.
    """
    prompt = f"""
    You are an expert chef. Adapt the following recipe to be {preferences}.
    Provide the full new recipe with a clear "New Ingredients:" list and "New Instructions:" section.
    
    Original Recipe:
    {original_recipe}
    
    Adapted Recipe:
    """
    
    # Generate the text with the AI model
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    outputs = model.generate(input_ids, max_length=500)
    
    # Decode and clean the generated text
    adapted_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return adapted_text

# --- Helper Functions (Updated) ---
def parse_recipe(recipe_text):
    """
    Parses ingredients, instructions, and title from a recipe string.
    """
    ingredients = []
    instructions = ""
    title = "Untitled Recipe"
    
    # Try to find the title
    title_match = re.search(r"Title:\s*(.*)", recipe_text, re.DOTALL | re.IGNORECASE)
    if title_match:
        title = title_match.group(1).strip()
    
    # Try to find the "New Ingredients:" and "New Instructions:" blocks
    ingredients_match = re.search(r"New Ingredients:\n(.*?)(?=\nNew Instructions:)", recipe_text, re.DOTALL)
    instructions_match = re.search(r"New Instructions:\n(.*)", recipe_text, re.DOTALL)
    
    if ingredients_match and instructions_match:
        ingredients = [line.strip() for line in ingredients_match.group(1).split('\n') if line.strip()]
        instructions = instructions_match.group(1).strip()
    else:
        # Fallback to a single-line, comma-separated format
        ingredients_match = re.search(r"Ingredients:\s*(.*)", recipe_text, re.DOTALL | re.IGNORECASE)
        if ingredients_match:
            # Clean up and split the single line of ingredients
            ingredients_str = ingredients_match.group(1).replace("New Ingredients:", "").strip()
            ingredients = [item.strip() for item in ingredients_str.split(',') if item.strip()]

    return title, ingredients, instructions

def calculate_nutrition(ingredients):
    """Simulates nutritional values based on a simplified mapping."""
    nutrition_db = {
        "chicken breast": {"calories": 165, "protein": 31, "fat": 3.6},
        "vegetable broth": {"calories": 15, "protein": 1, "fat": 0},
        "flour": {"calories": 364, "protein": 10, "fat": 1},
        "almond flour": {"calories": 579, "protein": 21, "fat": 53},
        "sugar": {"calories": 387, "protein": 0, "fat": 0},
        "maple syrup": {"calories": 260, "protein": 0, "fat": 0},
        "salt": {"calories": 0, "protein": 0, "fat": 0},
        "pepper": {"calories": 0, "protein": 0, "fat": 0},
        "zucchini": {"calories": 17, "protein": 1.2, "fat": 0.3},
        "butter": {"calories": 717, "protein": 0.8, "fat": 81},
        "olive oil": {"calories": 884, "protein": 0, "fat": 100},
        "cornstarch": {"calories": 381, "protein": 0, "fat": 0},
        "mushrooms": {"calories": 22, "protein": 3.1, "fat": 0.3},
        "gluten-free noodles": {"calories": 350, "protein": 7, "fat": 2},
        "carrots": {"calories": 41, "protein": 0.9, "fat": 0.2},
        "celery": {"calories": 16, "protein": 0.7, "fat": 0.2},
        "onion": {"calories": 40, "protein": 1.1, "fat": 0.1},
        "chicken broth": {"calories": 15, "protein": 1.6, "fat": 0.5},
        "dried thyme": {"calories": 10, "protein": 0.5, "fat": 0.2},
        "black pepper": {"calories": 15, "protein": 0.6, "fat": 0.2},
        "egg noodles": {"calories": 210, "protein": 8, "fat": 2}
    }

    total_nutrition = {"calories": 0, "protein": 0, "fat": 0}
    for item in ingredients:
        item_lower = item.lower()
        for key, values in nutrition_db.items():
            if key in item_lower:
                for nutrient, value in values.items():
                    total_nutrition[nutrient] += value
                break
    return total_nutrition

def plot_comparative_nutrition(original_data, adapted_data, filename):
    """
    Generates a bar plot comparing nutritional values and saves it to a file.
    The plot now includes values on the bars and has an updated color scheme.
    """
    nutrients = list(original_data.keys())
    original_values = list(original_data.values())
    adapted_values = list(adapted_data.values())
    
    x = np.arange(len(nutrients))
    width = 0.35
    
    plt.style.use('seaborn-v0_8-whitegrid') # A better-looking style
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Use a modern, appealing color palette
    bar1 = ax.bar(x - width/2, original_values, width, label='Original Recipe', color='#63b598')
    bar2 = ax.bar(x + width/2, adapted_values, width, label='Adapted Recipe', color='#c2c2f0')
    
    ax.set_title('Nutritional Comparison: Original vs. Adapted Recipe', fontsize=16)
    ax.set_ylabel('Amount (grams or calories)', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(nutrients, fontsize=10)
    ax.legend()
    
    # Add values on top of the bars
    for bars in [bar1, bar2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    
    fig.tight_layout()
    plt.show()
    
    # Save the plot with the dynamic filename
    plt.savefig(filename)
    print(f"Visualization saved as '{filename}'")

# --- Main Execution Block ---
def main():
    """Main function to run the recipe adaptation and analysis."""
    try:
        # Get the file path from the user.
        file_path = input("Please enter the full path to your recipe file (e.g., /content/drive/MyDrive/recipe.txt): ")
        if not os.path.exists(file_path):
            raise FileNotFoundError
            
        with open(file_path, "r") as f:
            original_recipe_text = f.read()
        
        print("Original Recipe:")
        print(original_recipe_text)
        print("-" * 20)

        # Get user preferences.
        dietary_preference = "vegetarian and gluten-free"
        print(f"Adapting recipe for: {dietary_preference}")

        # Adapt the recipe using the AI model.
        adapted_recipe_text = adapt_recipe_with_ai(original_recipe_text, dietary_preference)
        print("Adapted Recipe (from AI):")
        print(adapted_recipe_text)
        print("-" * 20)

        # Parse and analyze the recipes.
        original_title, original_ingredients, _ = parse_recipe(original_recipe_text)
        new_title, new_ingredients, _ = parse_recipe(adapted_recipe_text)

        if not new_ingredients:
            print("Warning: Could not parse ingredients from the AI-generated recipe.")
        else:
            original_nutrition = calculate_nutrition(original_ingredients)
            new_nutrition = calculate_nutrition(new_ingredients)
            
            print("Original Nutritional Analysis:")
            for nutrient, value in original_nutrition.items():
                print(f"{nutrient.capitalize()}: {value:.2f}")

            print("\nNew Nutritional Analysis:")
            for nutrient, value in new_nutrition.items():
                print(f"{nutrient.capitalize()}: {value:.2f}")
                
            print("\n--- Rate of Change ---")
            for nutrient in original_nutrition.keys():
                original_val = original_nutrition[nutrient]
                new_val = new_nutrition[nutrient]
                if original_val != 0:
                    percentage_change = ((new_val - original_val) / original_val) * 100
                    print(f"Percentage change in {nutrient}: {percentage_change:.2f}%")
                else:
                    print(f"Percentage change in {nutrient}: N/A (Original value is zero)")

            # Generate a dynamic filename and plot the nutritional data.
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = f"{original_title} - {timestamp}.png".replace(" ", "_")
            plot_comparative_nutrition(original_nutrition, new_nutrition, filename)
            print("\nComparative nutritional plot generated.")

    except FileNotFoundError:
        print("Error: The specified file was not found.")
        print("Please ensure the file path is correct and the file exists.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
