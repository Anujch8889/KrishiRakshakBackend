"""
KrishiRakshak - Class Labels
==============================
Disease class mapping for the PlantVillage dataset (38 classes).
Maps model output index → (plant_name, disease_name, is_healthy).
"""

# ═══════════════════════════════════════════
#  PlantVillage 38-Class Label Map
# ═══════════════════════════════════════════

DISEASE_CLASSES = {
    0: {"plant": "Apple", "disease": "Apple Scab", "healthy": False},
    1: {"plant": "Apple", "disease": "Black Rot", "healthy": False},
    2: {"plant": "Apple", "disease": "Cedar Apple Rust", "healthy": False},
    3: {"plant": "Apple", "disease": "Healthy", "healthy": True},
    4: {"plant": "Blueberry", "disease": "Healthy", "healthy": True},
    5: {"plant": "Cherry", "disease": "Powdery Mildew", "healthy": False},
    6: {"plant": "Cherry", "disease": "Healthy", "healthy": True},
    7: {"plant": "Corn (Maize)", "disease": "Cercospora Leaf Spot (Gray Leaf Spot)", "healthy": False},
    8: {"plant": "Corn (Maize)", "disease": "Common Rust", "healthy": False},
    9: {"plant": "Corn (Maize)", "disease": "Northern Leaf Blight", "healthy": False},
    10: {"plant": "Corn (Maize)", "disease": "Healthy", "healthy": True},
    11: {"plant": "Grape", "disease": "Black Rot", "healthy": False},
    12: {"plant": "Grape", "disease": "Esca (Black Measles)", "healthy": False},
    13: {"plant": "Grape", "disease": "Leaf Blight (Isariopsis Leaf Spot)", "healthy": False},
    14: {"plant": "Grape", "disease": "Healthy", "healthy": True},
    15: {"plant": "Orange", "disease": "Huanglongbing (Citrus Greening)", "healthy": False},
    16: {"plant": "Peach", "disease": "Bacterial Spot", "healthy": False},
    17: {"plant": "Peach", "disease": "Healthy", "healthy": True},
    18: {"plant": "Pepper (Bell)", "disease": "Bacterial Spot", "healthy": False},
    19: {"plant": "Pepper (Bell)", "disease": "Healthy", "healthy": True},
    20: {"plant": "Potato", "disease": "Early Blight", "healthy": False},
    21: {"plant": "Potato", "disease": "Late Blight", "healthy": False},
    22: {"plant": "Potato", "disease": "Healthy", "healthy": True},
    23: {"plant": "Raspberry", "disease": "Healthy", "healthy": True},
    24: {"plant": "Soybean", "disease": "Healthy", "healthy": True},
    25: {"plant": "Squash", "disease": "Powdery Mildew", "healthy": False},
    26: {"plant": "Strawberry", "disease": "Leaf Scorch", "healthy": False},
    27: {"plant": "Strawberry", "disease": "Healthy", "healthy": True},
    28: {"plant": "Tomato", "disease": "Bacterial Spot", "healthy": False},
    29: {"plant": "Tomato", "disease": "Early Blight", "healthy": False},
    30: {"plant": "Tomato", "disease": "Late Blight", "healthy": False},
    31: {"plant": "Tomato", "disease": "Leaf Mold", "healthy": False},
    32: {"plant": "Tomato", "disease": "Septoria Leaf Spot", "healthy": False},
    33: {"plant": "Tomato", "disease": "Spider Mites (Two-spotted Spider Mite)", "healthy": False},
    34: {"plant": "Tomato", "disease": "Target Spot", "healthy": False},
    35: {"plant": "Tomato", "disease": "Yellow Leaf Curl Virus", "healthy": False},
    36: {"plant": "Tomato", "disease": "Mosaic Virus", "healthy": False},
    37: {"plant": "Tomato", "disease": "Healthy", "healthy": True},
}

NUM_CLASSES = len(DISEASE_CLASSES)


def get_class_info(class_index: int) -> dict:
    """Get plant/disease info by class index."""
    if class_index in DISEASE_CLASSES:
        return DISEASE_CLASSES[class_index]
    return {"plant": "Unknown", "disease": "Unknown", "healthy": False}


def get_all_plant_names() -> list:
    """Get unique plant names."""
    return list(set(info["plant"] for info in DISEASE_CLASSES.values()))


def get_diseases_for_plant(plant_name: str) -> list:
    """Get all diseases for a specific plant."""
    return [
        info["disease"]
        for info in DISEASE_CLASSES.values()
        if info["plant"].lower() == plant_name.lower()
    ]


# ═══════════════════════════════════════════
#  Supported Plants Reference
# ═══════════════════════════════════════════

SUPPORTED_PLANTS = sorted(set(info["plant"] for info in DISEASE_CLASSES.values()))

# Minimum confidence to consider a prediction valid
# Below this, Gemini AI will be used as fallback
LOW_CONFIDENCE_THRESHOLD = 0.70  # 70%


def is_prediction_reliable(confidence: float) -> bool:
    """Check if the prediction confidence is high enough to be trusted."""
    return confidence >= LOW_CONFIDENCE_THRESHOLD
