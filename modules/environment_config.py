"""
GuardEye — Environment Configuration
Her ortam için farklı risk eşikleri ve davranış ağırlıkları.
"""

ENVIRONMENT_PROFILES = {
    "general": {
        "label": "Genel",
        "description": "Varsayılan profil",
        "thresholds": {
            "high_recall":     {"LOW": 0.10, "MEDIUM": 0.14, "HIGH": 0.18},
            "balanced":        {"LOW": 0.12, "MEDIUM": 0.16, "HIGH": 0.20},
            "low_false_alarm": {"LOW": 0.15, "MEDIUM": 0.19, "HIGH": 0.22},
        },
        "action_weights": {
            "running_penalty":   0.0,   # koşmak şüpheli değil
            "loitering_penalty": 0.15,  # bekleme orta şüpheli
        },
        "notes": []
    },

    "school": {
        "label": "Okul",
        "description": "Okul, üniversite kampüsü",
        "thresholds": {
            "high_recall":     {"LOW": 0.05, "MEDIUM": 0.07, "HIGH": 0.12},
            "balanced":        {"LOW": 0.07, "MEDIUM": 0.08, "HIGH": 0.14},
            "low_false_alarm": {"LOW": 0.09, "MEDIUM": 0.11, "HIGH": 0.17},
        },
        "action_weights": {
            "running_penalty":   0.2,   # okulda koşmak şüpheli
            "loitering_penalty": 0.25,  # bekleme yüksek şüpheli
        },
        "notes": ["Silah tespiti kritik", "Toplu panik riski yüksek"]
    },

    "hospital": {
        "label": "Hastane",
        "description": "Hastane, klinik, sağlık tesisi",
        "thresholds": {
            "high_recall":     {"LOW": 0.06, "MEDIUM": 0.08, "HIGH": 0.13},
            "balanced":        {"LOW": 0.08, "MEDIUM": 0.10, "HIGH": 0.15},
            "low_false_alarm": {"LOW": 0.11, "MEDIUM": 0.14, "HIGH": 0.20},
        },
        "action_weights": {
            "running_penalty":   0.15,  # hastanede koşmak şüpheli
            "loitering_penalty": 0.10,
        },
        "notes": ["Yavaş hareket normal", "Çığlık kritik sinyal"]
    },

    "gym": {
        "label": "Spor Salonu",
        "description": "Spor salonu, fitness merkezi",
        "thresholds": {
            "high_recall":     {"LOW": 0.10, "MEDIUM": 0.14, "HIGH": 0.22},
            "balanced":        {"LOW": 0.12, "MEDIUM": 0.16, "HIGH": 0.25},
            "low_false_alarm": {"LOW": 0.15, "MEDIUM": 0.20, "HIGH": 0.30},
        },
        "action_weights": {
            "running_penalty":   0.0,   # spor salonunda koşmak normal
            "loitering_penalty": 0.0,
        },
        "notes": ["Hızlı hareket normal", "Yüksek eşik gerekli"]
    },

    "mall": {
        "label": "AVM",
        "description": "Alışveriş merkezi, market",
        "thresholds": {
            "high_recall":     {"LOW": 0.06, "MEDIUM": 0.08, "HIGH": 0.14},
            "balanced":        {"LOW": 0.08, "MEDIUM": 0.10, "HIGH": 0.16},
            "low_false_alarm": {"LOW": 0.10, "MEDIUM": 0.13, "HIGH": 0.20},
        },
        "action_weights": {
            "running_penalty":   0.15,
            "loitering_penalty": 0.20,
        },
        "notes": ["Hırsızlık riski", "Kalabalık panik riski"]
    },
}


def get_profile(env_key: str) -> dict:
    return ENVIRONMENT_PROFILES.get(env_key, ENVIRONMENT_PROFILES["general"])


def list_environments() -> list:
    return [(k, v["label"]) for k, v in ENVIRONMENT_PROFILES.items()]
