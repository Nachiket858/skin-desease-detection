"""
Skin disease class names and metadata.
Matches the label mapping of `Jayanth2002/dinov2-base-finetuned-SkinDisease`.
"""

CLASS_NAMES = [
    'Basal Cell Carcinoma',
    'Darier\'s Disease',
    'Epidermolysis Bullosa Pruriginosa',
    'Hailey-Hailey Disease',
    'Herpes Simplex',
    'Impetigo',
    'Larva Migrans',
    'Leprosy Borderline',
    'Leprosy Lepromatous',
    'Leprosy Tuberculoid',
    'Lichen Planus',
    'Lupus Erythematosus Chronicus Discoides',
    'Melanoma',
    'Molluscum Contagiosum',
    'Mycosis Fungoides',
    'Neurofibromatosis',
    'Papilomatosis Confluentes And Reticulate',
    'Pediculosis Capitis',
    'Pityriasis Rosea',
    'Porokeratosis Actinic',
    'Psoriasis',
    'Tinea Corporis',
    'Tinea Nigra',
    'Tungiasis',
    'Actinic Keratosis',
    'Dermatofibroma',
    'Nevus',
    'Pigmented Benign Keratosis',
    'Seborrheic Keratosis',
    'Squamous Cell Carcinoma',
    'Vascular Lesion',
]

# Human-friendly descriptions for each disease
DISEASE_INFO = {
    'Basal Cell Carcinoma': {
        'category': 'Malignant',
        'description': 'Most common form of skin cancer arising from basal cells.',
        'severity': 'High',
    },
    "Darier's Disease": {
        'category': 'Genetic',
        'description': 'Rare genetic disorder causing wart-like skin lesions.',
        'severity': 'Medium',
    },
    'Epidermolysis Bullosa Pruriginosa': {
        'category': 'Genetic',
        'description': 'Blistering skin disorder with intense itching.',
        'severity': 'High',
    },
    'Hailey-Hailey Disease': {
        'category': 'Genetic',
        'description': 'Rare blistering disorder affecting the skin folds.',
        'severity': 'Medium',
    },
    'Herpes Simplex': {
        'category': 'Viral',
        'description': 'Common viral infection causing blisters on skin or mucous membranes.',
        'severity': 'Low',
    },
    'Impetigo': {
        'category': 'Bacterial',
        'description': 'Highly contagious bacterial skin infection common in children.',
        'severity': 'Low',
    },
    'Larva Migrans': {
        'category': 'Parasitic',
        'description': 'Parasitic infection causing itchy skin tracks from larval migration.',
        'severity': 'Low',
    },
    'Leprosy Borderline': {
        'category': 'Bacterial',
        'description': 'Intermediate form of leprosy with mixed immune response.',
        'severity': 'Medium',
    },
    'Leprosy Lepromatous': {
        'category': 'Bacterial',
        'description': 'Severe form of leprosy with widespread skin involvement.',
        'severity': 'High',
    },
    'Leprosy Tuberculoid': {
        'category': 'Bacterial',
        'description': 'Mild form of leprosy with limited skin lesions.',
        'severity': 'Medium',
    },
    'Lichen Planus': {
        'category': 'Inflammatory',
        'description': 'Chronic inflammatory condition affecting skin and mucous membranes.',
        'severity': 'Medium',
    },
    'Lupus Erythematosus Chronicus Discoides': {
        'category': 'Autoimmune',
        'description': 'Chronic autoimmune skin disease causing disc-shaped lesions.',
        'severity': 'Medium',
    },
    'Melanoma': {
        'category': 'Malignant',
        'description': 'Dangerous form of skin cancer developing from melanocytes.',
        'severity': 'Critical',
    },
    'Molluscum Contagiosum': {
        'category': 'Viral',
        'description': 'Viral skin infection causing small pearly bumps.',
        'severity': 'Low',
    },
    'Mycosis Fungoides': {
        'category': 'Malignant',
        'description': 'Type of non-Hodgkin lymphoma primarily affecting the skin.',
        'severity': 'High',
    },
    'Neurofibromatosis': {
        'category': 'Genetic',
        'description': 'Genetic disorder causing tumors of the nerve tissue.',
        'severity': 'Medium',
    },
    'Papilomatosis Confluentes And Reticulate': {
        'category': 'Dermatological',
        'description': 'Rare skin condition with papillomatous plaques on the trunk.',
        'severity': 'Low',
    },
    'Pediculosis Capitis': {
        'category': 'Parasitic',
        'description': 'Infestation of the scalp by head lice.',
        'severity': 'Low',
    },
    'Pityriasis Rosea': {
        'category': 'Inflammatory',
        'description': 'Common self-limiting skin rash often preceded by a herald patch.',
        'severity': 'Low',
    },
    'Porokeratosis Actinic': {
        'category': 'Dermatological',
        'description': 'Skin condition with keratotic lesions, risk of malignancy.',
        'severity': 'Medium',
    },
    'Psoriasis': {
        'category': 'Autoimmune',
        'description': 'Chronic autoimmune condition causing rapid skin cell buildup.',
        'severity': 'Medium',
    },
    'Tinea Corporis': {
        'category': 'Fungal',
        'description': 'Ringworm infection of the body caused by dermatophyte fungi.',
        'severity': 'Low',
    },
    'Tinea Nigra': {
        'category': 'Fungal',
        'description': 'Superficial fungal infection causing dark patches on skin.',
        'severity': 'Low',
    },
    'Tungiasis': {
        'category': 'Parasitic',
        'description': 'Skin infestation by the sand flea Tunga penetrans.',
        'severity': 'Medium',
    },
    'Actinic Keratosis': {
        'category': 'Premalignant',
        'description': 'Rough scaly patch from years of sun exposure, may become cancerous.',
        'severity': 'Medium',
    },
    'Dermatofibroma': {
        'category': 'Benign',
        'description': 'Common benign fibrous nodule usually found on the legs.',
        'severity': 'Low',
    },
    'Nevus': {
        'category': 'Benign',
        'description': 'Common mole — typically benign growth of pigmented cells.',
        'severity': 'Low',
    },
    'Pigmented Benign Keratosis': {
        'category': 'Benign',
        'description': 'Benign pigmented skin lesion with no malignant potential.',
        'severity': 'Low',
    },
    'Seborrheic Keratosis': {
        'category': 'Benign',
        'description': 'Common noncancerous wart-like growth on the skin surface.',
        'severity': 'Low',
    },
    'Squamous Cell Carcinoma': {
        'category': 'Malignant',
        'description': 'Second most common skin cancer arising from squamous cells.',
        'severity': 'High',
    },
    'Vascular Lesion': {
        'category': 'Vascular',
        'description': 'Skin lesions involving blood vessels, ranging from benign to complex.',
        'severity': 'Low',
    },
}

SEVERITY_COLORS = {
    'Critical': '#ff2d55',
    'High': '#ff6b35',
    'Medium': '#f7c59f',
    'Low': '#4cd964',
}

NUM_CLASSES = len(CLASS_NAMES)
