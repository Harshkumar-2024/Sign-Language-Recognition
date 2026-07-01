import numpy as np

def extract_features(hand):

    features = []

    # Wrist Landmark
    wrist = hand[0]

    # Middle MCP
    middle = hand[9]

    # Scale
    scale = np.sqrt(
        (middle.x - wrist.x) ** 2 +
        (middle.y - wrist.y) ** 2 +
        (middle.z - wrist.z) ** 2
    )

    if scale < 1e-6:
        scale = 1.0

    # Normalized Features
    for lm in hand:

        features.extend([
            (lm.x - wrist.x) / scale,
            (lm.y - wrist.y) / scale,
            (lm.z - wrist.z) / scale
        ])

    return np.array(
        features,
        dtype=np.float32
    )