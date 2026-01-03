import numpy as np

def get_weighted_score(lstm_p, prophet_p, rf_c_prob):
    # Weights as per requirements
    w1, w2, w3 = 0.4, 0.3, 0.3
    
    # Fusion Formula
    final_score = (w1 * lstm_p) + (w2 * prophet_p) + (w3 * rf_c_prob)
    
    # Categorization
    if final_score < 0.3:
        level = "LOW"
        color = "Green"
    elif final_score < 0.6:
        level = "MEDIUM"
        color = "Yellow"
    else:
        level = "HIGH"
        color = "Red"
        
    return {
        "final_score": round(float(final_score), 4),
        "risk_level": level,
        "zone_color": color
    }