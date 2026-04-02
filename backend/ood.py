import math

def check_ood(probabilities: dict) -> dict:
    """
    Check if a prediction is likely out-of-distribution.
    
    Computes Shannon entropy: -sum(p * log(p + 1e-9))
    Normalized entropy = entropy / log(9)
    Flags OOD if normalized_entropy > 0.75
    Flags OOD if max(probabilities.values()) < 0.35
    """
    # Compute Shannon entropy
    entropy = -sum(p * math.log(p + 1e-9) for p in probabilities.values())
    
    # Normalized entropy (normalized by log(9) for 9-class model)
    normalized_entropy = entropy / math.log(9)
    
    max_prob = max(probabilities.values()) if probabilities else 0.0
    
    is_ood = False
    ood_reason = None
    
    if normalized_entropy > 0.75:
        is_ood = True
        ood_reason = "high_entropy"
    elif max_prob < 0.35:
        is_ood = True
        ood_reason = "low_confidence"
        
    low_confidence = bool(max_prob < 0.40)
    
    return {
        "is_ood": is_ood,
        "ood_reason": ood_reason,
        "low_confidence": low_confidence
    }
