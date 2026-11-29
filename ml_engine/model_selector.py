
def select_best_model(results):

    best_model = max(
        results,
        key=lambda model: results[model]["f1_score"]
    )

    print("\nBest Model Selected:")
    print(best_model)

    print(
        "Best F1 Score:",
        round(results[best_model]["f1_score"] * 100, 2),
        "%"
    )

    return best_model
