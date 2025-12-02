import json
import pandas as pd

# Load results
with open('results/evaluation_summary.json') as f:
    summary = json.load(f)

comparison = pd.read_csv('results/baseline_comparison.csv')
predictions = pd.read_csv('results/predictions.csv')

# Print summary
print("=" * 60)
print("EVALUATION SUMMARY")
print("=" * 60)
print(f"\nQueries evaluated: {summary['num_queries']}")
print(f"Win rate: {summary['win_rate']:.1f}%")
print(f"Improvement: {summary['improvement_pct']:+.2f}%")

# Best and worst predictions
print("\n" + "=" * 60)
print("BEST PREDICTIONS")
print("=" * 60)
best = comparison.nlargest(3, 'improvement')
for _, row in best.iterrows():
    print(f"\n✅ {row['query']}")
    print(f"   Improvement: {row['improvement_pct']:+.2f}%")
    print(f"   Confidence: {row['confidence']:.2f}")

print("\n" + "=" * 60)
print("WORST PREDICTIONS")
print("=" * 60)
worst = comparison.nsmallest(3, 'improvement')
for _, row in worst.iterrows():
    print(f"\n❌ {row['query']}")
    print(f"   Improvement: {row['improvement_pct']:+.2f}%")
    print(f"   Confidence: {row['confidence']:.2f}")

# Prediction accuracy
print("\n" + "=" * 60)
print("PREDICTION ACCURACY")
print("=" * 60)
print(f"Average error: {predictions['avg_error'].mean():.3f}")
print(f"W_rel error:   {predictions['w_rel_error'].mean():.3f}")
print(f"W_sup error:   {predictions['w_sup_error'].mean():.3f}")
print(f"W_use error:   {predictions['w_use_error'].mean():.3f}")
print(f"Threshold err: {predictions['threshold_error'].mean():.3f}")