"""Run the full training and evaluation pipeline."""
import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
import matplotlib
matplotlib.use('Agg')

from src.data_loader import load_data, load_config
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.imbalance_handler import ImbalanceHandler
from src.model_trainer import ModelTrainer
from src.evaluator import ModelEvaluator

print("="*60)
print("CREDIT CARD FRAUD DETECTION - FULL PIPELINE")
print("="*60)

# 1. Load
config = load_config()
df = load_data(config=config)

# 2. Preprocess
preprocessor = DataPreprocessor(config)
X_train, X_test, y_train, y_test = preprocessor.preprocess(df)

# 3. Imbalance handling
handler = ImbalanceHandler(config)
class_weights = handler.get_class_weights(y_train)
spw = handler.get_scale_pos_weight(y_train)

# 4. Train all models
trainer = ModelTrainer(config)
results = trainer.train_all(X_train, y_train, class_weights, spw)

print("\n" + "="*60)
print("TRAINING SUMMARY")
print("="*60)
print(trainer.get_training_summary().to_string(index=False))

# 5. Evaluate
evaluator = ModelEvaluator(config)
eval_results = evaluator.evaluate_all_models(trainer, X_test, y_test)

print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
print(evaluator.get_comparison_table().to_string(index=False))

# 6. Generate plots
predictions = {}
for name in trainer.trained_models:
    y_pred, y_prob = trainer.predict(name, X_test)
    predictions[name] = (y_pred, y_prob)

evaluator.plot_confusion_matrices(y_test.values, predictions)
evaluator.plot_roc_curves(y_test.values, predictions)
evaluator.plot_precision_recall_curves(y_test.values, predictions)
evaluator.plot_model_comparison()

# 7. Best model
best = evaluator.get_best_model('pr_auc')
_, best_prob = predictions[best]
opt_t, opt_m = evaluator.find_optimal_threshold(y_test.values, best_prob, best)
print(f"\nBest Model: {best}")
print(f"Optimal Threshold: {opt_t:.2f}")
print(f"Optimized F1: {opt_m['f1_score']:.4f}")

# 8. Save
trainer.save_models('models')
preprocessor.save_scalers('models')
evaluator.save_results()

print("\n" + "="*60)
print("PIPELINE COMPLETE - All models and results saved!")
print("="*60)
