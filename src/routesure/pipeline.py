"""
Run the whole pipeline in one go: features -> train -> evaluate.

    python -m routesure.pipeline
"""
import json

import joblib

from routesure import config
from routesure.evaluate import evaluate
from routesure.features import build_model_table
from routesure.load import load_all
from routesure.train import split_by_time, train_model


def main():
    print("1/3  Building feature table ...")
    table = build_model_table(load_all())
    config.PROCESSED_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.PROCESSED_TABLE, index=False)

    print("2/3  Training on the past ...")
    train, test = split_by_time(table)
    bundle = train_model(train)
    config.MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_FILE)

    print("3/3  Evaluating on the future ...")
    results = evaluate(bundle, test)
    config.METRICS_FILE.write_text(json.dumps(results, indent=2))

    v = results["value_by_success_rate"]["0.7"]
    print(f"\nAUC model {results['auc_model']:.3f} vs rule {results['auc_rule']:.3f} | "
          f"model better by Rs {v['model_minus_rule_per_year']:,}/year at 70% success")


if __name__ == "__main__":
    main()
