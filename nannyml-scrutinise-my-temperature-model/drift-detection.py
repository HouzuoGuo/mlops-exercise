#!/usr/bin/env python3

import nannyml as nml
import pandas as pd
import json
from IPython.display import display

chunk_size = 300

def main():
    all_records = []
    with open("./iot-environment-sensing-with-inferred-temp.jsonl", "r") as input:
        all_records = [json.loads(line) for line in input.readlines()]
        print(f"read {len(all_records)} records")

    # Divide the records into two parts - baseline and prediction with targets
    baseline_reference = all_records[: int(len(all_records) / 2)]
    inference_with_targets = all_records[int(len(all_records) / 2) :]
    df_baseline = pd.DataFrame(baseline_reference)
    display(df_baseline.head())
    df_targets = pd.DataFrame(inference_with_targets)
    display(df_targets.head())

    # Look for the model prediction drift.
    performance_calculator = nml.PerformanceCalculator(
        problem_type="regression",  # the temperature model is a regression model.
        y_pred="predicted_temp",  # the inferred value from model prediction
        y_true="ambient_temp_celcius",  # the ground truth (aka targets)
        # https://nannyml.readthedocs.io/en/stable/tutorials/performance_calculation/regression_performance_calculation.html?highlight=metrics#monitoring-realized-performance-for-regression
        metrics=["mae", "mape", "mse", "msle", "rmse", "rmsle"],
        chunk_size=chunk_size,  # the IoT devices take a reading about every minute.
    )
    performance_calculator.fit(df_baseline)
    calculated_performance = performance_calculator.calculate(df_targets)
    figure = calculated_performance.filter(period="analysis").plot()
    figure.show()

    # Look for any drifts in the data.
    features = [
        "ambient_altitude_metre",
        "ambient_humidity_pct",
        "ambient_pressure_hpa",
        # "ambient_temp_celcius",
        "batt_millivolt",
        "cpu0_reset_reason",
        "cpu1_reset_reason",
        "cpu_wake_up_cause",
        "esp_reset_reason",
        "heap_usage_kb",
        "is_batt_charging",
        "last_rx_sec",
        "power_milliamp",
        "uptime_sec",
    ]
    univariate_calculator = nml.UnivariateDriftCalculator(
        column_names=features, chunk_size=chunk_size
    )
    # Look for the top-N drift-y features.
    univariate_calculator.fit(df_baseline)
    univariate_drift = univariate_calculator.calculate(df_targets)

    figure = univariate_drift.filter(
        column_names=[
            "batt_millivolt",
            "power_milliamp",
            "ambient_humidity_pct",
            "ambient_pressure_hpa",
        ],
    ).plot()
    figure.show()

    alert_count_ranker = nml.AlertCountRanker()
    alert_count_ranked_features = alert_count_ranker.rank(univariate_drift)
    display(alert_count_ranked_features.head(10))
    figure = univariate_drift.filter(
        period="analysis",
        column_names=[
            "batt_millivolt",
            "power_milliamp",
            "ambient_humidity_pct",
            "ambient_pressure_hpa",
        ],
    ).plot(kind="distribution")
    figure.show()


if __name__ == "__main__":
    main()
