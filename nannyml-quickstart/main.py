#!/usr/bin/env python

# Credits: https://nannyml.readthedocs.io/en/stable/quick.html

import nannyml as nml
import pandas as pd
from IPython.display import display

# The model is a binary classification model that predicts whether a person is employed or not.

# Analyse all data sets in chunks of this size.
chunk_size = 5000

# Load the reference (incl. ground truth) and analysis (collected from model production usage) data sets.
df_reference, df_analysis, _ = nml.load_us_census_ma_employment_data()

# The reference data forms the baseline performance, and contains the ground truth - aka target, the actual "employed" boolean data.
print(f"Reference data size: {df_reference.size}")
# Reference data size: 1375700
display(df_reference.head())
#    AGEP SCHL MAR RELP DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM SEX RAC1P  employed  year  prediction  predicted_probability
# 0  62.0   16   1   17   1   0   1   1   4   2        1    2    2    2   2     1         0  2015           0               0.121211
# 1  48.0   21   1    0   2   0   1   1   4   2        1    2    2    2   2     1         0  2015           1               0.816033
# 2  47.0   21   1    1   2   0   1   1   4   4        1    2    2    2   1     1         0  2015           1               0.951815
# 3  34.0   12   5    0   2   0   1   3   4   1        1    2    2    2   1     2         0  2015           1               0.563825
# 4  33.0   23   5    0   2   0   5   1   4   1        2    2    2    2   1     1         1  2015           1               0.944436

# The data to analyse come from the model deployed in production. So of course they are missing the ground truth.
print(f"Inference data size: {df_analysis.size}")
# Inference data size: 3968948
display(df_analysis.head())
#    AGEP SCHL MAR RELP DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM SEX RAC1P  year  prediction  predicted_probability
# 0  46.0   21   1    0   2   0   3   1   4   2        1    2    2    2   1     1  2016           1               0.948828
# 1  46.0   21   1    1   2   0   1   1   4   1        1    2    2    2   2     1  2016           1               0.772002
# 2  12.0    9   5    2   2   1   1   1   0   2        1    2    2    2   2     1  2016           0               0.000149
# 3  52.0   21   3    0   2   0   1   1   4   2        1    2    2    2   2     1  2016           1               0.906070
# 4  21.0   18   5    2   2   0   1   1   4   2        1    2    2    2   1     1  2016           1               0.699663

# Performance monitoring is straightforward when target (aka ground truth) is available.
# In practice the ground truth often comes delayed.
# So nannyML can make a performance estimation without using target at all.

# CBPE - confidence based performance estimation.
# https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html#confidence-based-performance-estimation-cbpe
# Suitable for classification models, because the model output consists of both the prediction and the score (aka confidence, probability estimate).
estimator = nml.CBPE(
    problem_type="classification_binary",
    y_pred_proba="predicted_probability",  # score, aka confidence, aka probability estimate.
    y_pred="prediction",  # classification target from the predicted / inferred value - the inferred employment status (0 or 1).
    y_true="employed",  # classification target from ground truth.
    metrics=["roc_auc"],
    chunk_size=chunk_size,
)

estimator = estimator.fit(df_reference)
estimated_performance = estimator.estimate(df_analysis)

figure = estimated_performance.plot()

# Notice the significantly degraded confidence in chunk 135000 and 140000.
figure.show()

# All features minus the ground truth and data period (year).
features = [
    "AGEP",
    "SCHL",
    "MAR",
    "RELP",
    "DIS",
    "ESP",
    "CIT",
    "MIG",
    "MIL",
    "ANC",
    "NATIVITY",
    "DEAR",
    "DEYE",
    "DREM",
    "SEX",
    "RAC1P",
]

# The univariate drift detector scrutinises variables individually...
# https://nannyml.readthedocs.io/en/stable/tutorials/detecting_data_drift/univariate_drift_detection.html#univariate-drift-detection
univariate_calculator = nml.UnivariateDriftCalculator(
    column_names=features, chunk_size=chunk_size
)

# And compares chunks of analysis data against the reference data.
univariate_calculator.fit(df_reference)
univariate_drift = univariate_calculator.calculate(df_analysis)

alert_count_ranker = nml.AlertCountRanker()
alert_count_ranked_features = alert_count_ranker.rank(univariate_drift)
display(alert_count_ranked_features.head())
#    number_of_alerts column_name  rank
# 0                27        RELP     1
# 1                14        AGEP     2
# 2                 2        SCHL     3
# 3                 2         MIL     4
# 4                 2         MIG     5

# The interactive plot features the Jensen-Shannon distance per chunk per variable.
figure = univariate_drift.filter(column_names=["RELP", "AGEP", "SCHL"]).plot()
figure.show()


# Plot the features with data drifts alongside the performance estimation.
# Because CBPE slices analysis data into chunks, the feature drifts too are sliced into chunks of identical size.
agep_relp_drift = univariate_drift.filter(
    column_names=["AGEP", "RELP"], period="analysis"
)
figure = estimated_performance.compare(agep_relp_drift).plot()
figure.show()

# Inspect the data profile of the features of interest.
figure = univariate_drift.filter(
    period="analysis", column_names=["RELP", "AGEP", "SCHL"]
).plot(kind="distribution")
figure.show()

# Now suppose the model has run in production for ~weeks and the targets (ground truth) data have become available.
# The targets help calculate the realised performance.

# df_reference: baseline model performance, it includes actual employment status.
# df_analysis: inferred employment status and probability (aka score, aka confidence).
# analysis_targets: actual employment status for the analysis data set
_, _, analysis_targets = nml.load_us_census_ma_employment_data()
df_analysis_with_targets = pd.concat([df_analysis, analysis_targets], axis=1)
print(
    f"Analysis target data size: {analysis_targets.size}, inference data + analysis target size:{df_analysis_with_targets.size}"
)
# Analysis target data size: 208892, inference data + analysis target size:4177840
# There are more inferred / predicted data (3968k) than what we have ground truth for (208k).
display(df_analysis_with_targets.head())
display(df_analysis_with_targets.tail())
#    AGEP SCHL MAR RELP DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM SEX RAC1P  year  prediction  predicted_probability  employed
# 0  46.0   21   1    0   2   0   3   1   4   2        1    2    2    2   1     1  2016           1               0.948828         1
# 1  46.0   21   1    1   2   0   1   1   4   1        1    2    2    2   2     1  2016           1               0.772002         1
# 2  12.0    9   5    2   2   1   1   1   0   2        1    2    2    2   2     1  2016           0               0.000149         0
# 3  52.0   21   3    0   2   0   1   1   4   2        1    2    2    2   2     1  2016           1               0.906070         1
# 4  21.0   18   5    2   2   0   1   1   4   2        1    2    2    2   1     1  2016           1               0.699663         0
#         AGEP SCHL MAR RELP DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM SEX RAC1P  year  prediction  predicted_probability  employed
# 208887  46.0   21   1    1   2   0   1   1   4   1        1    2    2    2   1     1  2018           1               0.951815         1
# 208888  15.0   11   5    2   2   1   1   1   0   1        1    2    2    2   1     1  2018           0               0.000141         0
# 208889  36.0   22   1    0   2   0   1   1   4   2        1    2    2    2   2     1  2018           1               0.855221         1
# 208890  35.0   21   1    1   2   0   1   1   4   2        1    2    2    2   1     1  2018           1               0.953470         1
# 208891   1.0    0   5    2   2   1   1   1   0   2        1    2    2    0   2     1  2018           0               0.000156         0

# Earlier, without the analysis targets, nannyML gave us a CBPE - confidence based performance estimation.
# Now with analysis targets
performance_calculator = nml.PerformanceCalculator(
    problem_type="classification_binary",
    y_pred_proba="predicted_probability",  # score, aka confidence, aka probability estimate.
    y_pred="prediction",  # classification target from the predicted / inferred value - the inferred employment status (0 or 1).
    y_true="employed",  # classification target from ground truth.
    metrics=["roc_auc"],
    chunk_size=chunk_size,
)

performance_calculator.fit(df_reference)
calculated_performance = performance_calculator.calculate(df_analysis_with_targets)

figure = (
    estimated_performance.filter(period="analysis")
    .compare(calculated_performance)
    .plot()
)
figure.show()
