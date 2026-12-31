# Target analysis

`TargetAnalyzer` relates features to a target column and picks methods to suit the task.

```python
import numpy as np
import pandas as pd
from feature_engineering_tk import TargetAnalyzer

rng = np.random.default_rng(0)
n = 400
df = pd.DataFrame({
    'age': rng.integers(18, 80, n),
    'income': rng.lognormal(10, 0.6, n),
    'segment': rng.choice(['a', 'b', 'c'], n),
})
df['churned'] = (df['age'] + rng.normal(0, 15, n) > 50).astype(int)
df['spend'] = 0.1 * df['income'] + rng.normal(0, 500, n)
```

## Choosing the task

With `task='auto'`, the default, a target is classification if it is non-numeric or has at most 20 distinct values. Any other numeric target is regression. If you have more than 20 integer class labels, pass `task='classification'`.

```python
classifier = TargetAnalyzer(df.drop(columns='spend'), target_column='churned')
regressor = TargetAnalyzer(df.drop(columns='churned'), target_column='spend', task='regression')
print(classifier.task, regressor.get_task_info()['task'])
```

## Classification

```python
classifier.analyze_class_distribution()
classifier.get_class_imbalance_info()
classifier.analyze_feature_target_relationship()
classifier.analyze_class_wise_statistics()  # {feature: DataFrame}

classifier.plot_class_distribution(show=False)
classifier.plot_feature_by_class('age', plot_type='box', show=False)
```

## Regression

```python
regressor.analyze_target_distribution()
regressor.analyze_feature_correlations(method='spearman')
regressor.plot_target_distribution(show=False)
regressor.plot_feature_vs_target(max_features=6, show=False)

# Your model's predictions: an array in row order, or a Series with the index of df
predictions = 0.1 * df['income']
regressor.analyze_residuals(predictions)
regressor.plot_residuals(predictions, show=False)
```

See [Statistics](statistics.md) for assumption checks, effect sizes and corrections.

## Both tasks

```python
# Numeric and categorical features, strongest first
classifier.analyze_mutual_information()

classifier.analyze_data_quality()  # missing values, constants, possible leakage
classifier.calculate_vif()

for item in classifier.suggest_feature_engineering():
    print(item['priority'], item['feature'], item['suggestion'])

for item in classifier.recommend_models():
    print(item['priority'], item['model'], item['reason'])

classifier.generate_recommendations()
```

For regression targets, mutual information is reported with `relative_mi`, which only ranks the features against each other. A value of 1.0 means "best of these", not "strong". The score is missing for text without any repeated value.

A leakage suspect is a feature that nearly determines the target, so check whether you would really have it at prediction time. For regression, that means a Pearson or Spearman correlation above 0.99, which also finds copies such as the target's logarithm.

For regression, polynomial features are suggested only when a squared term is significant at the 1% level and explains at least 20% more variance than a straight line. Interactions are suggested only between features that are significantly correlated with the target.

For classification, binning is suggested for features whose class averages are similar but whose classes are spread differently across the range, such as one class lying in the middle of the other.

### From suggestions to a pipeline

`suggest_pipeline()` turns the suggestions into a [`FeaturePipeline`](pipelines.md). Its result has only numbers and no missing values, so any model can use it:

```python
pipeline = classifier.suggest_pipeline()
print(pipeline.steps)  # a list that you can change before fitting

X_train = pipeline.fit_transform(df.drop(columns=['churned', 'spend']), df['churned'])
```

Use only training rows for `TargetAnalyzer` here, because the suggestions depend on the target.

- Every suggestion has a `step`: the pipeline step that does it, or `None` if there is none.
- Skewed columns get the `power` step, which finds a suitable strength itself and also works for new values below the training range.
- The pipeline also fills missing numbers with the median and drops columns with only one value.
- Text with a different value in almost every row, such as a customer number, is dropped. If part of it has a meaning, such as a country code, extract that part first.

**Do the suggestions help?** With `check=True`, each optional step is tried in cross-validation with a linear model. It stays only if the predictions clearly improve:

```python
pipeline = classifier.suggest_pipeline(check=True)
```

A step that can't help is kept in about 1% of cases. The log says what was left out. Tree-based models, such as random forests, need few of these steps, and may benefit from others. Compare the finished models too.

## Reports

```python
print(classifier.generate_summary_report())  # a short text
report = classifier.generate_full_report()  # dictionary
classifier.export_report('analysis.html', format='html')
classifier.export_report('analysis.md', format='markdown')
classifier.export_report('analysis.json', format='json')
```

The HTML report is one file that you can send to others. It shows the target's distribution and plots of the features most related to it. For a much smaller file, pass `plots=False`.
