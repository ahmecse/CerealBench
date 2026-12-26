# Data

`cereal.csv` is the 80 Cereals dataset: 77 rows and 16 columns.

- Source: 80 Cereals by Chris Crawford, Kaggle, https://www.kaggle.com/datasets/crawford/80-cereals
- Public mirror used by this benchmark: https://github.com/amalieshi/2022Q3_breakfast_cereal
- License: CC BY-SA 3.0
- SHA-256 of `cereal.csv`: `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`

## Benchmark preparation

Nine numeric nutritional features are used: calories, protein, fat, sodium, fibre, carbohydrate, sugars, potassium, and vitamins. Values of -1 in carbohydrate, sugars, and potassium are missing-value sentinels (four cells in three rows). The primary analysis imputes the feature median (carbohydrate 14.5 g, sugars 7 g, potassium 90 mg) and applies Min-Max scaling to [0, 1]. Mean imputation and complete-case analysis are included as sensitivity treatments.

The loader is `src/cerealbench/data.py`. All nine scaled coordinates enter Euclidean distances equally.
