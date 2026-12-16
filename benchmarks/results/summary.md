## Average over all runs (lower is better)

| imputer                      |   nrmse |    ks |   corr_err |   seconds |
|:-----------------------------|--------:|------:|-----------:|----------:|
| sklearn IterativeImputer     |   0.753 | 0.25  |      0.036 |     0.125 |
| VoidFill (accuracy-first)    |   0.782 | 0.334 |      0.041 |     0.841 |
| sklearn KNNImputer           |   0.821 | 0.293 |      0.038 |     0.014 |
| VoidFill (auto)              |   1.02  | 0.226 |      0.053 |     0.888 |
| sklearn SimpleImputer mean   |   1.147 | 0.714 |      0.098 |     0.005 |
| sklearn SimpleImputer median |   1.167 | 0.687 |      0.104 |     0.005 |

## NRMSE by mechanism

| imputer                      |   MAR |   MCAR |
|:-----------------------------|------:|-------:|
| VoidFill (accuracy-first)    | 0.878 |  0.685 |
| VoidFill (auto)              | 1.086 |  0.953 |
| sklearn IterativeImputer     | 0.893 |  0.613 |
| sklearn KNNImputer           | 0.973 |  0.67  |
| sklearn SimpleImputer mean   | 1.295 |  0.999 |
| sklearn SimpleImputer median | 1.31  |  1.024 |
