# Data

## Sources
1. Crop Recommendation Dataset (Kaggle):
   https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
2. Crop Yield Prediction Dataset (Kaggle):
   https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset

## Expected Files
Place the downloaded CSV files as:
- data/crop_recommendation.csv (or Crop_recommendation.csv)
- data/crop_yield.csv (optional if you provide component files below)

### Yield Component Files (alternative to crop_yield.csv)
If you are using the multi-file yield dataset, include all of these:
- data/yield_df.csv (or yield.csv)
- data/rainfall.csv
- data/temp.csv
- data/pesticides.csv

## Data Dictionary
### Crop Recommendation Dataset
- N: Nitrogen content in soil (numeric)
- P: Phosphorus content in soil (numeric)
- K: Potassium content in soil (numeric)
- temperature: Temperature in Celsius (numeric)
- humidity: Relative humidity (numeric)
- ph: Soil pH (numeric)
- rainfall: Rainfall in mm (numeric)
- label: Crop name (target)

### Crop Yield Prediction Dataset
The training code uses numeric columns only:
- average_rain_fall_mm_per_year: Annual rainfall (numeric)
- pesticides_tonnes: Pesticide use (numeric)
- avg_temp: Average temperature (numeric)
- Year: Year (integer)
- hg/ha_yield: Crop yield (target)

## Preprocessing Rationale
- Missing values: median imputation
- Outliers: IQR clipping per numeric column
- Feature scaling: StandardScaler for all models
- Categorical encoding: none (numeric-only yield features)
