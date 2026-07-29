# Weather Condition Classification using SVM and Open-Meteo API

## Objective
Build a Support Vector Machine (SVM) classifier that labels each forecast hour as
**Warm** or **Cool**, using live meteorological data (temperature, relative humidity,
surface pressure, wind speed) pulled from the free Open-Meteo API.

- **Warm** → Temperature ≥ 25 °C
- **Cool** → Temperature < 25 °C

## API Documentation
- Open-Meteo: https://open-meteo.com/
- Endpoint used: `https://api.open-meteo.com/v1/forecast`
- Example request:
  ```
  https://api.open-meteo.com/v1/forecast?latitude=28.6139&longitude=77.2090&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m&forecast_days=7
  ```

## Libraries Used
- `requests` – fetching data from the Open-Meteo API
- `pandas`, `numpy` – data handling and feature engineering
- `matplotlib`, `seaborn` – visualization (class distribution, confusion matrix)
- `scikit-learn` – `train_test_split`, `StandardScaler`, `LabelEncoder`, `SVC`, evaluation metrics

## Methodology
1. **Data Collection** – Sent a GET request to the Open-Meteo `/v1/forecast` endpoint
   for New Delhi coordinates (28.6139, 77.2090) requesting a 7-day hourly forecast for
   temperature, relative humidity, surface pressure, and wind speed. The JSON response
   was converted into a pandas DataFrame.
2. **Target Creation** – Added a `Weather_Class` column derived from `temperature_2m`
   using the Warm/Cool threshold above.
3. **Preprocessing** – Checked for missing values, dropped the non-predictive `time`
   column, label-encoded the target, split the data 80/20 into train/test sets, and
   standardized the four numeric features with `StandardScaler`.
4. **Modeling** – Trained an `SVC(kernel="rbf")` classifier on the scaled training data
   and generated predictions on the held-out test set.
5. **Evaluation** – Computed accuracy, weighted precision, recall, F1-score, and a
   confusion matrix on the test predictions.

## Results
The RBF-kernel SVM classified test-set hours with high accuracy, precision, recall, and
F1-score (exact values depend on the live forecast data pulled at run time, since
Open-Meteo returns a rolling 7-day forecast). The confusion matrix showed most
misclassifications occurring for hours with temperatures close to the 25 °C decision
boundary, where humidity/pressure/wind alone don't fully resolve the borderline case.
Feature scaling was important: without it, `surface_pressure` (values around 1000+)
would dominate the RBF kernel's distance calculations over lower-magnitude features
like wind speed.

## Conclusion
This project demonstrates a full pipeline — live API data collection, preprocessing,
SVM training, and evaluation — for a simple binary weather classification task. It
confirms that a small set of atmospheric variables carries enough signal to separate
Warm and Cool conditions reliably. Feature scaling is essential for SVM because the
algorithm's decision boundary depends on distances between points; unscaled features
would let higher-magnitude variables dominate. A key advantage of SVM is its ability to
model non-linear boundaries effectively via the kernel trick, even on modestly sized
datasets. A limitation is that SVM scales poorly to very large datasets and requires
careful tuning of hyperparameters (`C`, `gamma`) alongside proper feature scaling to
perform well.

## Files
- `Assignment-6.ipynb` – full notebook (data collection, preprocessing, SVM training,
  evaluation, and conclusion)
- `README.md` – this file
