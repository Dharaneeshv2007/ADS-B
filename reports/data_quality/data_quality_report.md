# ADS-B Data Quality Audit

All root-level CSV files were inspected. No input files or rows were modified.
Prediction columns in derived files are model-generated and are not ground truth.

## Dataset Summary

| File | Rows | Columns | Missing cells | Exact duplicate rows | Aircraft |
|---|---:|---:|---:|---:|---:|
| adsb_anomalies_only.csv | 957 | 10 | 0 | 0 | 640 |
| adsb_predictions.csv | 19137 | 10 | 0 | 0 | 4946 |
| adsb_with_predictions.csv | 19137 | 10 | 0 | 0 | 4946 |
| tartanaviation_adsb_19k_clean.csv | 19714 | 17 | 0 | 0 | 4946 |

## adsb_anomalies_only.csv

Measurement checks: `{"altitude_negative": 1, "bearing_out_of_range": 0, "ground_speed_negative": 0, "ground_speed_zero": 102, "heading_360_encoding": 0, "heading_out_of_range": 0, "heading_zero_or_north": 104, "latitude_out_of_range": 0, "longitude_out_of_range": 0, "range_negative": 0}`

| Column | Type | Missing | Unique | Min | Median | Max | IQR outliers |
|---|---|---:|---:|---:|---:|---:|---:|
| aircraft_id | int64 | 0 | 640 | 855514.0 | 10904875.0 | 12618036.0 | n/a |
| altitude_ft | float64 | 0 | 591 | -943.0 | 31056.0 | 45000.0 | 0 |
| ground_speed_kts | float64 | 0 | 368 | 0.0 | 390.0 | 599.0 | 0 |
| heading_deg | float64 | 0 | 254 | 0.0 | 115.0 | 359.0 | 0 |
| latitude | float64 | 0 | 956 | 39.522934 | 40.51877 | 41.68798 | 11 |
| longitude | float64 | 0 | 953 | -81.95068 | -79.84277 | -77.56729 | 0 |
| range_nm | float64 | 0 | 957 | 4.048631126658655 | 65.23576859102016 | 230.3853398253514 | 58 |
| bearing_deg | float64 | 0 | 957 | -179.7632215468813 | 40.59026771582853 | 179.8512482335582 | 0 |
| anomaly_prediction | int64 | 0 | 1 | -1.0 | -1.0 | -1.0 | n/a |
| anomaly_label | object | 0 | 1 | n/a | n/a | n/a | n/a |

## adsb_predictions.csv

Measurement checks: `{"altitude_negative": 9, "bearing_out_of_range": 0, "ground_speed_negative": 0, "ground_speed_zero": 149, "heading_360_encoding": 7, "heading_out_of_range": 0, "heading_zero_or_north": 339, "latitude_out_of_range": 0, "longitude_out_of_range": 0, "range_negative": 0}`

| Column | Type | Missing | Unique | Min | Median | Max | IQR outliers |
|---|---|---:|---:|---:|---:|---:|---:|
| aircraft_id | int64 | 0 | 4946 | 434278.0 | 10926744.0 | 15938494.0 | n/a |
| altitude_ft | float64 | 0 | 5520 | -943.0 | 7705.0 | 45000.0 | 0 |
| ground_speed_kts | float64 | 0 | 592 | 0.0 | 209.0 | 599.0 | 0 |
| heading_deg | float64 | 0 | 361 | 0.0 | 180.0 | 360.0 | 0 |
| latitude | float64 | 0 | 15282 | 39.522934 | 40.772186 | 41.68798 | 1314 |
| longitude | float64 | 0 | 15063 | -81.95068 | -79.9505 | -77.56729 | 1656 |
| range_nm | float64 | 0 | 18998 | 0.0134145049029045 | 15.836946585187466 | 230.3853398253514 | 626 |
| bearing_deg | float64 | 0 | 18998 | -179.99461394631086 | -3.7564414365877 | 179.96857180681164 | 0 |
| prediction | int64 | 0 | 2 | -1.0 | 1.0 | 1.0 | n/a |
| label | object | 0 | 2 | n/a | n/a | n/a | n/a |

## adsb_with_predictions.csv

Measurement checks: `{"altitude_negative": 9, "bearing_out_of_range": 0, "ground_speed_negative": 0, "ground_speed_zero": 149, "heading_360_encoding": 7, "heading_out_of_range": 0, "heading_zero_or_north": 339, "latitude_out_of_range": 0, "longitude_out_of_range": 0, "range_negative": 0}`

| Column | Type | Missing | Unique | Min | Median | Max | IQR outliers |
|---|---|---:|---:|---:|---:|---:|---:|
| aircraft_id | int64 | 0 | 4946 | 434278.0 | 10926744.0 | 15938494.0 | n/a |
| altitude_ft | float64 | 0 | 5520 | -943.0 | 7705.0 | 45000.0 | 0 |
| ground_speed_kts | float64 | 0 | 592 | 0.0 | 209.0 | 599.0 | 0 |
| heading_deg | float64 | 0 | 361 | 0.0 | 180.0 | 360.0 | 0 |
| latitude | float64 | 0 | 15282 | 39.522934 | 40.772186 | 41.68798 | 1314 |
| longitude | float64 | 0 | 15063 | -81.95068 | -79.9505 | -77.56729 | 1656 |
| range_nm | float64 | 0 | 18998 | 0.0134145049029045 | 15.836946585187466 | 230.3853398253514 | 626 |
| bearing_deg | float64 | 0 | 18998 | -179.99461394631086 | -3.7564414365877 | 179.96857180681164 | 0 |
| anomaly_prediction | int64 | 0 | 2 | -1.0 | 1.0 | 1.0 | n/a |
| anomaly_label | object | 0 | 2 | n/a | n/a | n/a | n/a |

## tartanaviation_adsb_19k_clean.csv

Timestamp audit: `{"distinct_timestamp_collisions": 1791, "duplicate_aircraft_timestamp_rows": 1791, "interval_seconds_quantiles": {"1": 0.0, "25": 47.0, "50": 1837.123361082, "75": 439345.103, "99": 18980072.7794}, "intervals_over_600_seconds": 8227, "invalid": 0, "max": "2022-10-27 20:49:28", "min": "2022-01-02 09:51:24.193000", "monotonic_in_file": false, "nonpositive_sorted_aircraft_intervals": 1290}`

Measurement checks: `{"altitude_negative": 9, "bearing_out_of_range": 0, "data_age_negative": 65, "data_age_over_10_seconds": 4626, "data_age_over_60_seconds": 0, "ground_speed_negative": 0, "ground_speed_zero": 167, "heading_360_encoding": 7, "heading_out_of_range": 0, "heading_zero_or_north": 421, "latitude_out_of_range": 0, "longitude_out_of_range": 0, "range_negative": 0}`

| Column | Type | Missing | Unique | Min | Median | Max | IQR outliers |
|---|---|---:|---:|---:|---:|---:|---:|
| aircraft_id | int64 | 0 | 4946 | 434278.0 | 10923999.5 | 15938494.0 | n/a |
| year | int64 | 0 | 1 | 2022.0 | 2022.0 | 2022.0 | n/a |
| month | int64 | 0 | 10 | 1.0 | 6.0 | 10.0 | n/a |
| day | int64 | 0 | 31 | 1.0 | 18.0 | 31.0 | n/a |
| hour | int64 | 0 | 22 | 0.0 | 15.0 | 23.0 | n/a |
| minute | int64 | 0 | 60 | 0.0 | 28.0 | 59.0 | n/a |
| second | float64 | 0 | 6679 | 0.0 | 30.0 | 59.997171334 | n/a |
| altitude_ft | float64 | 0 | 5520 | -943.0 | 8028.0 | 45000.0 | 0 |
| ground_speed_kts | float64 | 0 | 592 | 0.0 | 215.0 | 599.0 | 0 |
| heading_deg | float64 | 0 | 361 | 0.0 | 179.0 | 360.0 | 0 |
| latitude | float64 | 0 | 15282 | 39.522934 | 40.772362 | 41.68798 | 1320 |
| longitude | float64 | 0 | 15063 | -81.95068 | -79.95026 | -77.56729 | 1634 |
| aircraft_tail | object | 0 | 4894 | n/a | n/a | n/a | n/a |
| data_age_sec | float64 | 0 | 19675 | -0.262716 | 1.5131345 | 59.971223 | 3565 |
| range_nm | float64 | 0 | 18998 | 0.0134145049029045 | 15.972067143075481 | 230.3853398253514 | 636 |
| bearing_deg | float64 | 0 | 18998 | -179.99461394631086 | -1.987097075658415 | 179.96857180681164 | 0 |
| altitude_is_gnss | bool | 0 | 2 | 0.0 | 0.0 | 1.0 | n/a |
