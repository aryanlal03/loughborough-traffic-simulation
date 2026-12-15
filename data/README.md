# Traffic Dataset

## Overview

This project utilises historical road traffic count data obtained from the UK Department for Transport.

The data was collected from multiple traffic count locations across Loughborough and consolidated into a single CSV file for use in the traffic demand modelling process.

## Data Source

Department for Transport — Road Traffic Statistics

[Road Traffic Statistics](https://roadtraffic.dft.gov.uk/)

## Dataset Characteristics

| Attribute | Value |
|---|---:|
| Observations | 1,536 |
| Columns | 32 |
| Unique count point identifiers | 18 |
| Observation years | 2000–2023 |
| Temporal resolution | Hourly |

## Relevant Features

| Feature | Description |
|---|---|
| `count_point_id` | Unique traffic count location identifier |
| `count_date` | Date of observation |
| `hour` | Hour of observation |
| `latitude` | Latitude of the traffic count location |
| `longitude` | Longitude of the traffic count location |
| `road_name` | Name or identifier of the road |
| `all_motor_vehicles` | Total observed motor vehicle count |

Additional columns contain information regarding road characteristics, direction of travel and individual vehicle classifications.

## Data Acquisition

The original dataset was created by downloading individual traffic count CSV files from the Department for Transport and consolidating them using the `consolidate_excel_file_data.py` script located in the `src` directory.

The resulting file was named `combined_traffic_data.csv`.

The traffic demand generator requires this consolidated dataset.

The original collection of individual CSV files was not included in the dissertation submission. The consolidation script has therefore been retained to document the original data acquisition process.

## Data Limitations

Traffic counts were collected at different locations and on different dates. Consequently, the dataset does not provide continuous, synchronised observations across the entire road network.

This limited the ability to accurately represent short-term traffic fluctuations and unusual traffic conditions.

## Data Licence and Attribution

The traffic count data used in this project was obtained from the UK Department for Transport's GB Road Traffic Counts dataset.

The consolidated dataset is redistributed under the Open Government Licence v3.0.

Contains public sector information licensed under the Open Government Licence v3.0.

- [Original data source](https://roadtraffic.dft.gov.uk/)
- [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)

The original data has been consolidated into a single CSV file for the purposes of this research project.