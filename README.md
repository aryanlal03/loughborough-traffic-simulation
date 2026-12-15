# Loughborough Traffic Simulation

## Overview

This project was undertaken as part of my final year dissertation in Computer Science and Mathematics at Loughborough University in 2025.

The aim of the project was to investigate whether a realistic traffic simulation of Loughborough could be created through the integration of real-world traffic data, machine learning, statistical modelling and microscopic traffic simulation.

The project uses Eclipse SUMO (Simulation of Urban Mobility) alongside Python to generate traffic demand, assign vehicle routes and investigate how closely predicted traffic flows resemble historical observations.

## Motivation

I wanted to undertake a project that would allow me to apply my knowledge of mathematics and computer science to a real-world problem.

I was particularly interested in how mathematical modelling and machine learning could be used to represent complex systems, such as road networks, where the behaviour of individual components contributes to the behaviour of the system as a whole.

One of the main challenges of this project was determining how historical traffic data, collected at different locations and on different dates, could be utilised to generate representative traffic patterns within a simulation.

## Project Objectives

- Consolidate and preprocess historical traffic count data.
- Construct a simulation of Loughborough's road network using OpenStreetMap.
- Map geographical traffic count locations to corresponding road segments.
- Investigate machine learning and spatio-temporal approaches to traffic demand modelling.
- Generate and calibrate vehicle routes using predicted traffic volumes.
- Evaluate the relationship between predicted and observed traffic flows.
- Identify limitations of the methodology and potential areas for improvement.

## Dataset

The project utilises historical traffic count data from the UK Department for Transport's Road Traffic Statistics dataset.

The consolidated dataset contains 1,536 observations across 32 columns, covering 18 unique traffic count point identifiers, with observations collected between 2000 and 2023.

The data includes geographical coordinates, hourly traffic volumes, road characteristics, vehicle classifications and observation dates.

Further information regarding the dataset can be found in [data/README.md](data/README.md).

## Methodology

### Data Preprocessing

Historical traffic count records were consolidated into a single dataset using Pandas.

Missing traffic volumes were handled using count-point-specific median imputation, with the global median used where necessary. The interquartile range (IQR) was used to identify and cap extreme upper values.

### Geospatial Mapping

OpenStreetMap data was used to construct a road network within SUMO.

The geographical coordinates of each traffic count point were converted into Cartesian coordinates and mapped to nearby road segments using a point-to-line-segment distance calculation.

This allowed traffic observations to be associated with specific edges within the simulation network.

![Detector mapping](results/detector_mapping.png)

Map data: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
licensed under ODbL 1.0.

### Traffic Demand Modelling

Two approaches were investigated for modelling hourly traffic demand.

**Gradient Boosting Regression**

A Gradient Boosting Regressor was implemented using scikit-learn to model nonlinear relationships between traffic volumes, temporal features and road segment identifiers.

The model was configured using the following hyperparameters:

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 600 |
| Learning rate | 0.05 |
| Maximum tree depth | 3 |
| Random state | 42 |

**STARIMA-inspired spatial modelling**

A simplified spatial autoregressive approach inspired by Space-Time ARIMA was implemented using spatial weight matrices and ordinary least squares estimation.

The aim of this approach was to investigate the relationship between traffic volumes on neighbouring road segments. Hourly estimates were rescaled using the aggregate traffic volumes predicted by the Gradient Boosting model.

### Trip Generation and Route Calibration

Hourly traffic demand predictions were divided into five-minute intervals and used to generate synthetic vehicle trips.

DUAROUTER was used to assign routes to individual vehicles. SUMO's routeSampler utility was subsequently used to adjust route frequencies against the predicted traffic demand.

The calibrated routes were then used as input for the SUMO microsimulation.

## Results

Predicted traffic demand was compared against historical average traffic volumes using statistical metrics and visual analysis.

| Evaluation metric | Result |
|---|---:|
| Root Mean Square Error (RMSE) | 122.7 vehicles/hour |
| Pearson correlation coefficient | 0.863 |

The results indicate that the model was capable of capturing several characteristics of historical traffic patterns, although discrepancies remained between predicted and observed traffic volumes.

### Predicted vs Observed Traffic Flow

![Prediction and residual analysis](results/scatter_diagnostics.png)

### Aggregate Traffic Trends

![Aggregate traffic trends](results/aggregate_trends.png)

### Prediction Error Analysis

![Prediction error heatmap](results/error_heatmap.png)

Additional visualisations can be found in the [results](results/) directory.

## Limitations

Whilst the project demonstrated the feasibility of integrating machine learning with traffic simulation, several limitations were identified:

- Limited geographical and temporal coverage of the historical traffic data.
- Synthetic origin-destination patterns rather than observed individual vehicle journeys.
- Simplified spatial modelling rather than a complete STARIMA implementation.
- Reliance on static route assignment.
- Limited validation of travel times, queue lengths and congestion behaviour.

In retrospect, the evaluation methodology could also be improved by fitting preprocessing parameters exclusively on training data, using chronological dataset partitioning and evaluating predictions against a completely independent test dataset.

The reported metrics represent agreement between predicted demand and historical average traffic counts, rather than independent out-of-sample forecasting or simulation accuracy.

## Technologies

- Python
- Pandas
- NumPy
- SciPy
- scikit-learn
- Matplotlib
- Eclipse SUMO
- Sumolib
- OpenStreetMap
- XML

## Repository Structure

- `src/` — Data consolidation, demand modelling and visualisation scripts.
- `simulation/` — SUMO network, configuration and route files.
- `data/` — Dataset documentation.
- `results/` — Original experimental visualisations.
- `docs/` — Documentation relating to the original dissertation.
- `tools/` — Third-party SUMO route calibration utility.

## Getting Started

The project was originally developed using Eclipse SUMO 1.20.0.

Install the required Python dependencies:

    pip install -r requirements.txt

Eclipse SUMO must also be installed separately, with its executable tools available through the system PATH.

The traffic demand generator requires the consolidated traffic dataset and the SUMO road network. It also uses DUAROUTER and routeSampler to generate calibrated vehicle routes.

As this repository is an archive of my original academic project, full reproducibility following the reorganisation of the project files has not yet been verified.

## Future Improvements

Given the opportunity to revisit this project, I would focus on improving the evaluation methodology and investigating approaches that better represent spatial and temporal dependencies within traffic networks.

I would also investigate dynamic traffic assignment, additional data sources and more comprehensive validation of simulation outputs.

## Project Status

Completed academic research project — 2025.

The purpose of this repository is to document the original implementation, findings and limitations of my final year project.

## Acknowledgements

I would like to acknowledge my dissertation supervisor, Dr George Vogiatzis, for his guidance throughout the project.

The project also utilises publicly available resources and software provided by the Department for Transport, OpenStreetMap contributors and the Eclipse SUMO development team.