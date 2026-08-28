# Edge-Intelligent Indoor Air Quality Monitoring

This repository contains the implementation and analysis materials for an edge-intelligent indoor air quality (IAQ) monitoring research project.

The system integrates heterogeneous low-cost environmental sensors with a Raspberry Pi 5 for continuous sensing, local data acquisition, machine-learning-based IAQ classification, real-time visualization, and GPIO-level relay actuation interfacing.

## Hardware

The prototype uses:

- **Raspberry Pi 5** — edge computing and data acquisition
- **BME688** — temperature, relative humidity, pressure, and gas resistance
- **PMSA003I** — laser light-scattering particulate-matter sensor
- **SGP30** — TVOC and CO₂-equivalent (eCO₂) outputs
- **SGP40** — VOC Index
- **MQ-135 with MCP3008 ADC** — relative gas-loading indicator
- **Latching relay module** — GPIO 22/23 actuation interface

## Repository Contents

```text
iaq-edge-monitoring/
├── src/
│   ├── air_quality_datacollection.py   # Sensor acquisition, logging, and dashboard
│   └── iaq_realtime.py                 # MLP inference, relay-interface logic, and dashboard
├── analysis/
│   └── IAQ_ML_Analysis.py              # Complete machine-learning analysis pipeline
├── data/
│   └── README.md                       # Detailed dataset documentation and download 
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset

The study uses an 8-day indoor air-quality dataset collected at approximately 5-second intervals with the sensor platform described above. After cleaning, the analysis dataset contains **138,929 observations**.

The authoritative dataset is publicly available through **Mendeley Data**:

> Siddique, Md Abubakar (2026).  
> *Longitudinal Indoor Air Quality Dataset Collected Using a Low-Cost Multi-Sensor IoT Monitoring Platform.*  
> Mendeley Data, Version 2.  
> https://doi.org/10.17632/b5jvs7kykn.2

The dataset itself is not duplicated in this GitHub repository.

For detailed information on the deployment, data columns, units, preprocessing, chronological split, machine-learning variables, measurement interpretation, and download instructions, see [`data/README.md`](data/README.md).

## Machine-Learning Workflow

The analysis evaluates regression and multiclass IAQ classification using a chronological train-evaluation design.

### Regression targets

- TVOC
- eCO₂

Evaluated regression models include:

- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

PM₂.₅ was also evaluated as a regression target during model development but was not retained because the available non-PM predictors provided very limited predictive capability under this deployment.

### IAQ classification

The classification framework assigns each observation to one of three operational surrogate states:

```text
Good
Moderate
Unhealthy
```

Evaluated classifiers include:

- Random Forest
- XGBoost
- LightGBM
- Support Vector Machine
- Multi-Layer Perceptron
- Logistic Regression

The post-training real-time implementation uses the trained **MLP classifier** as the deployed edge-classification model.

The classifier is a **surrogate sensor-fusion classifier** that reproduces the study-defined operational IAQ-state formulation. The derived Good, Moderate, and Unhealthy labels are not substitutes for regulatory-grade air-quality classifications.

## Model Input Features

The machine-learning models use five predictor variables:

1. Temperature (°C)
2. Relative humidity (%)
3. Gas resistance (kΩ)
4. VOC Index
5. MQ-135-derived relative gas-loading indicator

The MQ-135-derived variable is treated as a relative gas-sensitive indicator rather than an absolutely calibrated pollutant concentration.

## Running the Analysis

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Follow the instructions in:

```text
data/README.md
```

and place the required analysis CSV in the local:

```text
data/
```

directory.

### 3. Run the analysis

From the repository root:

```bash
python analysis/IAQ_ML_Analysis.py
```

The analysis pipeline includes:

- Data cleaning and preprocessing
- Chronological train-evaluation splitting
- Correlation analysis
- Regression model comparison
- Multiclass IAQ classification
- Temporal cross-validation
- Regression and classification feature-importance analysis
- Gas-resistance ablation analysis
- Multi-output regression
- ROC analysis
- Probability-threshold sensitivity analysis
- PCA and KMeans exploratory analysis
- MQ-135 label-sensitivity analysis
- TVOC target-capping sensitivity analysis

Applicable stochastic procedures use fixed random seeds:

```python
random_state=42
```

Run the script from the repository root so that relative file paths resolve correctly.

## Running on Raspberry Pi 5

Install the required Python packages:

```bash
pip install -r requirements.txt --break-system-packages
```

Hardware-specific packages may require additional Raspberry Pi OS configuration.

### Sensor data collection

For the sensing, logging, and monitoring phase:

```bash
python src/air_quality_datacollection.py
```

This script performs sensor acquisition, CSV logging, SGP30 baseline handling, and local dashboard visualization. It does **not** perform machine-learning inference or relay actuation.

### Post-training real-time edge inference

For sensor acquisition, MLP-based IAQ classification, relay-interface logic, CSV logging, and dashboard visualization:

```bash
python src/iaq_realtime.py
```

The required serialized MLP model, scaler, and label-encoder files must be available in the expected working directory before running the real-time implementation.

## Dashboard

After starting a dashboard-enabled script, the local interface is available at:

```text
http://<pi-ip>:8050
```

Replace `<pi-ip>` with the local IP address of the Raspberry Pi.

## Relay Actuation Interface

The post-training real-time implementation contains GPIO logic for controlling a latching relay using the predicted IAQ state.

The implemented workflow is:

```text
Sensor acquisition
        ↓
Feature preprocessing
        ↓
ML-based IAQ classification
        ↓
Decision logic
        ↓
GPIO relay signaling
```

During the reported 8-day experimental data-collection period, the relay was **not connected to operational HVAC or air-purification equipment**. The implementation therefore validates the sensing, edge-inference, and actuation-interface architecture rather than a complete building-scale closed-loop HVAC controller.

## Important Measurement Notes

- **SGP30 eCO₂** is a CO₂-equivalent gas-sensor output and is not a direct NDIR CO₂ measurement.
- **MQ-135 relative PPM** is treated as a relative gas-loading indicator because the sensor was not calibrated against a traceable reference-gas concentration.
- **IAQ labels** are operational composite surrogate states derived from the study's multi-sensor labeling framework and are not regulatory classifications.

Detailed dataset-specific measurement notes are provided in [`data/README.md`](data/README.md).

## Reproducibility

The public Mendeley dataset together with `analysis/IAQ_ML_Analysis.py` is intended to reproduce the principal machine-learning analyses reported in the associated study.

Hardware-dependent data acquisition and post-training real-time execution require the Raspberry Pi 5 and the corresponding sensors and interfaces.

## Research Status

This repository supports an ongoing research study under preparation for publication.

The repository may be updated as the associated manuscript progresses through review and publication. Final article citation information and DOI will be added when available.

## Citation

If you use the dataset, please cite:

> Siddique, Md Abubakar (2026).  
> *Longitudinal Indoor Air Quality Dataset Collected Using a Low-Cost Multi-Sensor IoT Monitoring Platform.*  
> Mendeley Data, Version 2.  
> https://doi.org/10.17632/b5jvs7kykn.2

If you use the implementation or analysis code, please cite the associated research article once its final bibliographic information becomes available.

## License

This repository is distributed under the **MIT License**.

See the [`LICENSE`](LICENSE) file for details.

## Disclaimer

This repository contains an academic research prototype. The sensing system, derived IAQ classifications, and GPIO/relay interface are not certified regulatory monitoring or safety-critical control systems and are not substitutes for reference-grade environmental monitoring or independently validated building-control systems.
