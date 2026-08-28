# Dataset

The dataset used in this study is publicly available on Mendeley Data:

> **Siddique, Md Abubakar (2026).** Longitudinal Indoor Air Quality Dataset
> Collected Using a Low-Cost Multi-Sensor IoT Monitoring Platform.
> *Mendeley Data*, V2.
> doi: [10.17632/b5jvs7kykn.2](https://doi.org/10.17632/b5jvs7kykn.2)

## File Used in This Study

Under the `Research_Subsets/` folder in the Mendeley repository:

```
IAQ_Classification_Subset.csv
```

This file contains the 138,929-observation, 5-second-interval subset used
for the regression and classification analyses described in the paper.

## Dataset Description

| Property | Value |
|----------|-------|
| Observations | 138,929 (after cleaning) |
| Sampling interval | 5 seconds |
| Deployment period | June 29 -- July 7, 2026 (8 days) |
| Location | University laboratory |
| Sensors | BME688, PMSA003I, SGP30, SGP40, MQ-135 |

## Columns

| Column | Unit | Sensor |
|--------|------|--------|
| Timestamp | datetime | -- |
| Temperature (C) | degrees C | BME688 |
| Humidity (%) | % RH | BME688 |
| Pressure (hPa) | hPa | BME688 |
| Gas Resistance (Ohms) | ohms | BME688 |
| PM2.5 | ug/m3 | PMSA003I |
| TVOC (ppb) | ppb | SGP30 |
| eCO2 (ppm) | ppm | SGP30 |
| VOC Index | dimensionless | SGP40 |
| PPM | relative | MQ-135 |

## License

Please refer to the Mendeley Data repository for dataset license terms.
