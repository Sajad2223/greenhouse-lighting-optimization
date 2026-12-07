# Greenhouse Lighting Optimization

Research scripts for combining natural daylight with supplemental LED lighting. The collection includes Markov daylight models, daily-light-integral calculations, predictive scheduling, comparison experiments and ESP32 acquisition/control sketches.

## Getting started

Python dependencies vary by experiment: NumPy, pandas, SciPy, Matplotlib, CVXPY, requests and paho-mqtt are common. Firmware uses board-specific Arduino/ESP32 libraries. Review each script's imports and settings before running it.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
```

## Project structure

`Simulation/` contains offline scheduling studies. `Real/` and `Experiments 3/` contain deployment and experiment variants. `nsrdb_clemson_5min/` contains daylight-model preparation code. NREL downloader scripts retrieve external weather inputs.

## Configuration

Choose a study in `Simulation/` and set its input paths and experiment parameters. Weather downloads need locally configured access keys. Recorded measurements and fitted model files must be supplied separately.
