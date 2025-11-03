# TimeCalibration: Bridging Qualitative Reasoning and Prompt-Enhanced LLM for PM2.5 Calibration
## Requirements
Run `pip install -r requirements.txt` to install all dependencies with python==3.11.
## Dataset
You can download the dataset in *AirHeritage Datalake* and put it in the folder `dataset/input_data`.
## Quick Start
Before running the model, you need to download the LLM: `Qwen1.5-1.8B-Chat` to your local.

Run `scripts/storage.sh` to generate the last token embeddings file in the folder `Embeddings`.

Run `scripts/run_cma.sh` to get the TimeCMA model.

Run `scripts/CVG.sh` to generate the final calibration values.
