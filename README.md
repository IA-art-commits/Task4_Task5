
# DDoS Detection from Network-Flow Images (Assignments 4 & 5)

This project implements an end-to-end pipeline for detecting DDoS attacks from
network-flow data by converting each flow into a small grayscale image and
training a Convolutional Neural Network (CNN) on those images.

## Files

- `train_ddos_cnn.py` — main training & evaluation script.
- `report.md` — technical documentation (Assignment 5).
- `requirements.txt` — Python dependencies.
- `README.md` — this file.

## How to Use

1. Create a Python virtual environment (recommended).
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the Kaggle CSV:
   `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

4. Save or rename it to:

   ```text
   network_data.csv
   ```

   and place it in the same folder as `train_ddos_cnn.py`.

5. Run:

   ```bash
   python train_ddos_cnn.py
   ```

The script will:

- Plot and save:
  - `feature_correlation_heatmap.png`
  - `confusion_matrix_heatmap.png`
- Generate example PNG images of BENIGN and DDoS flows in `flow_images/`.
- Train a CNN on 9x9 flow images.
- Evaluate on a test set and print metrics.
- Scan the entire dataset and:
  - Count how many flows are detected as DDoS.
  - Save all predictions with Flow IDs in `ddos_predictions.csv`.
- Save:
  - `ddos_cnn.pth` — trained model weights.
  - `scaler_stats.npz` — feature normalization statistics.
  - `metrics.txt` — summary of performance.
