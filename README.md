# Experimental Dataset Preparation

This package contains simulated device-resource inputs and the acquisition and partitioning program for MNIST and CIFAR-10. The public image archives are not bundled; download them with the provided script. The original manuscript's client partitions and hardware logs were not provided.

## Acquisition

```bash
python -m pip install -r requirements.txt
python prepare_data.py --root data
```

The program downloads the official train/test splits through torchvision and creates JSON files of training sample indices for 100 clients (Dirichlet concentration 0.5, seed 42). No test samples enter the training partitions. For offline use, transfer the downloaded `data` directory to the experiment machine. Use the identical root in the source project's `--data` option.

MNIST: 60,000 training and 10,000 testing grayscale images, 28x28, ten classes. CIFAR-10: 50,000 training and 10,000 testing RGB images, 32x32, ten classes. The loader maps image values to [0,1]. Official links and archive checksums are in sources.csv. Dataset attribution and terms remain those of the original providers.

## Included simulation inputs

- `simulation/device_profiles.csv`: 100 rows, with client ID, CPU GHz, RAM GB, disk GB, battery fraction and device speed coefficient. The values use a correlated multivariate normal distribution and the speed levels 0.1, 0.25 and 1.0.
- `simulation/resource_trace.npz`: two arrays of shape (5000,100), availability (float32, fraction of available resources) and stragglers (boolean, Bernoulli probability 0.05). Row index is zero-based scheduler iteration; column index is client ID.
- `simulation/trace_summary.json`: configuration and observed trace summary.

The simulation inputs use reconstruction defaults, not measurements from the manuscript. The source package regenerates the same values with the default configuration. Data partitions require the original dataset labels and are produced after successful download. This package does not include fabricated benchmark images, labels, experimental accuracy or timing logs.
