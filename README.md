# FedMed: Cross-Silo Federated Learning for Brain Tumor Segmentation

Privacy-preserving 3D U-Net training across 3 simulated hospitals using Flower, gRPC + TLS, TenSEAL (CKKS) and differential privacy, with a React dashboard.

## Mid-Project Audit

| Check | Result |
|---|---|
| Centralized baseline (15 epochs, 60 cases) | best mean Dice 0.3291 |
| Federated FedAvg (15 rounds, 3 hospitals, TLS) | best mean Dice 0.2366 (72% of baseline) |
| Transport security | gRPC + TLS; plain client rejected (`UNAVAILABLE`) |
| Node resilience | crashed hospital: 2 results, 1 failure; training continued |
| Data exposure | payload audit: only weight arrays sent, no image-shaped tensors |

Setup: CPU-only, 64^3 patches, small 3D U-Net (8-128 channels), 60 MSD Task01 cases
split 20/20/20 across hospitals, shared 12-case validation set. Absolute Dice is low
because of the reduced scale; the federated-vs-centralized comparison is the point.

## Architecture

![Architecture](docs/architecture.png)


Roadmap: Week 3 adds TenSEAL homomorphic encryption and live WebSocket metrics. Week 4 adds differential privacy.

## Homomorphic Encryption Results (Week 3)

| Check | Result |
|---|---|
| Scheme | CKKS (TenSEAL), poly degree 8192, 4096 values per ciphertext |
| Server key | public context only; `Server holds secret key: False` |
| Aggregation | server adds ciphertexts without decrypting (295 per hospital per round) |
| Accuracy | rounds 1-5: encrypted Dice tracks plain (0.1501 vs 0.1498 at round 5) |
| Upload cost | 98.6 MB vs 4.8 MB plaintext per hospital per round (about 20x) |
| Memory | server was killed at round 6 on a 15 GB laptop; comparison covers 5 rounds |

**Caveats**
- All hospitals share one secret key. A leaked hospital copy breaks confidentiality; real deployments need threshold or multi-party key schemes.
- The round-1 starting model is a plaintext random initialisation with no patient data.
- Evaluation runs at the hospitals (they decrypt), not on the server.
- Encrypted and plain runs differ in random seeds, so small Dice gaps are noise.

## Differential Privacy (Week 4)

Each hospital clips its update to L2 norm 1.0 and adds Gaussian noise (std = noise x clip) before sending.
5 rounds, 30 cases, fixed seed, one run per setting.

| Noise | Final mean Dice | Approx. epsilon per round | After 5 rounds |
|---|---|---|---|
| 0.0 | 0.0798 | no noise | - |
| 0.005 | 0.0771 | 969.0 | 4844.8 |
| 0.02 | 0.0762 | 242.2 | 1211.2 |
| 0.05 | 0.0550 | 96.9 | 484.5 |
| 0.2 | 0.0505 | 24.2 | 121.1 |
| 1.0 | 0.0527 | 4.8 | 24.2 |
| 4.0 | 0.0234 | 1.2 | 6.1 |

**Caveats**
- Epsilon uses the classic Gaussian bound with simple composition and delta = 1e-5. It is a loose upper bound, and the classic bound is only valid for epsilon per round of 1 or less.
- One run per setting on a barely trained model, so small Dice gaps are within run-to-run noise.
- Clipping alone costs accuracy: updates have norm about 4.4 and are clipped to 1.0.
- Encryption and DP were evaluated separately, not combined.

Accuracy holds up to noise 0.02, drops at 0.05, and stalls at noise 4.0, where epsilon is about 1.2 per round. Strong privacy was not affordable at this scale.

## How to run

```bash
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data outputs && python -m src.data.download
python -m src.train_baseline --epochs 15            # centralized baseline
bash gen_certs.sh && bash run_fed.sh 15 60 1 --tls  # federated over TLS
python -m src.privacy.gen_he_keys && bash run_fed_he.sh 5 60 1 --tls  # encrypted
bash run_dp.sh 5 30 1.0 0.05                        # differential privacy
python -m src.make_masks                            # tumor mask images
python -m uvicorn src.api:app --port 8000           # live metrics API
cd ../frontend && npm install && npm run dev        # dashboard
```

## Limitations (read before citing any number)
- Small scale: CPU only, 64^3 patches, 60 cases, small 3D U-Net. Dice is far below published BraTS results.
- Federated reached about 72% of the centralized baseline Dice.
- Encryption: one shared key, plaintext random initial model, only 5 rounds compared (server ran out of memory at round 6).
- Differential privacy: epsilon is a loose simple-composition bound; accuracy fell at noise 0.05 and learning stalled at noise 4.0. Strong privacy was not affordable at this scale. Encryption and DP were not combined.
- Mask images come from the centralized baseline, not the federated model.



**Live results demo:** https://fedmed.streamlit.app

## Project Structure

```
fedmed/
├── README.md
├── .gitignore
├── docs/
│   ├── architecture.png          # architecture diagram
│   └── make_diagram.py           # script that draws it
│
├── backend/                      # PyTorch, Flower, TenSEAL, FastAPI
│   ├── requirements.txt
│   ├── gen_certs.sh              # makes TLS certificates (kept out of git)
│   ├── run_fed.sh                # federated run: server + 3 hospitals
│   ├── run_fed_he.sh             # encrypted federated run
│   ├── run_dp.sh                 # differential privacy run
│   ├── demo.sh                   # replays all proofs in about 5 minutes
│   ├── src/
│   │   ├── api.py                # FastAPI WebSocket live metrics
│   │   ├── train_baseline.py     # centralized 3D U-Net baseline
│   │   ├── plot_baseline.py      # baseline curves
│   │   ├── audit_table.py        # baseline vs federated table
│   │   ├── compare_he.py         # encrypted vs plain comparison
│   │   ├── plot_dp.py            # DP trade-off chart
│   │   ├── make_masks.py         # tumor mask images
│   │   ├── data/
│   │   │   ├── download.py       # downloads MSD Task01_BrainTumour
│   │   │   ├── verify.py         # shapes and sample slice
│   │   │   └── transforms.py     # preprocessing, WT/TC/ET labels
│   │   ├── models/
│   │   │   └── unet.py           # MONAI 3D U-Net
│   │   ├── federated/
│   │   │   ├── partition.py      # splits cases across 3 hospitals
│   │   │   ├── client.py         # hospital node (TLS, DP, crash test)
│   │   │   ├── server.py         # FedAvg server + evaluation
│   │   │   ├── client_he.py      # hospital node with CKKS encryption
│   │   │   ├── server_he.py      # server adds ciphertexts only
│   │   │   └── audit_payload.py  # proves no images are sent
│   │   └── privacy/
│   │       ├── he_demo.py        # CKKS encrypted-average demo
│   │       ├── gen_he_keys.py    # makes public and secret contexts
│   │       ├── accountant.py     # approximate epsilon
│   │       └── readme_table.py   # builds the DP results table
│   ├── results/                  # metrics JSON, charts, mask images
│   ├── data/                     # dataset (not in git)
│   ├── outputs/                  # model checkpoints (not in git)
│   ├── certs/                    # TLS and HE keys (not in git)
│   └── logs/                     # run logs (not in git)
│
├── frontend/                     # React + Recharts dashboard
│   ├── package.json
│   ├── index.html
│   ├── public/                   # result JSON, charts, mask images
│   └── src/
│       ├── main.jsx
│       └── App.jsx               # charts, live WebSocket, masks
│
└── streamlit_app/                # online results viewer
    ├── app.py
    ├── requirements.txt          # light: streamlit, pandas
    └── data/                     # saved results only
```

| Folder | Purpose |
|---|---|
| `backend/` | Training, federation, encryption, privacy, live API |
| `frontend/` | Local dashboard with live charts |
| `streamlit_app/` | Deployed results viewer (no training, no patient data) |
| `docs/` | Diagrams |

Folders marked "not in git" are listed in `.gitignore` so that data, keys and models are never published.
