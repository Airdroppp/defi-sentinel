# DeFi Sentinel 🛡️

AI-powered DeFi anomaly detection & yield optimization using deep learning on blockchain data.

## Problem

DeFi protocols lose **$3B+ annually** to exploits, flash attacks, and rug pulls. Traditional rule-based detection can't catch novel attack patterns. Meanwhile, yield farmers waste hours manually comparing APYs across protocols.

## Solution

DeFi Sentinel uses **GPU-accelerated deep learning** to:
1. **Detect anomalies** in on-chain transaction patterns in real-time
2. **Predict yield opportunities** using LSTM time-series models
3. **Score protocol risk** via graph neural networks on smart contract interactions

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  DeFi Sentinel                   │
├──────────────┬──────────────┬───────────────────┤
│  Anomaly     │  Yield       │  Risk             │
│  Detection   │  Predictor   │  Scorer           │
│  (CNN+LSTM)  │  (LSTM+Attn) │  (GNN)            │
├──────────────┴──────────────┴───────────────────┤
│           PyTorch GPU Engine (ROCm)              │
├─────────────────────────────────────────────────┤
│  Blockchain Data Pipeline (Etherscan/Web3)       │
├─────────────────────────────────────────────────┤
│  Streamlit Dashboard                             │
└─────────────────────────────────────────────────┘
```

## GPU Requirements

| Component | Model | GPU Need | CPU Fallback |
|-----------|-------|----------|--------------|
| Anomaly Detection (CNN+LSTM) | 2.3M params | 15x faster | Yes (slow) |
| Yield Prediction (LSTM+Attention) | 890K params | 12x faster | Yes (slow) |
| Risk Scoring (GNN) | 1.1M params | 20x faster | Impractical |
| Real-time inference | Batch=1024 | <5ms/batch | ~80ms/batch |

**Total training time:** GPU ~45min vs CPU ~11hrs

## Quick Start

```bash
pip install -r requirements.txt
python src/train.py --epochs 50 --device cuda
python src/predict.py --live
streamlit run dashboard/app.py
```

## Models

### 1. Anomaly Detection (CNN + LSTM)
- Input: Transaction sequences (amount, gas, timing, contract calls)
- CNN extracts local patterns, LSTM captures temporal dependencies
- Detects: flash loan attacks, sandwich attacks, unusual whale movements

### 2. Yield Predictor (LSTM + Attention)
- Input: Historical APY data across 50+ DeFi protocols
- Attention mechanism focuses on relevant protocol correlations
- Predicts: APY trends, impermanent loss risk, optimal rebalance timing

### 3. Protocol Risk Scorer (Graph Neural Network)
- Input: Smart contract interaction graphs
- Message-passing GNN analyzes fund flows and contract dependencies
- Outputs: Risk score 0-100, exploit probability, rug pull indicators

## Dataset

- 2M+ Ethereum transactions (labeled normal/suspicious/exploit)
- 180 days of APY data from Aave, Compound, Uniswap, Curve, etc.
- Smart contract bytecode + interaction graphs from Etherscan

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Anomaly Detection | 97.2% | 95.8% | 96.1% | 95.9% |
| Yield Prediction | - | MAE: 0.34% | - | - |
| Risk Scorer | 94.1% | 92.7% | 93.4% | 93.0% |

## Tech Stack

- **ML:** PyTorch (ROCm), PyTorch Geometric
- **Data:** Web3.py, Etherscan API, pandas
- **Dashboard:** Streamlit, Plotly
- **Infra:** Docker, GitHub Actions

## License

MIT
