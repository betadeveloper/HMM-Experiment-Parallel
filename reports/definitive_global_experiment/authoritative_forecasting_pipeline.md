
## Authoritative Forecasting Evaluation Pipeline

### **1. Dataset**
- Assets: BTC-USD, ETH-USD, LTC-USD (global joint model)
- Period: 2019-01-21 to 2026-01-01
- Observations: 2,546 per asset
- Split: 60% train (1,527), 20% validation (509), 20% test (510)

### **2. Target Variable**
- Primary: Log return (r_t = ln(P_t / P_{t-1}))
- Features: log_return, range_pct, vol_change, rolling_vol
- Standardization: Features standardized using training data only
- Trading returns: Unscaled log returns used for backtest

### **3. Model**
- Type: Gaussian HMM
- Selected: 2-state tied covariance (BIC: -50149.75)
- Selection criterion: Validation BIC (minimum)
- State labels: Frozen from training data (based on conditional returns)

### **4. Forecast Formula**
- Method: One-step-ahead forecast using state conditional means
- Formula: r̂_{t+1} = μ_{s_t}
  where s_t is predicted state at time t
  and μ_{s_t} is conditional mean return for state s_t
- Horizon: 1 day ahead (t → t+1)
- Information set: O_{1:t} (observations up to time t)

### **5. Evaluation Metrics**
- RMSE: sqrt(mean((r_true - r_pred)^2))
- NRMSE: RMSE / std(r_true)
- MAPE: NOT USED (inappropriate for log returns near zero)
- Directional hit ratio: sign(r_true) == sign(r_pred)
- DM test: vs random-walk benchmark (r̂_{t+1} = r_t)

### **6. Key Clarifications**
- DO NOT use MAPE for log-return targets
- DO NOT claim 50% is random benchmark for win rate
- DO define DM test benchmark explicitly
- DO clarify state labeling (bull/bear based on training)
- DO report exact test dates and observation counts
