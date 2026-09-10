
## Model Selection Hierarchy

### **1. Statistical Model Quality (BIC)**
**Objective**: Select model that provides good likelihood fit while penalizing complexity
**Metric**: Bayesian Information Criterion (BIC)
**Selection**: Based on validation data only
**Result**: 2-state tied covariance model selected

**What BIC Optimizes**:
- Likelihood fit to data
- Penalizes model complexity
- Prefers parsimonious models
- Does NOT consider trading performance

### **2. Forecasting Evaluation (RMSE/NRMSE/MAPE)**
**Objective**: Evaluate prediction accuracy on held-out data
**Metrics**: RMSE, NRMSE, MAPE
**Evaluation**: On validation/test data
**Result**: 2-state model achieves RMSE 0.085712 (validation)

**What Forecasting Metrics Optimize**:
- Minimize prediction error
- Measure forecast accuracy
- Do NOT consider trading costs
- Do NOT consider regime timing/persistence

### **3. Economic Evaluation (Trading Performance)**
**Objective**: Evaluate profitability of trading strategy
**Metrics**: Total return, Sharpe ratio, maximum drawdown, win rate
**Evaluation**: On untouched test set with transaction costs
**Result**: Strategy underperforms buy-and-hold by 28-44 percentage points

**What Trading Metrics Optimize**:
- Risk-adjusted returns
- Account for transaction costs
- Consider regime timing and persistence
- Require economically useful signals

### **Key Insight**
**Best BIC model ≠ Best forecasting model ≠ Best trading model**

This is NOT a bug - it's a scientifically valid finding that demonstrates:
- Statistical model quality does not necessarily imply economic usefulness
- Good likelihood fit does not guarantee profitable trading signals
- Different objectives require different model selection criteria

### **Research Contribution**
This distinction is academically interesting because:
1. It shows the limitations of purely statistical model selection
2. It demonstrates the gap between prediction and decision-making
3. It highlights the importance of objective-specific evaluation
4. It provides motivation for multi-objective optimization approaches

### **Recommendation**
Do NOT change model selection to maximize trading profit. This would:
- Risk severe overfitting
- Compromise statistical validity
- Reduce generalizability
- Potentially introduce test-set leakage

Instead, explicitly document the hierarchy and show that different models may be optimal for different objectives. This is an honest and scientifically valuable finding.
