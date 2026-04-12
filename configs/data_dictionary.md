# Data dictionary — credit card customer behavior

Source file: `data/raw/Customer_Data.csv`  
Domain: **anonymized credit card accounts** (monthly-behavior style features). Not shopping-mall foot traffic.

| Column | Description |
|--------|-------------|
| `CUST_ID` | Anonymous customer identifier |
| `BALANCE` | Outstanding balance |
| `BALANCE_FREQUENCY` | How often balance is updated (0–1 scale) |
| `PURCHASES` | Total purchase amount (period) |
| `ONEOFF_PURCHASES` | One-off purchase amount |
| `INSTALLMENTS_PURCHASES` | Installment purchase amount |
| `CASH_ADVANCE` | Cash advance amount |
| `PURCHASES_FREQUENCY` | Purchase frequency (0–1) |
| `ONEOFF_PURCHASES_FREQUENCY` | One-off purchase frequency |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | Installment purchase frequency |
| `CASH_ADVANCE_FREQUENCY` | Cash advance frequency |
| `CASH_ADVANCE_TRX` | Count of cash advance transactions |
| `PURCHASES_TRX` | Count of purchase transactions |
| `CREDIT_LIMIT` | Credit limit |
| `PAYMENTS` | Total payment amount |
| `MINIMUM_PAYMENTS` | Minimum payment due (may be missing) |
| `PRC_FULL_PAYMENT` | Share of months with full payment (0–1) |
| `TENURE` | Months as customer |

**Note:** Features are used for unsupervised segmentation only. This repo does not imply causal impact of any intervention.
