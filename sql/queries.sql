-- SQL examples for churn predictions

-- 1. Top 100 high-risk customers
SELECT customerID AS customer_id,
       churn_probability,
       churn_flag
FROM predictions
ORDER BY churn_probability DESC
LIMIT 100;

-- 2. Revenue at risk for flagged churners
SELECT SUM(MonthlyCharges) AS revenue_at_risk
FROM predictions
WHERE churn_flag = 1;

-- 3. Churn probability segments
SELECT churn_flag,
       COUNT(*) AS customers,
       AVG(churn_probability) AS avg_probability
FROM predictions
GROUP BY churn_flag;
