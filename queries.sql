-- Q1: Per subscriber recharge count, >3 times chesina vallu
SELECT subscriber_id, COUNT(*) AS recharge_count
FROM recharges
GROUP BY subscriber_id
HAVING COUNT(*) > 3;

-- Q2: Month-wise Success recharges only
SELECT strftime('%Y-%m', recharge_date) AS month,
       SUM(amount_inr) AS total_amount,
       COUNT(*) AS recharge_count
FROM recharges
WHERE status = 'success'
GROUP BY month
ORDER BY month;

-- Q3: First, Latest recharge + months between
SELECT subscriber_id,
       MIN(recharge_date) AS first_recharge,
       MAX(recharge_date) AS latest_recharge,
       CAST(julianday(MAX(recharge_date)) - julianday(MIN(recharge_date)) AS INTEGER) AS days_between
FROM recharges
GROUP BY subscriber_id;

-- Q4: Top 5 plans by recharges
SELECT s.plan_id, COUNT(r.recharge_id) AS recharge_count,
       SUM(r.amount_inr) AS total_amount,
       COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r
JOIN subscribers s ON r.subscriber_id = s.subscriber_id
GROUP BY s.plan_id
ORDER BY recharge_count DESC
LIMIT 5;