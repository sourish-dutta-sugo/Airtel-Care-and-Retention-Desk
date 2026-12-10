-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi','Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT p.plan_id, COUNT(s.subscriber_id) AS subscribers,
       ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
       ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans p INNER JOIN subscribers s ON s.plan_id=p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) AS subscribers
FROM plans p LEFT JOIN subscribers s ON s.plan_id=p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents a LEFT JOIN tickets t ON t.agent_id=a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
SELECT
(SELECT COUNT(*) FROM (SELECT DISTINCT subscriber_id FROM tickets WHERE category='billing' UNION ALL SELECT DISTINCT subscriber_id FROM tickets WHERE category='router')) AS n_union_all,
(SELECT COUNT(*) FROM (SELECT DISTINCT subscriber_id FROM tickets WHERE category='billing' UNION SELECT DISTINCT subscriber_id FROM tickets WHERE category='router')) AS n_union,
(SELECT COUNT(*) FROM (SELECT DISTINCT subscriber_id FROM tickets WHERE category='billing' INTERSECT SELECT DISTINCT subscriber_id FROM tickets WHERE category='router')) AS n_intersect,
(SELECT COUNT(*) FROM (SELECT DISTINCT subscriber_id FROM tickets WHERE category='billing' EXCEPT SELECT DISTINCT subscriber_id FROM tickets WHERE category='router')) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing AS (
    SELECT subscriber_id, resolution_hours FROM tickets
    WHERE category='billing' AND resolution_hours IS NOT NULL
),
subscriber_billing AS (
    SELECT subscriber_id, COUNT(*) AS n_tickets, AVG(resolution_hours) AS avg_hours
    FROM closed_billing GROUP BY subscriber_id
)
SELECT b.subscriber_id, b.n_tickets, ROUND(b.avg_hours,1) AS avg_hours
FROM subscriber_billing b
WHERE b.avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing)
ORDER BY b.avg_hours DESC, b.subscriber_id
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       ROUND(city_avg_charges_inr,2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage AS (
    SELECT subscriber_id, month, data_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg
    FROM monthly_usage
)
SELECT subscriber_id,
       MAX(CASE WHEN month='2026-10' THEN data_gb END) AS usage_oct_gb,
       MAX(CASE WHEN month='2026-09' THEN data_gb END) AS usage_sep_gb,
       ROUND(100.0*(MAX(CASE WHEN month='2026-10' THEN data_gb END)
                    -MAX(CASE WHEN month='2026-09' THEN data_gb END))
             /NULLIF(MAX(CASE WHEN month='2026-09' THEN data_gb END),0),2) AS usage_change_pct,
       ROUND(MAX(CASE WHEN month='2026-10' THEN moving_avg END),2) AS usage_3m_avg_gb
FROM usage
GROUP BY subscriber_id
ORDER BY subscriber_id;

-- name: q09_features
WITH ticket_summary AS (
    SELECT subscriber_id, COUNT(*) AS tickets_90d, AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets GROUP BY subscriber_id
),
high AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets WHERE priority='High' GROUP BY subscriber_id
),
usage_oct AS (
    SELECT subscriber_id,
           MAX(CASE WHEN month='2026-10' THEN data_gb END) AS oct_gb,
           MAX(CASE WHEN month='2026-09' THEN data_gb END) AS sep_gb,
           ROUND(MAX(CASE WHEN month='2026-10' THEN moving_avg END),2) AS usage_3m_avg_gb
    FROM (
        SELECT subscriber_id, month, data_gb,
               AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                                  ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS moving_avg
        FROM monthly_usage
    ) usage
    GROUP BY subscriber_id
)
SELECT s.subscriber_id, p.line, s.contract, s.tenure_months, s.monthly_charges_inr,
       s.support_calls_30d, s.autopay, t.tickets_90d,
       ROUND(t.avg_resolution_hours,2) AS avg_resolution_hours,
       h.high_priority_tickets,
       ROUND(100.0*(u.oct_gb-u.sep_gb)/NULLIF(u.sep_gb,0),2) AS usage_change_pct,
       u.usage_3m_avg_gb, s.cancellation_reason, s.retention_offer_declined, s.churned
FROM subscribers s
INNER JOIN plans p ON p.plan_id=s.plan_id
INNER JOIN usage_oct u ON u.subscriber_id=s.subscriber_id
LEFT JOIN ticket_summary t ON t.subscriber_id=s.subscriber_id
LEFT JOIN high h ON h.subscriber_id=s.subscriber_id
ORDER BY s.subscriber_id;