
-- QUERY 1: Revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS subscriber_count
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- QUERY 2: Subscribers who never successfully recharged

SELECT
    s.subscriber_id,
    s.tenure_months,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.subscriber_id IS NULL
ORDER BY s.subscriber_id;


-- QUERY 3: Rank subscribers by spending within each city

WITH subscriber_spending AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_spending
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)

SELECT
    subscriber_id,
    city,
    total_spending,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_spending DESC
    ) AS rank_position,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_spending DESC
    ) AS dense_rank_position,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_spending DESC, subscriber_id
    ) AS row_number_position
FROM subscriber_spending
ORDER BY city, rank_position, subscriber_id;


-- QUERY 4: Running total for subscriber TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date, recharge_id;
