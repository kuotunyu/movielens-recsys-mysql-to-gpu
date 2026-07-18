-- name: 最活躍前 20 用戶
-- interpretation: 第一名(user 72315)評了 32,202 部——超過被評電影總數的一半,且是第二名(9,178)的 3.5 倍,重度用戶極端集中;前 20 的平均分大多低於全域平均 3.53(偏嚴格),但也有全給 5.0(75309)與平均 1.12(57548)的極端評分行為,建模時值得當離群用戶處理。
-- 沿複合 PK (user_id, movie_id) 前綴順序聚合,免額外排序雜湊
SELECT user_id,
       COUNT(*)              AS rating_cnt,
       ROUND(AVG(rating), 2) AS avg_rating
FROM ratings
GROUP BY user_id
ORDER BY rating_cnt DESC
LIMIT 20;
