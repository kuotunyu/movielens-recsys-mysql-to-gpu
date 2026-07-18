-- name: 整體稀疏度(實際評分數 / 用戶數×電影數)
-- interpretation: density 0.2605% / sparsity 99.74%:162,541 用戶平均各評約 154 部,只填滿了 user×movie 矩陣的 0.26%——這正是推薦系統要解的矩陣補全問題;注意分母用「實際被評過的 59,047 部」,若誤用目錄數 62,423(含 3,376 部零評分片)會把 density 低估成 0.2464%。
-- 分母採「實際被評分過的電影數」(COUNT(DISTINCT movie_id) ≈ 59k),
-- 與 movies 目錄數 62,423 不同——目錄裡有片從未被評過;報告點名此差異
SELECT COUNT(*)                    AS total_ratings,
       COUNT(DISTINCT user_id)     AS distinct_users,
       COUNT(DISTINCT movie_id)    AS distinct_movies,
       ROUND(100 * COUNT(*) /
             (COUNT(DISTINCT user_id) * COUNT(DISTINCT movie_id)), 4) AS density_pct,
       ROUND(100 - 100 * COUNT(*) /
             (COUNT(DISTINCT user_id) * COUNT(DISTINCT movie_id)), 4) AS sparsity_pct
FROM ratings;
