-- name: 評分分佈
-- interpretation: 峰值在 4.0(26.56%),整星評分(3.0+4.0+5.0 合計約 60.6%)遠多於半星——半星 2003 年才開放且使用者天然偏好整星;分佈整體偏高分側,低分(≤2.0)合計僅約 12.8%。
-- 全表聚合 + 視窗函數算占比;(movie_id, rating) covering index 免回表
SELECT rating,
       COUNT(*) AS cnt,
       ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM ratings
GROUP BY rating
ORDER BY rating;
