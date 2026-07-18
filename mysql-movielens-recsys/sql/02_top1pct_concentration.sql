-- name: 長尾集中度:Top 1% 電影吃掉多少評分量
-- interpretation: Top 1%(591 部)就吃掉 47.63% 的評分量,近半互動集中在極頭部,是典型長尾分佈;對推薦系統的含義:只靠熱門片就能覆蓋近半流量,但冷門片(長尾另一端)的曝光與冷啟動需要專門處理。
-- PERCENT_RANK 而非 NTILE:同評分數的 ties 得到相同名次,結果可重現
WITH per_movie AS (
  SELECT movie_id, COUNT(*) AS cnt
  FROM ratings
  GROUP BY movie_id
),
ranked AS (
  SELECT cnt,
         PERCENT_RANK() OVER (ORDER BY cnt DESC) AS pr,
         SUM(cnt) OVER () AS total_cnt
  FROM per_movie
)
SELECT COUNT(*)                                  AS top1pct_movie_cnt,
       SUM(cnt)                                  AS top1pct_rating_cnt,
       MAX(total_cnt)                            AS total_rating_cnt,
       ROUND(100 * SUM(cnt) / MAX(total_cnt), 2) AS share_pct
FROM ranked
WHERE pr <= 0.01;
