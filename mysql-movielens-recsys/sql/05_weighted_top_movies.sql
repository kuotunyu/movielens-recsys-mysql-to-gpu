-- name: 加權後平均分最高的電影(IMDb WR 公式,m=1000)
-- interpretation: 榜首 Shawshank Redemption(WR 4.403,81,482 票)——高票數讓 WR 幾乎等於原始平均;榜單由 1990s 前後的公認經典主導,WR 公式(m=1000)成功把「少量高分的小眾片」壓出榜外:所有上榜片票數皆破萬,raw_avg 與 WR 差距隨票數增加而縮小。
-- WR = v/(v+m)*R + m/(v+m)*C;HAVING 最低票數門檻與 m 對齊(1000 票),
-- 避免小眾片以極少高分霸榜;C(全域平均)在 CTE 算一次
WITH global_avg AS (
  SELECT AVG(rating) AS c FROM ratings
),
per_movie AS (
  SELECT movie_id, COUNT(*) AS v, AVG(rating) AS r
  FROM ratings
  GROUP BY movie_id
  HAVING COUNT(*) >= 1000
)
SELECT m.title,
       m.`year`,
       p.v AS vote_cnt,
       ROUND(p.r, 3) AS raw_avg,
       ROUND(p.v / (p.v + 1000) * p.r + 1000 / (p.v + 1000) * g.c, 3) AS weighted_rating
FROM per_movie p
CROSS JOIN global_avg g
JOIN movies m ON m.movie_id = p.movie_id
ORDER BY weighted_rating DESC
LIMIT 20;
