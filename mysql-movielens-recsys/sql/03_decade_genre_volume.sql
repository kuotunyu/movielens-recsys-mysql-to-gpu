-- name: 各年代×類型聲量趨勢(每年代前 5 類型)
-- interpretation: 聲量由「出品年代 × 評分者世代」共同驅動:1990s 出品的電影聲量最大(MovieLens 用戶主力世代的成長期),Drama/Comedy 幾乎每個年代都霸榜,Action/Sci-Fi 自 1970s–1980s 起竄升;1920 以前樣本極少(該年代甚至湊不滿 5 個類型)。
-- 一筆評分計入該片的每個 genre(聲量本意,會多次計入);year 為 NULL 的片排除
WITH decade_genre AS (
  SELECT (m.`year` DIV 10) * 10 AS decade,
         g.genre,
         COUNT(*) AS rating_cnt
  FROM ratings r
  JOIN movies m       ON m.movie_id = r.movie_id AND m.`year` IS NOT NULL
  JOIN movie_genres g ON g.movie_id = r.movie_id
  GROUP BY decade, g.genre
)
SELECT decade, genre, rating_cnt
FROM (
  SELECT dg.*,
         ROW_NUMBER() OVER (PARTITION BY decade ORDER BY rating_cnt DESC) AS rn
  FROM decade_genre dg
) x
WHERE rn <= 5
ORDER BY decade, rn;
