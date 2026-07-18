# SQL_REPORT — ml-25m 六題探索

產生時間:2026-07-18 00:52:08 UTC;MySQL 8.4.10;資料庫 `movielens`

| 表 | 列數 |
|---|---:|
| ratings | 25,000,095 |
| movies | 62,423 |
| tags | 1,093,360 |
| links | 62,423 |
| movie_genres | 107,245 |

## 01. 評分分佈

執行時間:**2.78 s**;結果 10 列

```sql
-- name: 評分分佈
-- interpretation: 峰值在 4.0(26.56%),整星評分(3.0+4.0+5.0 合計約 60.6%)遠多於半星——半星 2003 年才開放且使用者天然偏好整星;分佈整體偏高分側,低分(≤2.0)合計僅約 12.8%。
-- 全表聚合 + 視窗函數算占比;(movie_id, rating) covering index 免回表
SELECT rating,
       COUNT(*) AS cnt,
       ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM ratings
GROUP BY rating
ORDER BY rating;
```

| rating | cnt | pct |
|---|---|---|
| 0.5 | 393068 | 1.57 |
| 1.0 | 776815 | 3.11 |
| 1.5 | 399490 | 1.60 |
| 2.0 | 1640868 | 6.56 |
| 2.5 | 1262797 | 5.05 |
| 3.0 | 4896928 | 19.59 |
| 3.5 | 3177318 | 12.71 |
| 4.0 | 6639798 | 26.56 |
| 4.5 | 2200539 | 8.80 |
| 5.0 | 3612474 | 14.45 |

> 解讀:峰值在 4.0(26.56%),整星評分(3.0+4.0+5.0 合計約 60.6%)遠多於半星——半星 2003 年才開放且使用者天然偏好整星;分佈整體偏高分側,低分(≤2.0)合計僅約 12.8%。

## 02. 長尾集中度:Top 1% 電影吃掉多少評分量

執行時間:**1.25 s**;結果 1 列

```sql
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
```

| top1pct_movie_cnt | top1pct_rating_cnt | total_rating_cnt | share_pct |
|---|---|---|---|
| 591 | 11907821 | 25000095 | 47.63 |

> 解讀:Top 1%(591 部)就吃掉 47.63% 的評分量,近半互動集中在極頭部,是典型長尾分佈;對推薦系統的含義:只靠熱門片就能覆蓋近半流量,但冷門片(長尾另一端)的曝光與冷啟動需要專門處理。

## 03. 各年代×類型聲量趨勢(每年代前 5 類型)

執行時間:**74.25 s**;結果 67 列

```sql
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
```

| decade | genre | rating_cnt |
|---|---|---|
| 1870 | Documentary | 18 |
| 1880 | Documentary | 62 |
| 1890 | Documentary | 380 |
| 1890 | Fantasy | 134 |
| 1890 | Comedy | 107 |
| 1890 | Horror | 71 |
| 1890 | Drama | 27 |
| 1900 | Fantasy | 981 |
| 1900 | Sci-Fi | 777 |
| 1900 | Adventure | 756 |
| 1900 | Action | 754 |
| 1900 | Comedy | 281 |
| 1910 | Drama | 1522 |
| 1910 | Comedy | 1303 |
| 1910 | War | 500 |
| 1910 | Romance | 309 |
| 1910 | Adventure | 239 |
| 1920 | Drama | 17590 |
| 1920 | Comedy | 13027 |
| 1920 | Romance | 7047 |
| 1920 | Horror | 6973 |
| 1920 | Sci-Fi | 6520 |
| 1930 | Drama | 96016 |
| 1930 | Romance | 62403 |
| 1930 | Musical | 59222 |
| 1930 | Comedy | 52941 |
| 1930 | Fantasy | 52289 |
| 1940 | Drama | 186369 |
| 1940 | Romance | 94117 |
| 1940 | Mystery | 70805 |
| 1940 | Children | 63648 |
| 1940 | Film-Noir | 59115 |
| 1950 | Drama | 261707 |
| 1950 | Romance | 143011 |
| 1950 | Thriller | 106571 |
| 1950 | Comedy | 103401 |
| 1950 | Adventure | 97874 |
| 1960 | Drama | 363646 |
| 1960 | Comedy | 192176 |
| 1960 | Adventure | 185066 |
| 1960 | Action | 161485 |
| 1960 | Romance | 128522 |
| 1970 | Drama | 567920 |
| 1970 | Comedy | 376765 |
| 1970 | Action | 273244 |
| 1970 | Sci-Fi | 268918 |
| 1970 | Crime | 264581 |
| 1980 | Comedy | 1324014 |
| 1980 | Drama | 1088665 |
| 1980 | Action | 1081898 |

(僅顯示前 50 列,共 67 列)

> 解讀:聲量由「出品年代 × 評分者世代」共同驅動:1990s 出品的電影聲量最大(MovieLens 用戶主力世代的成長期),Drama/Comedy 幾乎每個年代都霸榜,Action/Sci-Fi 自 1970s–1980s 起竄升;1920 以前樣本極少(該年代甚至湊不滿 5 個類型)。

## 04. 最活躍前 20 用戶

執行時間:**2.19 s**;結果 20 列

```sql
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
```

| user_id | rating_cnt | avg_rating |
|---|---|---|
| 72315 | 32202 | 3.08 |
| 80974 | 9178 | 3.28 |
| 137293 | 8913 | 3.18 |
| 33844 | 7919 | 2.58 |
| 20055 | 7488 | 3.21 |
| 109731 | 6647 | 2.82 |
| 92046 | 6564 | 3.48 |
| 49403 | 6553 | 1.52 |
| 30879 | 5693 | 2.88 |
| 115102 | 5649 | 2.46 |
| 110971 | 5633 | 3.75 |
| 75309 | 5525 | 5.00 |
| 78849 | 5276 | 2.96 |
| 61010 | 5244 | 3.02 |
| 29803 | 5219 | 2.47 |
| 122011 | 5160 | 2.41 |
| 57548 | 5066 | 1.12 |
| 93855 | 5045 | 2.50 |
| 103611 | 4861 | 3.23 |
| 34987 | 4831 | 3.04 |

> 解讀:第一名(user 72315)評了 32,202 部——超過被評電影總數的一半,且是第二名(9,178)的 3.5 倍,重度用戶極端集中;前 20 的平均分大多低於全域平均 3.53(偏嚴格),但也有全給 5.0(75309)與平均 1.12(57548)的極端評分行為,建模時值得當離群用戶處理。

## 05. 加權後平均分最高的電影(IMDb WR 公式,m=1000)

執行時間:**3.65 s**;結果 20 列

```sql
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
```

| title | year | vote_cnt | raw_avg | weighted_rating |
|---|---|---|---|---|
| Shawshank Redemption, The (1994) | 1994 | 81482 | 4.414 | 4.403 |
| Godfather, The (1972) | 1972 | 52498 | 4.324 | 4.310 |
| Usual Suspects, The (1995) | 1995 | 55366 | 4.284 | 4.271 |
| Godfather: Part II, The (1974) | 1974 | 34188 | 4.262 | 4.241 |
| Schindler's List (1993) | 1993 | 60411 | 4.248 | 4.236 |
| Fight Club (1999) | 1999 | 58773 | 4.228 | 4.217 |
| Seven Samurai (Shichinin no samurai) (1954) | 1954 | 13367 | 4.255 | 4.205 |
| Rear Window (1954) | 1954 | 20162 | 4.238 | 4.205 |
| 12 Angry Men (1957) | 1957 | 16569 | 4.243 | 4.203 |
| One Flew Over the Cuckoo's Nest (1975) | 1975 | 36058 | 4.219 | 4.200 |
| Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1964) | 1964 | 26714 | 4.216 | 4.191 |
| Spirited Away (Sen to Chihiro no kamikakushi) (2001) | 2001 | 22719 | 4.212 | 4.184 |
| Casablanca (1942) | 1942 | 26890 | 4.207 | 4.182 |
| Pulp Fiction (1994) | 1994 | 79672 | 4.189 | 4.181 |
| Goodfellas (1990) | 1990 | 32663 | 4.181 | 4.161 |
| North by Northwest (1959) | 1959 | 16850 | 4.197 | 4.159 |
| Dark Knight, The (2008) | 2008 | 41519 | 4.167 | 4.152 |
| City of God (Cidade de Deus) (2002) | 2002 | 19894 | 4.182 | 4.151 |
| Matrix, The (1999) | 1999 | 72674 | 4.154 | 4.146 |
| Silence of the Lambs, The (1991) | 1991 | 74127 | 4.151 | 4.143 |

> 解讀:榜首 Shawshank Redemption(WR 4.403,81,482 票)——高票數讓 WR 幾乎等於原始平均;榜單由 1990s 前後的公認經典主導,WR 公式(m=1000)成功把「少量高分的小眾片」壓出榜外:所有上榜片票數皆破萬,raw_avg 與 WR 差距隨票數增加而縮小。

## 06. 整體稀疏度(實際評分數 / 用戶數×電影數)

執行時間:**26.97 s**;結果 1 列

```sql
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
```

| total_ratings | distinct_users | distinct_movies | density_pct | sparsity_pct |
|---|---|---|---|---|
| 25000095 | 162541 | 59047 | 0.2605 | 99.7395 |

> 解讀:density 0.2605% / sparsity 99.74%:162,541 用戶平均各評約 154 部,只填滿了 user×movie 矩陣的 0.26%——這正是推薦系統要解的矩陣補全問題;注意分母用「實際被評過的 59,047 部」,若誤用目錄數 62,423(含 3,376 部零評分片)會把 density 低估成 0.2464%。

## 附錄:Sanity Check 對照表

(預期值為 ml-25m 公開常識的近似值,僅做方向驗證;實際值全部來自本次執行)

| 項目 | 預期(近似) | 實際 | 判定 |
|---|---|---|---|
| 01 分佈峰值 | 4.0(約 26–27%) | 4.0(26.56%) | ✅ |
| 02 Top 1% 集中度 | 約五成上下(±10%) | 47.63%(Top 1% = 591 部) | ✅ |
| 04 第一名用戶評分數 | 數萬級 | 32,202 | ✅ |
| 05 加權分冠軍 | Shawshank Redemption (1994),WR≈4.4 | Shawshank Redemption, The (1994)(WR=4.403) | ✅ |
| 06 density | ≈0.26%(分母=實際被評電影數) | 0.2605% | ✅ |
