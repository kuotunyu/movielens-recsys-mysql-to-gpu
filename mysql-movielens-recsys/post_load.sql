-- post_load.sql — 全部 CSV 載入完成後執行一次(由 scripts/load_full.py 逐段執行並計時)

-- 0) 加速 sorted index build(8.0.27+ session 變數;8 執行緒 + 512MB DDL buffer)
SET SESSION innodb_ddl_threads = 8;
SET SESSION innodb_parallel_read_threads = 8;
SET SESSION innodb_ddl_buffer_size = 536870912;

-- 1) ratings 二級索引:載入後建立(sorted index build,一次排序完成,
--    避免載入期間 25M 次隨機插入的頁分裂與隨機 I/O)
--    (movie_id, rating) 是 covering index:JOIN movie_id + per-movie COUNT/AVG(rating) 免回表
ALTER TABLE ratings
  ADD INDEX idx_movie_rating (movie_id, rating),
  ALGORITHM=INPLACE, LOCK=NONE;

-- 2) 填充 movie_genres:JSON_TABLE 拆 pipe 字串
--    (19 種官方 genre 全為 ASCII、不含雙引號,CONCAT 構造 JSON 陣列安全)
INSERT INTO movie_genres (movie_id, genre)
SELECT m.movie_id, jt.genre
FROM movies m
JOIN JSON_TABLE(
       CONCAT('["', REPLACE(m.genres, '|', '","'), '"]'),
       '$[*]' COLUMNS (genre VARCHAR(32) PATH '$')
     ) AS jt
WHERE m.genres <> '(no genres listed)';

-- 3) 更新統計資訊,讓 optimizer 拿到新鮮的 cardinality
ANALYZE TABLE ratings, movies, tags, links, movie_genres;
