-- schema.sql — MovieLens ml-25m(MySQL 8.4, Docker)
-- 原則:ratings/tags 採「先載後建」(load-first-index-later),本檔不含任何二級索引;
--       二級索引與 movie_genres 的填充都在 post_load.sql。
-- 為什麼先載後建:先載入後建索引,可讓 InnoDB 對已存在的 2,500 萬列做一次排序後
-- 順序建構 B-tree(sorted index build),避免邊載入邊對二級索引做 2,500 萬次隨機插入
-- 造成的頁分裂與隨機 I/O。

CREATE TABLE IF NOT EXISTS movies (
  movie_id INT UNSIGNED      NOT NULL COMMENT 'ml-25m movieId,最大 ~209171,INT UNSIGNED 足夠',
  title    VARCHAR(255)      NOT NULL COMMENT '保留 CSV 原始完整字串(含年份括號),不破壞原始資料',
  year     SMALLINT UNSIGNED NULL     COMMENT '由 title 尾端 " (YYYY)" 以 Python 前處理解析;解析不到為 NULL',
  genres   VARCHAR(255)      NOT NULL COMMENT '原始 pipe 分隔字串(含 "(no genres listed)");正規化版在 movie_genres',
  PRIMARY KEY (movie_id)
  -- 不對 year 建索引:62k 列全掃描 <10ms,分析成本在 25M 列的 ratings 那側
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='movies.csv,62,423 列';

CREATE TABLE IF NOT EXISTS ratings (
  user_id  INT UNSIGNED NOT NULL COMMENT '最大 162,541,INT UNSIGNED 足夠',
  movie_id INT UNSIGNED NOT NULL,
  rating   DECIMAL(2,1) NOT NULL COMMENT '0.5–5.0 步進 0.5;DECIMAL 保可讀與精確聚合,較 TINYINT 半星編碼僅多 ~25MB',
  rated_at DATETIME     NOT NULL COMMENT 'UTC;由 epoch 秒 FROM_UNIXTIME 轉入(載入 session 固定 time_zone=+00:00);不用 TIMESTAMP 以避開 2038 與時區換算',
  PRIMARY KEY (user_id, movie_id)
  -- 複合 PK:ratings.csv 依 (userId, movieId) 排序 → clustered index 近乎循序寫入,無頁分裂;
  -- 每人每片至多一筆評分,天然唯一;免 8 bytes 代理鍵。
  -- 二級索引 (movie_id, rating) 延後到 post_load.sql(先載後建,理由見檔頭)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='ratings.csv,25,000,095 列';

CREATE TABLE IF NOT EXISTS tags (
  tag_id    INT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '代理鍵:(user,movie,tag) 官方不保證唯一(可重貼),且 ai_ci 大小寫不敏感會撞鍵',
  user_id   INT UNSIGNED NOT NULL,
  movie_id  INT UNSIGNED NOT NULL,
  tag       VARCHAR(500) NULL     COMMENT '自由文字(unicode/逗號/引號);空字串以 NULLIF 轉 NULL;VARCHAR 而非 TEXT 保行內儲存與未來可索引',
  tagged_at DATETIME     NOT NULL COMMENT '同 ratings.rated_at,UTC',
  PRIMARY KEY (tag_id)
  -- 本階段六題查詢皆不用 tags,不建二級索引;未來需要再加 (movie_id) / (tag(64))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='tags.csv,~1,093,360 列';

CREATE TABLE IF NOT EXISTS links (
  movie_id INT UNSIGNED NOT NULL,
  imdb_id  VARCHAR(10)  NOT NULL COMMENT '保留零填補原始字串(如 0114709):識別碼非數字,直接可組 tt-URL;IMDb 已出現 8 碼故不用 CHAR(7)',
  tmdb_id  INT UNSIGNED NULL     COMMENT 'CSV 有空值 → NULL(載入時 SET tmdb_id=NULLIF(@tmdb,""));tmdb id 純數字無零填補語意',
  PRIMARY KEY (movie_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='links.csv,62,423 列';

CREATE TABLE IF NOT EXISTS movie_genres (
  movie_id INT UNSIGNED NOT NULL,
  genre    VARCHAR(32)  NOT NULL COMMENT '單一類型(最長 Film-Noir/Documentary 級);"(no genres listed)" 不進本表',
  PRIMARY KEY (movie_id, genre)
  -- 主要存取路徑是以 movie_id JOIN 後 GROUP BY genre,(genre) 單獨索引本階段不需要
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='genres pipe 拆解後的正規化表,由 post_load.sql 一次填充,供重複查詢與未來特徵工程';
