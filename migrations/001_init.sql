CREATE TABLE IF NOT EXISTS prompt_template (
  name        VARCHAR(128) NOT NULL,
  version     INT          NOT NULL,
  content     MEDIUMTEXT   NOT NULL,
  created_at  DATETIME(3)  NOT NULL,
  PRIMARY KEY (name, version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS run (
  run_id            VARCHAR(64)  NOT NULL,
  trace_id          VARCHAR(64)  NOT NULL,
  agent             VARCHAR(128) NOT NULL,
  status            VARCHAR(16)  NOT NULL,
  output            MEDIUMTEXT   NULL,
  error_code        VARCHAR(64)  NULL,
  error_message     TEXT         NULL,
  template_name     VARCHAR(128) NULL,
  template_version  INT          NULL,
  created_at        DATETIME(3)  NOT NULL,
  finished_at       DATETIME(3)  NULL,
  PRIMARY KEY (run_id),
  UNIQUE KEY uk_run_trace (trace_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

CREATE TABLE IF NOT EXISTS trace (
  trace_id       VARCHAR(64)    NOT NULL,
  run_id         VARCHAR(64)    NOT NULL,
  agent          VARCHAR(128)   NOT NULL,
  model          VARCHAR(128)   NOT NULL,
  fallback_used  TINYINT(1)     NOT NULL,
  attempts       INT            NOT NULL,
  rounds         INT            NOT NULL,
  input_tokens   INT            NOT NULL,
  output_tokens  INT            NOT NULL,
  cost_usd       DECIMAL(12, 6) NOT NULL,
  latency_ms     INT            NOT NULL,
  status         VARCHAR(16)    NOT NULL,
  created_at     DATETIME(3)    NOT NULL,
  PRIMARY KEY (trace_id),
  KEY idx_trace_run (run_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
