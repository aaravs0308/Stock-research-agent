CREATE TABLE IF NOT EXISTS search_request (
    request_id   SERIAL PRIMARY KEY,
    ticker       VARCHAR(20) NOT NULL,
    requested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS stock_price_history (
    id               SERIAL PRIMARY KEY,
    request_id       INTEGER REFERENCES search_request(request_id),
    ticker           VARCHAR(20) NOT NULL,
    trade_date       DATE,
    current_price    NUMERIC(20,4),
    previous_close   NUMERIC(20,4),
    market_cap       BIGINT,
    week_52_high     NUMERIC(20,4),
    week_52_low      NUMERIC(20,4),
    price_change     NUMERIC(20,4),
    price_change_pct NUMERIC(12,4),
    fetched_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS financial_data (
    id               SERIAL PRIMARY KEY,
    request_id       INTEGER REFERENCES search_request(request_id),
    ticker           VARCHAR(20) NOT NULL,
    trade_date       DATE,
    pe_ratio         NUMERIC(20,4),
    eps              NUMERIC(20,4),
    revenue          BIGINT,
    profit_margin    NUMERIC(20,6),
    debt_to_equity   NUMERIC(20,4),
    return_on_equity NUMERIC(20,6),
    recorded_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
