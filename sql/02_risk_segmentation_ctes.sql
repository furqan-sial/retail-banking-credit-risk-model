import sqlite3
import pandas as pd

df_raw = pd.read_csv("loans_raw.csv")

conn = sqlite3.connect(":memory:")
df_raw.to_sql("loans_raw", conn, index=False, if_exists="replace")

sql_query = """
WITH deduped AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY applicant_id
            ORDER BY loan_amount DESC
        ) AS rn
    FROM loans_raw
    WHERE applicant_id IS NOT NULL
),
cleaned_base AS (
    SELECT
        applicant_id,
        loan_amount,
        -- Cap extreme income outliers above $350k and impute missing with median-style fallback
        COALESCE(
            CASE WHEN annual_income > 350000 THEN 350000.0 ELSE annual_income END,
            60000.0
        ) AS clean_annual_income,
        COALESCE(monthly_debt, 0.0) AS clean_monthly_debt,
        COALESCE(NULLIF(credit_limit, 0), 1000.0) AS clean_credit_limit,
        COALESCE(credit_balance, 0.0) AS clean_credit_balance,
        COALESCE(avg_monthly_deposits, 0.0) AS clean_avg_monthly_deposits,
        COALESCE(months_on_file, 12.0) AS clean_months_on_file,
        COALESCE(delinquencies_12m, 0.0) AS clean_delinquencies_12m,
        loan_term_months,
        COALESCE(employment_type, 'Unknown') AS employment_type,
        CAST(default_flag AS INTEGER) AS default_flag
    FROM deduped
    WHERE rn = 1
),
ratios AS (
    SELECT
        *,
        ROUND((clean_monthly_debt * 12.0) / NULLIF(clean_annual_income, 0), 4) AS dti_ratio,
        ROUND(
            MIN(clean_credit_balance / NULLIF(clean_credit_limit, 0), 1.5),
            4
        ) AS credit_utilization,
        ROUND(
            clean_avg_monthly_deposits / NULLIF(loan_amount / NULLIF(loan_term_months, 0), 0),
            4
        ) AS deposit_to_est_pmt_ratio
    FROM cleaned_base
),
segmented AS (
    SELECT
        *,
        CASE
            WHEN clean_delinquencies_12m >= 2 OR dti_ratio > 0.50 OR credit_utilization > 0.85 THEN 'Subprime'
            WHEN clean_delinquencies_12m = 1 OR dti_ratio > 0.35 OR credit_utilization > 0.60 THEN 'High Risk'
            WHEN dti_ratio > 0.22 OR credit_utilization > 0.35 OR clean_months_on_file < 24 THEN 'Near-Prime'
            ELSE 'Prime'
        END AS risk_tier
    FROM ratios
)
SELECT
    risk_tier,
    COUNT(*) AS applicants,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(AVG(dti_ratio), 3) AS avg_dti,
    ROUND(AVG(credit_utilization), 3) AS avg_util,
    ROUND(AVG(clean_delinquencies_12m), 2) AS avg_delinq_12m,
    SUM(default_flag) AS defaults,
    ROUND(AVG(default_flag) * 100.0, 2) AS default_rate_pct
FROM segmented
GROUP BY risk_tier
ORDER BY default_rate_pct DESC;
"""

tier_summary = pd.read_sql_query(sql_query, conn)
print(tier_summary.to_string(index=False))
conn.close()