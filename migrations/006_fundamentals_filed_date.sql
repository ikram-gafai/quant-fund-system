-- Quant Fund System — repair fundamentals rows stored with the wrong filed_date
-- Until now sec_edgar_provider.py wrote filed_date = report_date, so every
-- as-of query (DESIGN.md §8.2) could see a quarter's numbers on the day the
-- quarter ended, weeks before they were filed. The provider now stores the
-- real SEC filing date; this clears the old rows and re-queues their tickers.
--
-- Deploy the provider fix FIRST: the old code would just write them again.
-- Run against Supabase Postgres AFTER 001-005. Idempotent: the fixed
-- provider only writes filed_date > report_date, so a re-run matches nothing.
--
-- Rows are deleted rather than left for the next upsert to overwrite, since
-- a period the provider now rejects would never be overwritten. Everything
-- deleted is re-derived from EDGAR (one call per ticker) by the next
-- fundamentals ingestion run; until then quality_z and value_z are NULL.
-- Inactive tickers aren't re-fetched unless they become active again.

WITH misdated AS (
    DELETE FROM fundamentals
    WHERE filed_date <= report_date
    RETURNING ticker
)
UPDATE ingestion_state
SET fetch_status = 'pending', retry_count = 0
WHERE data_type = 'fundamentals'
  AND ticker IN (SELECT ticker FROM misdated);

-- NOT done here, because it discards derived history: backfilled
-- factor_scores (and any model trained on them) were computed from the old
-- rows. backfill_factor_scores.py skips dates it already completed, so
-- rebuilding them after re-ingestion means clearing them first:
--
--   DELETE FROM factor_scores fs USING job_runs jr
--   WHERE jr.run_id = fs.run_id AND jr.triggered_by = 'backfill';
--
-- then backfill_factor_scores.py, then train_ml_ranking_model.py.
-- training_labels come from prices alone and are unaffected.
