-- Quant Fund System — re-fetch fundamentals stored with the wrong filed_date
-- Until now sec_edgar_provider.py wrote filed_date = report_date, so every
-- as-of query (DESIGN.md §8.2) could see a quarter's numbers on the day the
-- quarter ended, weeks before they were filed. The provider now stores the
-- real SEC filing date, but rows already stored stay wrong until their
-- ticker is fetched again, which could take up to
-- FUNDAMENTALS_STALENESS_DAYS (80). This re-queues them all now.
--
-- Deploy the provider fix FIRST: the old code would store the same dates
-- again. Run against Supabase Postgres AFTER 001-005. Idempotent: once a
-- ticker is re-fetched it no longer matches.
--
-- Deletes nothing. The next ingestion run overwrites each row in place, so
-- the scheduled scoring job never finds the table empty in between.

UPDATE ingestion_state
SET fetch_status = 'pending', retry_count = 0
WHERE data_type = 'fundamentals'
  AND ticker IN (SELECT ticker FROM fundamentals WHERE filed_date <= report_date);

-- AFTER that ingestion run, by hand:
--
-- 1. See what it could not correct: inactive tickers, tickers without a
--    CIK, failed fetches, and any period the provider no longer returns.
--
--      SELECT ticker, count(*) FROM fundamentals
--      WHERE filed_date <= report_date GROUP BY ticker;
--
--    Retry or investigate those, then remove what is left, because every
--    one of these rows is still visible before it was filed:
--
--      DELETE FROM fundamentals WHERE filed_date <= report_date;
--
-- 2. Rebuild what was computed from the old rows. Backfilled factor_scores
--    are the ones affected, and backfill_factor_scores.py skips dates it
--    has already completed, so they have to be cleared first (do the same
--    for any manual run made with a past --score-date):
--
--      DELETE FROM factor_scores fs USING job_runs jr
--      WHERE jr.run_id = fs.run_id AND jr.triggered_by = 'backfill';
--
--    then backfill_factor_scores.py, then train_ml_ranking_model.py.
--    training_labels come from prices alone and are unaffected.
