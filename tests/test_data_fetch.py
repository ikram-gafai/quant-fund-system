import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

import numpy as np

from src.scoring import data_fetch


class TestFetchPricePanelDecimalHandling(unittest.TestCase):
    """Regression test: psycopg2 returns Postgres NUMERIC columns as
    decimal.Decimal, not float. If fetch_price_panel doesn't cast those to
    float64 at the boundary, the resulting object-dtype 'price' column
    crashes downstream in zscore.py's pandas groupby std/mean with
    "unsupported operand type(s) for -: 'float' and 'decimal.Decimal'" —
    a real failure hit against live Supabase data, not caught by any
    existing test because every other test constructs its price panel
    directly with native floats, never through this fetch function."""

    def _conn_returning(self, rows):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = rows
        conn.cursor.return_value.__enter__.return_value = cursor
        return conn

    def test_close_and_adj_close_cast_to_float64_not_left_as_decimal(self):
        rows = [
            ("AAA", date(2026, 7, 10), Decimal("100.50"), Decimal("100.50")),
            ("AAA", date(2026, 7, 11), Decimal("101.25"), Decimal("101.25")),
        ]
        conn = self._conn_returning(rows)

        df = data_fetch.fetch_price_panel(conn, as_of=date(2026, 7, 13))

        self.assertEqual(df["close"].dtype, np.float64)
        self.assertEqual(df["adj_close"].dtype, np.float64)
        self.assertEqual(df["price"].dtype, np.float64)
        self.assertNotIsInstance(df["price"].iloc[0], Decimal)

    def test_price_prefers_adj_close_falls_back_to_close_with_decimal_input(self):
        rows = [
            ("AAA", date(2026, 7, 10), Decimal("100.00"), Decimal("105.00")),  # has adj_close
            ("AAA", date(2026, 7, 11), Decimal("102.00"), None),               # missing adj_close
        ]
        conn = self._conn_returning(rows)

        df = data_fetch.fetch_price_panel(conn, as_of=date(2026, 7, 13))

        self.assertAlmostEqual(df["price"].iloc[0], 105.00)  # adj_close preferred
        self.assertAlmostEqual(df["price"].iloc[1], 102.00)  # fell back to close

    def test_decimal_price_panel_survives_pandas_groupby_std(self):
        """The actual crash site: zscore.py's sector_zscore does a pandas
        groupby().std()/.mean() over raw factor values. This asserts that
        boundary doesn't blow up when the panel originated as Decimal."""
        rows = [(f"T{i}", date(2026, 7, 1), Decimal(f"{100 + i}.00"), Decimal(f"{100 + i}.00")) for i in range(5)]
        conn = self._conn_returning(rows)

        df = data_fetch.fetch_price_panel(conn, as_of=date(2026, 7, 13))

        import pandas as pd
        df["sector"] = "Tech"
        try:
            std = df.groupby("sector")["price"].transform(lambda g: (g - g.mean()) / g.std(ddof=1))
        except TypeError as exc:
            self.fail(f"Decimal leaked past fetch_price_panel and broke pandas std: {exc}")
        self.assertFalse(std.isna().all())


class TestFetchLatestFundamentals(unittest.TestCase):
    """As-of selection over the fundamentals table (DESIGN.md §8.2)."""

    Q3 = ("AAA", date(2024, 9, 30), date(2024, 11, 1), 0.10, None, None, None, None)
    FY = ("AAA", date(2024, 12, 31), date(2025, 2, 20), 0.20, None, None, None, None)

    def _latest(self, rows, as_of):
        """Stands in for Postgres: applies the query's own filed_date
        cutoff, and returns matches in no particular order."""
        conn = MagicMock()
        cursor = conn.cursor.return_value.__enter__.return_value
        cursor.fetchall.side_effect = lambda: [
            r for r in rows if r[2] <= cursor.execute.call_args.args[1][0]
        ]
        return data_fetch.fetch_latest_fundamentals(conn, as_of=as_of)

    def test_report_is_invisible_until_the_day_it_is_filed(self):
        rows = [self.Q3, self.FY]
        for as_of, expected_roe in [
            (date(2024, 12, 31), 0.10),  # period has ended, nothing filed yet
            (date(2025, 2, 19), 0.10),
            (date(2025, 2, 20), 0.20),
        ]:
            with self.subTest(as_of=as_of):
                self.assertEqual(self._latest(rows, as_of)["roe"].tolist(), [expected_roe])

    def test_no_row_before_the_first_filing(self):
        self.assertTrue(self._latest([self.Q3], date(2024, 10, 31)).empty)

    def test_newest_period_wins_when_one_filing_discloses_several(self):
        # A company's first XBRL 10-K carries prior years too, all sharing
        # one filed_date, so filed_date alone cannot pick the latest.
        same_day = date(2010, 2, 26)
        rows = [
            ("AAA", date(2009, 12, 31), same_day, 0.3, None, None, None, None),
            ("AAA", date(2007, 12, 31), same_day, 0.1, None, None, None, None),
            ("AAA", date(2008, 12, 31), same_day, 0.2, None, None, None, None),
        ]
        latest = self._latest(rows, date(2010, 3, 1))
        self.assertEqual(latest["report_date"].tolist(), [date(2009, 12, 31)])

    def test_late_filed_older_period_does_not_displace_a_newer_one(self):
        late_q3 = self.Q3[:2] + (date(2025, 3, 15),) + self.Q3[3:]
        latest = self._latest([self.FY, late_q3], date(2025, 4, 1))
        self.assertEqual(latest["report_date"].tolist(), [date(2024, 12, 31)])


if __name__ == "__main__":
    unittest.main()
