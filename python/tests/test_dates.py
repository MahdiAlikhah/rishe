import unittest

from rishe import JalaliDate, parse_date


class DateTest(unittest.TestCase):
    def test_parse_and_format(self):
        date = parse_date("۱۲ مرداد ۱۴۰۲")
        self.assertIsNotNone(date)
        assert date is not None
        self.assertEqual((date.year, date.month, date.day), (1402, 5, 12))
        self.assertEqual(date.iso, "2023-08-03")
        self.assertEqual(date.to_gregorian(), (2023, 8, 3))
        self.assertEqual(date.format_persian(), "۱۲ مرداد ۱۴۰۲")
        self.assertEqual(date.format_numeric(), "۱۴۰۲/۰۵/۱۲")
        self.assertEqual(repr(date), "JalaliDate(1402, 5, 12)")
        self.assertIsNone(parse_date("not a date"))

    def test_from_gregorian_and_validation(self):
        date = JalaliDate.from_gregorian(2023, 8, 3)
        self.assertIsNotNone(date)
        assert date is not None
        self.assertEqual((date.year, date.month, date.day), (1402, 5, 12))
        with self.assertRaises(ValueError):
            JalaliDate(1402, 12, 30)

    def test_from_gregorian_refuses_days_before_the_window(self):
        self.assertIsNone(JalaliDate.from_gregorian(560, 1, 1))
        self.assertIsNone(JalaliDate.from_gregorian(560, 3, 19))
        date = JalaliDate.from_gregorian(560, 3, 20)
        self.assertIsNotNone(date)
        assert date is not None
        self.assertEqual((date.year, date.month, date.day), (-61, 1, 1))
        self.assertEqual(date.to_gregorian(), (560, 3, 20))


if __name__ == "__main__":
    unittest.main()
