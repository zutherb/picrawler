import unittest

from services.agent.numwords import math_digits, to_digits


class NumwordsTest(unittest.TestCase):

    def test_german_hundreds_with_ein(self):
        """'einhundertvierundvierzig' came out as 444, 'einhundert vierundvierzig' as 44."""
        self.assertEqual(to_digits("wie viel ist einhundertvierundvierzig durch zwölf", "de"),
                         "wie viel ist 144 durch 12")
        self.assertEqual(to_digits("wie viel ist einhundert vierundvierzig durch zwölf", "de"),
                         "wie viel ist 144 durch 12")
        self.assertEqual(to_digits("hundertvierundvierzig plus eintausend", "de"), "144 plus 1000")
        self.assertEqual(to_digits("einhundert minus eins", "de"), "100 minus 1")

    def test_known_forms_unchanged(self):
        self.assertEqual(to_digits("drei hundertacht mal zwei", "de"), "308 mal 2")
        self.assertEqual(to_digits("zweiundvierzig durch sieben", "de"), "42 durch 7")
        self.assertEqual(math_digits("welcher tag ist heute", "de"), "welcher tag ist heute")


if __name__ == "__main__":
    unittest.main()
