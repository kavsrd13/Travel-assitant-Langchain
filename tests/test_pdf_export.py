import unittest

from pdf_export import generate_pdf


class PdfExportTests(unittest.TestCase):
    def test_generate_pdf_produces_valid_pdf_bytes(self):
        responses = [
            ("FlightAgent", "### Flights\n| Airline | Price |\n|---|---|\n| Air India | ₹43,067 |\n- Nonstop outbound"),
            ("HotelAgent", "- **Kuta Central Park**: ₹1,475/night"),
            ("TravelSupervisor", "# Summary\nEstimated total: **₹56,214**"),
        ]
        pdf_bytes = generate_pdf(responses)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 1000)


if __name__ == "__main__":
    unittest.main()
