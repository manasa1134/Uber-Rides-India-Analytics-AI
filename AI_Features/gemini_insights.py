
from pathlib import Path
import sys
import os
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent.parent
AI_DIR = Path(__file__).resolve().parent
OUT_DIR = AI_DIR / "outputs"

sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


def generate_gemini_insights():

    if not GEMINI_API_KEY or GEMINI_API_KEY == "PASTE_YOUR_NEW_API_KEY_HERE":
        print("Error: Please set GEMINI_API_KEY in your .env file or environment variables")
        return

    insights_file = OUT_DIR / "demand_business_insights.txt"
    output_file = OUT_DIR / "gemini_ai_insights.txt"

    if not insights_file.exists():
        print("Error: demand_business_insights.txt not found.")
        print("Run demand_forecasting.py and demand_insights.py first.")
        return

    business_data = insights_file.read_text(encoding="utf-8").strip()

    if not business_data:
        print("Error: Business insights file is empty.")
        return

    prompt = f"""
You are an experienced business data analyst.

Analyze the following Uber Rides India dataset insights.

Prepare a clear and accurate business analysis report using these sections:

1. Executive Summary
2. Key Findings
3. Business Reasons
4. Operational Recommendations
5. Data Limitations

REPORT WRITING RULES:

1. Use simple, professional English.
2. Write plain text only.
3. Do not use Markdown formatting.
4. Do not use #, **, *, backticks or Markdown bullet symbols.
5. Use numbered section headings.
6. Explain findings in short, clear paragraphs.
7. Display all currency values in Indian Rupees (₹).
8. Use only figures provided in the input data.
9. Never invent statistics, percentages or business facts.
10. Do not claim profitability because expense data is not provided.
11. Do not describe rides as ongoing, pending or unmatched unless the data explicitly supports it.
12. The ride status categories are Completed, Cancelled and No Driver Found.
13. Do not combine Cancelled and No Driver Found into one category.
14. If pickup_datetime is available, do not say timestamps are missing.
15. Do not claim that a business reason is proven when the dataset only suggests a possible explanation.
16. Give practical recommendations based on the actual findings.
17. Mention limitations only when they are genuinely supported by the available data.
18. Do not repeat the same finding in multiple sections.
19. Do not add a fake conclusion or unsupported future prediction.

IMPORTANT:
Check that the status figures and totals are consistent with the supplied data.
If any figures do not match, mention the inconsistency instead of correcting or guessing them.

BUSINESS DATA:

{business_data}
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt
        )

        report = response.text

        if not report or not report.strip():
            print("Error: Gemini returned an empty response.")
            return

        output_file.parent.mkdir(parents=True, exist_ok=True)

        output_file.write_text(
            report.strip(),
            encoding="utf-8"
        )

        print("Gemini AI insights generated successfully.")
        print("Output saved in:", output_file)

    except Exception as error:
        print("Gemini AI generation failed.")
        print("Error:", error)


if __name__ == "__main__":
    generate_gemini_insights()
