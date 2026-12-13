"""Every tunable number in one place, each with the reason it has that value."""

# ---------------------------------------------------------------- graph limits
# How many times the agent may pause to ask clarifying questions. After this
# many rounds it stops asking, makes an explicit assumption and logs it, so a
# vague answer like "idk, any" can never trap the run in a loop.
MAX_CLARIFY_ROUNDS = 2

# How many times the "too few postings" branch may broaden the search and fetch
# again. After that we analyse whatever we have and say so in the brief.
MAX_BROADEN_RETRIES = 2

# Upper bound on search_jobs tool calls the model may make in one fetch round.
# Each call can pull up to 4 pages x 50 results, so 6 calls is plenty and
# protects the Adzuna quota from a model that keeps calling the tool.
MAX_TOOL_CALLS_PER_ROUND = 6

# The "enough postings?" threshold. 30 is the same number we require for a
# High-confidence insight, so if we reach it the brief can be confident.
ENOUGH_POSTINGS = 30

# Hard cap on postings analysed (most recent first). Keeps LLM cost bounded.
MAX_POSTINGS_TO_ANALYSE = 600

# Above this many postings the analysis is split into batches that run in
# parallel through the Send API (the brief says: more than 200 -> batch).
ANALYSIS_BATCH_SIZE = 200

# Postings per LLM skill-extraction call. 25 snippets keeps the prompt small
# enough for a cheap model to answer reliably in one structured response.
SKILL_EXTRACT_CHUNK = 25

# ---------------------------------------------------------------- Adzuna
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE = 50        # API maximum
ADZUNA_MAX_PAGES_PER_CALL = 4       # 4 x 50 = 200 postings per tool call
ADZUNA_TIMEOUT_SECONDS = 15
ADZUNA_MAX_ATTEMPTS = 3             # 1 try + 2 retries on 429 / 5xx / timeout
ADZUNA_BACKOFF_SECONDS = 1.5        # 1.5s, 3s (doubles each retry)

# Countries Adzuna covers, with the currency its salaries are reported in.
COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR",
    "at": "EUR", "be": "EUR", "pl": "PLN", "sg": "SGD", "nz": "NZD",
    "za": "ZAR", "br": "BRL", "mx": "MXN", "ch": "CHF",
}

# ---------------------------------------------------------------- confidence
# Confidence of an insight depends on how many postings back it:
#   High   = 30+ postings  (a small change in the sample barely moves the number)
#   Medium = 10-29 postings (direction is reliable, exact value is not)
#   Low    = under 10        (anecdotal, shown only with a warning)
# Salary insights are additionally capped at Medium when the middle-50% range
# is very wide (see SALARY_WIDE_SPREAD), because then the "typical" pay is unclear.
HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10

# Need at least this many disclosed (non-predicted) salaries to publish a band.
# With fewer, a p25-p75 range is mostly noise, so we say "not enough data".
MIN_SALARIES_FOR_BAND = 5

# (p75 - p25) / median above this = pay is inconsistent across postings.
SALARY_WIDE_SPREAD = 0.8

# ---------------------------------------------------------------- salary sanity
# Annual salaries outside these bounds are treated as data errors and dropped
# before Tukey outlier removal. Values are in the local currency.
ANNUAL_SALARY_BOUNDS = {
    "INR": (60_000, 30_000_000),
    "USD": (12_000, 1_000_000),
    "GBP": (10_000, 600_000),
    "EUR": (10_000, 600_000),
}
DEFAULT_ANNUAL_SALARY_BOUNDS = (1_000, 50_000_000)

HOURS_PER_YEAR = 2080   # 40 h x 52 weeks
DAYS_PER_YEAR = 260     # 5 days x 52 weeks
MONTHS_PER_YEAR = 12

# ---------------------------------------------------------------- hiring outlook
# The outlook is a rule over signals computed in code. Each signal adds a point
# of "hiring pressure" (more competition for the same candidates):
#   +1 volume:       ENOUGH_POSTINGS * 3 or more relevant postings (many employers hiring)
#   +1 freshness:    at least 50% of postings are from the last 30 days (demand is current)
#   +1 competition:  OUTLOOK_MANY_EMPLOYERS or more distinct employers hiring
#   +1 pay pressure: pay spread above SALARY_WIDE_SPREAD (employers bidding very differently)
# 0-1 points -> Favourable, 2 -> Competitive, 3-4 -> Hard to fill.
# The LLM only writes the one-line reason from these signals; it never picks the label.
OUTLOOK_HIGH_VOLUME = ENOUGH_POSTINGS * 3
OUTLOOK_FRESH_SHARE = 0.5
OUTLOOK_MANY_EMPLOYERS = 25
