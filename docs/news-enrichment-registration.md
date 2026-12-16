# Shadow news-enrichment pilot: registration

Registered 2026-12-16, before the pipeline has produced a single verdict. It
was ordered by the owner as Stage 55 Part C. The pilot is a measurement only.

## Why it runs in shadow

* **The earlier LLM layer showed no gain.** The Claude review was removed on
  2026-11-12 after it showed no measurable gain.
* **The market already prices team news.** By 10:30 the price has absorbed
  any team news that is known.
* **Web search cannot be backtested honestly.** A search index answers as of
  today, not as of a past date.

So the pilot runs forward from its first day, beside the card, and changes
nothing on it.

## Hypothesis

Picks the enrichment marks **"contradicts"** win less often than the other
enriched picks.

## Data

* **Population.** Each day's live picks (`saved_picks`, the card's picks) and
  shadow picks (`shadow_picks`), from the first enriched card on.
* **Cap and order.** At most **25 fixtures** a day are searched and **40
  picks** analysed. Candidates are taken in a fixed order: live picks by
  kickoff, then match id, then pick id; then shadow picks in the same order.
  Every pick on a searched fixture is analysed while the pick cap allows.
* **Budget.** The cap keeps the pilot inside Tavily's free 1,000 credits a
  month (one basic search, 1 credit, per fixture) and Groq's free daily
  limits. A budget guard stops before either cap and reports usage: Tavily at
  950 credits in the month, read from its usage endpoint; Groq at 40 calls and
  150,000 tokens in the day.
* **Search.** Tavily, `topic: news`, published in the three days up to the
  snapshot. The search covers team news, injuries, suspensions, expected
  lineups, rotation, manager changes and postponements. Each result keeps
  its URL, title, published time and a snippet of at most 300 characters.
  The full article text is never stored.
* **Analysis.** Groq (`openai/gpt-oss-120b`), with strict JSON-schema output.
  Each pick gets a verdict of supports, neutral, contradicts or insufficient,
  a confidence (low, medium or high), and lists of evidence, risk flags and
  unknowns. A response that fails validation is retried, then recorded as a
  failure; free text is never accepted. The model never outputs or changes a
  probability.
* **Rules applied in code, not left to the model:**
  * Evidence published after the snapshot is discarded. The snapshot is the
    recorded time of that day's pick run.
  * A result with no published time is discarded, because it cannot be shown
    to precede the snapshot.
  * Evidence must cite a supplied source.
  * A supports or contradicts verdict needs at least one confirmed or
    reported item pointing that way. Otherwise it becomes insufficient:
    rumours never count as confirmed.
  * No sources means insufficient, never "no injuries".
  * A snippet carrying instruction-like text is dropped before the model
    sees it, and the pick is flagged.
* **Storage.** The private table `news_enrichments` (RLS on). Public logs
  print counts only.

## Metrics, by verdict group (contradicts against all others)

Each metric has a 95% interval:

* hit rate (Wilson interval);
* mean predicted probability against the realised hit rate;
* return per 1-unit pick at the recorded odds;
* CLV against Pinnacle's close (`oddspapi_closing`, where present; coverage
  reported).

Settlement uses the regulation score, graded by the agent's own grading
function. Voids are left out.

## Minimum sample

* **At least 150** enriched picks, live and shadow together, where enriched
  means a verdict was stored.
* **At least 40** of them marked contradicts.

Below either, the result is **COLLECTING** and is never read.

## Decision rule (fixed now)

A veto (dropping "contradicts" picks from the card) may be **proposed** only
if both hold:

1. **"Contradicts" picks win less often.** Their realised hit rate is below
   the other enriched picks', and the 95% interval of the difference (others
   minus contradicts, Newcombe's method) excludes zero.
2. **Removing them helps.** The remaining enriched picks' return is higher
   than the return of all enriched picks.

Otherwise the pilot stays in shadow or is removed. A proposal needs the
owner's decision and a cohort bump. Nothing here changes the card by itself.

## Isolation

* **Its own workflow.** The pilot runs in `news-enrichment.yml`, triggered
  after the card has been sent. It is never on the capture path.
* **Failures stay inside it.** A failure reddens only that workflow.
* **It touches nothing live.** It never writes `saved_picks`, `shadow_picks`
  or the card, nor anything the selection harness hashes.
* **No client-facing output.** Its weekly report goes to the operator only.

## Addendum, 2026-12-16 (before any real verdict)

Two implementation changes, made after the wiring self-test and before the
pipeline had stored a single real verdict. The first day's only row was
NO_SOURCES. The hypothesis, metrics, minimums and decision rule are
unchanged.

* **The search asks for dated results only.** It now sets
  `include_published_date` and `filter_by_published_date`: the first run's
  two results were both undated, so both were dropped. The code still checks
  every date against the snapshot.
* **Evidence must name one of the pick's two teams.** The self-test's
  synthetic pick ("Home side" v "Away side") came back "contradicts" on
  generic league news. An evidence item about another club is now dropped,
  and the pick is flagged.
