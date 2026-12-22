# Shipping an LLM feature: a working checklist

This note is about applied AI engineering: taking a model that is already available and turning it into a dependable product surface. The hard part is rarely the first demo. It is defining the job, containing failure modes, and proving that a change did not make things worse.

## 1. Write down the job before choosing a model

Describe the user, the trigger, the desired outcome, and what happens when the model is wrong. A feature brief should fit on one page. If the team cannot agree on a concrete example of a good output and a bad output, the prompt is not ready to be tuned.

Prefer the smallest capability that satisfies the job. Classification or extraction can often be checked exactly. Open-ended generation needs a different review process and usually a narrower scope.

## 2. Turn failure modes into checks

List the ways the feature can fail in business terms: missing a required fact, exposing forbidden text, returning invalid structure, being too verbose, or drifting from policy. Convert the ones that must never happen into deterministic checks first.

Some qualities need human or model review. Keep those judgements separate from hard gates so that subjective scores do not hide a broken requirement. A release can require both: zero tolerance for policy violations and an acceptable human quality rating.

## 3. Build a small golden set before tuning prompts

Start with real inputs from the workflow, including the boring majority cases and the awkward edge cases. Twenty thoughtful cases are more useful than two hundred synthetic variations of the same prompt. Version the set and give every case a stable identifier.

When a production failure is discovered, add it to the golden set. The suite should accumulate organizational memory rather than stay frozen at the demo stage.

## 4. Evaluate retrieval separately from generation

If the feature uses RAG, check whether the right evidence was retrieved before blaming the model. Measure retrieval on labelled questions and inspect the cited line ranges. A confident answer grounded in the wrong chunk is a retrieval failure; an unsupported answer despite the right chunk is a generation or prompting failure.

## 5. Gate releases on regressions

A new prompt, model snapshot, or retrieval setting is a product change. Run the same suite, compare the case pass rate with the previous baseline, and fail the pipeline when the drop exceeds the agreed tolerance. A single pass rate is a snapshot; a baseline comparison turns it into a regression signal.

Track latency and cost next to quality. A change that improves one benchmark point while doubling response time may still be the wrong trade-off for the user experience.
