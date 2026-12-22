# Production readiness checklist for AI applications

This checklist is for teams moving an LLM-powered feature from a prototype to a dependable service. It is written for application engineers who integrate models rather than train them.

## Observe the full request path

Record structured events for retrieval, prompt assembly, model call, post-processing, and final response. Capture latency per stage and a correlation identifier that follows the request. Do not log raw secrets or unnecessary personal data; redact sensitive fields before they reach telemetry.

## Make cost and latency visible

Track token usage, estimated cost, time to first token when streaming, and total latency by feature and model version. Set budgets before launch. Averages hide the slow tail, so alert on high percentiles for both latency and cost per request.

## Design for graceful degradation

Decide what the user sees when a model provider times out, rate limits the request, or returns malformed structure. Safe options include a retry with backoff, a deterministic fallback path, or a clear message that the assistant is temporarily unavailable. Never silently return an unchecked partial result as if it were complete.

## Keep a rollback path

Version prompts, retrieval indexes, model identifiers, and evaluation datasets. A release should be reproducible from those pinned inputs. If quality or latency regresses, roll back the smallest component responsible rather than redeploying the whole stack blindly.

## Review permissions and data flow

List every external service that receives user data and the retention settings that apply. Keep credentials in a managed secret store, not in prompts, repository files, or client-side code. Apply least privilege to tool-using agents and log each tool invocation with enough context for audit.

## Test with failures in the loop

Simulate timeouts, invalid JSON, empty retrieval results, and upstream errors before launch. Verify that retries do not duplicate side effects. The best AI feature still fails like a normal distributed system sometimes, and it should fail predictably.
