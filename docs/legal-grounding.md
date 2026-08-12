# Legal grounding

Only retrieved official-source text is legal evidence. Each parent/child carries document, version, article and subsection metadata. The verifier rejects answers with neither validated source markers nor article numbers present in retrieved metadata. User-facing answers contain no citations by default; structured `sources` can be enabled for audit clients with `RETURN_SOURCE_REFERENCES=true`. Golden cases are human-reviewable in `evals/golden_cases.yaml`; model outputs are never legal authority.
