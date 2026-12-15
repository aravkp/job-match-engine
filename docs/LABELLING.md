# Labelling guide (for you, not for Claude Code)

This is the part of the project that no tool can do for you, and the part interviewers will ask about.

## Grades

Ask: **would this person, with this intent, be glad to see this posting in their top 10?**

| Grade | Meaning | Test |
|---|---|---|
| 3 | Ideal | Right role, right level, location works, most skills match. They would apply today |
| 2 | Good | One soft mismatch, such as a neighbouring role or 1 extra year of experience. Worth applying |
| 1 | Marginal | Same broad field, but a clear mismatch in level or focus. They would skim it and move on |
| 0 | Wrong | Wrong field, or they **cannot** take it: US-only, 5+ years required for a graduate, a location they excluded |

Tie-breakers:
- A hard blocker is always 0, however good the skills match is.
- Information the posting does not give is not a mismatch. Grade on what it says.
- Judge the job, not the company's fame.
- For typed searches with no profile, ignore seniority unless the query mentions it.

## Rules against bias

- Finish writing all queries before looking at any results.
- The labelling app must not show which system found a posting, its rank or its score.
- Read the **original posting text**. The app must not show extracted fields, because that would favour the systems that use them.
- Postings come in random order. Do not go back to make grades "consistent" after seeing a score table.

## Routine

1. Grade 30 pairs as practice. Note every hesitation, and turn repeated ones into a rule above. Discard the practice grades.
2. Work in sessions of 45 minutes or less. Finish a query in one session if you can.
3. After at least 10 days, regrade a random 10% blind. Report linear-weighted kappa. Aim for 0.6 or higher; below 0.5, tighten the rules and regrade before trusting any metric.
4. If a friend can grade 100 pairs, report agreement with them too. It is stronger evidence than agreeing with yourself.
