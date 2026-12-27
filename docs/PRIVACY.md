# Privacy and terms

Practical notes for a student project, not legal advice. Re-read the linked terms before launch.

## What the Gemini free tier requires

From the [Gemini API additional terms](https://ai.google.dev/terms) (version effective 23 March 2026):

| Term | What we do |
|---|---|
| Do not submit sensitive, confidential or personal information to unpaid services. Google may use the content, and human reviewers may read it | Resume text never goes to the LLM. Posting text has contact details removed first. Chat is redacted and the user is warned |
| Only paid services may be used in apps made available to users in the EEA, Switzerland or the UK | The agent is off by default. Opt-in includes "I am not in the EEA, Switzerland or the UK" |
| You must be 18 or older, and the app may not be aimed at, or likely to be accessed by, under-18s | 18+ confirmation at sign-up. Share it with university students, not schools |

Limits of this approach: self-declaration is weak, and preferences such as skills and city describe a person even without a name. Turning on billing for the key's project moves it to the paid data terms, which is the proper fix if the app grows beyond a small pilot. `GEMINI_TIER` controls this in code.

## What we store

| Data | Stored | Kept for |
|---|---|---|
| Account | Hash of a random key, consent version and time, 18+ flag | Until deletion, or 180 days without activity |
| Profile | Skills, years, seniority, locations, salary floor | Same |
| Resume text or file | **Never** | Memory only, during the request |
| Searches and feedback | Query, filters, result ids, actions | Same as account |
| Searches without an account | **Never** | Memory only, during the request |
| Chat | Redacted messages, preferences | Same, or cleared by the user |

Encrypted daily backups keep a copy for about 30 days and are then deleted automatically, so deleted data leaves the backups within that time. Backups are used only to recover from a failure. They are encrypted with a key that is not on the server. Restoring one brings back accounts deleted since it was taken, so prefer the newest backup (docs/RESTORE.md).

There is no email or name, so a lost key cannot be recovered. Say that on the sign-up page.

Searching and reading jobs need no account. Those requests are rate limited by a salted hash of the network address (IPv6 cut to its /64), held in memory only. The salt is random per process and never written down.

## Redaction

`privacy/redact.py` removes emails, phone numbers, web profile links, Aadhaar-like and PAN-like numbers. It runs on posting text at ingest and on chat before it is stored or sent. It is pattern-based and will miss things such as names; say so on the privacy page. Presidio is an option later, but its language model is heavy for a small host.

## India's DPDP rules

The rules were notified in November 2025 and phase in over 18 months, with the main duties reported to apply from mid-May 2027. Build for them now: plain notice, specific consent, easy withdrawal, erasure (`DELETE /v1/me`), export, and a breach note in the runbook.

## Fairness

- Never infer or use gender, caste, religion, age or photos. Do not guess age from a graduation year.
- Do not penalise career gaps.
- Show the reasons for each match and keep "not stated" jobs visible by default.
- State in the README that a 20-person student pilot is not a fairness evaluation.

## Text for the app

Sign-up:
> We store the skills and preferences you enter, your searches, and the jobs you save or dismiss, to rank jobs for you. We do not ask for your name or email. If you upload a resume, it is read on our server to pre-fill the form and is then discarded. You can export or delete everything at any time. You must be 18 or older.

Assistant opt-in (separate):
> The assistant uses Google's Gemini free tier. Google may use what you type to improve its products, and people may read it. Do not type your name, contact details or anything private. Confirm that you are not in the EEA, Switzerland or the UK.
