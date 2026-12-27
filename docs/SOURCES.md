# Job sources

Checked 15 December 2026. Tags: **[docs]** read in the provider's own documentation, **[3rd]** third-party write-up, **[?]** not verified. Re-check before launch and record the date here.

## Start with these three

All are public, need no key and return full descriptions. Together with HN they cover clean and messy data.

### Greenhouse
`GET https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true` · [docs](https://docs.greenhouse.io/job-board.html)
- No auth, no pagination. "Requests may be rate limited", with no figure given. **[docs]**
- `content` is HTML stored as entities: unescape, then strip tags. **[docs]** Some boards are reported to be escaped twice. **[3rd]**
- The list response documents `id, title, updated_at, location, absolute_url, content, departments, offices, metadata`. **[docs]**
- `first_published` and pay ranges are documented only for single-job requests. **[docs]** If they are missing from the list, store `posted_at = NULL` and use `first_seen_at`. Do not make one extra request per job, and do not treat `updated_at` as the posting date.

### Ashby
`GET https://api.ashbyhq.com/posting-api/job-board/{name}?includeCompensation=true` · [docs](https://developers.ashbyhq.com/docs/public-job-posting-api)
- No auth, one response. Large boards can be over 10 MB, so set a generous timeout. **[3rd]**
- **Skip `isListed: false`**: those are meant to be reachable by direct link only. **[docs]**
- `isRemote` is true for hybrid jobs as well. Use `workplaceType` (`OnSite`, `Remote`, `Hybrid`). **[docs]**
- No `id` field is documented. Use it if present, else the last path segment of `jobUrl`. **[docs]**
- Pay is in `compensation.compensationTiers[].components[]`; keep `compensationType == "Salary"`. Location is in `address.postalAddress` and `secondaryLocations`. **[docs]**

### Lever
`GET https://api.lever.co/v0/postings/{site}?mode=json` (EU: `api.eu.lever.co`) · [docs](https://github.com/lever/postings-api/blob/master/README.md)
- No auth for reads. `skip` and `limit` for paging. Only application POSTs have a stated rate limit. Published postings are described as public. **[docs]**
- The text is split over `description`, `lists[]` and `additional`. Join all three or requirements will be missing. **[docs]**
- `workplaceType`, `categories.allLocations`, `country` and an optional `salaryRange` are available. **[docs]** `createdAt` is not in the documentation, so treat it as optional.

### Then: Hacker News "Who is hiring"
Find the monthly thread through `https://hn.algolia.com/api/v1/search_by_date?tags=story,author_whoishiring`, then its top-level comments. The Algolia API allows 10,000 requests an hour per IP. **[3rd]**
- Use only top-level comments. One comment can hold several roles; in v1 treat it as one posting with a role list.
- Comments often include a person's email. Redact it, do not store the commenter's username, and link back to the comment.

## Added 24 December 2026

Approved by the author on that date. Each was read in the provider's own pages and tried with one small request.

### SmartRecruiters
`GET https://api.smartrecruiters.com/v1/companies/{company}/postings` · [docs](https://developers.smartrecruiters.com/docs/posting-api)
- Works without a key (tried). The list has `releasedDate` but no description, so each posting needs one more request.
- To keep that small: set `country` on the board, ask only for postings inside the age limit (`releasedAfter`), at most 400 per company.
- `remote` and `hybrid` are false by default, so false does not mean on-site. An unknown company returns an empty list, not a 404.
- The pages we read state no rate limit and no terms for third parties.

### Recruitee
`GET https://{company}.recruitee.com/api/offers/` · [docs](https://docs.recruitee.com/reference/offers)
- No key. One response with full text and `published_at`. No rate limit or third-party terms stated. **[docs]**

### Jobicy
`GET https://jobicy.com/api/jobs?geo=apac&count=100` · [docs](https://jobicy.com/jobs-rss-feed) · [terms, 4.7](https://jobicy.com/terms)
- No key. Full text, last 7 days only, remote jobs. Storing, processing and display in own products are allowed. **[docs]**
- **Required:** credit Jobicy, and point every link, Apply included, at the Jobicy page. **[docs]**
- We use `geo=apac`, which also returns "Anywhere" jobs. Most of the full feed is US-only.

## Getting board tokens

Take them from career pages of companies you would apply to; the token is the last part of the address. Build the list by hand and check it with `jobmatch boards check`. Do not enumerate tokens automatically. Mark companies that hire in India; without them, results will be mostly US jobs.

## Rules for every source

- One fetch per board per day, 1 s between requests to the same host, honest User-Agent with a contact link.
- Show the source and link to the original posting. Applications always happen on the employer's site.
- Do not republish the corpus. Posting text stays out of the public repo.
- Remove a company at once if asked. The contact is the project repository, given in the README and in the User-Agent; the site itself has no contact line (DECISIONS #67).
- None of the three ATS docs we read state terms for aggregators. Silence is not permission, so keep use small and polite.

## Considered, not used now

| Source | Reason |
|---|---|
| Himalayas | Allows display and storage, but `pubDate` is the last update, so a posting's age is unknown. **[docs]** |
| Remotive | Requires attribution and a link, forbids sign-up walls, data delayed by 24 h. Workable later. **[3rd]** |
| RemoteOK | Requires a followed link and a mention. Only about 100 recent jobs. **[3rd]** |
| Arbeitnow | Mostly Germany. **[3rd]** |
| Adzuna | Returns snippets, not full text, and needs a commercial licence to show listings behind a login. **[docs]** |
| Workable, Personio, Teamtailor | Public endpoints are reported. Good candidates for a fifth adapter. **[?]** |

**Do not use:** LinkedIn, Indeed, Naukri, or Kaggle datasets scraped from them.
