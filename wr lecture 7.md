# WR Lecture 7 — Web Crawling

**Course:** Information Web Retrieval and Analytics
**Lecturer:** DORN Dawin · **Date:** December 1, 2026
**Sources:** `Lecture 7 Web Crawling.pptx` + `crawling_deep_dive_khmer.html` (CS3245 deep dive, Khmer slides)

---

## 1. What is Web Crawling?

- Web crawling = the process of gathering pages from the web in order to **index** them and support a search engine.
- **Objective:** quickly and efficiently gather as many useful web pages as possible, together with the **link structure** that interconnects them.
- A crawler (also called **Spider** or **Robot**) starts from a set of URLs, fetches webpages, then discovers links inside those pages to find more pages.

```
Seed URLs → Crawler (Fetch + Parse) → New URLs (discovered links) ↺ back into the queue
```

> A crawler is **not** the whole search engine: it only *collects* pages. The **Indexer** organizes the data, and **Search/Retrieval** uses the index to answer queries.

### The three basic stages
1. **Discover** — find URLs via links
2. **Fetch** — download pages from the web server
3. **Organize** — check URL/content, then send to the indexer

---

## 2. Why is Crawling Hard?

| Challenge | Meaning |
|---|---|
| **Huge** | Billions of URLs must be managed |
| **Dynamic** | Pages are created, edited, or deleted constantly |
| **Distributed** | Pages live on many different servers and domains |
| **Connected** | Hyperlinks chain pages together endlessly |

Other concerns: **bandwidth**, **latency**, and **not overloading other people's web servers**.

---

## 3. Features a Crawler Must Provide

- **Robustness** — resilient to traps; not all traps are malicious, some are side effects of faulty website development.
- **Politeness** — web servers have implicit and explicit policies regulating the rate at which a crawler may visit; these must be respected.

## 4. Features a Crawler Should Provide

- **Distributed** — run across multiple machines.
- **Scalable** — scale up crawl rate by adding machines and bandwidth.
- **Performance & efficient use of resources** — processor, storage, network bandwidth.
- **Quality** — many pages are of poor utility; bias toward fetching "useful" pages first.
- **Freshness** — operate in continuous mode, re-fetch pages so the index holds fairly current copies.
- **Extensible** — modular architecture to cope with new data formats and fetch protocols.

---

## 5. Basic Operation of a Hypertext Crawler

1. Begin with a **seed set** of URLs.
2. Pick a URL from the seed set and **fetch** the page.
3. **Parse** the page to extract both text and links.
4. Feed the extracted **text** to a text indexer.
5. Add extracted **links** to the **URL frontier** — URLs whose pages have not yet been fetched.

### The 6-step flow (deep-dive version)

| Step | Action | Code sketch |
|---|---|---|
| 1 | Initialize — put seed URLs in queue | `Queue = [home.html]` |
| 2 | Take URL from queue | `current = Queue.pop()` |
| 3 | Fetch — send HTTP request, receive HTML | `html = fetch(current)` |
| 4 | Parse — extract links | `links = parse_links(html)` |
| 5 | Filter + Queue — new, unique, allowed URLs | `Queue.add(new_links)` |
| 6 | Send page to Indexer | `indexer.add(page)` |

---

## 6. Components of a Web Crawler Architecture

Large-scale crawling must be distributed across multiple machines to sustain download rates. Main components:

| Component | Role |
|---|---|
| **Domain name translation** | Resolve host name → IP address |
| **Robots exclusion protocol** | Check whether access to the page is permitted |
| **Download** | Fetch the page over HTTP |
| **Post-processing** | Store page, respect meta/rel directives |
| **Priority queue (URL Frontier)** | Hold URLs waiting to be crawled |

Supporting structures from the deep dive:

- **URL Frontier** — stores discovered-but-not-yet-crawled URLs.
- **Fetcher** — downloads the page from the web server.
- **Parser** — analyzes HTML and extracts links.
- **URL Seen** — checks whether a URL was seen before.
- **Content Seen** — checks whether content duplicates something already in the index.
- **URL Filter** — filters out URLs that should not be crawled.

```
URL Frontier → Fetcher → Parser → Indexer
URL Filter ↔ URL Seen ↔ Content Seen
```

### Worked example (university site)
`/home` contains links to `/admissions`, `/faculties`, `/research`; the parser extracts them, and after filtering + duplicate check they enter the URL Frontier. `/admissions` then reveals `/apply`, `/fees`, and so on.

---

## 7. Domain Name Translation

- Processing a URL begins by translating its host name into a 32-bit IP address.
- DNS speed is fine for most applications but **insufficient for a crawler** needing thousands of translations per second.
- Solution: maintain a **translation cache** mapping host names → IP addresses, expiring and refreshing stale entries.

## 8. Robots Exclusion Protocol (robots.txt)

- With the IP address available, the crawler must check that access is permitted by the website.
- Permission is determined by fetching `http://<host>/robots.txt` (e.g. `http://en.wikipedia.org/robots.txt`).
- The page is a series of comments and instructions, e.g.:

```
User-agent: ExampleBot
Disallow: /private/
Allow: /public/
```

- **Do:** fetch and **cache** each host's robots.txt so you don't request it too often.
- **Note:** robots.txt is *guidance for polite crawlers*, not a way to protect secret data.

## 9. Download

- The crawler accesses the site via **HTTP** and downloads the page.
- Page formats: **HTML, PDF, Images**.
- The crawler may need to resolve **redirects** (the real content lives elsewhere).
- **JavaScript-generated redirects cause the most trouble** — correctly finding the target may require executing the JavaScript.

## 10. Post Processing

- After download, the page is stored in an **archive** for indexing.
- **Old copies are retained**, letting the crawler estimate how often and in what way a page changes.
- If a download fails (site temporarily unavailable), older copies remain available for indexing.
- The crawler must respect conventions not to index a page or follow certain links:
  - `<meta name="robots" content="noindex">` — do not index this page.
  - `<a href="..." rel="nofollow">` — ignore this link.

## 11. Priority Queue (URL Frontier)

- URLs extracted during post-processing are inserted into a **priority queue**.
- Scale example: at ~64 bytes per URL, a queue for **8 billion pages** needs **half a terabyte** just to store URLs (before compression).
- Storage needs + millions of updates per second **limit how sophisticated** priority/management strategies can be.

---

## 12. Politeness (Deep Dive)

Two principles: **crawl only permitted pages** and **space out requests to the same website**.

```
❌ Bad                      ✅ Good
12:00:00 GET /page1         12:00:00 GET /page1
12:00:00 GET /page2         12:00:05 GET /page2
12:00:00 GET /page3         12:00:10 GET /page3
12:00:00 GET /page4         12:00:15 GET /page4
```

Real crawl delays depend on each host's policy and capacity.

## 13. Duplicate Detection

- **Duplicate URLs** — same address found again → `URL Seen` marks it and it isn't queued again.
- **Duplicate content** — different URLs, identical text → `Content Seen` compares using **document fingerprints / shingles**.
- Don't confuse them: URL dedup checks the *address*, content dedup checks the *content*.

## 14. URL Normalization & Freshness

- **Relative → Absolute:** resolve `../admissions` against base `https://university.test/dept/` → `https://university.test/admissions` *before* duplicate checking.
- **Freshness:** not all pages change at the same rate, so schedule crawls differently:
  - News site → crawl often
  - Static profile → crawl rarely

## 15. Scalability

- **Multiple crawl threads** — run downloads concurrently.
- **Distributed nodes** — many machines, URLs partitioned by host or another strategy.
- Goal: increase crawl capacity **while still respecting politeness** toward each host.

## 16. Spider Traps

- **Simple loop:** Page A → Page B → A. Without `URL Seen`, the crawler loops forever.
- **Dynamic calendar:** `/calendar?month=01` → `02` → `03` → … generates endless new pages.
- Traps can be intentional or accidental, and waste bandwidth and time.

---

## 17. Full Workflow

```
Seed URLs → URL Frontier → Politeness + Robots → Fetcher
HTML Page → Parser → Normalize URLs → URL Seen / Filter
New URLs → Frontier (loop)   |   Content Seen → Indexer
```

> **Core idea:** the crawler is a continuous loop — fetched pages yield new links, which create work for the next crawl.

---

## 18. Check Your Understanding

1. **Which component stores discovered but not-yet-crawled URLs?** → **URL Frontier**
2. **Difference between duplicate URL and duplicate content?** → Same *address* vs. same *content* (even with different URLs).
3. **Why must a crawler be polite?** → To crawl only permitted pages and space out requests so the host isn't overloaded.
4. **What problem do spider traps cause?** → Infinite loops / endless new pages, wasting resources.

---

## 19. Summary — 8 Points to Remember

1. **Seed URLs** — the crawler's starting points.
2. **Fetch + Parse** — download HTML and find links.
3. **URL Frontier** — manage URLs waiting to be crawled.
4. **Politeness** — respect websites and space out requests.
5. **Robots.txt** — follow each site's crawl rules.
6. **Deduplication** — check for duplicate URLs and content.
7. **Freshness** — crawl pages according to how often they change.
8. **Scale + Traps** — use threads/nodes and defend against spider traps.

**Crawling = Discover URLs → Fetch pages → Parse links → Filter and manage → Index → Repeat.**
