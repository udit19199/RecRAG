Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=0c912dece82a91fa ===
Gold sentences and facts:
Sentence 0: Because Flexport makes money by charging fees for the transportation of goods, the company's business was getting hammered.
  Fact 0.0: Flexport makes money by charging fees for the transportation of goods.
  Fact 0.1: Flexport's business was getting hammered.
Sentence 1: Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.
  Fact 1.0: Petersen has spent the past month cutting costs.
  Fact 1.1: Petersen has laid off about 20% of Flexport's workers.
  Fact 1.2: Petersen's layoffs were about 600 people.
Sentence 2: Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board, calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
  Fact 2.0: There was turmoil at Flexport.
  Fact 2.1: Dave Clark is a former Amazon executive.
  Fact 2.2: Dave Clark was ousted as CEO of Flexport just a year into the job.
  Fact 2.3: Dave Clark fired back at Flexport's founder and board.
  Fact 2.4: Dave Clark called recent reporting on Flexport 'deeply concerning'.
  Fact 2.5: Dave Clark made the comments on Monday in a lengthy post on the social media site X.
  Fact 2.6: Dave Clark's post followed a CNBC report.
  Fact 2.7: The CNBC report provided new information about Dave Clark's last days at Flexport.
  Fact 2.8: Flexport is a freight forwarding and customs brokerage startup.
  Fact 2.9: Flexport is valued at $8 billion.

Retrieved items:
<item 1>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
This comes after its first round of layoffs, which eliminated 150 roles about a year ago.

Shopify

Announced May 4 that it is laying off 20% of its workforce, impacting more than 2,000 people. It’s also selling its logistics business to Flexport for roughly
13% in stock.

Bishop Fox

Announced May 3 that it laid off around 50 employees — or 13% of its workforce — on May 2.

Neato Robotics

Announced May 1 that Vorwerk-owned Neato Robotics is shutting down, with nearly 100 employees impacted by the move.

April 2023

Clubhouse

Announced April 27 that it has laid off more than 50% of staff. A spokesperson for Clubhouse declined to comment on the number of people impacted by today’s
workforce reduction or the number of employees who remain at the company. Last October, Davison told TechCrunch that Clubhouse had close to 100 employees.
</item 1>

<item 2>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
After all, that would require Gogoro to set up a swapping network in those regions. But if so, it would signal a new revenue stream for the company, which has
been struggling to reach profitability amid softening demand and large investments into international expansion.

— Rebecca Bellan

Deal of the week

Well this is a fun one.

Flexport is in talks to acquire the technology of Convoy, the once buzzy digital freight startup that abruptly shuttered after failing to find a buyer. This
possible deal, which was reported by WSJ, didn’t have any other details, but it still made me raise an eyebrow.

Lest you forget, Flexport founder Ryan Petersen just took back the CEO title after his hand-picked successor was pushed out. Petersen’s big message has been
getting the company’s financial house back in order and has criticized former CEO Dave Clark of overspending, specifically around hiring and expanding too
quickly.
</item 2>

<item 3>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
A GitHub spokesperson told TechCrunch that the layoff is part of the streamlining effort the firm had disclosed in February to cut roughly 10% of its workforce
by end of Q1 2023.

Disney

On March 27 in an internal memo to employees, Disney revealed there will be three rounds of layoffs, the first beginning this week. The job cuts will impact
approximately 7,000 employees, which was announced in February.

Salesforce

On March 24, Bloomberg reported that more layoffs could be on the way at Salesforce, quoting chief operating officer Brian Millham, who indicated that the
company could be adding to the ongoing job cutting at the CRM leader and in tech in general. If the layoffs happen, it would come on top of the 10% cut in
January.

Accenture

Announced March 23 that it plans to cut 19,000 jobs, or 2.5% of its workforce.

Indeed

Announced March 22 that it will lay off 2,200 employees, or 15% of its staff.
</item 3>

<item 4>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Consensus EPS Estimates: $-2.53

Consensus Revenue Estimates: $18.37B

Earnings Insight: Boeing has beaten EPS expectations just once in the past 8 quarters and revenue just twice in that span.

Also reporting: International Business Machines (IBM), QuantumScape Corporation (QS), ServiceNow (NOW), General Dynamics (GD), Automatic Data Processing (ADP),
Baker Hughes Company (BKR), KLA Corporation (KLAC) and more.

Thursday, October 26

Amazon (AMZN)

Ecommerce and cloud giant Amazon (AMZN) is due to release its Q3 earnings on Thursday after the market closes. The quarter will focus on Amazon's cost-cutting
initiatives, supply chain management, and AI product deployment as potential positive factors for attracting investment in equities amidst current market
environments.

Wall Street analysts have a consensus Strong Buy rating, but Seeking Alpha Quant Ratings assesses the company as a Hold. On a YTD basis, Amazon shares have
expanded by almost 50% in value.
</item 4>

<item 5>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Shares of the now-Virginia-based industrial and defense giant have dropped over 7% over the past 6 months, attracting a cautious view of Hold from Seeking
Alpha's Quant Rating system, pointing to valuation concerns. Meanwhile, Wall Street analysts rate the stock a Buy.

During the third quarter, Boeing and its supplier Spirit AeroSystems (SPR) determined that the aft pressure bulkhead on many Boeing 737 MAX airplanes had
erroneously drilled fastening holes. At the 2023 Industrial Conference, CFO Brian West claimed that the current issue will affect 75% of the 220 planes in
inventory, or 165 planes. Despite persistent 737 manufacturing problems, the firm reiterated its ambitions to boost 787 production from three to four per month
by the end of 2023.

The company delivered 27 commercial jets to customers in the month of September, raising its yearly total to 371 planes.
</item 5>

<item 6>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Multiverse

Will lay off nearly a third of their U.S. staff. It’s the second round of layoffs at the U.K.-based unicorn company in just over a month.

ONE

Is cutting its workforce by around 25% November 27, citing “market conditions” affecting the EV battery startup.

ByteDance

Started mass layoffs November 27 in its gaming department, Nuverse, after two years of tepid performance. The number of affected employees is unknown.

Veev

Is closing up shop, according to multiple reports, after reaching unicorn status in 2022.

Tulip

Laid off 25 employees, CEO Ali Asaria announced November 24.

Anar

Is shutting down operations and returning capital to investors, CEO Nishank Jain announced November 23.

Alerzo

Cut 100 workers November 21, reportedly due to increases in automation. The recent layoffs come after Alzero cut 15% of its workforce earlier this year and 5%
in 2022.
</item 6>

<item 7>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Five hours after the letter was sent, the source close to Petersen contacted CNBC and asked to retract their statements and all details related to Clark's
firing or about the so-called whistleblower. CNBC declined to retract his statements. Petersen has since deleted several of his posts criticizing Clark.

Dave Clark, Amazon's former senior vice president of worldwide operations. Lindsey Wasson | Reuters

The letter cited two documents that had been presented to the board. Both were viewed by CNBC. The first was a pre-acquisition financial analysis of the
Deliverr deal, and the second was a review of Flexport's first-quarter numbers. The Deliverr analysis was presented by the co-CEOs to the board for their
approval and was shaped by multiple prior board meetings. Clark's camp suggested that other factors may have led to the abrupt firing. For example, politics.
</item 7>

<item 8>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
The question is whether Uber believes in the long-term income potential of freight.

So what?

When discussing Uber’s results internally, our vibe was that it is a very profitable and healthy company today, albeit one that is not growing as fast as the
market had hoped. The fact that Uber’s share price is up as we write this indicates that investors are content thus far to excuse the small Q3 misses and keep
their eyes more focused on its year-over-year improvements and forward guidance. More when we get Lyft’s numbers.
</item 8>

<item 9>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Booms-turned-busts have been more abrupt and sensational, but rarely has an established industry so tied to the global economy lurched from historic profits to
below break-even levels more directly than the shipping lines that move 80% of the world’s merchandise trade have this year. After Covid’s massive demand shock,
the culprit now is too much supply.

“I’m certainly concerned about the next 24 to 36 months,” Rolf Habben Jansen, chief executive officer of Hamburg-based Hapag-Lloyd AG, said in an interview last
week. “We are going to see a downturn.”

Consider the tougher times facing A.P. Moller-Maersk A/S, the largest publicly traded container line. According to Bloomberg Intelligence credit analyst
Stephane Kovatchev, the Copenhagen-based company’s free cash flow, which reached $27 billion last year, may drop about 80% this year and could turn negative in
2024.
</item 9>

<item 10>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Bandcamp

Eliminated 50% of its staff on October 16 after ownership changed from video game company Epic to music licensing platform Songtradr.

LinkedIn

Confirmed October 16 that it will cut 668 more jobs, bringing the total to nearly 1,400 this year, with the bulk of the most recent cuts impacting those with
R&D roles.

Flexport

On October 13 began laying off 20% of its workers, about 600 people, as it prepares for restructuring, and continues a cost-cutting campaign that began with
rescinding offers and working to lease office space.

Qualcomm

Is cutting 1,258 jobs in two of its California offices. According to a filing with the California Employment Development Department, the semiconductor company
plans to make the reductions in December.

Blue Origin

Laid off 40 people October 10, including software engineers and program managers, according to The Information.

Stitch Fix

Will lay off 558 employees after the personal styling subscription service closes a distribution center in Dallas.
</item 10>

<item 11>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Tropic

Eliminated 26 roles, CEO David Campbell confirmed in a LinkedIn post October 21.

Convoy

Is halting operations due to a “massive freight recession,” CEO Dan Lewis announced in a memo October 19, a week after laying off 20% of its workforce.

LegalZoom

Plans to lay off more than 100 workers in its sales division, the company disclosed in a Worker Adjustment and Retraining Notification Act letter.

Plume

Laid off more than two dozen workers, TechCrunch learned October 18, about a year after the trans healthcare startup raised a $24 million Series B.

Google

Eliminated at least 40 roles in its news division, Google confirmed October 18.

Expedia Group

Cut around 100 jobs, Skift reports, in its second round of layoffs in recent months. The cuts reportedly impacted employees across data and AI.

Stack Overflow

Laid off 28% of its staff, more than likely impacting 100 people, the Prosus-owned company announced October 16.
</item 11>

<item 12>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.

If Flexport acquires the technology, the company plans to restore Convoy’s trucking services for as many customers and partners as possible, according to WSJ’s
source. And folks, that’s going to cost money. Is Petersen’s reign of financial frugality already over?

Other deals that got my attention …

Faction, the driverless tech developer, raised an undisclosed amount in a round led by TDK Ventures. Ducera Partners, Trucks Venture Capital and Fifty Years
also joined the round.

Ola Electric raised $384.4 million in a funding round, which included about $240 million in debt. Singapore’s sovereign wealth fund Temasek led the funding
round and Indian government-backed lender State Bank of India bankrolled the debt.
</item 12>

<item 13>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Prior to the layoff, TuSimple had about 550 employees in the U.S. and post reduction in force the company will have about 220, according to the company.

Nuro

Announced May 12 that it will lay off 30%, or about 340 employees across the company.

LinkedIn

Announced May 8 that it is cutting 716 jobs, or about 3.6% of total employees, and will phase out its local jobs app in China. Despite reducing some roles,
LinkedIn also plans to open about 250 new jobs on May 15.

Rapid

Announced May 5 that Rapid (previously known as RapidAPI) has laid off another 70 employees less than two weeks after letting go of 50% of its staff. Just 42
people remain at the company, down from 230 in April, dropping a total of 82% in headcount.

Meesho

Announced May 4 that it has cut 15% of its workforce, or 251 roles.
</item 13>

<item 14>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Lyft

Announced on April 21 that employees will learn whether they have a job or not via an email that will be sent out April 27.

Lyft layoffs to affect 26% of workforce, or about 1,072 people as promised on April 27.

Meta

Announced April 18th that it is expected to lay off 10,000 jobs in the coming months. This is on top of the 11,000 jobs that were cut in November.

Redfin

Announced April 13th that it has laid off 201 employees, about 4% of its workforce. This is the third time the Seattle-based real estate company has reduced its
workforce since June.

Apple

Bloomberg reported on April 3 that Apple is laying off a small number of roles on its corporate retail teams.

March 2023

Netflix

Announced on March 31, Netflix confirms a “handful of layoffs,” which includes two longtime executives. The exact number of layoffs is unclear.
</item 14>

<item 15>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Despite both stocks lagging behind the broader market index, Seeking Alpha's Quant Rating system has approached them cautiously, assigning a Hold rating. In
contrast, Wall Street analysts express optimism, giving both stocks a Buy rating.

Given the prevailing market conditions and the upward trend in crude oil prices, analysts anticipate Y/Y growth in earnings per share and revenue for CVX, while
expecting a decline for XOM.

Also reporting: WisdomTree (WT), AbbVie (NYSE:ABBV), Phillips 66 (PSX), Colgate-Palmolive Company (CL), Sanofi (SNY), T. Rowe Price Group (TROW), Stanley Black
& Decker (SWK), Charter Communications (CHTR), Newell Brands (NWL), Xcel Energy (XEL), Aon (AON), AutoNation (AN), CBRE Group (CBRE), and more.

Related stock stories:
</item 15>

<item 16>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Michael Prior guided West Coast to a gutsy win. Credit: Getty

Aisling McCarthy and Amy Franklin drew first blood for West Coast within the opening five minutes, while the hosts were kept goalless. The Bombers only added
three behinds in the second term and the Eagles failed to score as the blustery conditions took their toll on the game. West Coast’s Kellie Gibson broke the
goal drought with the only major of the third quarter, before the home side came to life with the wind at their backs in the final term, with skipper Bonnie
Toogood and Amber Clarke reducing the margin to four points. Toogood continued to pepper the scoreboard, but the Eagles held on to secure a rare victory. “We’ve
had a horror week back at home, and it’s been really bloody tough on all of us, and Mick as well. I’m just really proud of the girls,” West Coast captain Emma
Swanson said post-game on the broadcast. “I can name the whole team.
</item 16>

<item 17>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Superpedestrian

Is shutting down its U.S.-based shared scooter operation and exploring a sale of its European business, TechCrunch has exclusively learned.

Bolt

Confirmed it laid off 29% of its staff December 15. The e-commerce company known for its one-click checkout technology was at one time the subject of a federal
probe.

Cruise

In an announcement obtained exclusively by TechCrunch, the embattled self-driving car company is cutting 900 employees, or 24% of its workforce, per a December
14 email from new president and CTO Mo Elshenawy.

Etsy

Is laying off 11% of its workforce. In a letter to employees December 13, CEO Josh Silverman cited a “very challenging macro and competitive environment.”

Chipper Cash

Has reportedly laid off 15 people across various departments. It would be the fintech unicorn’s fourth round of layoffs this year.

SmileDirectClub

Has shut down three months after filing for Chapter 11 bankruptcy, citing $900 million of debt.
</item 17>

<item 18>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Snap

Laid off fewer than 20 project managers November 8. CNBC reported that Snap’s vice president of engineering, ​​Nima Khajehnouri, will also be leaving.

Amazon

Started cutting workers in its music streaming division in Latin America, North America and Europe, the company confirmed November 8.

Google

Confirmed November 8 it eliminated “a small number of roles” in its consumer support staff, Google Users & Products.

Virgin Galactic

Said in a memo to staff November 8 it is cutting costs and reducing staff. The number of employees impacted is currently unknown.

Ubisoft Montreal

Confirmed November 7 it will cut 98 roles in business administration and IT. Ubisoft said 124 positions will be eliminated overall across Canada, including
reductions in its global IT team and its VFX studio, Hybride.

Nextdoor

Revealed in its Q3 earnings that it is reducing its workforce by 25%.

Beyond Meat

Announced cuts November 6 affecting around 19% of its non-production employees.
</item 18>

<item 19>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Kovatchev said what’s emerging is a standoff between the strong and the weak. “The bigger companies such as Maersk and Hapag-Lloyd have the cash to wait and
focus on cost-cutting, as opposed to aggressive capacity reductions — for now,” he said. “It all boils down to supply, demand and who will blink first.”

Of course, the flipside of shipping’s pain are lower costs for the manufacturers and retailers that own the cargo being transported, which ultimately helps
central bankers tasked with bringing down still-elevated inflation across many developed economies.

“A couple years ago, it was double-digit inflation in goods prices and maybe a 4% or 5% increase in services,” said Phil Levy, chief economist at Flexport Inc.,
a San Francisco-based digital freight-forwarding company. “To the extent you were getting inflationary pressure from goods, or in a very tight goods market —
that has disappeared.”
</item 19>

<item 20>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Also reporting: Lululemon Athletica (LULU), Dollar General Corporation (DG), Ciena Corporation (CIEN), Smartsheet (SMAR), Vail Resorts (MTN), Planet Labs PBC
(PL), Guidewire Software (GWRE), The Cooper Companies (COO), HashiCorp (HCP), Lakeland Industries (LAKE), Greif (GEF), Liquidity Services (LQDT), GMS (GMS),
Methode Electronics (MEI), Hooker Furnishings Corporation (HOFT), DLH Holdings (DLHC), SecureWorks (SCWX), and more.

Friday, December 8

Hello Group (NASDAQ:MOMO) will release its Q3 earnings results before the opening bell on Friday. Following upbeat Q2 results, the company saw a softer Q3 and
anticipated a drop in revenues of 10.3% to 7.2% Y/Y.

The Seeking Alpha's Quant Ratings moved to a Hold recommendation just days before the earnings announcement.
</item 20>

<item 21>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
SiriusXM

Announced on March 6, the company laid off 475 employees, or 8% of its total workforce.

Alerzo

The Nigerian B2B e-commerce platform had a headcount of more than 2,000 before a first round of layoffs in September 2022. Alerzo has laid off 15% of its
full-time workforce, the company confirmed on March 6, leaving about 800 employees at the startup.

Cerebral

Announced March 1, the company is letting go 15% of it’s workforce — roughly 285 employees.

Waymo

Announced March 1, Alphabet’s Waymo issued a second round of layoffs this year. Combined with the initial cuts in January, the self-driving technology company
has let go of 8%, or 209 employees, of its workforce.

Thoughtworks

Announced on March 1, the company laid off about 4% of its global workforce — approximately 500 employees.
</item 21>

<item 22>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
VinFast

VinFast has not shared how many employees have been cut, but a LinkedIn post from a former employee said “nearly 35 roles” were affected. Announced on February
6.

Dell

Announced February 6, impacting 6,650 people, or 5% of worldwide workforce.

Getaround

Announced February 2, 10% of staff — about 42 employees.

Pinterest

Announced February 2, 150 employees impacted. This is the second job-cutting move within weeks of the first round in December 2022.

Rivian

Announced on February 1, cutting 6% of its workforce for the second time in less than a year.

January 2023

SoFi Technologies

Announced on January 31, cutting 65 jobs, or about 5% of its 1,300-person workforce. First reported by The Wall Street Journal.

NetApp

Announced on January 31, impacting 8% of its staff — about 960 people.
</item 22>

<item 23>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Sunfolding

Is reportedly winding down its operations. On its website, Y Combinator categorizes Sunfolding as an “inactive” company.

Zulily

Will lay off more than 500 employees after closing fulfillment centers in Ohio and Nevada in February 2024.

D2iQ

Is shutting down its operations and selling its assets to Nutanix.

Atmosphere

Has reportedly eliminated a large part of its workforce. The business-focused streaming TV service raised $100 million in 2022.

Tidal

Is laying off more than 10% of its staff, the company confirmed to TechCrunch December 7.

ZestMoney

Is shutting down operations. The Goldman Sachs-backed “buy now, pay later” startup was once valued at $450 million.

Navan

Is cutting about 145 roles as the travel startup previously known as TripActions plans to become public.

Incredibuild

Is laying off 20% of its workforce. The software development startup previously raised $35 million in a Series B funding in 2022.
</item 23>

<item 24>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Other deals that got our attention . . .

Hayden AI, an AI and geospatial analytics company, raised $53 million in a Series B funding round led by the Drawdown Fund. The company’s tech is being used by
government agencies to enforce traffic violations that obstruct transit buses and capture data to help increase ridership and improve traffic efficiency.

Commercial fleet insurance startup Nirvana Insurance has raised a $57 million Series B to expand its big data platform, hire new staff and grow its business in
the trucking industry. Lightspeed Venture Partners led the round, with General Catalyst and Valor Equity Partners also participating. The round doubles
Nirvana’s valuation to more than $350 million post-money.

Supply chain logistics company Transfix raised a $40 million Series F. The company is backed by New Enterprise Associates, G Squared and Canvas Ventures.

EV charging company Wallbox has acquired the operations and assets of German-based EV charging solutions company ABL for €15 million.
</item 24>

<item 25>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
In a note to employees Monday, Spotify founder and chief executive Daniel Ek — citing slow economic growth and rising capital costs — said right-sizing the
workforce is crucial for the company to face the “challenges ahead.”

TuSimple exits: When TuSimple went public in 2021, it was flying high as the leading self-driving trucks developer in the U.S. Now — after a string of internal
controversies and the loss of a critical partnership with truck manufacturer Navistar — TuSimple is exiting the U.S. altogether. TuSimple said in a regulatory
filing Monday that it’s laying off the majority of its U.S. workforce and selling assets here as it exits the country for Asia.

ZestMoney shuts down: ZestMoney — a buy now, pay later startup whose ability to underwrite small-ticket loans to first-time internet customers attracted many
high-profile investors, including Goldman Sachs — is shutting down following unsuccessful efforts to find a buyer.
</item 25>

<item 26>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
The plant-based meat company says it will also review its entire global operations for cost-cutting opportunities.

Ava Labs

Is cutting 12% of its workforce, CEO Emin Gün Sirer confirmed November 6.

OpenSea

Laid off about 50% of its staff, the company confirmed November 3. CEO Devin Finzer posted a statement on X saying the NFT marketplace is now focused on
“OpenSea 2.0.”

Starz

Is laying off more than 10% of its staff ahead of the company spinning out from Lionsgate, CEO Jeffrey Hirsch announced November 3. The network and streaming
app will also exit Australia and the U.K.

Faire

Laid off about 250 people November 3 as part of restructuring. The wholesale marketplace raised a $416 million extension at a $12.6 billion valuation last year.

Niu

Confirmed to TechCrunch November 3 that it is issuing a round of layoffs affecting about 10% of their workforce, citing “fierce competition.”
</item 26>

<item 27>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Informatica

Reported on January 11 that it will lay off 7% of it’s workforce, or 450 staffers globally.

Carta

Announced on January 11, the equity management platform cut 10% of its staff. Judging by LinkedIn data, the layoff could have impacted around 200 employees.

Citizen

Impacting 33 staff members on January 11.

Coinbase

To cut 950 jobs, or about 20% of its workforce, and shut down “several” projects, announced on January 10. This is the second round of major layoffs at the
crypto exchange, which eliminated 18% of its workforce, or nearly 1,100 jobs last June.

SuperRare

The NFT marketplace is cutting 30% of its staff, announced on January 6.

Amazon

Announced on January 5, eliminating more than 18,000 roles. This announcement extends a previously announced round of layoffs in November of 2022. On January
19, the company announced it would end AmazonSmile.
</item 27>

<item 28>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
That may weigh on the company’s bonds, he wrote in a research note on Friday.

Read More: Maersk Slumps After Forecasting Weak Global Trade Until 2026

Over the past 10 days, Maersk, Hapag-Lloyd and closely held CMA CGM SA of France — all top-five players that together control about one-third of the world’s
container capacity — said they’re cutting costs as some fear the slump will last at least through 2024.

Some executives are urging against price wars, which contributed to a wave of consolidation and at least one major bankruptcy in the years leading up to the
pandemic.

“Each actor will have to be responsible to ensure that the market remains reasonable amid rates that are relatively low,” CMA CGM Chief Financial Officer Ramon
Fernandez told reporters Friday. “Price wars after a while hurt not only those who start them but everyone.”
</item 28>

<item 29>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Domo

Made reductions to 7% of staff, in addition to reductions in its contract workforce, CEO Joshua G. James announced in the company’s Q3 earnings call November
30.

Mojo

Is laying off 20% of its staff, the company announced to staff November 30. The A-Rod and Marc Lore-founded sports betting startup previously raised $100
million.

Loco

Is cutting its workforce by about 36%, co-founders Anirudh Pandita and Ashwin Suresh announced at a November 30 town hall.

Unity

Is laying off 265 workers November 29 after eliminating its Wētā Digital division, which it acquired in 2021.

Tier Mobility

Is cutting roughly 22% of its staff, CEO and co-founder Lawrence Leuschner announced November 28.

Dataminr

Is laying off about 20% of its staff starting November 28, citing “the recent rapid advancements of our AI platform,” according to a memo from founder and CEO
Ted Bailey.
</item 29>

<item 30>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Companies including clothing brand Under Armour Inc. and furniture maker Lovesac Co. cited relief from lower ocean shipping expenses over the past quarter.

With inflation eating away at their paychecks, consumers are being cautious about spending and seeking cheaper ways to have parcels delivered.

“Our own data tells us that the wider economic picture may be having an influence on the services our customers opt for, with many looking for more
cost-effective shipping options,” said Karen Reddington, president of FedEx Express Europe. “We expect external business conditions to be challenging in the
near term, and there remains uncertainty with respect to the timing of demand recovery.”

Read More: Powell Says Fed to Be Careful, Won’t Hesitate to Hike If Needed

For the container carriers, the cost of moving merchandise can’t stay this low indefinitely, because their expenses are heading in the opposite direction.
</item 30>

<item 31>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
By late 2022, prices of ocean freight from Asia to the U.S. West Coast were down 90% from a year earlier, due largely to weakening global demand. Because
Flexport makes money by charging fees for the transportation of goods, the company's business was getting hammered. But Wagers and Stuart Leung, a Flexport
finance executive and a close Petersen ally, were reluctant to pare back forecasts, frustrating Clark, who felt those projections were overly optimistic. Wagers
and Leung did not respond to CNBC's interview requests. Clark ultimately prevailed, but the revised forecasts distressed Petersen. Clark, Petersen and Wagers
met in Texas in mid-August to fine-tune the forecasts. A source close to Petersen told CNBC that the meeting went poorly for Clark because a so-called
whistleblower — identified as a senior finance executive — stepped forward shortly before it began and told Petersen that the numbers being presented were "not
real."
</item 31>

<item 32>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
The second-generation scion Rodolphe Saade, who leads the company started by his father, has used the pandemic windfall to invest in an airline, ports and
logistics operations and even the media.

The Saade family is worth about $19 billion, according to the Bloomberg Billionaires Index. That compares with $33 billion in April.
</item 32>

<item 33>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Future of flight

EVTOL company Archer Aviation plans to start air taxi operations in Abu Dhabi in 2026. From there, Archer says it will expand across the UAE as part of a
memorandum of understanding with the Abu Dhabi Investment Office.

Miscellaneous

The United Auto Workers strike is affecting CES. Stellantis canceled its planned presentations for the tech trade show in January, citing the cost of ongoing
UAW strikes.

Zipcar is getting hit with a fine from the NHTSA for “renting vehicles with open, unrepaired recalls.” One recall concerns 2015–2017 Ford Transit Vans, which
continued to appear on Zipcar’s platform despite safety issues with the vehicles.

People

Autobrains hired Uri Yacovy, a former SVP at Mobileye, as its chief operating officer.

Logistics company Flexport is laying off 20% of workers, or about 600 people, topping off a spate of staff upheavals at the company.
</item 33>

<item 34>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Mojocare

Announced on June 18 that the company will be laying off some 150 employees, a majority of the workforce.

Tada

Operated by Korean ride-sharing company Socar’s subsidiary VCNC announced on June 15 that it plans to let go of at least 50% of its staff or about 45 people at
Tada.

Better.com

Announced on June 7 that it laid off its real estate team, it is not clear how many people were impacted.

Ursa Major

At least 14 people have been laid off from the rocket engine startup, announced on June 7. Ursa Major did not respond to TechCrunch’s inquiry into the layoffs,
or the number of people affected. According to LinkedIn, 292 people are listed as currently working at Ursa.

Spotify

Announced June 5 that it will cut 200 jobs in its podcast unit, leading to a workforce reduction of 2%. This comes just a few months after the company announced
a significant wave of layoffs.
</item 34>

<item 35>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Hippo

Plans to eliminate 120 roles, the company said in an SEC filing October 30.

Liberty Mutual

Plans to cut 850 members of its staff, the insurance company confirmed October 27.

Salsify

Cut 110 jobs and are moving some roles abroad, CEO and co-founder Jason Purcell announced October 25.

Slync

Is shutting down, months after its former CEO Chris Kirchner was arrested on fraud charges and sued the company to pay for his legal bills.

Shipt

Announced October 24 in a company statement that it laid off 3.5% of their workforce and will close many open roles.

Pebble

The X alternative previously known as T2 announced October 24 that it is shutting down its operations.

Nokia

Announced October 19 that it will cut up to 14,000 jobs, or 16% of its workforce, following a sizable dip in Q3.

Roblox China

Cut 15 roles on October 24, two years after the joint effort with Tencent abruptly paused its service.
</item 35>

<item 36>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Deal of the week

Kirsten here again! Convoy isn’t a traditional deal of the week, but its collapse sure got my attention.

The digital freight broker told employees this past week it was shutting down due to what executives described as a “massive freight recession.” It turns out
that disrupting the freight business is hard.

The abrupt closure, which wiped out investors, comes about 18 months since the Seattle-based company raised $260 million in fresh funding that pushed its
valuation to $3.8 billion.

I went back and read an interview TechCrunch conducted with Convoy co-founder and CEO Dan Lewis. A few things he said stuck out, namely what led him to start
the company in the first place.
</item 36>

<item 37>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
(MRK), Bristol-Myers Squibb (BMY), Mastercard (MA), Southwest Airlines (LUV), Newmont Corporation (NEM), United Parcel Service (UPS), Comcast Corporation
(CMCSA), Honeywell International (HON), Chipotle Mexican Grill (CMG), United States Steel Corporation (X), Royal Caribbean Cruises (RCL), Northrop Grumman
Corporation (NOC), International Paper Company (IP), Boston Scientific Corporation (BSX), Capital One Financial (COF), L3Harris Technologies (LHX), Peabody
Energy (BTU), Hertz Global Holdings (HTZ), The Hershey Company (HSY), PG&E Corporation (PCG), Hasbro (HAS), FirstEnergy (FE), Harley-Davidson (HOG), W.W.
Grainger (GWW) and more.

Friday, October 27

Oil giants Chevron (CVX) and Exxon Mobil (XOM) are set to announce their Q3 earnings before the market opens on Friday.
</item 37>

<item 38>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Notable reads and other tidbits

Autonomous vehicles

Waymo driverless vehicles are now available through the Uber app, starting with Phoenix. The launch comes five months since the two companies announced a
multi-year agreement for the autonomous vehicle service to be accessed via the Uber app.

Electric vehicles, batteries & charging

Ford is delaying about $12 billion in planned investments on EVs, including construction of a second battery plant with joint venture partner SK On due to
softening demand for higher-priced premium electric vehicles. While EV sales have grown, consumers aren’t willing to pay a premium for an EV over a gas or
hybrid vehicle. That price pressure has squeezed profits, and in the case of Ford’s EV business caused losses to grow.

General Motors and long-time partner Honda have ended plans to build millions of affordable and smaller electric vehicles as the automakers come to terms with
high interest rates and battery costs coupled with softening EV demand. Anyone spotting a trend here?
</item 38>

<item 39>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
On a quarter-over-quarter basis, Uber Freight had a 1% gain in revenue.

The results don’t get any better once we turn to net income. On an adjusted basis, Uber Freight lost $13 million in the third quarter compared to a $1 million
profit in the same quarter last year.

Uber said the dismal year-over-year revenue results for its freight business was driven by lower revenue per load and volume. Both are consequences of the
challenging freight market cycle.

Uber Freight isn’t alone. Other more recent entrants to the freight and logistics industry such as Flexport and Convoy have struggled this year. In Convoy’s
case, the business was forced to shut down with its assets gobbled up by Flexport.

Uber Freight continues to plug along, despite these economic headwinds. The question is whether Uber believes in the long-term income potential of freight.

So what?
</item 39>

<item 40>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
Of course, adjusted EBITDA is to profit as hidden heels in men’s shoes are to height, so we’ll want some harder figures as well. In the third quarter, Uber
generated $394 million in operating income and $219 million worth of net income. Mix in $966 million worth of positive operating cash flow, and Uber looks very
healthy, given that all of the figures in this paragraph were improvements on its year-ago results.

But while food delivery and scooting humans about town were profitable for Uber in the quarter, the final major portion of its business had a more lackluster
quarter.

Freight falls

One area that continues to drag on Uber is its freight business.

While Uber’s ride-hailing and delivery business saw an uptick in gross bookings in the third quarter, Uber Freight experienced a 27% drop year-over-year.
Revenue, as a result, had a similar fall.

The business unit reported revenue of $1.3 billion in the third quarter, a 27% drop from the same period last year.
</item 40>

<item 41>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
The list of companies reporting also includes major automakers General Motors (NYSE:GM) and Ford (NYSE:F), consumer staples manufacturers Coca-Cola (NYSE:KO),
and Colgate Palmolive (NYSE:CL), defense leaders Boeing (BA), L3Harris Technologies (LHX), Raytheon Technologies (RTX), General Dynamics (GD), and Northrop
Grumman (NOC), energy sector giants ExxonMobil (NYSE:XOM) and Chevron (NYSE:CVX), payment processors Visa (NYSE:V) and Mastercard (NYSE:MA) and major airline
Southwest Airlines (NYSE:LUV).

Below is a rundown of major quarterly updates anticipated in the week of October 23 to 27:

Monday, October 23

Cleveland-Cliffs (NYSE:CLF)

Cleveland-Cliffs (CLF) is scheduled to announce Q3 earnings results on Monday, after market close. Analysts expect profit to surge by more than 50%, while
revenue is projected to go down slightly.
</item 41>

<item 42>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
“Price wars after a while hurt not only those who start them but everyone.”

Read More: Shipping Giant CMA CGM Warns Against Price War as Profit Plunges

Such concern stems from a combination of economic forces: Goods demand is returning to pre-pandemic levels just as supply is rising in the form of new, bigger
ships. It can take two to three years to build a container ship, which typically operate for about 25 years. So timing their launch and retirement with the ebbs
and flows of the business cycle is inherently difficult.

To manage capacity in the short term, the main tools at the carriers’ disposal are canceling individual voyages or suspending services entirely on trade lanes
where demand is weak. In prolonged slumps they can also let charter contracts expire, idle some ships or sell old ones in the scrap steel market.

Kovatchev said what’s emerging is a standoff between the strong and the weak.
</item 42>

<item 43>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Chipper Cash relieved almost one-third of its workforce, about 100 employees.

Evernote

On February 17 the company confirmed laying off 129 people.

Jumia

Announced February 16 that it cut 20% of its staff, or more than 900 positions across its 11 markets, in Q4 of 2022.

Convoy

Announced on February 16 that it is shuttering its Atlanta office and laying off workers as part of restructuring. This is the third time in less than a year
that the company has laid off workers.

Sprinklr

Announced on February 15 that it will impact 4% of its global workforce — or more than 100 employees.

iRobot

Announced on February 13 that it will lay off 7% of its workforce, roughly 85 employees.

Twilio

Announced on February 13 that it will impact around 17% of its global workforce, about 1,400 people.
</item 43>

<item 44>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Clearco

Announced on January 17, impacting 30% of staff across all teams.

ShareChat

Announced on January 15, ShareChat laid off 20% of its workforce — or over 400 employees — just a month after eliminating more than 100 roles.

SmartNews

Announced on January 12 a 40% reduction of its U.S. and China workforce, or around 120 people.

Intrinsic

Alphabet’s robot software firm, Intrinsic, is laying off 40 employees TechCrunch confirmed on January 12. Amounting to around 20% of the headcount.

Greenlight

The fintech startup offering debit cards to kids laid off 104 employees on January 12, or over 21% of its total headcount of 485 employees.

Career Karma

Learning navigation platform Career Karma laid off another 22 people on January 12 across its global and domestic workforce.

DirectTV

Announced on January 12 plans to lay off about 10% of its management staff on January 20.
</item 44>

<item 45>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Together the plan is to deploy more than 1 million chargers globally.

Volta Trucks filed for bankruptcy proceedings in Sweden as difficulties with suppliers proved a hindrance to raising funds. Volta said the bankruptcy in August
of Proterra, an EV parts supplier, and the uncertainty over its own battery supplier means it needed to cut down the number of trucks it could produce. Volta,
which is based in Sweden but has operations in the U.K., also said it would file for bankruptcy in Britain.

Notable reads and other tidbits

Autonomous vehicles

Cruise, General Motors and Honda are launching a robotaxi service in Japan under a new joint venture. The service will launch with Origin vehicles in Tokyo in
2026.

Speaking of Cruise, the National Highway Traffic Safety Administration (NHTSA) has opened an investigation into the GM subsidiary’s AV system following several
incidents involving pedestrians in San Francisco.
</item 45>

<item 46>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
C3.ai

Reportedly cut jobs across departments November 20, citing a need to reduce costs. People familiar with the matter told Bloomberg that several impacted
employees received just one month of severance.

Jodo

Reportedly cut around 100 roles across engineering, customer success, data and sales November 20.

Amazon

Is reportedly laying off “several hundred” employees in their Alexa division and its freshly launched Artificial General Intelligence team.

FreshBooks

Laid off 6% of their workforce November 17 as the company shuts down operations in Raleigh, North Carolina. President Mark Girvan and CEO Don Epperson are also
leaving the company.

Beamery

Is reportedly cutting 25% of its workforce amid a larger restructuring and cost-cutting effort.

Paystack

Laid off 33 employees in Europe and Dubai November 16 as the company cuts down on operations outside of Africa.

Sega

Is reportedly planning to “phase out” 80 temporary workers by 2024.
</item 46>

<item 47>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Insightec

Is reportedly laying off 100 employees, with 60 from the company’s Israel headquarters.

Udaan

Reportedly laid off up to 150 employees in a restructuring effort. This month, the business-to-business e-commerce startup scored $340 million in new funding.

Enphase

Is reducing their workforce by around 10%, impacting roughly 350 contractors and employees, president and CEO Badri Kothandaraman wrote in a blog post December
18.

Arm Holdings PLC

Reportedly laid off more than 70 software engineers in China and will relocate some roles.

Delivery Hero

Is shutting down operations in Taiwan and Turkey and plans to eliminate roles at its Berlin headquarters, the company said December 18.

eBay

Is reportedly eliminating nearly 10% of its workforce in Israel. It’s the company’s second round of layoffs this year.

Intel

Will cut 235 employees at its Folsom office campus at the end of the year, the company reported to state employment officials December 15.
</item 47>

<item 48>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Alphabet

Google’s parent company announced laying off 6% of its global workforce on January 21, equating to 12,000 employees. These cuts impact divisions such as Area
120, the Google in-house incubator and Alphabet’s robotics division, Intrinsic.

Fandom

The entertainment company announced an unspecified number of employees impacted across multiple properties on January 20. According to a report by Variety, the
company employs around 500 people, and the layoffs have affected roughly 10% of its staff across different sites.

Swiggy

Announced plans to lay off 380 jobs on January 20 and shut down its meat marketplace.

Sophos

Announced on January 18, 10% of its global workforce, about 450 people were let go.

Microsoft

As announced on January 18, 10,000 employees will be impacted.

GoMechanic

Laid off 70% of its workforce on January 18.

Clearco

Announced on January 17, impacting 30% of staff across all teams.
</item 48>

<item 49>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
The company is now facing an unfair labor practice complaint, with workers alleging the layoffs are retaliation for unionizing.

Chewy

Laid off more than 200 employees November 14. The cuts impact roles in HR, recruiting, data, business intelligence, plus directors and higher managers.

Amazon

Is cutting “just over 180” roles in its gaming division, VP Christoph Hartmann wrote in an email to employees November 13.

Carta

Is reportedly cutting more of its workforce. The number of positions affected are unknown, but it would be the unicorn startup’s third layoff round this year.

Pico

Is cutting a “few hundred” roles, a person familiar with the matter told TechCrunch November 9. ByteDance’s Oculus challenger held an internal meeting
announcing it is halting its expansion this week.

Cruise

Started laying off contingent workers who supported driverless operations November 9. Those layoffs came after the company recalled 950 robotaxis and lost key
commercial permits to operate in California.
</item 49>

<item 50>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Groupon

Impacting another 500 employees announced on January 31. The company said this new set of layoffs will be spread across the first two quarters of 2023.

Impossible Foods

Reportedly affecting 20% of its staff, over 100 employees, Bloomberg reported first.

PayPal

Announced on January 30, about 2,000 full-time employees, or 7% of its workforce, were affected.

Arrival

Announced on January 30, with a newly appointed CEO, slashing 50% of its workforce — 800 employees globally.

Waymo

The self-driving technology unit under Alphabet quietly laid off workers on January 24, according to The Information and several posts on LinkedIn and Blind.
It’s not yet clear how many of Waymo’s staff will be affected.

Spotify

Announced on January 23, impacting around 6% of its global workforce — around 600 employees.
</item 50>
=== END ITEM id=0c912dece82a91fa ===
