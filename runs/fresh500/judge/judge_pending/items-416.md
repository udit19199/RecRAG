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

=== ITEM id=387e1d90dc689648 ===
Gold sentences and facts:
Sentence 0: The ride-hail company claims that the rate of sexual assault reported on the app decreased 38% between its first and second reports.
  Fact 0.0: The ride-hail company claims the rate of sexual assault reported on the app decreased 38%.
  Fact 0.1: The 38% decrease is between its first and second reports.
Sentence 1: The survivors in the joined lawsuit also allege that Uber’s “fast and shallow background checks” are substandard and designed to make it as easy as possible for drivers to sign up quickly.
  Fact 1.0: Survivors in the joined lawsuit allege that Uber's 'fast and shallow background checks' are substandard.
  Fact 1.1: Survivors allege the background checks are designed to make it as easy as possible for drivers to sign up quickly.
Sentence 2: Uber has attempted to address sexual assaults by drivers — which the lawsuits claim Uber has known about since 2014 — through new safety features in its app, like a 911 button and the ability to share location with a friend.
  Fact 2.0: Uber has attempted to address sexual assaults by drivers through new safety features in its app.
  Fact 2.1: The lawsuits claim Uber has known about sexual assaults by drivers since 2014.
  Fact 2.2: One of Uber's new safety features is a 911 button.
  Fact 2.3: Another of Uber's new safety features is the ability to share location with a friend.
Sentence 3: In the third quarter, Uber generated $394 million in operating income and $219 million worth of net income.
  Fact 3.0: In the third quarter, Uber generated $394 million in operating income.
  Fact 3.1: In the third quarter, Uber generated $219 million worth of net income.

Retrieved items:
<item 1>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Either way, Cruise said it’s now going to examine “processes, systems, and tools and reflect on how we can better operate in a way that will earn public trust.”

That might be a hefty challenge, especially in California. As the Cruise drama unfolded, opposition against robotaxis grew in cities like Los Angeles. And two
of the biggest groups to oppose robotaxi expansion in California are now formally working together.

Want to reach out with a tip, comment or complaint? Email Kirsten at kirsten.korosec@techcrunch.com or Rebecca at rebecca.techcrunch@gmail.com.

Reminder that you can drop us a note at tips@techcrunch.com. If you prefer to remain anonymous, click here to contact us, which includes SecureDrop
(instructions here) and various encrypted messaging apps.

Micromobbin’

Taiwanese battery swapping giant Gogoro came to play at the Japan Mobility Show 2023, showing off how its scooter batteries can also be used to power a tiny
car.
</item 1>

<item 2>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
account-to-account payment grows

Recapitalization, $60M Series D support growth of e-commerce financier Clearco

Stitch raises $25M Series A extension led by Ribbit Capital, increasing the round’s total to $46M

Resy and Eater co-founder raises $24M for Blackbird, a restaurant loyalty platform

Sparx wants to do for enterprise what Truebill did for consumer recurring bills

Ten Key Labs wants to simplify managing equity for startups

Seen elsewhere

Logistics company Loop raises $35M to modernize the supply chain (Also, check out TechCrunch’s previous story on Loop.)

Shift4 acquires SpotOn unit for $100M (TechCrunch previously covered SpotOn here.)

Reserv raises $20M for AI-driven insurtech software

Vyzer raises $6.3M seed round for AI-powered wealth management platform

Kafene adds another $12.6M to its Series B round (TechCrunch previously covered Kafene here.)
</item 2>

<item 3>
In 2023, small-EV projects faltered while oversized vehicles remained popular despite greater environmental costs; electric bike-share grew. Uber faces 80+
consolidated assault lawsuits seeking stronger safeguards, amid privacy disputes, and reported lower assault rates. Its Q3 revenue reached $9.3 billion and
bookings rose 21%, though revenue missed expectations. Cybertruck deliveries began with three models priced $60,990–$99,990; its pedestrian safety remains
untested. Trump criticized EV costs and job
</item 3>

<item 4>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Aside from in-vehicle surveillance and more extensive background checks, the survivors are asking Uber to implement driver training on interactions with
passengers, a zero-tolerance policy for drivers, sexual harassment education and training, and a more adequate system to encourage customer reporting and
monitor customer complaints.

Are Uber’s in-app safety features working?

Abrams argues that Uber’s safety features are insufficient because they’re all app-based and only potentially useful if a rider has access to their own phone.

“The majority of clients I represent and the women I’ve spoken to who have been sexually assaulted have experienced: (A) someone else ordered the ride for them;
(B) their phone is dead or they can’t locate their phone to use the safety shield; or (C) if they could use their phone, they’re incapacitated,” said Abrams.

The lawyer says she has interviewed upward of 5,000 survivors over the course of several years and has seen no difference in the number of attacks before or
after implementation of these in-app features.
</item 4>

<item 5>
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
</item 5>

<item 6>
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
</item 6>

<item 7>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Aside from the 911 button and location-sharing feature, which were both introduced in 2018, Uber has added other features to the app over the last five years.
In 2021, Uber introduced a feature that allows riders and drivers to record audio during a trip. The following year, Uber launched a pilot to provide passengers
with live help from an ADT safety agent, as well as PIN verifications to ensure passengers are connected to the correct driver.

Rachel Abrams — a sexual assault attorney and partner at law firm Peiffer Wolf Carr Kane Conway & Wise, one of the law firms working on the multidistrict
litigation, who filed the petition to consolidate the various actions in federal court — argues the app-based solutions are half-measures that haven’t quelled
instances of sexual violence against passengers on the platform. Mandatory in-vehicle cameras in Uber cars is “essential for safety,” she says.

Uber told TechCrunch it cannot comment on pending litigation but said it remains committed to the safety of all users on its platform.
</item 7>

<item 8>
TechCrunch’s Feb. 2023 roundup reported layoffs across nine tech companies: Twitter cut 200+ employees (headcount down over 70% since Musk’s takeover); Poshmark
affected under 2%; Green Labs may cut at least 50%; Chipper Cash cut about 100, nearly a third, after an earlier 12.5% reduction. GitHub planned a 10%
reduction; Yahoo cut 1,600 adtech jobs (20%); GitLab cut
</item 8>

<item 9>
Uber’s Q3 revenue rose 11% year over year to $9.3 billion, below expectations, while net income swung to $221 million from a $1.2 billion loss. Gross bookings
grew 21% to $35.3 billion. Ride-hailing and delivery bookings increased 31% and 18%; adjusted profits rose substantially, lifting company adjusted EBITDA to
$1.09 billion. Operating cash flow was $966 million. Freight revenue fell 27% to $
</item 9>

<item 10>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
The combined impact of those two items was 8 percentage points of growth.

The profit perspective

From bookings to revenues to profits: How did the main portions of Uber’s business generate black ink?

Turning to what Uber calls “segment adjusted EBITDA,” it’s not hard to see how the company managed to rack up more income in its most recent quarter.
Ride-hailing adjusted profit rose to $1.29 billion, up 43% from $898 million in the year-ago quarter, while delivery saw its own profitability skyrocket from
$181 million in Q3 2022 to $413 million in its most recent fiscal period.

Uber did spend more during Q3 2023 when compared to its Q3 2022 result, but the 5% gain in “Corporate G&A and Platform R&D” costs to $595 million was far less
than the gains we saw above. So, Uber’s adjusted EBITDA rose from $516 million in aggregate to $1.09 billion in the third quarter of this year.
</item 10>

<item 11>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
WeWork goes bust: As predicted, flexible office-space firm WeWork has filed for Chapter 11 bankruptcy protection, listing over $18.6 billion of debt in a
remarkable collapse for the once high-flying startup co-founded by Adam Neumann and bankrolled by SoftBank, BlackRock and Goldman Sachs.

Slack’s loss, Bumble’s gain: Dating app Bumble announced a doozy this week: It’s replacing founder CEO Whitney Wolfe Herd with Slack CEO Lidiane Jones. Jones
only started as CEO at Slack last year, stepping in for another founder CEO, Stewart Butterfield. Ron and Sarah write that — while Bumble now has a clear line
of succession — the move leaves Slack in a bit of a pickle.

Arrival fails to deliver: Arrival set out eight years ago to make electric vehicle production “radically more efficient.”
</item 11>

<item 12>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
The idea, O’Hara said, is to rethink social networking from the ground up.

Ford shutters SaaS app for field work: Ford has shut down VIIZR, a software-as-a-service company that, along with Salesforce, built an app to help tradespeople
like plumbers, locksmiths and electricians to schedule field appointments, send invoices and manage customers, Kirsten reports. VIIZR, which was announced in
December 2021, was a separate company majority owned by Ford, with Salesforce as a minority investor.

Apple bets on generative AI: Apple CEO Tim Cook pushed back against the notion that the company was behind in AI on Apple’s Q4 earnings call with investors, as
he highlighted technology developments that Apple had made recently that “would not be possible without AI.” Cook also said that Apple was working on generative
AI technologies, lending credence to reports suggesting the company is on track to spend $1 billion per year on developing generative AI products.
</item 12>

<item 13>
TechCrunch’s roundups covered Sam Altman backing Induced AI, a teen-founded workflow-automation startup; Google’s Pixel 8 launch; TikTok testing a $4.99 ad-free
tier; and new Gmail spam rules and LinkedIn AI tools. Other stories included Flexport turmoil, FTX trial revelations, IronNet’s closure and conflicting X usage
figures. Later coverage detailed Google’s misleading AI demo, Anduril’s autonomous Roadrunner weapon, a 23andMe breach affecting
</item 13>

<item 14>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Read more. — Christine

Weekly News

Banking-as-a-service startup Synapse confirmed Friday that it laid off 86 people, or about 40% of the company. The San Francisco–based company, which operates a
platform enabling banks and fintech companies to easily develop financial services, has been open about past layoffs. In June, CEO Sankaet Pathak wrote in a
blog post that the company had let go of 18% of its workforce as “the current macroeconomic conditions” had begun to impact its clients and platforms, affecting
its anticipated growth. More here.

Visa plans to invest $100 million in companies developing generative AI technologies and applications “that will impact the future of commerce and payments,”
Mary Ann reports. Visa Ventures head David Roff told TechCrunch that the fintech giant has “a lot of flexibility” with regards to how many investments it would
make out of the new fund, and average check size. More here.
</item 14>

<item 15>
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
</item 15>

<item 16>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
In business segment terms, Uber generated $17.9 billion in ride-hailing bookings (+31% year over year), and $16.1 billion worth of delivery bookings (+18%).
Those key business groups at the company generated $5.1 billion and $2.9 billion in revenue, respectively, during the September quarter.

There’s nuance to the revenue figures that we need to consider as the rule-changes in question do affect startups that operate in related categories. On the
ride-hailing front, Uber told its investors that its Q3 2023 revenue was “negatively impacted by business model changes in some countries that classified
certain sales and marketing costs as contra revenue by $161 million.” That was not the only legal change that led to Uber’s results changing shape. Under its
delivery business results, the company added that its revenue result was “negatively impacted by business model changes that classified certain sales and
marketing costs as contra revenue by $360 million.”

The combined impact of those two items was 8 percentage points of growth.
</item 16>

<item 17>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Abrams expects the timeline of the proceedings to last over the next one to two years.
</item 17>

<item 18>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Uber hasn’t released safety data for 2021 and 2022, and won’t say when it plans to do so. Older data backs up some of Abrams’ claims.

Uber has published two safety reports — one containing data from 2017 to 2018 and another with data from 2019 to 2020. The ride-hail company claims that the
rate of sexual assault reported on the app decreased 38% between its first and second reports.

While the rate decrease is positive, not all the data delivers the same message. Over that same time period, the total number of sexual assault reports across
five categories fell from 5,981 to 3,824. That drop could be explained by the decrease of trips from 1.4 billion in 2019 to 650 million in 2020.

And while the total number of incidents as a percentage of total number of rides does decrease through the years, the number of incidents in certain categories
actually increases.
</item 18>

<item 19>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
In-vehicle cameras as a deterrent

Abrams cited data from studies of taxis equipped with in-vehicle cameras, which she says has drastically reduced instances of sexual assaults against
passengers, as well as assault of passengers against drivers.

“These are predatory, opportunistic drivers taking advantage of vulnerable women, so if they’re on film, they likely wouldn’t commit the crime,” Abrams told
TechCrunch.

Uber didn’t respond to TechCrunch’s request for more information about why it hasn’t mandated the use of cameras in ride-hail vehicles, but as with any
surveillance, there are privacy issues. The legality of mandating cameras also varies across local and state laws.

Abrams has her own theory as to why Uber has been slow to implement security cameras.

“Cost isn’t the issue,” she said. “It’s that it would deter drivers because a lot of drivers don’t want cameras. And so if they don’t have drivers, they don’t
make money.”
</item 19>

<item 20>
TechCrunch’s 2023 layoffs list reports cuts at 13 companies, ranging from 22 jobs at Career Karma to about 1,400 at Twilio. Major reductions included Jumia
(>900; 20%), Twilio (~1,400; 17%), ShareChat (>400; 20%), SmartNews (~120; 40%), and Clearco (30%). Other affected firms: Chipper Cash, Evernote (129), Convoy,
Sprinklr (>100),
</item 20>

<item 21>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
The former Amazon and Google executive, who has a background in strategy and management consulting, told TechCrunch that when he was struck by the urge to start
a company, he researched the money-attracting industries of the world, and then, using AngelList, saw how many companies were trying to disrupt those
industries.

Here’s the nugget:

His search yielded thousands of companies that were working on industries ranging from telecommunications and fashion to video games and food. Billions of
dollars were going into trucking each year but fewer than 30 startups showed an interest in the field.

“I saw a massive opportunity and few people going after it,” Lewis told TechCrunch.

And then later, when asked if his method of deciding on a direction for a startup is still a good method, Lewis said, in short, yes. Read the whole interview
from May 2022 here.

Other deals that got our attention . . .
</item 21>

<item 22>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
“We look forward to focusing on the momentum for the business and how we can help the retailers, especially the big retailers who are looking to us to innovate
for them, because this is a tough year for retailers.”

You might remember that Bolt, which provides checkout technology to merchants, and its co-founder Ryan Breslow, were subpoenaed last year by the SEC to
investigate whether the company violated any securities laws during fundraising in 2021 when Bolt was seeking its $355 million Series E round that valued the
company at $11 billion.

The investigation took about 15 months, but news of that probe didn’t go public until July of 2023. Shortly thereafter on August 23, the SEC said, in a letter
viewed by TechCrunch, it was not recommending an enforcement action for the company.

Kuruvilla spoke with me about how, exactly, the company can put something like this behind it, what it told customers and what’s next. Read more.
</item 22>

<item 23>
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
</item 23>

<item 24>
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
</item 24>

<item 25>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
The lawsuit calls on Uber to also include fingerprinting, which would run prospective drivers through FBI databases.

“This is a very intentional and deliberate decision as evidenced by Uber’s active lobbying and resistance against municipalities and regulatory bodies
implementing any kind of biometric fingerprinting requirements for drivers,” said Kevin Conway, managing partner at Peiffer Wolf Carr Kane Conway & Wise.

Uber has lobbied against additional background requirements for drivers, which has given the company authority to conduct its own background checks with little
or no oversight, unlike most taxi operators.

Uber and Lyft say smudged fingerprints can lead to inaccurate results and that fingerprint checks reference historical arrest records, which can have
discriminatory effects on some minority communities that face disproportionately high arrest rates. An Uber spokesperson told CNN arrest records are incomplete
and often lack information about whether a person has been convicted of a crime.
</item 25>

<item 26>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
The Station is a weekly newsletter dedicated to all things transportation. Sign up here — just click The Station — to receive the newsletter every weekend in
your inbox. Subscribe for free.

Welcome back to The Station, your central hub for all past, present and future means of moving people and packages from Point A to Point B.

It was an absolutely wild week on the robotaxi front, and more specifically for GM’s self-driving car subsidiary Cruise.

The week started off with the California Department of Motor Vehicles suspending Cruise’s driverless and deployment permits (with the California Public
Utilities Commission following shortly after), effectively ending the company’s robotaxi operations in San Francisco just months after receiving the last
necessary permit to commercialize its operations.

Two days later, Cruise decided to pause driverless operations in every market it had started to charge for its robotaxi service, including Austin, Houston and
Phoenix.
</item 26>

<item 27>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
In a note to employees Monday, Spotify founder and chief executive Daniel Ek — citing slow economic growth and rising capital costs — said right-sizing the
workforce is crucial for the company to face the “challenges ahead.”

TuSimple exits: When TuSimple went public in 2021, it was flying high as the leading self-driving trucks developer in the U.S. Now — after a string of internal
controversies and the loss of a critical partnership with truck manufacturer Navistar — TuSimple is exiting the U.S. altogether. TuSimple said in a regulatory
filing Monday that it’s laying off the majority of its U.S. workforce and selling assets here as it exits the country for Asia.

ZestMoney shuts down: ZestMoney — a buy now, pay later startup whose ability to underwrite small-ticket loans to first-time internet customers attracted many
high-profile investors, including Goldman Sachs — is shutting down following unsuccessful efforts to find a buyer.
</item 27>

<item 28>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Anyone spotting a trend here?

Nikola, the electric and hydrogen-powered heavy truck maker, was awarded $165 million from its founder and former executive chairman, Trevor Milton, in an
arbitration proceeding.

Nio has opened its 2,000th Power Swap Station in China, nearing its goal to build 2,300 stations by the end of 2023. The company has expanded on its strategy of
swapping out EV batteries, rather than charging them, an infrastructure-intensive process that has the potential to make topping up a battery as quick as
filling up a gas tank.

Tesla has the attention of the U.S. Department of Justice — again. This time it has received requests for information, including subpoenas from the DOJ related
to perks, the advertised range of its EVs and personnel decisions.

In-car and mobile tech

Google Maps and Waze stopped live traffic updates in Israel and the Gaza Strip at the request of the Israel Defense Forces.
</item 28>

<item 29>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Other deals that got our attention . . .

Hayden AI, an AI and geospatial analytics company, raised $53 million in a Series B funding round led by the Drawdown Fund. The company’s tech is being used by
government agencies to enforce traffic violations that obstruct transit buses and capture data to help increase ridership and improve traffic efficiency.

Commercial fleet insurance startup Nirvana Insurance has raised a $57 million Series B to expand its big data platform, hire new staff and grow its business in
the trucking industry. Lightspeed Venture Partners led the round, with General Catalyst and Valor Equity Partners also participating. The round doubles
Nirvana’s valuation to more than $350 million post-money.

Supply chain logistics company Transfix raised a $40 million Series F. The company is backed by New Enterprise Associates, G Squared and Canvas Ventures.

EV charging company Wallbox has acquired the operations and assets of German-based EV charging solutions company ABL for €15 million.
</item 29>

<item 30>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
A Google spokesperson said the ability to see live traffic conditions and business information was halted temporarily out of “consideration for the safety of
local communities.” Google did something similar in 2022 amid the Russian invasion of Ukraine because the apps were being used to track military movements.

XPeng, often called the Chinese challenger to Tesla, has removed high-definition mapping in its XNGP assisted driving feature following its rival’s lead.

Ride-hailing and car-sharing

Rapido, the eight-year-old Indian bike taxi startup, is expanding into the cab market in the South Asian nation, where Uber and its homegrown competitor Ola
dominate.

Peer-to-peer car-sharing marketplace Turo has introduced a buy-now-pay-later option. Now you can reserve a car without immediately paying for it until seven
days before a trip. Turo says it built the BNPL option in-house.

UAW strike

Progress was made as the United Autoworkers strike wrapped up its sixth week.
</item 30>

<item 31>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Deal of the week

Kirsten here again! Convoy isn’t a traditional deal of the week, but its collapse sure got my attention.

The digital freight broker told employees this past week it was shutting down due to what executives described as a “massive freight recession.” It turns out
that disrupting the freight business is hard.

The abrupt closure, which wiped out investors, comes about 18 months since the Seattle-based company raised $260 million in fresh funding that pushed its
valuation to $3.8 billion.

I went back and read an interview TechCrunch conducted with Convoy co-founder and CEO Dan Lewis. A few things he said stuck out, namely what led him to start
the company in the first place.
</item 31>

<item 32>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Hundreds of women have filed lawsuits against Uber claiming the company hasn’t done enough to prevent instances of sexual assault by drivers. Now a panel of
judges has ruled that more than 80 cases can be consolidated into federal court.

The stakes are high for both parties with implications extending to future Uber riders and drivers. The outcome of the case could result in sweeping changes to
Uber’s platform, which plaintiffs argue will reduce sexual assault and also raise new concerns over privacy.

The upshot? Technology lies at the center of this very human story.

Uber has attempted to address sexual assaults by drivers — which the lawsuits claim Uber has known about since 2014 — through new safety features in its app,
like a 911 button and the ability to share location with a friend. Yet survivors, and their attorneys, say that response has been inadequate, and they’re
calling for better technological solutions like in-vehicle surveillance cameras.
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
TechCrunch’s 2023 layoff roundup reports cuts and closures across tech. In December, Cruise cut 900 jobs (24%); Etsy 11% of staff; Bolt 29%; and Chipper Cash
reportedly 15 employees. Superpedestrian is ending its U.S. scooter operation and exploring a European sale; SmileDirectClub shut down after bankruptcy, citing
$900 million in debt. Earlier, Amazon eliminated over 18,000 roles; Coinbase cut 950 (20%
</item 34>

<item 35>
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
</item 35>

<item 36>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.

If Flexport acquires the technology, the company plans to restore Convoy’s trucking services for as many customers and partners as possible, according to WSJ’s
source. And folks, that’s going to cost money. Is Petersen’s reign of financial frugality already over?

Other deals that got my attention …

Faction, the driverless tech developer, raised an undisclosed amount in a round led by TDK Ventures. Ducera Partners, Trucks Venture Capital and Fifty Years
also joined the round.

Ola Electric raised $384.4 million in a funding round, which included about $240 million in debt. Singapore’s sovereign wealth fund Temasek led the funding
round and Indian government-backed lender State Bank of India bankrolled the debt.
</item 36>

<item 37>
From Jan. 23 to Feb. 6, 2023, reported tech layoffs included: Spotify, about 600 (6%); Arrival, 800 (50%); PayPal, 2,000 (7%); Groupon, 500; NetApp, about 960
(8%); SoFi, 65 (5%); Rivian, 6% of staff; Pinterest, 150; Getaround, 42 (10%); Dell, 6,
</item 37>

<item 38>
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
</item 38>

<item 39>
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
</item 39>

<item 40>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
Uber reported third-quarter earnings on Tuesday that show a profitable ride-hail and delivery company that’s chugging along in spite of slowing growth in some
sectors.

The company reported revenue of $9.3 billion, an 11% increase year over year. Investors had expected Uber to report revenues of around $9.5 billion (FactSet,
Refinitiv), meaning that despite the company’s growth, it fell short of estimates. Turning to profitability, Uber reported net income of $221 million in the
third quarter, or 10 cents per share, compared with a net loss of $1.2 billion, or 61 cents per share, in the same quarter last year. Again, the company fell
short of expectations that it would generate 12 cents in per-share profit.

Looking ahead, Uber anticipates gross bookings of $36.5 billion to $37.5 billion, up just 6% at the top-end from its Q3 result.
</item 40>

<item 41>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
13; Sardine, No. 16; and Tapcheck, No. 48.

CB Insights also released its Fintech 100 list, made up of the “most promising 100 fintech startups of 2023.”

Other items we are paying attention to:

The great Zelle pool scam

The Public platform offers everyday investors a slice of ‘Shrek’ catalog with quarterly payouts

Stockpile and Green Dot partner on debit cards for minors

Amex pilots biometrics in online checkout

Pie Insurance appoints Audra Foglietta as chief financial officer

Monzo picks Cash App vet Conor Walsh for US CEO

Folsom-based EV Life launches electric car loan to lower monthly payments

CLEAR launches reusable KYC solution

Funding and M&A

As seen in TechCrunch

Open banking led to a fintech boom — as Brite raises $60M, account-to-account payment grows

Recapitalization,
</item 41>

<item 42>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
And so if they don’t have drivers, they don’t make money.”

Many drivers install their own dash cams to record trips, usually as backup evidence for insurance claims or to defend themselves against unfair deactivations
from Uber’s platform. Uber is also piloting a new video recording feature for drivers that allows them to record video on their smartphones. But in those cases,
the driver can decide what and when to record, and when to share that data.

Other demands

The survivors in the joined lawsuit also allege that Uber’s “fast and shallow background checks” are substandard and designed to make it as easy as possible for
drivers to sign up quickly. Uber uses third-party companies like Checkr and Appriss to do background checks, which Sergio Avedian, senior contributor at The
Rideshare Guy, says “are at best watered down and not guaranteed of bad apples from falling through the cracks.”

The lawsuit calls on Uber to also include fingerprinting, which would run prospective drivers through FBI databases.
</item 42>

<item 43>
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
</item 43>

<item 44>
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
</item 44>

<item 45>
More than 80 lawsuits alleging Uber failed to prevent driver sexual assaults have been consolidated for federal pretrial proceedings. Survivors seek mandatory
in-car cameras, fingerprint-based FBI checks, driver training, zero tolerance, and better complaint monitoring. Uber cites privacy and fairness concerns around
surveillance and fingerprinting; it has introduced app safety tools, audio recording, and PIN checks. Plaintiffs say app tools fail when riders can’t use
phones. Uber’s reports show a 38% decline in assault rates, but rape
</item 45>

<item 46>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Tesla’s shares, which are priced more as a tech stock than as an automaker’s stock, were down after Q3 earnings. Investors were clearly feeling skittish after
Tesla reported a gross margin of 17.9%, down from 25.1% in the same period last year. That’s also down from Q2’s margins of 18.2%. As a result, profits fell 44%
to $1.85 billion in Q3 from the same year-ago period.

Investors see the falling margins and Tesla’s price cuts as proof that demand is lessening for the vehicles as other EVs take market share and rising interest
rates make it difficult for many buyers to afford big ticket purchases. The company also reported that solar deployments slipped 48% in Q3 from the same period
last year. But the company made up for it by pulling in a 90% spike in energy storage deployments.

Tesla also gave some updates about its long-delayed Cybertruck.
</item 46>

<item 47>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
The question is whether Uber believes in the long-term income potential of freight.

So what?

When discussing Uber’s results internally, our vibe was that it is a very profitable and healthy company today, albeit one that is not growing as fast as the
market had hoped. The fact that Uber’s share price is up as we write this indicates that investors are content thus far to excuse the small Q3 misses and keep
their eyes more focused on its year-over-year improvements and forward guidance. More when we get Lyft’s numbers.
</item 47>

<item 48>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Judge Charles Breyer in the Northern District of California will preside over pretrial hearings. This will be the first time a federal judge is able to make
decisions for a large amount of these cases, which will streamline the proceedings. Breyer may preside over the trials depending on whether the parties agree.
If the parties do not agree to have Judge Breyer preside of the case for trial, the cases go back to their home jurisdiction for trial.

Another consolidated lawsuit has also been filed against Uber in California, but it only covers survivors in that state.

Uber has attempted, through several filings for motions to dismiss, to stop the consolidation of these cases. It argues that the company did not owe a duty to
the plaintiffs to protect against criminal conduct. Lawyers representing the survivors will have to prove that Uber owed a duty of care to passengers, including
the duty of taking reasonable precautions to ensure their safety.

The pretrial matters, including witness and expert depositions and document discovery, will be heard by Judge Charles Breyer.
</item 48>

<item 49>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
After reporting, shares of Uber are up 1.6% in trading, after an up-and-down morning of shares exchange.

Against a backdrop of macroeconomic uncertainty, the former startup darling’s results can be viewed as an indication that its business model has matured and is
now in a stable, profitable and cash-generating position. On the other hand, under-performing demand results from a company as global as Uber could indicate
that consumer spend is coming in lighter than anticipated.

For startups in the transport and on-demand sectors, Uber’s earnings are a regular informational zeitgeist. So let’s work to understand where Uber’s revenue
came from in the third quarter, and how each of its top-line sources converted — or not — to bottom-line results.

Where did the money come from?

In the third quarter, Uber saw total bookings rise from $29.1 billion to $35.3 billion, a gain of around 21%.
</item 49>

<item 50>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
The number of incidents increased in the categories of nonconsensual kissing, nonconsensual touching and nonconsensual penetration, or rape, between 2017 and
2019.

The total number of rape incidents also rose from 2017 to 2019. And while the number of reported rapes dropped in 2020, the rate has remained the same since
2017. In other words, there has not been an improvement in the rate of rapes on the platform.

Sexual assaults are an ongoing problem for Uber

Uber has been sued numerous times over the past few years by passengers who claim they were sexually assaulted during a ride. Lyft has faced similar lawsuits
and accusations.

Under Uber’s terms of use, class action lawsuits can’t be filed against the company in cases of sexual assault, so each case has to be heard individually. This
has prevented survivors from advocating for themselves collectively.

Judge Charles Breyer in the Northern District of California will preside over pretrial hearings.
</item 50>
=== END ITEM id=387e1d90dc689648 ===
