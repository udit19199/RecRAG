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

=== ITEM id=97fd2e7ed4c7ac55 ===
Gold sentences and facts:
Sentence 0: In the third quarter, Uber generated $394 million in operating income and $219 million worth of net income.
  Fact 0.0: In the third quarter, Uber generated $394 million in operating income.
  Fact 0.1: In the third quarter, Uber generated $219 million worth of net income.
Sentence 1: The ride-hail company claims that the rate of sexual assault reported on the app decreased 38% between its first and second reports.
  Fact 1.0: The ride-hail company claims that the rate of sexual assault reported on the app decreased 38%.
  Fact 1.1: The 38% decrease was between the ride-hail company's first and second reports.

Retrieved items:
<item 1>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Nike shares rose about 8% in extended trading Thursday.

The retailer maintained its full-year guidance of revenue growth in the mid-single digits and gross margin expansion of 1.4 to 1.6 percentage points.

"We're closely monitoring the operating environment, including foreign currency exchange rates, consumer demand over the holiday season, and our second half
wholesale order book," said finance chief Matthew Friend on a call with analysts.

"We are cautiously planning for modest markdown improvements for the balance of the year, given the promotional environment," he added.

For the second quarter, Nike expects revenue growth to be up slightly versus the prior year and gross margins to grow by about 1 percentage point versus the
prior year.

Investors have been laser focused on Nike's recovery in China, its relationship with its wholesale partners and how the resumption of student loan payments will
impact sales.

They're also keen to see Nike's margins recover after bloated inventories, high promotions and supply chain woes contributed to lower profits over the last few
quarters.
</item 1>

<item 2>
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
</item 2>

<item 3>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
A social social network network: Lauren reports that a former TikTok employee is building a social app for content creators to network and “spill the tea,” so
creators can help each other out making better, more engaging content.

X may go ad-free?: It appears that X (formerly Twitter) is testing three tiers of its Premium service, its CEO says. Under the hood, code shows one tier may be
ad-free. If it’s also troll free, please take my money right now.

Top reads on TechCrunch this week

A lot of amazing news on the site this week, but if we go by the raw numbers, here are the most popular stories — the ones that I didn’t already cover above,
that is.

Passwords? We don’t need no steenkin’ passwords: Passkeys are a phishing-resistant alternative to passwords that allow users to sign in to accounts using the
same biometrics or PINs they use to unlock their devices or with a physical security key. Google is now making it the default sign-in method for all users.
</item 3>

<item 4>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Undoubtedly, those numbers are all going to be significantly lower this year, not least because the disruptions of this war are coming directly on the heels of
a major protest movement.

The tech industry led opposition to the government’s bid for judicial reform. Even before the fighting started, it was voting with its feet, and some companies
and investors are already refusing to do business in the country with the prospect of the reforms getting pushed through. (That effort, in turn, has been
brought to a halt: People on the two sides of that debate are now standing together for what they see as the significantly bigger fight and threat.)

Even before last weekend’s assault, startup investment in Israel was way down from the prior year. As TechCrunch’s Anna Heim reported in July, “With a
provisional tally of $3.2 billion for the first half of the year, funding activity in Israel dropped by 73% compared to the same period in 2022, IVC data
shows.” Other countries and regions have reported similar declines in their private-market capital flows this year.
</item 4>

<item 5>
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
</item 5>

<item 6>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
The combined impact of those two items was 8 percentage points of growth.

The profit perspective

From bookings to revenues to profits: How did the main portions of Uber’s business generate black ink?

Turning to what Uber calls “segment adjusted EBITDA,” it’s not hard to see how the company managed to rack up more income in its most recent quarter.
Ride-hailing adjusted profit rose to $1.29 billion, up 43% from $898 million in the year-ago quarter, while delivery saw its own profitability skyrocket from
$181 million in Q3 2022 to $413 million in its most recent fiscal period.

Uber did spend more during Q3 2023 when compared to its Q3 2022 result, but the 5% gain in “Corporate G&A and Platform R&D” costs to $595 million was far less
than the gains we saw above. So, Uber’s adjusted EBITDA rose from $516 million in aggregate to $1.09 billion in the third quarter of this year.
</item 6>

<item 7>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
After reporting, shares of Uber are up 1.6% in trading, after an up-and-down morning of shares exchange.

Against a backdrop of macroeconomic uncertainty, the former startup darling’s results can be viewed as an indication that its business model has matured and is
now in a stable, profitable and cash-generating position. On the other hand, under-performing demand results from a company as global as Uber could indicate
that consumer spend is coming in lighter than anticipated.

For startups in the transport and on-demand sectors, Uber’s earnings are a regular informational zeitgeist. So let’s work to understand where Uber’s revenue
came from in the third quarter, and how each of its top-line sources converted — or not — to bottom-line results.

Where did the money come from?

In the third quarter, Uber saw total bookings rise from $29.1 billion to $35.3 billion, a gain of around 21%.
</item 7>

<item 8>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
And now we’re able to expand that reach to a much broader set of advertisers and serve the needs of both the affiliate marketing end of sponsorships, which is
more of a performance model, as well as more of the top of the funnel, where you’re looking for more brand awareness.

Obviously a lot of this discord among Twitch’s community also comes at a time when other streaming platforms like YouTube or Kick are starting to take off, and
enticing streamers with better revenue splits. A common complaint that I’ve heard is that bigger streamers are going to be making money wherever they are, but
smaller streamers who have less of an audience don’t qualify for Partner Plus will get a better deal at YouTube or Kick than at Twitch. What is Twitch doing to
keep those streamers?

There are a couple of things that I’ll point out.
</item 8>

<item 9>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
But 40 Wall Street has its own unique problems. Tenant departures meant occupancy slid to 77 per cent in June, down from 98 per cent in 2015. Its net operating
income is only 61 per cent of what was projected by underwriters. Loading “There’s not a lot of leasing velocity down there,” said Albert Sultan, a broker at
Kassin Sabbagh Realty. The financial district used to offer a lower cost for tenants, but with Midtown rents declining, “there’s no reason to go downtown.” The
property is also subject to a ground lease that resets in 2032 at either 6 per cent of the land value or 85 per cent of its rent in the prior year. Based on
current rent, that means the ground lease would jump to $US30 million from about $US2.6 million now.
</item 9>

<item 10>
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
</item 10>

<item 11>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
: Shield AI, a startup specializing in autonomous flying systems for the U.S. military, has raised $200 million in a new funding round, reaching a valuation of
$2.7 billion.

Eero grows up, with best-in-class Wi-Fi: Amazon’s Eero has launched its most advanced mesh Wi-Fi router yet, the Eero Max 7.

Boksing claver: Danish startup Soundboks released its fourth-generation Bluetooth speaker that has been a hit in Europe’s festival scene but has yet to gain a
strong foothold in the U.S. market.

Highs and lows in the world of startups

The current bear market in cloud stocks has led to a reversal of revenue multiples from earlier this year, making it difficult for late-stage startups to accrue
value, Alex writes on TC+. However, early-stage startups that are growing rapidly may still be able to raise funds and demand for a better valuation. The trend
points toward a favorable environment for startups prioritizing growth over cash preservation.
</item 11>

<item 12>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The trend points toward a favorable environment for startups prioritizing growth over cash preservation.

At the same time, we wouldn’t be surprised if WeWork ends up filing for bankruptcy (TC+). The company has been grappling with significant challenges. WeWork’s
stock hit a new low, dropping over 47% after hours to just $1.21, which brings the company’s market cap down to a mere $121 million. This is a drastic fall from
the $47 billion valuation it achieved after its SoftBank-led Series H round in early 2019.

Hope for the best, prepare for the worst: Startup co-founders don’t always make it, and in her fantastic TC+ piece, Rebecca explores what you can do to prepare
today, should a co-founder breakup be on your startup journey’s path.

Bumper banking backing in Brazil: Brazilian startup QI Tech, a banking-as-a-service platform, has raised $200 million in a Series B funding round, marking the
largest raise in Brazil this year across all sectors.
</item 12>

<item 13>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
The rear-wheel version — which, reminder isn’t available until 2025 — starts at $60,990. The all-wheel drive version has a $79,990 starting price and the
Cyberbeast comes in just shy of $100,000.

The federal tax credit for EVs has a number of eligibility requirements including price. Under current rules, the trucks and SUVs priced above $80,000 don’t
qualify for the $7,500 credit.

Can I resell my Cybertruck?

Tesla indeed threatened to punish early Cybertruck resellers, but it seemed to walk back its previously published rules in a November 2023 update to its U.S.
order agreement page. The rules once stated that Cybertruck customers couldn’t sell their vehicles during their first year of ownership without permission from
Tesla. The rules also said the company would seek $50,000 in damages from early resellers. But such language is gone from that particular page, at least for
now.
</item 13>

<item 14>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
It was written in Python; the upshot was that it added two columns to the account database; the relevant one for our purposes was “allow_negative.” This was a
toggle that, when it was on, let the account go negative. The feature was turned on the same day in a second set of code that also had Singh’s username on it.
Wang said he supervised.

That same day, Bankman-Fried tweeted, “Alameda is a liquidity provider on FTX, but their account is just like everyone else’s.” The tweet was, of course, shown
in court. Never tweet.

It was a tough day for the jury

At first, Bankman-Fried said the change was to pay for expenses for the FTT token, which was issued by FTX, Wang said. (Wang described the FTT token as being
“sort of equity” in FTX, which I think some crypto lawyers would dispute but would probably make the SEC happy.)
</item 14>

<item 15>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
The search-engine giant has outperformed the broader market index with a 55% growth rate this year, surpassing the S&P 500's 12%.

Following the tech behemoth's upbeat Q2 results, investment firm Bank of America said it is expecting "favorable" headlines, due in part to strength in YouTube,
search, and artificial intelligence.

Just a few days before the earnings report, Seeking Alpha's Quant Rating system changed its view from Strong Buy to Hold, while Wall Street analysts maintained
a bullish view on the stock, giving it a Strong Buy rating.

Consensus EPS Estimates: $1.45

Consensus Revenue Estimates: $75.73B

Earnings Insight: Google has topped EPS expectations in 4 of the past 8 quarters, beating revenue estimates in 5 of those reports.

Microsoft (MSFT)

Joining Alphabet on Tuesday, Microsoft (MSFT) is also set to report its Q4 performance after the closing bell.
</item 15>

<item 16>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
📣 We’re updating how we calculate progress toward the Partner Plus program. To recognize deeper support from your community, Tier 1, 2, and 3 subs will earn you
1, 2, and 6 points respectively towards qualifying for the program. pic.twitter.com/HdOiLvg3qC — Twitch Support (@TwitchSupport) August 28, 2023

Twitch also walked back its policy restricting embedded ads and other sponsored content, following fallout from streamers who depend on branded content as the
bulk of their income.

The company’s CEO Dan Clancy, who took over earlier this year, has prioritized engaging with Twitch streamers, and involving their perspectives in policy
changes going forward. The company’s receptiveness to community feedback has marginally lessened animosity from its streamers, and community sentiment toward
Twitch at this year’s TwitchCon in Las Vegas was significantly more positive than it was last year.
</item 16>

<item 17>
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
</item 17>

<item 18>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Welcome to Startups Weekly. Sign up here to get it in your inbox every Friday.

A few months ago, Alexis Ohanian, the co-founder of Reddit, tweeted that if he could go back in time and do one thing differently when he was building Reddit,
he would have spent significantly less time attending events. Personally I have a different experience — I always regret getting on a plane (or in an Uber, for
that matter) to go to an event. However, as I’m traveling back, I’ve never regretted it: There’s always something magical that comes out of going to an event,
in my experience.

Our TC+ team is not interested in anecdotes, however: neither mine nor Alexis’. So, like the data-driven journalists they are, they surveyed more than 50
founders, trying to figure out whether attending events still makes sense in 2023.

Spoiler alert: There isn’t a real consensus, but there are some really good pros and cons.
</item 18>

<item 19>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
California-based EV startup Pebble unveiled a prototype of its flagship all-electric travel trailer. The $100,000 EV is designed to support a digital nomad
looking to get lost in the wilderness — it can live off-grid for seven days.

Commercial EV startup REE Automotive has reported an order book that now totals $25 million for its modular battery EV platforms, dedicated to B2B customers.

About 10,000 of Rivian’s all-electric vans are delivering packages throughout the U.S. for Amazon.

Tesla has urged the Biden administration to adopt stricter fuel economy standards than the NHTSA has proposed. Most other automakers have already said the
NHTSA’s proposal was unfeasible, so Tesla’s call on regulators to double down seems to be yet another way the EV maker can one-up its competitors.

Toyota has also joined the NACS bandwagon. The automaker will build certain Toyota and Lexus vehicles from 2025 onward with an NACS port.
</item 19>

<item 20>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
Now, onto the roundup!

A window into Google’s most popular search queries

Judge Amit Mehta ruled to make a list public that provides a glimpse of which search terms make Google the most money. The list of popular search terms ordered
by revenue includes 20 terms that were lucrative for the week of September 22, 2018. Information like revenue per search term, how many queries each of those
terms got, along with a separate list of popular search terms ordered by queries (not revenue), were all redacted. The list we can see is as follows:

iPhone 8

iPhone 8 plus

Auto insurance

Car insurance

Cheap flights

Car insurance quotes

DirecTV

Online colleges

AT&T

Hulu

iPhone

Uber

Spectrum

Comcast

Xfinity

Insurance quotes

Free credit report

Cheap car insurance

AARP

LifeLock

There is, in reality, little surprise here.
</item 20>

<item 21>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
During the quarter, Nike's gross margin fell about 0.1 percentage points to 44.2%, but it was higher than the 43.7% analysts had expected, according to
StreetAccount. The company attributed the gross margin drop to higher product costs and currency exchange rates, but those trends were offset by price
increases, which contributed to the earnings beat.

Sales in China grew by 5% compared to the year-ago period to $1.7 billion, which fell short of the $1.8 billion analysts had expected, according to
StreetAccount.

During the previous quarter ended May 31, Nike saw China sales jump 16% compared to the year-ago period. But the numbers were against easy comparisons because
the region was still under Covid-related lockdown orders during the prior year.

While Nike remains bullish on China, the region's economic recovery has so far been a mixed bag.
</item 21>

<item 22>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
as an important early step in its plans for an initial public offering, a Klarna spokesperson tells TechCrunch+.

The unicorn’s legacy isn’t over: It’s been 10 years since Cowboy Ventures’ founder Aileen Lee coined an incredibly catchy nickname for what were very rare
startups at the time: Unicorns. TechCrunch+ spoke with Lee about how she feels about the term 10 years later, now that her venture firm is also a decade old.
</item 22>

<item 23>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
Except, uh, he also said this: FTX “didn’t have a chief risk officer, which became an issue when the storm hit.”

I couldn’t stop thinking about the missing risk officer

The problem with this metaphor is that if FTX was a plane, it was a plane flying with a key component missing — namely, the risk officer, an executive whose job
it is to, well, manage risk. This is sort of an important thing, as risks can be anything from reputational to regulatory to financial.

FTX was named such as it was because it was a futures exchange, which, to borrow a phrase from Bloomberg’s Matt Levine, “sits between the winners and losers of
bets.” That means FTX can’t pay out what it owes the winners unless the losers pay up. Risk management is a crucial part of the business; risk officers exist to
identify business’ potential risks, monitor, and mitigate them. This is to say nothing of the regulatory risks around crypto.
</item 23>

<item 24>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Battery-boosting software tech: Tim covers Breathe Battery Technologies, a startup that’s developed a bit of software that can be slipped into just about any
lithium-ion battery in use today — endowing it with either faster charging speeds or greater longevity.

What lies beyond ChatGPT: Anna surveyed 10 investors about the future of AI and what they believe might be the next big thing. Among other topics, they touched
on where startups still stand a chance, where oligopoly dynamics and first-mover advantages are shaping up and the value of proprietary data.
</item 24>

<item 25>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
But costs are only one area where we have unanswered questions. We are also incredibly curious about how startups should approach building tools for AI
technologies, how defensible startup-focused AI work will prove, and how upstart tech companies should charge for AI-powered tooling.

With the amount of capital flowing to startups working with and building AI today, it’s critical that we understand the market as best we can. So we asked a
number of venture capitalists who are active in the AI investing space to walk us through what they are seeing in the market today.

What we learned from the investing side of the house was useful. Rick Grinnell, founder and managing partner at Glasswing Ventures, said that within the new AI
tech stack, “most of the opportunity lies in the application layer,” where “the best applications will harness their in-house expertise to build specialized
middle-layer tooling and blend them with the appropriate foundational models.”
</item 25>

<item 26>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
I have to wonder if those decisions to change these policies were in response to competition from other platforms.

I would say it this way: I think they are an acknowledgement, and maybe a closer connectivity to the community via Dan specifically. I credit Dan in his short
time as CEO to really make some big, hard decisions. Both the launch of Partner Plus, as well as simulcasting, the embed stuff we talked about in the keynote —
these are three things that I think are very much an acknowledgement of the feedback from the community. We’ve made that change, so I wouldn’t call it out of
competitive pressures. I would call it out of focus on the community.
</item 26>

<item 27>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
PayPal’s fees are, however, driven by the costs imposed upon them by the dominant card schemes, Visa, Mastercard and American Express. So, we can expect PayPal
will respond to this suit by arguing that it is as much of a price taker as the merchants themselves, and that the terms imposed upon it by the card schemes
drive some of its anti-steering rules.”

PayPal did not respond to requests for comment. — Mary Ann

Bolt CEO gets frank about SEC probe

Bolt Financial CEO Maju Kuruvilla told me in an interview that the one-click checkout company is putting a recent U.S. Securities and Exchange Commission probe
behind it and is moving on.

“It obviously is a very, very involved process, but we’re really happy to put that behind us,” Kuruvilla told TechCrunch.
</item 27>

<item 28>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
Uber reported third-quarter earnings on Tuesday that show a profitable ride-hail and delivery company that’s chugging along in spite of slowing growth in some
sectors.

The company reported revenue of $9.3 billion, an 11% increase year over year. Investors had expected Uber to report revenues of around $9.5 billion (FactSet,
Refinitiv), meaning that despite the company’s growth, it fell short of estimates. Turning to profitability, Uber reported net income of $221 million in the
third quarter, or 10 cents per share, compared with a net loss of $1.2 billion, or 61 cents per share, in the same quarter last year. Again, the company fell
short of expectations that it would generate 12 cents in per-share profit.

Looking ahead, Uber anticipates gross bookings of $36.5 billion to $37.5 billion, up just 6% at the top-end from its Q3 result.
</item 28>

<item 29>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Mike Butcher, Frederic Lardinois, Anna Heim and Kyle Wiggers also contributed to this report.
</item 29>

<item 30>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
—

November 18

“Not … in response to malfeasance”

In an internal memo obtained by Axios sent Saturday morning, OpenAI COO Brad Lightcap said yesterday’s announcement “took [the management team] by surprise” and
that management had had “multiple conversations with the board to try to better understand the reasons and process behind their decision.” Discussions were
ongoing as of Saturday morning, per the memo.

“We can say definitively that the board’s decision was not made in response to malfeasance or anything related to our financial, business, safety, or
security/privacy practices,” Lightcap added. “This was a breakdown in communication between Sam and the board … We still share your concerns about how the
process has been handled, are working to resolve the situation, and will provide updates as we’re able.”

OpenAI’s funding in jeopardy

The planned sale of OpenAI employee shares that would value the startup at about $86 billion could be in jeopardy.
</item 30>

<item 31>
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
</item 31>

<item 32>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Judge Charles Breyer in the Northern District of California will preside over pretrial hearings. This will be the first time a federal judge is able to make
decisions for a large amount of these cases, which will streamline the proceedings. Breyer may preside over the trials depending on whether the parties agree.
If the parties do not agree to have Judge Breyer preside of the case for trial, the cases go back to their home jurisdiction for trial.

Another consolidated lawsuit has also been filed against Uber in California, but it only covers survivors in that state.

Uber has attempted, through several filings for motions to dismiss, to stop the consolidation of these cases. It argues that the company did not owe a duty to
the plaintiffs to protect against criminal conduct. Lawyers representing the survivors will have to prove that Uber owed a duty of care to passengers, including
the duty of taking reasonable precautions to ensure their safety.

The pretrial matters, including witness and expert depositions and document discovery, will be heard by Judge Charles Breyer.
</item 32>

<item 33>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
More from the US v Google trial: Vertical search, pre-installs and the case of Firefox/Yahoo

We’re nearly two months into the Justice Department’s landmark antitrust case against Google — one of the biggest fights in tech antitrust since the U.S. took
Microsoft to trial in the 1990s — and the revelations just keep getting juicier.

In our last roundup, we learned how Google spent $26.3 billion in 2021 making itself the default search engine across platforms and how Google tried to have
Chrome preinstalled on iPhones. Over the past couple of weeks, more of the inner workings of Google has come to light, including some of the search engine’s
most lucrative search queries, what the revenue-share agreements between Google and Android OEMs look like and why Expedia has a bone to pick with Google.

Before we go into some of these tidbits…

Why the Google vs. U.S.
</item 33>

<item 34>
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
</item 34>

<item 35>
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
This is Hot Pod, The Verge’s newsletter about podcasting and the audio industry. Sign up here for more.

In pursuit of profit, Spotify looks to AI rather than original content for its podcasting future

Spotify shareholders are thrilled with the company reporting an operating profit for the first time in a year, sending the stock up nearly 10 percent on the
news. The revenue bump was in large part due to the streamer’s $1 price increase earlier this year, but executives also pointed to the downsizing of the podcast
operation — which included hundreds of layoffs and the dissolution of Gimlet and Parcast — as a contributing factor. The adage that “content is king” no longer
applies, with Spotify increasingly focusing on tools that will scale the business rather than content that will attract listeners.

In a call with investors, CFO Paul Vogel said that after being a real “drag” on profit margins in the past, podcasting will soon break even and turn toward
profitability. CEO Daniel Ek echoed that sentiment.
</item 35>

<item 36>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
While we have lots of details it’s still unclear if the Cybertruck will kick off the vehicle’s journey toward success, or failure.

What is the Cybertruck?

The Cybertruck is a steel-clad electric pickup truck made by Tesla. According to Musk, the vehicle measures fewer than 19 feet long and features a bed longer
than six feet. It has four doors and room for six adults.

Tesla shared Cybertruck specs in 2019, promising three variants of the vehicle. That included a $39,900 single-motor version with rear-wheel drive and a
250-mile range. But this was eons ago, figuratively speaking. At least one variant is reported to weigh about as much as a Hummer.

Tesla is planning to offer three variants of the Cybertruck, but the prices, range and other specs have changed since 2019.
</item 36>

<item 37>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
Let’s say I am the owner of a hedge fund, and one fine June day, my employees come to me and say, “Hey, Liz, we have an accounting problem. We are missing
several billion dollars.” How would I react?

I have been wondering this since Danielle Sassoon walked Sam Bankman-Fried through his reaction to the FTX software bug fixed by Adam Yedidia. In my case, there
would probably be shouting? Like, a lot of shouting. I would also probably have my assistant figure out which law enforcement agency to call immediately.
Misplacing $900 million is a five-alarm fire even for Citibank; misplacing several billion is kicking over a lantern in Chicago in 1871.

Obviously, this is not how Bankman-Fried reacted to the software bug that overestimated the amount Alameda owed to FTX by about $8 billion. Nor is it how he
reacted to finding out that even after fixing the bug, Alameda still owed FTX about $8 billion.
</item 37>

<item 38>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 38>

<item 39>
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
</item 39>

<item 40>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Any other metric could be wrong and misleading.

For example, price by revenue or price by EBITDA is incorrect. Why? How do you differentiate between two companies A and B — both having same market cap of ₹100
and similar in all means except for debt levels — same revenue (₹100) and same gross margin and same EBITDA margins of 20 per cent and thus same EBITDA of ₹20.
But A has zero debt, while B has debt of ₹10. Since revenue or sales and EBITDA are same, if you do a market cap/revenue or Price /Sales, or marketcap/EBITDA,
both companies will have the same valuation.

However, let’s assume depreciation is ₹10, interest cost is 10 per cent and taxes are zero. This means the net profit of A is ₹10, while that of B is ₹9.
</item 40>

<item 41>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 41>

<item 42>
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
</item 42>

<item 43>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
60 Minutes got rightly community noted here. How is it that SBF is _still_ getting super positive media coverage when the media has nothing good to say about
the founders that have actually created things and brought value into the world? https://t.co/VPV1ORVHqf — tobi lutke (@tobi) October 2, 2023

The germination of “Going Infinite” sounds as unlikely as the story of SBF himself.

In an interview broadcast yesterday on 60 Minutes, Lewis, the famed chronicler of financial adventure and misadventure — his books include “Liar’s Poker,”
“Moneyball” and “The Big Short” — said that he didn’t set out to write a book about SBF. Rather, Lewis claims he was introduced to him in early 2021 by a friend
who wanted to back FTX. Before any financial commitment, that friend asked Lewis to meet the young billionaire — both lived in Berkeley — to “evaluate his
character.”
</item 43>

<item 44>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Reminder that you can drop us a note at tips@techcrunch.com. If you prefer to remain anonymous, click here to contact us, which includes SecureDrop
(instructions here) and various encrypted messaging apps.

Micromobbin’

This week was the trade show Micromobility America. Here are some of the best bits that came out of it:

Bird is now doing e-bikes again? But instead of the VanMoof knockoff of previous years, Bird has partnered with TradeHubb, an e-bike supplier, and Spring, a
strategic retail growth company, to launch the bike. You might recall that Bird last year ditched its retail bike offering to focus on shared rides in an
attempt to reach profitability. The struggling company was also recently delisted from the stock market. Who knows what’s going on behind the scenes? I tried
reaching out to learn more, but no response. If you have a tip, hit me up!
</item 44>

<item 45>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
"We have the right level of redundancies and business continuity plans in place around the world," Hollenbeck said. "So we're okay."
</item 45>

<item 46>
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
</item 46>

<item 47>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
It has evolved into working in humanitarian aid, delivering emergency food supplies to people in need in Afghanistan and Turkey.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Another superconductor disappointment: Tim writes that a new, supposedly room-temperature superconducting material isn’t what the scientific community hoped it
would be. With the Nature-published paper detailing the material facing retraction, the odds of researchers discovering a room-temperature superconductor are
looking even longer.

Klarna inches toward an IPO: Mary Ann and Alex write that Swedish fintech Klarna is taking steps toward an eventual IPO. The company has initiated a process for
a legal entity restructuring to set up a holding company in the U.K.
</item 47>

<item 48>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
WeWork goes bust: As predicted, flexible office-space firm WeWork has filed for Chapter 11 bankruptcy protection, listing over $18.6 billion of debt in a
remarkable collapse for the once high-flying startup co-founded by Adam Neumann and bankrolled by SoftBank, BlackRock and Goldman Sachs.

Slack’s loss, Bumble’s gain: Dating app Bumble announced a doozy this week: It’s replacing founder CEO Whitney Wolfe Herd with Slack CEO Lidiane Jones. Jones
only started as CEO at Slack last year, stepping in for another founder CEO, Stewart Butterfield. Ron and Sarah write that — while Bumble now has a clear line
of succession — the move leaves Slack in a bit of a pickle.

Arrival fails to deliver: Arrival set out eight years ago to make electric vehicle production “radically more efficient.”
</item 48>

<item 49>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
She claimed X was seeing 500 million posts per day on the platform. So who’s right? Beats us.

Former NSA director’s startup shutters: IronNet, a once-promising cybersecurity startup founded by a former NSA director, has shuttered and laid off its
remaining staff following its collapse. The Virginia-based IronNet was founded in 2014 by retired four-star general Keith Alexander and had raised more than
$400 million in funding. But IronNet failed to gain traction after going public in August 2021, and its stock price continued to steeply decline in the wake of
an initial spike.

Audio

On the hunt for a new podcast to listen to while you work out, do the dishes or rake the leaves (now that fall’s arrived)? Look no further than TechCrunch’s
roster, which covers the world of startups, the blockchain and more.
</item 49>

<item 50>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
When he was evaluating the exchange, he thought the sheer volume of users was important, too — at the time, FTX was among the top three biggest exchanges. Plus,
major VC firms had invested, and “they don’t commit hundreds of millions without doing due diligence, checking the books, the accountancy of the firm, going
through several compliance process[es], so that was a vote of confidence for me,” Juilliard said. (Evidently he had not paid attention to the Elizabeth Holmes
trial.)

He also noted FTX’s glossy ads — featuring Gisele Bündchen, for instance — suggested a very high budget. It wouldn’t make sense to spend that much money unless
FTX had very strong financials, Juilliard figured. He opened an account, transferred in both regular money and cryptocurrency, and used the exchange to execute
his plan: buying Bitcoin to sell back in five to ten years at higher prices.
</item 50>

<item 51>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Then a bigger one. Then an effectively limitless one.

Ellison testified to something similar, choking back tears: “When I started working at Alameda, I don’t think I would have believed you if you told me I would
be sending false balance sheets to our lenders or taking customer money, but over time, it was something I became more comfortable with.”

Ellison’s tenure as CEO of Alameda Research was an exercise in optics, she testified. Alameda Research was, by then, FTX’s sin-eater. When FTX took a loss in
the hundreds of million dollars because a trader had exploited its system, Wang moved that loss onto Alameda’s balance sheet. FTX’s “insurance fund,” meant to
keep traders from getting stuck with other traders’ losses, was totally made up — Alameda simply picked up the tab.

Even that wasn’t good enough.
</item 51>

<item 52>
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
</item 52>

<item 53>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Equity multiples

If you check the balance sheet of any company, the liabilities side is primarily made up of two line items — shareholder funds and borrowings. To the contrary,
a Profit and Loss statement has many line items — starting with revenue, followed by variable costs and then fixed costs and taxes. The only claim that equity
shareholders have for distribution or for appropriation amongst themselves is what is left after paying the taxes — net profit.

So, if you are doing relative valuation based on equity multiples, it is important to ensure you divide the equity – ie price per share or market cap of the
company by line items that apply to equity shareholders.

Based on this, there are only 3 items that can be attributed to equity shareholders — net profit from P&L statement, book value or shareholder funds from the
Balance Sheet, and the free cash flows to equity (FCFE) from the cash flow statement. Any relative valuation multiples will be linked to these three items one
way or the other. Any other metric could be wrong and misleading.
</item 53>

<item 54>
SoftBank Corp takes 51% of Cubic Telecom for $513M to drive into the connected car world (TechCrunch, 2023-12-05T07:24:23+00:00)
Cubic plans to continue building more connectivity for vehicles, Sorohan said, but he added that the company’s infrastructure and partnerships can work in a
number of other verticals, such as the agricultural industry, where national and multinational companies are now using a multitude of connected tooling and
autonomous equipment in remote areas.

Cubic Telecom’s business goes back to before connected cars were a significant business — it actually appeared at TechCrunch’s first-ever Battlefield in 2007,
when it was focused more on helping consumers connect mobile phones to international networks when roaming. But it was its current focus on vehicles that
turbo-charged the business, attracting investment from the likes of Audi and Qualcomm.
</item 54>

<item 55>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
They soon realized that China had entered a new era, where the regulatory hurdles for running a startup have significantly heightened.

The year 2022 saw just $14.5 billion invested in Chinese companies by U.S.-headquartered VCs, compared to $45.4 billion the year before.

To launch an AI service in China, for example, a company needs to navigate a multitude of complications, which can include obtaining a license for its large
language model, seeking regulatory approval for its algorithms and implementing a costly censorship mechanism to comply with censorship requirements.

“You need to pick sides. You either focus on China or go overseas, otherwise, you end up doing double the workload but with a lot less funding secured from the
last two years,” said one of the five China-based VCs we interviewed for the story. We also spoke to six diaspora Chinese entrepreneurs. Due to the sensitivity
of the topic, all of them have asked to remain anonymous.

Some ambitious, well-funded AI startups want to target both sides.
</item 55>

<item 56>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
It is aiming to help any software play nice with ChatGPT and other LLM ecosystems.

What big eyes you have: Adobe continues to push for easier image editing, showing off its Project Stardust as a sneak preview of its next-gen AI photo editing
engine.

Holding back the tide: Creatives across industries are strategizing in a campaign that targets potential corporate abuse of AI technology. The conglomeration is
realistic about the ways that musicians and some other creatives could benefit on an individual level from automating parts of their work. The goal is that AI
tools “become ways for individual humans to make more money, work less, and compete with the corporations that exploit them.”

Tech you can touch

A while back I argued that Apple’s new AR headset is a game-changer for startups. It seems that’s likely the case at the high end. But more in the realm of
affordability, Meta Quest 3 takes a step closer to mainstream AR/VR, Brian reports.
</item 56>

<item 57>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
Other customers didn’t have the same privileges.

Alameda also allegedly kept FTX from looking bad by assuming some of its losses. In 2021, FTX was facing a “several hundred million dollar” loss from an exploit
in MobileCoin, Wang said. (This seems to have happened in April 2021, though Wang didn’t give a month.) Bankman-Fried directed him to have Alameda take it on
instead, because FTX’s balance sheets were visible to investors and Alameda’s weren’t.

Yesterday, Paradigm Capital’s Matt Huang showed us the balance sheets he received from Bankman-Fried. They didn’t include the loss, which should have been
included in the second quarter numbers he’d received — they showed $63 million in trading expenses and $63 million in “other expenses” in that quarter, and an
estimated profit of $732 million.

“FTX was not fine and assets were not fine.”

By 2022, Alameda’s negative balance on FTX was a cause for concern for Caroline Ellison, Singh, and Wang.
</item 57>

<item 58>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
That compared with the $3.51 billion analysts had expected. Sales in its Latin America and Asia Pacific unit came in 2% higher at $1.57 billion, just shy of the
$1.59 billion analysts had expected, according to StreetAccount.

The Converse brand, on the other hand, fell well short of expectations for a second quarter in a row. Sales came in at $588 million, down 9% compared to the
year-ago period. Analysts had expected sales to be about $660 million, according to StreetAccount.

Nike's direct channel, which includes its owned stores and its digital channel, led the retailer's growth during the quarter and was up 6% compared to the prior
year. In June, the company noticed that shoppers were shifting towards its stores over its digital channels, signaling consumers are getting closer to
pre-pandemic shopping habits.
</item 58>

<item 59>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
That in and of itself is probably still largely unexplored territory that will see a lot of change and maturing in the next few years. One key aspect there
might be cost monitoring as well since companies like OpenAI charge largely “by the token,” which is a very different metric than most cloud computing.

What can be done to ensure industry-specific startups that tune generative AI models for a specific niche will prove defensible?
</item 59>

<item 60>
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
</item 60>

<item 61>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Deal of the week

Kirsten here again! Convoy isn’t a traditional deal of the week, but its collapse sure got my attention.

The digital freight broker told employees this past week it was shutting down due to what executives described as a “massive freight recession.” It turns out
that disrupting the freight business is hard.

The abrupt closure, which wiped out investors, comes about 18 months since the Seattle-based company raised $260 million in fresh funding that pushed its
valuation to $3.8 billion.

I went back and read an interview TechCrunch conducted with Convoy co-founder and CEO Dan Lewis. A few things he said stuck out, namely what led him to start
the company in the first place.
</item 61>

<item 62>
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
</item 62>

<item 63>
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
</item 63>

<item 64>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
This is to say nothing of the regulatory risks around crypto.

As Cohen droned on about airplanes, I couldn’t stop thinking about the missing risk officer. Bringing it up, I thought, was a tremendous mistake. The
prosecution hadn’t mentioned it. Either Bankman-Fried is stupid — unlikely — or he deliberately didn’t hire a risk officer. Was he worried about what one might
find?

Sure, as Cohen put it, Bankman-Fried was a math nerd who didn’t party. That paints a picture of someone who’s pretty deliberate, particularly since he
immediately left MIT and went to work on Wall Street. If he had been a party-hardy trainwreck, I could see overlooking a risk officer in order to do another
line, or a supermodel, or something else important. Why was the defense bringing this up?

But as Cohen tried to tell me that FTX’s and Alameda’s business relationships were “reasonable under the circumstances,” the lack of risk officer kept elbowing
me in the ribs.
</item 64>

<item 65>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
The software development startup previously raised $35 million in a Series B funding in 2022.

Bill

Will cut around 15% of its workforce, the company announced December 5, and close its Sydney office to increase profitability.

CourseHero

Announced December 5 it eliminated 23 employees across engineering, operations and development.

Pivo

Shut down operations December 5. The Nigerian fintech startup previously raised $2 million in a seed round.

Twilio

Announced hundreds of job cuts December 4, amounting to 5% of the company’s workforce.

Spotify

Is eliminating about 1,500 jobs, the company announced December 4. This marks Spotify’s third round of layoffs this year.

Bending Spoons

Has laid off the entire staff of Filmic, the team behind popular video and photo-editing apps that Bending Spoons acquired in July.

November 2023

Zepz

Cut 30 roles November 30 after the fintech unicorn eliminated 26% of its workforce earlier this year.
</item 65>

<item 66>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 66>

<item 67>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 67>

<item 68>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
GitHub

Announced February 9, 10% of its staff will be impacted through the end of the company’s fiscal year. Before this announcement, which was first reported by
Fortune, GitHub had about 3,000 employees.

Yahoo

Announced on February 9, 20% of its staff, impacting 1,600 employees in its adtech business. Yahoo is the parent company to TechCrunch.

GitLab

Announced February 9 that it’s reducing its headcount by 7%. The round of redundancies will impact around 114 people, though that specific figure is dependent
on its actual headcount as of February 9.

Affirm

Announced on February 8 that it is reducing its staff by 19%, or about 500 employees, and shutting down its crypto unit.

Zoom

Announced the cut of 15% of its staff, or 1,300 people on February 7.
</item 68>

<item 69>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
We’re hopefully hearing from Yared directly later today and will update this more after that.

Updated to correct the amount raised in 2021 to $180 million, not $140 million; and to specify the number of customers and the total raised, after the numbers
were provided by the company post-publication.
</item 69>

<item 70>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
The tiny car in question? Project X, a concept built by the Foxconn-led Mobility in Harmony Consortium (MIH). The cute little EV is a three-seater; the spot in
the backseat where you’d normally seat a fourth person is taken up by two Gogoro battery pack slots.

At the event, MIH said it aims to sell 100,000 of the minicars per year in India, Thailand and Japan starting in 2025. The company will initially target fleet
operators and ride-hailing services rather than individual customers. MIH says Project X supports autonomous driving Levels 2 to 4 depending on the user’s
needs. The price isn’t yet fixed, but should top around $20,000.

It’s not clear if Gogoro’s swappable batteries will be used to power the vehicles going forward. After all, that would require Gogoro to set up a swapping
network in those regions.
</item 70>

<item 71>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
More here.

As reported by Manish Singh, “Indian unicorn fintech Slice is merging with North East Small Finance Bank after receiving the approval from the central bank, in
an extremely rare feat that has eluded many tech giants, top financial startups and tycoons for decades. Slice — which earlier offered credit card–like cards
and at peak issued over 400,000 cards in a month, more than any other fintech or bank — said the merger with the Guwahati-headquartered bank will allow the
combined entity to better serve their shared mission and reach more consumers who currently lack access to basic banking services.” More here.

“CRED grew its operating revenue by a staggering 255% to $168.1 million in the financial year ending March as the fintech startup, which garners an unusually
high level of attention, finds rising adoption of its lending and commerce offerings among India’s affluent individuals.
</item 71>

<item 72>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
But tracking these layoffs helps us to understand the impact on innovation, which companies are facing tough pressures and who is available to hire for the
businesses lucky to be growing right now. Unfortunately, it also serves as a reminder of the deeply human impact of layoffs and how risk profiles could evolve
from here.

Below you’ll find a comprehensive list of all the known layoffs in tech that have occurred in 2023, to be updated monthly. If you have a tip on a layoff,
contact us here. If you prefer to remain anonymous, you can contact us here.

The running total of layoffs for 2023 based on full months to date is 224,503, according to Layoffs.fyi. Tech layoffs conducted to date this year currently
exceed the total number of tech layoffs in 2022, according to the data in the tracker.

Data visualization by Miranda Halpern, created with Flourish

December 2023

ShareChat

Is cutting 15% of its workforce in a “strategic restructuring” effort for 2024.
</item 72>

<item 73>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Hundreds of women have filed lawsuits against Uber claiming the company hasn’t done enough to prevent instances of sexual assault by drivers. Now a panel of
judges has ruled that more than 80 cases can be consolidated into federal court.

The stakes are high for both parties with implications extending to future Uber riders and drivers. The outcome of the case could result in sweeping changes to
Uber’s platform, which plaintiffs argue will reduce sexual assault and also raise new concerns over privacy.

The upshot? Technology lies at the center of this very human story.

Uber has attempted to address sexual assaults by drivers — which the lawsuits claim Uber has known about since 2014 — through new safety features in its app,
like a 911 button and the ability to share location with a friend. Yet survivors, and their attorneys, say that response has been inadequate, and they’re
calling for better technological solutions like in-vehicle surveillance cameras.
</item 73>

<item 74>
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
</item 74>

<item 75>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
A substantial chunk had been spent on various investments, including in the celebrity-connected venture firm K5, trading firm Modulo (co-founded by one of
Bankman-Fried’s ex-girlfriends), and AI company Anthropic.

Another $413 million had gone directly to Bankman-Fried himself, through his wholly-owned company Paper Bird. “Outflows to insiders,” which suggested Singh’s
not-quite-loans were included, was $192 million; real estate was another $228 million; and the donations to Gabe Bankman-Fried’s Guarding Against Pandemics,
combined with the philanthropy from the FTX Foundation, totaled less than $40 million.

It is easy to lie with words and harder to lie with money.
</item 75>

<item 76>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Tesla also gave some updates about its long-delayed Cybertruck. Initial deliveries are set for an event at Giga Texas on November 30. Elon Musk noted that
scaling the Cybertruck will be hard and it will take 18 months before the pickup is profitable.

“I mean, we dug our own grave with Cybertruck,” said Musk.

The billionaire executive also said Giga Texas will be able to produce about 250,000 Cybertrucks a year starting in 2025. But let’s remember that Musk isn’t
great at making predictions. After all, he initially said the Cybertruck would be on the market by 2021. Expect some of these numbers to be pushed out, too.

Want to reach out with a tip, comment or complaint? Email Kirsten at kirsten.korosec@techcrunch.com or Rebecca at rebecca.techcrunch@gmail.com.

Reminder that you can drop us a note at tips@techcrunch.com.
</item 76>

<item 77>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
Certainly most of the R&D budget inside of Toyota is spent figuring out how to make the next car or maybe the car five years from now. But there’s this notion —
and I’m sure Hyundai shares this — that we’re at the once-in-a-century time for transformation in the car industry. Battery electric vehicles are much simpler
to make than cars have been in the past — no engine, no transmission, etc. So, we’re going to have to compete in a much fiercer way in cars. But also, can we
use the skills, the dreams and the hopes of the company to go beyond cars? TRI’s job is to actually think about [what’s] next. What’s next after cars, as well
as some fancy stuff on cars.”

For TRI, much of the “what’s next” focuses on supporting aging populations. The organization invests a good portion of its resources to building out technology
designed to help older people live more independently. That’s at the root of the research we shared from the institute last week.
</item 77>

<item 78>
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
</item 78>

<item 79>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Fate of US venture capital in China teeters on uncertainty Tech crackdown in China and US scrutiny drive some of these VCs to look abroad

On a weekday afternoon at Red Rock Coffee, the café known for spotting venture capitalists in Silicon Valley, one is likely to overhear a few conversations in
Mandarin. With China reopening its borders this spring following three years of COVID-19 restrictions, managers of U.S. funds in the country have been flocking
to the Bay Area. While these trips were routine before the pandemic, they have now taken on a fresh purpose of discovering deals beyond China.

USD-denominated funds in China have long been drawing inspiration from Silicon Valley startups, using them as benchmarks for investment targets back home. They
would seek out the equivalents of Facebook, Amazon and Uber on the other side of the Pacific Ocean and hope they become winners in the country’s largely
untapped internet market.

This dealmaking strategy of American funds in China has become less effective in the face of shifting global and domestic landscapes.
</item 79>

<item 80>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
FTX lied about how much money was in the backstop fund

In the process of liquidating, FTX would try to sell the collateral on the open market, but if it couldn’t finish, then backstop liquidity providers would step
in. These were market makers, including Alameda, which could be compensated for the losses they take from a “backstop fund,” Wang said.

But FTX lied about how much money was in the backstop fund, Wang said. In court we saw the code that generated the fake number published on the website: it took
the daily trading volume on FTX, multiplied it by a random number, divided it by a billion, and added it to the existing number displayed on the site. It had
nothing to do with the actual amount of money in the insurance fund.

And when there wasn’t enough money in the fund, money was moved there from Alameda’s accounts in order to pay the insurance out, Wang said.

In late 2019, Alameda had a negative balance on FTX.
</item 80>

<item 81>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
FTX was no Ponzi scheme. It was a “very innovative, successful company.” And the business practices between the two were reasonable, he argued, claiming that
Alameda acted legally as an FTX customer, payment processor, and market maker, or financial entity that acts as a trading partner for customers looking to buy
and sell cryptocurrencies.

In an analogy he employed throughout his opening statement, he said that “working at a startup is like building a plane as you’re flying it” and that businesses
sometimes fail. In fact, he specifically pointed the finger at Ellison, the former CEO of Alameda, who, he said, did not adequately protect her hedge fund from
the inherent risk of the crypto markets.

When the walls came closing in and the aforementioned plane approached the “eye of the storm,” Bankman-Fried did not act like someone who was guilty. Rather, he
was willing to give up his personal wealth to make customers whole, Cohen argued.
</item 81>

<item 82>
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
</item 82>

<item 83>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
Among EVs, vehicles with smaller batteries are generally better for the environment.

Stay tuned

We have a lot more questions and we expect Tesla to share more details during its November 30 delivery event. How does the Cybertruck compare to other Teslas?
What about electric pickups from the competition, including Ford or GMC? When will Tesla release the cheaper, single-motor Cybertruck variant it promised back
in 2019? Check back for updates as we learn more.
</item 83>

<item 84>
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
CEO Daniel Ek echoed that sentiment. “We’re constantly finding new ways to bring more efficiencies out of the business… We’ve seen some improvements, but you
should expect us to continue to look for more improvements going forward because that’s just our modus operandi.”

While Ek and Vogel really hammered that “efficiency” theme (according to my transcript, they said the word more than 30 times over the course of the 50-minute
call), what was left unsaid about podcasting spoke louder. In the past, they would excitedly tout how many millions of podcasts were on the platform, the latest
new celebrity show, and the area’s explosive growth. But as investors have run out of patience for the time and money such ambitions required, the company’s
leadership changed its tune.

Rather than emphasizing, say, its new revenue sharing deal with Trevor Noah or the reliability of The Ringer, Ek pointed to Spotify’s new AI-driven translation
product.
</item 84>

<item 85>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Third-party Reddit app Narwhal says it hopes to survive Reddit’s app purge with a subscription plan.

Apropos “getting together,” Amanda reports that VidCon is still kickin’. For the first time, the conference hosted an industry leadership summit, where creator
economy experts and creators could hash out their grievances with the state of the business and share ideas to make the job of a creator more sustainable. That
makes sense, unlike creators raising venture capital: It’s so eye-wateringly hard to make money as a creator, I’d love to see the pitch that convinces a VC to
cut a check to a creator, with a realistic expectation of a venture-scale return.

Maybe they were hiding behind the sofa?: Sarah reports that Mastodon actually has 407K+ more monthly users than it thought — and it seems like Twitter has a lot
more traffic than Musk said. Still, the peak now is about the same as it was a decade ago, and it’s unclear what the social platform can do to encourage more
growth.
</item 85>

<item 86>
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
</item 86>

<item 87>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Could Altman have been working with — or against — OpenAI’s patron in secret? If Altman wanted to kill the golden goose by going independent, that might have
activated the board’s fiduciary or otherwise statutory duty. On the other hand, if he was negotiating some other deal, like an acquisition or deeper and more
exclusive integration, it could also have caused the board to bristle, either at the idea itself or at being excluded.

But if Microsoft was as shocked as the rest of us, as one report has it, it could hardly be the kind of high-stakes conspiracy some seem to be hoping for. But
one must assume that Microsoft would say that either way. Even if they’d been working with Altman on some kind of secret plan, they can truthfully say they were
surprised by his firing. (And they “remain committed to our partnership.”)

2. Do they disagree on long-term strategy?
</item 87>

<item 88>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
Twitch has had a tense year, in part due to community backlash over policy changes that affect the way creators can monetize their content.

Last year, the company announced that it would end the 70/30 subscription revenue split deal that it had offered select streamers in favor of prioritizing ad
revenue. In June, Twitch launched the Partner Plus program, a new monetization tier that would grant eligible creators a 70/30 subscription revenue split on the
first $100,000 they make per year. The program further strained its relationship with its community, because the requirements to qualify excluded the vast
majority of streamers. Streamers need at least 350 monthly paid subscriptions, and gift subs and monthly subs that come with an Amazon Prime account don’t
count.

In response, Twitch pivoted eligibility to a points-based system, assigning a value to each subscription tier. The higher-priced subscriptions now count more
toward the point total.

📣 We’re updating how we calculate progress toward the Partner Plus program.
</item 88>

<item 89>
Consistent policy is key to unlocking the climate tech boom, but the UK’s U-turn isn’t helping (TechCrunch, 2023-10-13T17:00:20+00:00)
If giants like Ford are feeling the frustration, imagine the mood at a small green tech startup.

So what’s the play? How can the government support those striving against an increasingly insecure (and insincere) backdrop?

The response of any tech company impacted by last week’s news surely has to be this.

First, we need a consistent macroeconomic policy. This has a major impact on startups raising and deploying capital into climate R&D. The global economic
contraction has made it difficult for these businesses to raise any money. Overall approaches to the economy have trickle-down effects on how we, as businesses,
make money and run our operations. Right down to salaries, which alone are hard to keep up with inflation-based pay rises.

The second is a consistent tax policy. One of the most critical things for startups is research and development (R&D) tax credits.
</item 89>

<item 90>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
We’ve already established that Google and Apple have a long and mutually beneficial relationship, even while competing, so it’s not surprising to see three
Apple search-related queries bringing in the big bucks — not least since September 22, 2017 was the official release date of the iPhone 8.

Meanwhile, queries like “car insurance,” “cheap flights” and “credit report” are perennial favorites and they speak to how much Google dominates vertical search
— that is, search in very specific market categories. As for LifeLock… the big Equifax data breach of 2017 was a hot topic in September 2017 and LifeLock was
making a big push to win business with people who wanted to buy identity theft protection.

Revenue-shares to pre-install Google apps on Androids

Jamie Rosenberg, a Google employee who focuses on Android and Google Play, testified in Google’s defense on November 8. He said that the competition between
Google and Apple is “as intense as it gets,” reports Bloomberg.
</item 90>

<item 91>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
There are a couple of things that I’ll point out. One is acknowledging what Dan has done as the CEO to get out and engage with streamers, hear their concerns,
and really influence our priorities as a company, is really a consequence of him both being an active streamer as well as being extremely engaged within the
community.

And then, more broadly for both Jeremy [Jeremy Forrester is VP of Community Product] and myself as the product leaders, building the product is continuing to
innovate and ensure that we are absolutely a unique service. Whether that’s features, like we’re working on Stories, whether that’s monetization — it’s all in
service of ensuring that livestreaming creators can be more successful on Twitch.

For a long time, there was a sort of exclusivity with Twitch, where there were exclusive deals, and simultaneous streaming on other platforms was forbidden. I
have to wonder if those decisions to change these policies were in response to competition from other platforms.
</item 91>

<item 92>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
the multiples that Merck Mercuriadis paid to acquire it?

Such questions will only be answered when Hipgnosis Songs Fund’s board elects to release the company’s six-monthly financial results to end of September 30.

The most important KPI within those results, in MBW’s view: the company’s Pro-Forma Revenue, and how it compares, like-for-like, vs. the previous year’s
equivalent period.

In the meantime, back in the ‘real world’ of the music biz, HSF is actually enjoying quite a fanciable Q4.

The company is benefitting from its cuts on hit albums including Taylor Swift’s 1989 (Taylor’s Version), via its acquired Jack Antonoff catalog, as well as
Swift’s Lover (via its acquired Joel Little catalog).
</item 92>

<item 93>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 93>

<item 94>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Then, Nishad Singh, about a month after founding Alameda Research. Finally, Caroline Ellison.

Not having a risk team, when you are any kind of financial anything, is certainly a choice

Though Bankman-Fried was the CEO, and also the majority owner, he wanted to be clear: he did not supervise Wang’s direct work. Anyway, after a bunch of wildly
successful arbitrage — 50 percent to 100 percent annualized returns, per his testimony — he decided to found a cryptocurrency exchange, FTX. He figured he’d
fail; that there was only a 20 percent chance of success. Bankman-Fried did not define what he expected the time period to be on this estimate, but arguably 20
percent was a much higher chance of success than FTX would enjoy once Alameda dipped into the customer deposits.

By the way, because he was such a good guy, Bankman-Fried made a point of “periodically” handling support tickets himself.
</item 94>

<item 95>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Even that wasn’t good enough. Singh testified to sprucing up FTX’s balance sheet with backdated transactions in December 2021 to push FTX’s revenue “over the
line” to $1 billion. By the time Singh found out about the use of customer money, in 2022, he was already compromised.

At every turn, the scams at FTX and Alameda led back to making Bankman-Fried more important

In Singh’s case, it wasn’t just balance sheets he was fiddling with — it was also the American political system. By coordinating with Gabe Bankman-Fried, Singh
had funneled money to a number of political causes. That money came from “loans,” which weren’t really loans since he hadn’t signed any term sheets.

What was the goal here? What was accomplished? Singh testified to more than a billion dollars spent on celebrity endorsements, which made FTX very famous — even
though the futures platform didn’t operate in the US.
</item 95>

<item 96>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Synapse

Confirmed October 6 that it had laid off 86 people, about 40% of the a16z-backed fintech company. Earlier in the year, Synapse laid off 18% of its employees
after its growth slowed.

Bird

Issued a new round of layoffs after acquiring Spin, according to an email interim CEO Michael Washinushi sent to the company. The layoffs came one week after
the company was delisted from the New York Stock Exchange, and the exact number remains unknown.

Qualtrics

Announced on October 4 that 780 roles are being eliminated and that “several hundred” roles are changing or moving locations in 2024.

Hopper

Is reducing its full-time staff by 30%, amounting to 250 job cuts, the company announced October 3.

Chainalysis

Announced October 2 that it is laying off around 15% of its workforce, affecting approximately 150 employees.
</item 96>

<item 97>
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
</item 97>

<item 98>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
You cannot escape conversations about AI no matter how far or fast you run. Hyperbole abounds around what current AI tech will be able to do (revolutionize
every industry!) and what current AI tech will be able to do (take over the world!). Closer to the ground, TechCrunch+ is working to understand where startups
might find footholds in the market by levering large language models (LLMs), a recent and impactful new method of creating artificially intelligent software.

How AI will play in startup land is not a new topic of conversation. A few years back, one venture firm asked how AI-focused startups would monetize and whether
they would suffer from impaired margins due to costs relating to running models on behalf of customers. That conversation died down, only to come roaring back
in recent quarters as it became clear that while LLM technology is quickly advancing, it’s hardly cheap to run in its present form.

But costs are only one area where we have unanswered questions.
</item 98>

<item 99>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
Hey, folks, and welcome to Week in Review (WiR), TechCrunch’s newsletter covering the past week (or so) in tech industry happenings. This week marked OpenAI’s
first-ever dev conference, where the Microsoft-backed AI startup announced a host of new products. But that was far from the only item of note.

In this edition of WiR, we spotlight Brian’s review of the 16-inch M3 Max MacBook Air and M3 iMac 24-inch; Mozilla betting on a decentralized social networking
future; Ford shuttering a company that was building an app for plumbers, electricians and other trades; and Tim Cook’s thoughts on generative AI. Also on the
agenda is WeWork officially filing for bankruptcy, Bumble getting a new CEO, and the spectacular failure of EV startup Arrival.

It’s a lot to get through, as always — so we won’t delay.
</item 99>

<item 100>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
“Not consistently candid” is a very diplomatic way of saying Altman lied.

It’s possible that Altman — and potentially OpenAI President Greg Brockman, who stepped down as chairman simultaneously, then resigned — wanted to make a bold
move that he knew the board would not like. It’s not uncommon for these deals to be hammered out quietly in smoke- (or vape-) filled rooms and then presented as
a fait accompli, but if it was controversial enough and the board found out about these maneuvers, it could be fuel for an ouster.

But what kind of deal would be big and dangerous enough for a summary dismissal of the CEO and famous face of the company? The man was onstage two weeks ago; I
just talked with him! What could have happened since then?

Few would be shocked if Microsoft, which is deeply, deeply embedded in OpenAI as an investor and customer, is a factor here. Could Altman have been working with
— or against — OpenAI’s patron in secret?
</item 100>

<item 101>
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
</item 101>

<item 102>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
The company is not limited to two-wheelers in its home country but also offers its swapping-battery technology to players that run auto-rickshaws.

Nonetheless, the growth of Gogoro is stagnant and is even dropping in Taiwan, as Luke admitted to TechCrunch.

In its recent earnings report, the Nasdaq-listed company mentioned a 10.2% year-on-year drop in its revenue of $91.8 million, resulting in a net loss of $3.1
million, down from a net income of $56.4 million in the same quarter last year.

He underlined there were a couple of reasons for seeing a decline in its financials and dropping its business in Taiwan. First, he said, it was due to a
lobbying effort against the speed of electric vehicle adoption after the 2020 elections. Second, the country took some time to return from the COVID-19
pandemic.

“Taiwan has always been a pilot for us,” Luke stated.
</item 102>

<item 103>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
(I was going to write this up next week, so thanks OpenAI board for eating my lunch.)

If you were the board and facing the mounting accusations that your product was built on a dataset that includes thousands or millions of copyrighted works —
and your CEO had systematically downplayed the potential liability there — how would you feel? I’d feel very hurt.

But again, if copyright liability was the reason, it seems unlikely that the board would promote the CTO. Presumably, OpenAI’s Chief Science Officer Ilya
Sutskever would also have been in the know, and he’s still on the board.

7. Did CTO Mira Murati launch a coup?

Probably not — she seems cool, and anyway what CTO wants to be CEO? Mira, answer my email!

8. Was it a “personal matter”?

When someone is kicked out in a hurry, it’s not uncommon that there was some kind of unprofessional behavior in the workplace. Some CEOs get a pass on things
like having kids with direct reports, but not all.
</item 103>

<item 104>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Before Rogier launched MasterClass, he worked as a VC, and — through his connections — he received a $500,000 seed round before he even had an idea for a
company.

And on Chain Reaction, Jacquelyn interviewed David Pakman, managing partner and head of venture investments at CoinFund. Before CoinFund, David spent 14 years
at the venture capital firm Venrock. He also led the Series A and B rounds at Dollar Shave Club, which was acquired by Unilever for $1 billion. And, in 1991,
David co-created Apple Music when he was part of Apple’s system software product marketing group.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
</item 104>

<item 105>
SoftBank Corp takes 51% of Cubic Telecom for $513M to drive into the connected car world (TechCrunch, 2023-12-05T07:24:23+00:00)
Daichi Nozaki, SoftBank’s SVP of global business, plus two other SoftBank-appointed people (still unnamed) will join the board, with the remaining three board
seats occupied by existing Cubic Telecom investors, which include CARIAD (the Volkswagen Group) and Qualcomm.

The funding will be used to continue building out Cubic Telecom’s technology and business. Today, it has partnerships with 90 national and multinational mobile
network operators and provides connectivity to 17 million+ vehicles in 190 countries and regions.

That’s only between 7% and 10% of the current market, Cubic Telecom COO Shane Sorohan said in an interview. (It might be actually slightly lower: Juniper
Research estimates that the number of connected vehicles in the market today is around 192 million.)

But the size of this particular round is due to how fast the company is growing right now.
</item 105>

<item 106>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
The general sense I got, from the testimony of Bankman-Fried’s former friends, was that things just kept escalating

During Yedidia’s testimony, we were shown a photograph in court: former President Bill Clinton and former Prime Minister Tony Blair onstage in suits next to
Bankman-Fried, in a rumpled T-shirt and cargo shorts. Sure, dressing down is a staple of Silicon Valley startup culture — and a sign of its swagger. The defense
counsel tried to elicit testimony from Yedidia that the cargo shorts were evidence of Bankman-Fried’s humility, but the photograph seemed to signify just the
opposite: that the man in cargo shorts is so important, he doesn’t need to dress up, even to meet former world leaders.

Now, in court, Bankman-Fried is wearing a suit.

In 2019, just months after FTX was founded, Wang oversaw code called “allow_negative” that let Alameda Research avoid being liquidated by FTX’s risk management.
It was turned on in July.
</item 106>

<item 107>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
The Bengaluru-headquartered startup employed about 150 people at peak and raised more than $130 million over its eight-year journey.

Audio

TechCrunch’s roster of podcast episodes keeps growing — just in time for weekend listening.

Equity featured a throwback conversation from TechCrunch Disrupt 2023, when Alex sat down with Serhii Bohoslovskyi, the founder of a no-code app builder,
Trible, that helps people construct online courses. The pair caught up on the state of the creator economy, the use of no-code tooling today (and how it’s
received by nontechnical creators) and the security of startups with roots in Ukraine.

Over on Found, the crew talked to David Rogier, the CEO and founder of MasterClass, a streaming platform where you can learn from the world’s experts on a range
of topics.
</item 107>

<item 108>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Using the effectively unlimited funds “allowed us to make profitable trades we couldn’t have made otherwise”

Bankman-Fried didn’t grant Ellison equity, even though she asked; he told her it would be too complicated. Instead, she got a $200,000 salary, even as CEO, and
bonuses twice a year, which ranged from $100,000 to $20 million.

Initially, Alameda and FTX were “very integrated,” Ellison said. They were run by the same team, from the same office. And when Alameda was scrounging for
funds, Bankman-Fried told Ellison that FTX would be a good source of capital. The $65 billion line of credit Alameda Research had meant that it did not have to
post collateral. There was no contract and no written terms, she testified. It also wasn’t visible to FTX’s auditors — she’d raised the question with
Bankman-Fried, and he told her not to worry about it.
</item 108>

<item 109>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
But there are many times when company profits are low, but its operational performance ie EBITDA is not bad. In such cases, as revenue and EBITDA continue to
grow, operating leverage will result in PE growing much faster than the above two line items.

For example, take the case of Bharti Airtel: at the start of FY22 (April ‘21) its trailing PE was negative/invalid due to losses in FY21. The stock would have
been avoided if one went by PE alone. However, on trailing EV/EBITDA basis, it was trading at 10 times EV/EBITDA. When this was considered against its estimated
next 2 years EBITDA CAGR of over 20 per cent, the valuation, combined with qualitative factors, made it an interesting buy. Since then, net profits have
improved substantially as operating leverage played out.

At bl.portfolio we had recommended a buy on the stock based on this in April 2021 and the stock has returned 80 per cent since.
</item 109>

<item 110>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
Despite cloud computing remaining critical, AI budgets are now more than double that of cloud computing. Eighty-two percent of business leaders believe the
integration of AI solutions will increase their employee performance and job satisfaction, and startups should expect a high level of desire for and experience
with AI solutions in their future customers.

Finally, we’ve seen consumption, or usage-based priced tech products’ growth slow in recent quarters. Will that fact lead startups building modern AI tools to
pursue more traditional SaaS pricing? (The OpenAI pricing schema based on tokens and usage led us to this question.)

The trajectory of usage-based pricing has organically aligned with the needs of large language models, given that there is significant variation in
prompt/output sizes and resource utilization per user. OpenAI itself racks upward of $700,000 per day on compute, so to achieve profitability, these operation
costs need to be allocated effectively.

Nevertheless, we’ve seen the sentiment that tying all costs to volume is generally unpopular with end users, who prefer predictable systems that allow them to
budget more effectively.
</item 110>

<item 111>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
This comes just a few months after the company announced a significant wave of layoffs.

May 2023

Taxfix

Announced on May 30 that it has laid off 20% of staff—120 employees.

Meta

Announced May 24 that it is laying off about 6,000 people. In total, about 21,000 people have lost their jobs at Meta since November.

JioMart

Reliance Retail’s online shopping platform laid off over 1,000 employees on May 22, and plans to cut as many as 9,900 more roles over the coming weeks.

Krebs Stamos Group

Announced May 18 that the consulting firm laid off six people. In April, the firm had 18 employees including the founders. On May 18, the site shows only 14
team members.

TuSimple

Announced May 18 that it is laying off about 30% of employees.

Prior to the layoff, TuSimple had about 550 employees in the U.S.
</item 111>

<item 112>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
“It’s leaner, obviously,” he said, likening it to how some e-commerce companies might invest in building out their own logistics, and some work with third
parties (Scalable’s banking partners, in lieu of a license, include ING). “Maybe I wouldn’t rule [getting a license] out forever. But right now we’re focusing
on building products and launching new markets and we are faster doing it our way.”

The other big forces that are playing in the market include the looming presence of AI and how it will be used both to manage investing platforms, but also
investments themselves; and the general state of the economy: Generally, markets have been in the doldrums, with inflation, and unfavorable interest rates
bringing a chilling effect to consumers’ inclination to take risks and invest money that could be used more immediately elsewhere.

Scalable’s positioning, as it is with others like it, is that it leaves the door open for smaller and more incremental buy-ins from its customers.
</item 112>

<item 113>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
That doesn’t sound a lot like the “mission” the board wants to advance. Then again, this shift didn’t happen today, and it certainly doesn’t seem like a
plausible reason for abruptly firing the CEO and a few others on a beautiful fall Friday afternoon.

6. What about IP and legal liability?

Altman told me at OpenAI’s Dev Day earlier this month that the company doesn’t want to incur any copyright problems by using (as I had asked about) datasets of
pirated books. But a lot of research I’ve been reading contradicts that, as does pretty much every AI data scientist I talk to. It’s exceedingly hard to imagine
that OpenAI built GPT-3 with the copyrighted books database (as seems to be the case) but not GPT-4 or succeeding models. (I was going to write this up next
week, so thanks OpenAI board for eating my lunch.)
</item 113>

<item 114>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
The new round values the Bengaluru-headquartered electric vehicle startup at about $5.4 billion

Pony.ai, the Chinese autonomous vehicle startup, scored $100 million from Neom, Saudi Arabia’s futuristic city and development project. As part of the deal, a
joint venture will be established to develop, manufacture and deploy autonomous vehicles and smart infrastructure in Neom and key markets in the Middle East
North Africa region.

Neom also announced plans this week to set up a $10 billion joint venture with Danish freight forwarder DSV.

Stellantis made a €1.5 billion deal ($1.59 billion) to take a 20% stake in Chinese electric vehicle maker Zhejiang Leapmotor Technologies, just days after
ending manufacturing in the country. The deal includes the formation of Leapmotor International, a 51% to 49% Stellantis-led joint venture that has exclusive
rights for the export and sale, as well as manufacturing, of Leapmotor products outside China.
</item 114>

<item 115>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Not Sonos fast there: Audio company Sonos scored a big $32.5 million win against Google a while back. Now it transpires that the company’s patents were deemed
unenforceable and invalid. Whoops. A federal judge threw out the $32.5 million win this week.

When it clicks, it really clicks: We took a deep look at Pixel 8, and our team discovered that it delivers solid performance and design upgrades. The camera got
a particularly enthusiastic shout-out, with Darrell declaring that Google’s Pixel 8 Pro camera is the new mobile photography champ, and Brian waxing lyrical
about the phone’s picture-snapper in “The camera’s still the thing.”

Who needs computers anyway?: It seems like all our mobile devices may be starting to cannibalize sales of personal computers — Ron reports that PC shipments
decline slows in Q3 2023 and that Apple’s sales plunge over 23%.

Let’s get together

Reddit’s API-powered chaos continues, but it appears that things are starting to resolve a little.
</item 115>

<item 116>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The latest funding round brings QI Tech’s total capital raised to $262 million.

New Web Summit CEO appointed: Former Wikimedia Foundation CEO Katherine Maher has been appointed as the new CEO of Web Summit, following the controversial
departure of its previous leader, Paddy Cosgrave. Maher’s appointment comes as the tech conference faces a challenge to rebuild relationships and trust within
the tech community.

Top reads on TechCrunch this week

Shinier, smarter maps: Google is rolling out a variety of updates for Maps, incorporating AI technology to enhance user experience. The feature is currently
available in France, Germany, Japan, the U.K. and the U.S., with plans for further expansion.

From stop-and-start to charging ahead: Over on TC+, Tim has had it with U.S. automakers hesitating on EVs, as Ford and GM are showing signs of backing away from
their commitment to electric vehicles. Cowards.
</item 116>

<item 117>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
and Canada across those same brands.

Speaking of NACS, global EV charging network ChargePoint has officially opened its AC and DC piles and is now deploying NACS connectors across its network.

General Motors is delaying its $4 billion plan to convert the Orion Assembly plant into an EV truck factory to late 2025 amid softening EV demand and, we’re
guessing, the ongoing UAW strike.

Kia has started taking reservations for its EV9 full-sized SUV. Reservations are $750 and can be applied to the purchase of the company. This is one of the
first vehicles Kia has allowed customers to reserve in advance.

Lucid missed Wall Street delivery estimates in the third quarter by about 500 vehicles. The automaker delivered 1,457 of its luxury Air sedans, reporting flat
growth year-over-year. The results sent shares down as investors worried about softening demand for Lucid’s only EV.

California-based EV startup Pebble unveiled a prototype of its flagship all-electric travel trailer.
</item 117>

<item 118>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
Wang said he trusted Bankman-Fried’s judgment and didn’t pursue the issue further. Later, though, Alameda’s balance was more negative than FTT and the trading
revenue, and Wang had more conversations with Bankman-Fried about it. Wang said he knew at the time that Alameda was using FTX’s customers’ funds and that he
knew it was wrong.

We heard yesterday about the line of credit Alameda had on FTX, a staggering $65 billion. Today we saw it in the database. The line of credit didn’t start that
big — Wang testified that Bankman-Fried had asked him to increase it a few times because Alameda kept running into its limits. First it was “a few hundred
million,” then a billion, then even that wasn’t enough. It wasn’t clear how Wang arrived at $65 billion specifically, but he said he’d discussed the number with
Bankman-Fried. Other customers didn’t have the same privileges.
</item 118>

<item 119>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Uber hasn’t released safety data for 2021 and 2022, and won’t say when it plans to do so. Older data backs up some of Abrams’ claims.

Uber has published two safety reports — one containing data from 2017 to 2018 and another with data from 2019 to 2020. The ride-hail company claims that the
rate of sexual assault reported on the app decreased 38% between its first and second reports.

While the rate decrease is positive, not all the data delivers the same message. Over that same time period, the total number of sexual assault reports across
five categories fell from 5,981 to 3,824. That drop could be explained by the decrease of trips from 1.4 billion in 2019 to 650 million in 2020.

And while the total number of incidents as a percentage of total number of rides does decrease through the years, the number of incidents in certain categories
actually increases.
</item 119>

<item 120>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
The lawsuit calls on Uber to also include fingerprinting, which would run prospective drivers through FBI databases.

“This is a very intentional and deliberate decision as evidenced by Uber’s active lobbying and resistance against municipalities and regulatory bodies
implementing any kind of biometric fingerprinting requirements for drivers,” said Kevin Conway, managing partner at Peiffer Wolf Carr Kane Conway & Wise.

Uber has lobbied against additional background requirements for drivers, which has given the company authority to conduct its own background checks with little
or no oversight, unlike most taxi operators.

Uber and Lyft say smudged fingerprints can lead to inaccurate results and that fingerprint checks reference historical arrest records, which can have
discriminatory effects on some minority communities that face disproportionately high arrest rates. An Uber spokesperson told CNN arrest records are incomplete
and often lack information about whether a person has been convicted of a crime.
</item 120>

<item 121>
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
</item 121>

<item 122>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
It is easy to lie with words and harder to lie with money. Bankman-Fried went around telling people that he wanted to make a lot of money to give it away, an
idea of the Effective Altruism movement that Bankman-Fried affiliated himself with — but the amount of money he funneled to his Paper Bird vehicle alone was ten
times the size of his philanthropic spending as outlined by Easton. And it was all vastly outweighed by his investments — the places where he could prove he was
very smart by investing in the right companies early.

And in brief, explosive testimony, former FTX lawyer Can Sun demonstrated what Bankman-Fried’s tactic was. During the days in November when the exchange
imploded, Bankman-Fried was trying to raise money from Apollo, the private equity group. Apollo wanted an explanation for what had happened, and so
Bankman-Fried came to Sun to ask him to come up with justifications for the missing funds.
</item 122>

<item 123>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Bankman-Fried said he worked 12 to 22 hours a day, and took one day off every couple of months. Because FTX had grown so much, he could no longer run both
companies, he said. Bankman-Fried handed the company off to Caroline Ellison and Sam Trabucco, who immediately after being named co-CEO promptly drifted away to
early retirement. (Quiet quitting king!) Bankman-Fried did remain involved in hedging and risk at Alameda, though.

About that $1 billion of revenue in 2021: Bankman-Fried definitely did not know that Singh, his employee, had backdated interest payments to get FTX “over the
line” to $1 billion. See, he’d just asked his employees to check and see if there was any source of funds that was missing to get to $1 billion. This testimony
was especially rambling.

Oh, also that MobileCoin loss? The one Wang said Alameda took to keep off FTX’s balance sheet?
</item 123>

<item 124>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
But one can never be sure.

4. Could it be a major security or privacy incident?

The idea that the company has experienced a major, perhaps pervasive, security issue is bolstered by the fact that Microsoft reportedly suspended use of ChatGPT
internally a few days ago. OpenAI subsequently stopped allowing new signups. If there was a serious security problem in its biggest product and Altman
downplayed it, that would obviously create distrust with the board.

There is also the potential for misuse at scale with the enormous amount of personal data that travels through OpenAI’s APIs and services.

Working against this theory is the fact that CTO Mira Murati was just elevated to interim CEO in Altman’s place. It seems unlikely that anything
security-related would go through the CEO and not the CTO, or that the two would be at odds to the point where one could be fired like this and the other
swapped in to clean up the mess. As the board’s statement notes, Murati is in charge of product and safety, among other things.
</item 124>

<item 125>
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
</item 125>

<item 126>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
Crunchbase

Announced on LinkedIn on July 9 that the company is laying off 52 employees.

Microsoft

Announced July 10 that the company is eliminating additional jobs a week after the start of its 2023 fiscal year. These layoffs are in addition to the 10,000
layoffs announced in January.

ClickUp

Announced on July 4 that it has laid off 10% of its workforce, about 90 people.

June 2023

Niantic

Announced June 29 that it laid of 230 employees — one year after it laid off around 90 employees.

Plex

Announced June 29 that it laid off approximately 20% of its staff, or 37 employees.

Grab

Announced the week of June 23 that it laid off more than a thousand people, or 11% of its staff.

Olx Group

Announced on June 20 that it has cut around 800 jobs globally. The news comes as the company started to close operations of its automotive business nit Olx
Autos in some markets.
</item 126>

<item 127>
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
</item 127>

<item 128>
The small and affordable EVs we lost in 2023 (TechCrunch, 2023-12-19T15:08:55+00:00)
VanMoof proclaimed at the time that it was the “most funded e-bike company in the world,” and co-founder Taco Carlier boasted the company was “reinventing,
redesigning, and re-engineering every component of the bicycle.”

VanMoof’s rapid growth and focus on proprietary parts led to its downfall. By 2023, the company reportedly lost money on each bike due to costly repairs, and
struggled to raise additional funds to stay afloat. This past summer, VanMoof paused sales and Taco Carlier left as the firm declared bankruptcy.

Electric scooter maker Lavoie acquired what was left of VanMoof in August for “tens of millions,” pulling it out of bankruptcy. Months later, it seems the
acquirer has yet to restart VanMoof production or resume repairs.

On the other hand

It’s been a bummer year for fans of small EVs, but all is not lost. For one, city bike-sharing programs are booming and increasingly electric. D.C.
</item 128>

<item 129>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
If you have a tip, hit me up!

The team at Ride Review launched the Rider’s Choice Awards again, for those who want to vote. Winners will be announced January 25.

The folks behind Micromobility America also launched the Electric Rider Alliance, a 501c6 membership organization that is set up to “create a level playing
field in the transportation industry for the small electric vehicle ecosystem through standards, lobbying and governance.”

In other news . . .

Bolt Mobility is introducing distance-based pricing for some of its micromobility vehicles. The aim here is to incentivize riders to slow down and ride more
safely, rather than racing the clock.

An e-scooter that looks like a Cybertruck? Check out Infinite Machine’s first product, the P1, which is on sale now.

Meet Shane, a two-wheeled EV concept space-pod-looking thing from the creator of the original hoverboard, Shane Chen.
</item 129>

<item 130>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
(GTLB) is due to post its Q3 results after the market closes on Monday. With a 10% surge in the stock this year, Seeking Alpha's Quant Rating system suggests a
Hold, expressing concerns about valuation. This contrasts with Wall Street analysts, who advocate a Buy rating.

Recently, Raymond James has rated the stock with a Market Perform rating, citing potential market exuberance and growth potential in fiscal 2025 due to a large
total addressable market, healthy customers, and a value proposition favoring consolidation over fragmentation.

On the other hand, Cantor Fitzgerald started coverage with an Overweight rating and a $55 price target, as the company anticipates benefits from product
consolidation and the generative artificial intelligence wave.

Consensus EPS Estimates: -$0.01

Consensus Revenue Estimates: $141.04M

Earnings Insight: GitLab has beaten EPS and revenue expectations in 8 straight quarters.
</item 130>

<item 131>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
“Sam acted in good faith and took reasonable business measures” is a pretty hard pill to swallow with that in mind.

Man, it’s no good when your defense lawyer has just made you sound worse than the prosecution already did. And while Cohen tried to make the common white-collar
defense argument that Bankman-Fried, as CEO, was simply too busy to oversee what everyone did every day, he just made me more suspicious. That’s why you hire a
risk officer and delegate! That’s the whole point! I could barely even hear Cohen blaming Caroline Ellison and Changpeng “CZ” Zhao for the debacle over the “no
risk officer” ringing in my ears.

Following the defense’s opening statements, things got still worse for Bankman-Fried. The prosecution called its first witness, Marc-Antoine Julliard, whose
money got stuck on FTX. Juilliard, who was born in Paris and lives in London, testified that he trusted FTX because Bankman-Fried came across as a leading
figure of the industry.
</item 131>

<item 132>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
Unfortunately, it’s because there are more hacks out there than ever before.”

Financials

Sales at Check Point (CHKP) have grown on a yearly basis amid the increase in demand. For the most recently reported quarter, non-GAAP earnings of $2.07 per
share beat the average analyst estimate by 5 cents, while revenue of $596.3M beat by $3.78M.

That resulted in an upgrade late last month at Piper Sandler with signs of recovery on the horizon.

The demand for cybersecurity is strong, but companies are not immune to the realities of the global economy.

This week, rival Palo Alto Networks (NASDAQ:PANW) lowered its billings forecast for the fiscal year, citing the cost of money which has remained a constant
discussion with and focus for customers.

It said it is constantly discussing payments in its annual billings plans, which can create variability on total billings more than before depending on
financing used or the duration of contracts.
</item 132>

<item 133>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
When he found it, he was “very surprised!”

Besides the two obvious lies Bankman-Fried told on the stand — about Alameda Research’s name and about “allow_negative” — I have been struck by how little he
seems to know about his own companies. Apparently, Singh, Wang, and Ellison were out there just doing whatever their little hearts desired. Because
Bankman-Fried was a CEO, but definitely not the kind that pays any attention to money at his crypto trading firm and futures exchange.
</item 133>

<item 134>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Some CEOs get a pass on things like having kids with direct reports, but not all.

Altman also has three siblings, and his younger sister Annie has publicly accused him of abuse. We have no way of evaluating these allegations, which involve
private matters.

Our read on the board’s language in dismissing Altman, however, is that it was not a legal or personal problem that provoked the action, but a professional or
business one.

We probably won’t know the full truth on this for a long time, as the characters in the drama are likely to be NDA’ed up. Per various whispers and leaks, an
all-hands meeting about the situation this afternoon didn’t produce any revelations beyond banal reassurances that the company is fine and they’ll get a fresh
CEO soon. Expect to hear a lot of rumors before we hear the real thing.
</item 134>

<item 135>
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
</item 135>

<item 136>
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
</item 136>

<item 137>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
(More on that theme in the latest annual, barometric report from Atomico.)

“Yes, we are four or five times bigger than we were at the last round,” Podzuweit said in an interview. “So like for like, obviously it’s a very attractive deal
for the investor. But in the current market environment, I think it’s really cool that we managed to get to pull this off.” He confirmed that the company still
has “the majority of the money from the last funding round” in the bank, but this extra injection means it can be a little more aggressive in its approach. “We
can do a bit more marketing, we can hire the top people but we also have a much bigger equity cushion,” he said. The company has now raised more than $345
million, it said.

Indeed, the fundraise may be coming at a tight time for startup finance, but one likely reason that Scalable took the money now is that, for neobrokers, the
landscape is getting more competitive and crowded.
</item 137>

<item 138>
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
</item 138>

<item 139>
SoftBank Corp takes 51% of Cubic Telecom for $513M to drive into the connected car world (TechCrunch, 2023-12-05T07:24:23+00:00)
The bigger gap in the market that the company has been targeting and building to plug for the last several years has been that, while tech companies and
automakers have been working on ways to build more functionality into vehicles — whether that be more clever ways to manage and respond to diagnostics on the
vehicle, or give you an easier way to listen to Spotify, or to help drive a car altogether — the piece that has remained more tricky is the internet
connectivity to make all of that work.

Typically, car makers will have to cut deals with individual carriers region-by-region, which is time-consuming, costly and does nothing for creating a seamless
experience at the front end for users, either. Cubic’s platform acts as a wholesale aggregator, and it essentially helps to manage all of that automatically and
at a lower cost, so that cars come delivered into a market ready to use, and if those cars are then driven into another region, they will continue to work
there, too.
</item 139>

<item 140>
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
</item 140>

<item 141>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
After the event, Musk took to X, formerly Twitter, to give a few more details about this add on. He said the range extender will be an “optional pack that fits
in about 1/3 of the truck bed. Still room for plenty of cargo. It’s meant for very long trips or towing heavy things up mountains.”

Why does the Cybertruck look like that?

Also referred to as Cybrtrk in an early trademark, the Cybertruck’s name, neon logo and exterior evoke a sort of cyberpunk, post-apocalyptic aesthetic. Why?
Because Musk wants it to.

The electric pickup is made of steel, a tough material that resists rust but is hard to shape. The material’s rigidity influenced the EV’s starkly geometric
design; it also led to launch delays and panel gaps on Cybertruck test vehicles.

Musk has described the tank-like vehicle as “an armored personnel carrier from the future — what Bladerunner would have driven.”
</item 141>

<item 142>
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
</item 142>

<item 143>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
It was that Ellison’s calculations assumed Alameda could borrow $1.8 billion in normal dollars and $1.5 billion in crypto from FTX. The spreadsheet makes this
clear with a row labeled “FTX borrows,” which Ellison said were customer funds.

Meanwhile, echoing Bankman-Fried and Ellison’s romantic relationship, FTX was keeping cozy private ties with Alameda yet publicly holding it at arm’s length. On
January 14th, 2022, Bankman-Fried tweeted, “We’re launching a $2b venture fund: FTX Ventures!” Those funds came from Alameda, Ellison testified. But
Bankman-Fried didn’t want to go public with the source of the funds. He said he thought Alameda’s brand was less good, and he didn’t want his name associated
with it. Alameda also bought Robinhood shares for Bankman-Fried, who moved them to a vehicle called “Emergent Fidelity Technologies” to avoid association with
Alameda.
</item 143>

<item 144>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The focus of the M3 chips is enhanced graphical capabilities. Compared to the previous M1 chip, Apple asserts that the M3 renders at 2.5 times the speed and has
a CPU that is 30% faster. The event’s videos looked great (of course they did — they were produced by Apple), but one delightful quirk was that they were all
shot on iPhones, showing off that the phones are becoming more and more capable, even for professional work.

Magic Leap, an augmented reality hardware company, has replaced its CEO Peggy Johnson with Ross Rosenberg, marking the completion of its enterprise pivot.
Johnson joined Magic Leap in August 2020 and led the shift in business strategy. Her successor previously served as executive at Belden and First Solar, and
will now guide the company through its next period, as the company faces the daunting challenge of achieving profitability.

More from hardware land:

Is it a bird? Is it a plane?: Shield AI, a startup specializing in autonomous flying systems for the U.S.
</item 144>

<item 145>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hiya, folks, and welcome to Week in Review (WiR), TechCrunch’s digest of the past week in tech news. It’s TC’s column that highlights the major stories over the
past few days, and — we humbly submit — it’s a darn useful resource for folks on the go.

This week, we cover Sam Altman backing a teen’s AI startup, Google’s hardware event (and first impressions of the Pixel 8 Pro), Flexport drama, and the ongoing
FTX fallout. Also on the agenda: Gmail’s harsher rules to prevent spam, TikTok testing an ad-free subscription plan, and LinkedIn going big on AI tools. And
that’s not all.

If you haven’t, sign up here to get WiR in your inbox every Saturday. And if you have, our thanks. Now, let’s get on with the news.
</item 145>

<item 146>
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
</item 146>

<item 147>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
Three years later, Pratt was named TRI’s CEO. Raibert continued as Boston Dynamics’ CEO until 2019, handing the reins over to longtime employee Rob Playter, who
managed the company’s shift to more commercial pursuits. Last year, Raibert (who still serves as BD’s chairman) founded the Boston Dynamics AI Institute. The
organization has a lot in common with TRI. Both are dedicated to pure research, with the backing of two major automakers (Toyota and Hyundai).

I recognize that “pure research” is a bit of a loaded term. The concept is certainly a hopeful one: finding a method that can sustain research outside of the
pressures of academia and corporate R&D.

Asked whether there is pressure from Toyota to productize, Pratt says, “There actually is not, and I’m not saying that just to be nice. I think one of the great
things about companies that have existed for long times is that this isn’t the first time that they’ve done R&D.
</item 147>

<item 148>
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
</item 148>

<item 149>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
The catch? GPS and other electronic devices are strictly prohibited.

So what am I checking out at this seemingly non-tech event? EVs and tech, of course. Oh, and green hydrogen, believe it or not.

There were 10 vehicles out of the 65 that fell into the electrified category such as the Jeep Wrangler Rubicon 4xe. Four of those vehicles — all of them Rivian
R1T pickups — were electric. And this year, one Rivian team took first place in the 4×4 class (there are two classes in the Rebelle) — the first time an
all-electric vehicle was on the top podium. The first place finishers, driver Lillian Macaruso and navigator Alexandra Anderson, are both employees of Rivian.

OK, Rebecca, back to you.

Tesla reported its third-quarter earnings this week, and once again, all eyes were on the automaker’s margins amid ongoing price cuts.
</item 149>

<item 150>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Perhaps you are wondering, was the jury also there? Reader, it was.

Bankman-Fried denied he knew about the effectively infinite line of credit Alameda Research received from FTX. This argument was peculiar; essentially my
take-away was that the CEO of a financial company simply didn’t pay attention to finances.

FTX couldn’t get bank accounts right away. Bankman-Fried anticipated it would take a year or two. Rather than wait, he decided to use Alameda as the “payment
provider” for bank transfers. “My understanding at the time was that there were teams managing the process,” he said. “At the time, I wasn’t entirely sure what
was happening.”

Well, sure, understandable! He’s an introvert!

Bankman-Fried definitely did not know that Singh, his employee, had backdated interest payments to get FTX “over the line” to $1 billion

In 2021, FTX was growing to millions of users, with $1 billion of revenue.
</item 150>

<item 151>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
X owner Elon Musk last projected revenues of about $3 billion for this year. It’s anyone’s guess if that’s accurate now, but as an example, that would result in
a fine of up to $180 million.

Indirectly, an investigation will also be a key way for the public to have significantly more transparency around how X is being used (and abused): since Musk
took Twitter private, the company no longer produces quarterly earnings reports and is not held to account as closely as a result.

EU officials confirmed to TechCrunch that an investigation has not been taken at this point. Clearly, though, yesterday’s development (and the pace at which
regulators are moving) is a strong indication of the bloc’s direction of travel.

The Commission said it is looking at X’s compliance with the DSA across a number of areas — including with regard to its policies and practices regarding
notices on illegal content; complaint handling; risk assessment and measures to mitigate the risks identified.
</item 151>

<item 152>
Uber sexual assault survivors call for in-car cameras, tech upgrades (TechCrunch, 2023-10-13T19:26:48+00:00)
Aside from the 911 button and location-sharing feature, which were both introduced in 2018, Uber has added other features to the app over the last five years.
In 2021, Uber introduced a feature that allows riders and drivers to record audio during a trip. The following year, Uber launched a pilot to provide passengers
with live help from an ADT safety agent, as well as PIN verifications to ensure passengers are connected to the correct driver.

Rachel Abrams — a sexual assault attorney and partner at law firm Peiffer Wolf Carr Kane Conway & Wise, one of the law firms working on the multidistrict
litigation, who filed the petition to consolidate the various actions in federal court — argues the app-based solutions are half-measures that haven’t quelled
instances of sexual violence against passengers on the platform. Mandatory in-vehicle cameras in Uber cars is “essential for safety,” she says.

Uber told TechCrunch it cannot comment on pending litigation but said it remains committed to the safety of all users on its platform.
</item 152>

<item 153>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Other deals that got our attention . . .

Hayden AI, an AI and geospatial analytics company, raised $53 million in a Series B funding round led by the Drawdown Fund. The company’s tech is being used by
government agencies to enforce traffic violations that obstruct transit buses and capture data to help increase ridership and improve traffic efficiency.

Commercial fleet insurance startup Nirvana Insurance has raised a $57 million Series B to expand its big data platform, hire new staff and grow its business in
the trucking industry. Lightspeed Venture Partners led the round, with General Catalyst and Valor Equity Partners also participating. The round doubles
Nirvana’s valuation to more than $350 million post-money.

Supply chain logistics company Transfix raised a $40 million Series F. The company is backed by New Enterprise Associates, G Squared and Canvas Ventures.

EV charging company Wallbox has acquired the operations and assets of German-based EV charging solutions company ABL for €15 million.
</item 153>

<item 154>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Meta's cost-cutting actions and a rebound in ad income boosted the stock's performance this year, which has climbed by about 150%. The stock has been rated as a
Strong Buy by sell-side analysts and Seeking Alpha's Quant Rating system.

Recently, Alphabet's unit Google (GOOG) (GOOGL), Meta Platforms (META), and Apple (AAPL) have received approval from U.S. regulators to deploy the new set of
mobile AR/VR devices, including goggles and in-car connections.

Consensus EPS Estimates: $3.60

Consensus Revenue Estimates: $33.43B

Earnings Insight: Meta has topped EPS expectations in 4 of the past 8 quarters, beating revenue estimates in 5 of those reports.

Boeing (BA)

Boeing (BA) is preparing to report Q3 results after the closing bell on Wednesday.
</item 154>

<item 155>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
For $4.99, subscribers get an ad-free experience on TikTok — no other strings attached. But don’t look for the option to arrive anytime soon. TikTok says that
it’s piloting the plan in a single, English-speaking market outside the U.S. for now.

LinkedIn leans into AI tools: LinkedIn this week unveiled a string of new AI features spanning its job hunting, marketing and sales products, Ingrid writes.
They include a big update to its Recruiter talent sourcing platform, with AI assistance built into it throughout; an AI-powered LinkedIn Learning coach; and a
new AI-powered tool for marketing campaigns.

Musk comes clean about X’s metrics — maybe: In September, Elon Musk said that X users were generating a lot of content — creating 100 million to 200 million
posts every day, excluding retweets. But speaking at an event this week, X CEO Linda Yaccarino offered a contradictory figure.
</item 155>

<item 156>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
In perhaps the most unexpected tech news of the year, billionaire and AI evangelist Sam Altman has been ejected from his CEO role at OpenAI by the company’s
board after an apparent vote of no confidence. Its exact wording in a release issued this afternoon: Altman’s “departure follows a deliberative review process
by the board, which concluded that he was not consistently candid in his communications with the board, hindering its ability to exercise its responsibilities.”

What the hell is happening at the most hyped company in the world?! Here are some totally speculative theories that occurred to us and others around the web.

1. Did Altman circumvent the board in a major deal?

Based on the board’s language and the way these giant tech companies work, this is the prevailing theory floating around right now. “Not consistently candid” is
a very diplomatic way of saying Altman lied.
</item 156>

<item 157>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
The idea, O’Hara said, is to rethink social networking from the ground up.

Ford shutters SaaS app for field work: Ford has shut down VIIZR, a software-as-a-service company that, along with Salesforce, built an app to help tradespeople
like plumbers, locksmiths and electricians to schedule field appointments, send invoices and manage customers, Kirsten reports. VIIZR, which was announced in
December 2021, was a separate company majority owned by Ford, with Salesforce as a minority investor.

Apple bets on generative AI: Apple CEO Tim Cook pushed back against the notion that the company was behind in AI on Apple’s Q4 earnings call with investors, as
he highlighted technology developments that Apple had made recently that “would not be possible without AI.” Cook also said that Apple was working on generative
AI technologies, lending credence to reports suggesting the company is on track to spend $1 billion per year on developing generative AI products.
</item 157>

<item 158>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Well, Bankman-Fried remembers it differently. See, Yedidia was just asking about Alameda’s risk profile, and Bankman-Fried wasn’t talking about insolvency at
all.

Also, when Singh and Bankman-Fried had the dramatic balcony conversation at their penthouse, it was just that Singh thought Alameda’s liabilities had gotten too
high, and FTX was spending too much money on marketing. But Bankman-Fried still thought that Alameda had more assets than liabilities, so it was all fine, and
besides, if Singh thought he was going to be better at marketing, he could take it over. It didn’t have anything to do with the money Alameda owed FTX at all.

Of course not! Bankman-Fried didn’t learn about the $8 billion liability associated with Alameda until October 2022, he said. And he learned it all by himself,
by looking at a computer database. When he found it, he was “very surprised!”
</item 158>

<item 159>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
In late 2019, Alameda had a negative balance on FTX. Because they sat in an open-plan office, Wang heard a trader ask Bankman-Fried if it was okay to keep
withdrawing money from that account. Bankman-Fried said it was okay as long as it was lower than FTX’s total trading revenue. He was the CEO of both companies
at the time.

Alameda also allegedly kept FTX from looking bad by assuming some of its losses.

The amount that Alameda was allowed to go negative began to creep up. Around 2019 or 2020, Wang checked the database and discovered that Alameda was negative by
about $200 million, which was more than the $150 million FTX made in revenue. That had to mean Alameda was taking customer money. It surprised him and he says
he discussed it with Bankman-Fried, who told him that he just needed to take into account the value of FTT. Wang said he trusted Bankman-Fried’s judgment and
didn’t pursue the issue further.
</item 159>

<item 160>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
A comprehensive list of 2023 tech layoffs From major layoffs at Google, Amazon and Microsoft to small fintech startups and apps

Last year’s techwide reckoning continues. The tech industry has seen more than 240,000 jobs lost in 2023, a total that’s already 50% higher than last year and
growing. Earlier this year, mass workforce reductions were driven by the biggest names in tech like Google, Amazon, Microsoft, Yahoo, Meta and Zoom. Startups
across many sectors also announced cutbacks through the first half of the year. And while tech layoffs slowed down in the summer and fall, it appears that cuts
are ramping up yet again.

Many economists have cautioned against fears of a recession, which would seem like a reason for optimism. But the momentum for a tech sector rebound has been
slow to build, resulting in tech companies continuing to cut back on their workforces and pivot from a growth mindset to one based on efficiency in the face of
stubborn market conditions.
</item 160>

<item 161>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
“We look forward to focusing on the momentum for the business and how we can help the retailers, especially the big retailers who are looking to us to innovate
for them, because this is a tough year for retailers.”

You might remember that Bolt, which provides checkout technology to merchants, and its co-founder Ryan Breslow, were subpoenaed last year by the SEC to
investigate whether the company violated any securities laws during fundraising in 2021 when Bolt was seeking its $355 million Series E round that valued the
company at $11 billion.

The investigation took about 15 months, but news of that probe didn’t go public until July of 2023. Shortly thereafter on August 23, the SEC said, in a letter
viewed by TechCrunch, it was not recommending an enforcement action for the company.

Kuruvilla spoke with me about how, exactly, the company can put something like this behind it, what it told customers and what’s next. Read more.
</item 161>

<item 162>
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
</item 162>

<item 163>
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
</item 163>

<item 164>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Cowards.

A swan song from the bird sanctuary: X has marked its value at $19 billion, according to internal documents, marking a 56% decrease in value since Elon Musk’s
purchase last year. Bad for shareholders and Musk, but potentially good for executives and employees, Amanda explains.
</item 164>

<item 165>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Google, which is also seeking to capitalise on surging demand for AI technology, saw revenue climb 11 per cent to $US76.7 billion, with net income of $US19.7
billion thanks to a recovery in digital advertising revenue. However, its closely watched cloud division, which houses its data storage business and many of its
AI efforts, missed Wall Street expectations. “Investors were disappointed by the relatively weak performance at its Google cloud platform, which is at risk of
falling further behind” competitors’ offerings, Jesse Cohen, a senior analyst at Investing.com, wrote in an email. Loading During trading hours, the S&P 500
slipped off session highs, led by losses in energy shares as oil slid below $US84 a barrel, but once again the index found support above the key 4200 mark.
Verizon Communications, 3M and General Electric climbed on bullish forecasts. Facebook and Instagram owner Meta dropped after being sued by California and dozen
of other US states over harmful youth marketing claims.
</item 165>

<item 166>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
In a note to employees Monday, Spotify founder and chief executive Daniel Ek — citing slow economic growth and rising capital costs — said right-sizing the
workforce is crucial for the company to face the “challenges ahead.”

TuSimple exits: When TuSimple went public in 2021, it was flying high as the leading self-driving trucks developer in the U.S. Now — after a string of internal
controversies and the loss of a critical partnership with truck manufacturer Navistar — TuSimple is exiting the U.S. altogether. TuSimple said in a regulatory
filing Monday that it’s laying off the majority of its U.S. workforce and selling assets here as it exits the country for Asia.

ZestMoney shuts down: ZestMoney — a buy now, pay later startup whose ability to underwrite small-ticket loans to first-time internet customers attracted many
high-profile investors, including Goldman Sachs — is shutting down following unsuccessful efforts to find a buyer.
</item 166>

<item 167>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
2. Do they disagree on long-term strategy?

Despite being the hottest tech company in the world right now and everyone talking about ChatGPT, OpenAI isn’t exactly a sound business. It’s shoveling money
into the furnace as fast as it can by serving, by all accounts, a fantastically expensive product at bargain-bin prices.

That’s all well and good for a year or two, but at some point that strategy changes from a growth hack to an existential liability. Could Altman and the board
have had irreconcilable differences on where that point lies?

This doesn’t seem so likely. The company has been very deliberately pursuing this very publicly, confidently and on a long-term basis. Altman and the board seem
to be in sync on this, at least for the present.

3. Do the numbers not add up?

On the other hand, could OpenAI be losing even more money than Altman admitted or projected? It seems impossible, but the costs of running this operation have
no precedent, nor really does the operation itself.
</item 167>

<item 168>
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
</item 168>

<item 169>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
That is despite the fact that the startup is now “four or five times bigger” than it was two years ago, according to co-CEO Erik Podzuweit, who co-founded the
company with Florian Prucker.

Today, Scalable Capital, which started as a digital wealth management platform, now describes itself as a full-service brokerage. It has 1.2 million savings
plans on the platform, which it tells me works out to over 600,000 customers, and close to €17 billion under management, with products covering ETFs, stocks,
funds, bonds, cryptocurrencies and derivatives, and loans. It gives users access to investing in 8,000 stocks, 2,500 ETFs and 3,500 funds among other products;
ETFs are the most popular today.

That speaks a lot to the ongoing pressure on startups amid a very tight market for finance at the moment in the region. (More on that theme in the latest
annual, barometric report from Atomico.)
</item 169>

<item 170>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
Meanwhile, Bankman-Fried tweeted. “FTX is fine. Assets are fine” and “We don’t invest customer assets even in treasuries.”

Pointing at Bankman-Fried, Rehn said, “This man stole billions of dollars from thousands of people.”

So how was the defense going to follow it up? I was very curious, having learned yesterday that Bankman-Fried had never been offered a plea deal since he and
his attorneys had told the government they wouldn’t negotiate. Surely there would be some manner of evidence, some something, that would have made him so
confident.

There was, instead, a metaphor.

Defense attorney Mark Cohen, with the energy of a patient father telling his obnoxious children a bedtime story, assured us that working at a startup was like
building a plane while flying it, and that FTX the plane had flown right into the perfect storm: the crypto crash.
</item 170>

<item 171>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
That decision was surprising to me based on how sources had described an all-hands meeting earlier in the week that was led by co-founder and CEO Kyle Vogt. In
that meeting, which came the day after the DMV suspended Cruise’s permit, Vogt and other leaders told staff the company had not paused operations elsewhere
besides California and gave no indication that the company was planning to. Instead, Vogt told employees the company was re-evaluating how it discloses
information to regulators to ensure it is clearly communicated, according to an account from sources who heard the call.

Cruise had even quietly launched driverless operations in Miami (just a few vehicles), a move that suggested the company was moving ahead despite its
significant problems in California.

What changed? Perhaps Cruise execs were pressured by GM or they looked around and realized that they were losing support from other states.
</item 171>

<item 172>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
The cheapest Cybertruck, a single-motor rear-wheel version with 250 miles of range, a 6.9-second zero to 60 miles per hour acceleration rate, won’t be available
until 2025. The all-wheel drive variant has an estimated 340-mile range and top speed of 112 mph.

The third variant, called the Cyberbeast, has three motors that delivers 845 horsepower, a 2.6-second 0 to 60 mph acceleration rate and a top speed of 130 mph.
The Cyberbeast has an estimated 320-mile range and $99,990 price tag. Both of the all-wheel drive and Cyberbeast versions have a claimed towing capacity of
11,000 pounds.

The company is also going to offer a range extender that will push the all-wheel drive version to an estimated 470 miles and the Cyberbeast to more than 440
miles of range.
</item 172>

<item 173>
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
</item 173>

<item 174>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Google is now making it the default sign-in method for all users.

2 sec, let me text you some cash: When questioned about Mastercard’s prospects in emerging markets such as India, Mastercard’s CFO Sachin Mehra praised UPI for
helping with digitization but voiced reservations about its commercial sustainability, saying it is an “incredibly painful experience” for ecosystem
participants.

Bravely browsing — or searching — for a new job . . . : Brave Software, the maker of Brave Browser and Search, confirmed that it has laid off 9% of its
workforce across departments.
</item 174>

<item 175>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
At the same time, domestic RMB funds play an increasing role in funding critical tech sectors. Zhipu AI, one of China’s most ambitious challengers to OpenAI,
for instance, raised financing in RMB instead of USD.

Even having the Chinese branches of famed American VCs listed on the cap table might deter U.S. investors from funding Chinese founders in their backyard. Local
investors are now shunning Chinese “links”, of which definition is ever evolving and broadening, at all costs.

The country’s USD investors continue to deploy capital in industries that aren’t in the crosshairs of U.S.-China competition, but overall, their activity has
dwindled significantly due to the changing regulatory and geopolitical currents, coupled with a slowing economy. The year 2022 saw just $14.5 billion invested
in Chinese companies by U.S.-headquartered VCs, compared to $45.4 billion the year before, according to a report from research firm PitchBook.
</item 175>

<item 176>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
According to McKinsey, companies that improved women’s representation outperformed their industry from 2019 to 2022 when compared to other companies with data
from the same time period.

“When there is gender parity of the board, that company tends to perform higher than the average,” she said. The question is “why is it the best kept secret and
why aren’t organizations responding to this faster and better?”

War

Like many companies in Israel, Tel Aviv-based Check Point (CHKP) has been impacted by the war, as Hollenbeck said some of its employees have been killed and
others have been called to serve.

However, she stressed operations are normal and business is continuing as usual. Check Point (CHK) has levels of redundancy around the world and research and
development happening in several locations, she said.

In addition, the company’s supply chain is 100% outside of Israel and tech support centers and data centers are found around the world.
</item 176>

<item 177>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Nike reported revenue Thursday that fell short of Wall Street's sales expectations for the first time in two years, but it beat on earnings and gross margin
estimates, sending its stock soaring in after-hours trading.

Here's how the sneaker giant performed during its fiscal first quarter compared with what Wall Street was anticipating, based on a survey of analysts by LSEG,
formerly known as Refinitiv:

Earnings per share: 94 cents vs. 75 cents expected

Revenue: $12.94 billion vs. $12.98 billion expected

The company's reported net income for the three-month period that ended August 31 was $1.45 billion, or 94 cents per share, compared with $1.47 billion, or 93
cents per share, a year earlier.

Sales rose to $12.94 billion, up about 2% from $12.69 billion a year earlier. Revenue for the quarter was just shy of the $12.98 billion analysts had expected,
according to LSEG.
</item 177>

<item 178>
SoftBank Corp takes 51% of Cubic Telecom for $513M to drive into the connected car world (TechCrunch, 2023-12-05T07:24:23+00:00)
Automakers and technology companies are building ever-more sophisticated digital platforms into the future generations of cars and other vehicles. Today, a
startup that’s built a system to make it easy to connect that software and hardware to wireless networks has picked up a major round of funding.

Cubic Telecom, which provides a software-based networking solution for vehicles (and other devices) to link up with mobile networks in whichever country they
happen to be, has picked up €473 million ($513 million at today’s rates) from SoftBank Corp. SoftBank is taking a 51% stake in the Dublin-based startup, valuing
it at just over $1 billion (€927 million).

This effectively makes Cubic Telecom a consolidated subsidiary of SoftBank. Barry Napier will stay on as CEO and will have a seat on the board of the company.
</item 178>

<item 179>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
The question is whether Uber believes in the long-term income potential of freight.

So what?

When discussing Uber’s results internally, our vibe was that it is a very profitable and healthy company today, albeit one that is not growing as fast as the
market had hoped. The fact that Uber’s share price is up as we write this indicates that investors are content thus far to excuse the small Q3 misses and keep
their eyes more focused on its year-over-year improvements and forward guidance. More when we get Lyft’s numbers.
</item 179>

<item 180>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
They created a spreadsheet to try to figure out how negative Alameda was. The spreadsheet we saw had several pages of attempts to reconcile. Wang figured that
Alameda owed FTX about $11 billion. FTX’s revenue at the time was about $1.5 billion.

Ellison, Singh, Wang, and Bankman-Fried met in the Bahamas office. Alameda’s lenders wanted their money back, and Bankman-Fried directed the group to pay back
the lenders using FTX customer funds. Bankman-Fried considered shutting down Alameda, and even wrote a long memo about it. But Wang says that in a now-deleted
Signal discussion about the memo, he told Bankman-Fried and Singh that they could not shut down Alameda because they couldn’t repay its debt.

Another empty Signal chat, along with its setting to delete messages after a week, was shown to the court. Its members were Ellison, Singh, Wang, and
Bankman-Fried.

Things happened quickly for Wang in November.
</item 180>

<item 181>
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
</item 181>

<item 182>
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
</item 182>

<item 183>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
If you’re not, consider signing up. Here are a few highlights from this week:

Bitcoin surge: Jacquelyn writes about Bitcoin’s rapid-fire ascent to $44,000, which came on the back of roughly 25% gains in the last week. Her piece for TC+
explores what’s driving Bitcoin’s price ascent and similar value gains among other tokens — and whether the good vibes continue into the new year.

To swap, or not to swap: Tim reports on how consumer EV battery swapping could usher in freedom for a wide range of people, allowing them to participate in the
EV transition in ways that traditional built-in batteries don’t. The challenge is making the unit economics work.

Coinbase and Robin and the future of fintech: Investors are betting that consumer trading of equity and crypto is rebounding and are consequently pushing the
value of some former startups higher, Alex writes. That could spell good news for startups offering consumer trading services directly — or indirectly, for that
matter.
</item 183>

<item 184>
What’s up with Tesla’s Cybertruck? Everything to know about much-hyped electric pickup (TechCrunch, 2023-11-30T12:05:46+00:00)
What’s up with Tesla’s Cybertruck? Everything to know about the much-hyped electric pickup

After four years, the long-awaited launch of the Tesla Cybertruck electric pickup has come and gone.

The boxy vehicle is Tesla’s first new model since 2020, when it started delivering the Model Y. Yet, Cybertruck’s initial debut predates that moment; Tesla CEO
Elon Musk showed off an early version of the pickup at a memorable 2019 event, when it accidentally smashed two windows while attempting to demonstrate
Cybertruck’s durability.

Here we’ll answer some questions we figured a brave explorer such as yourself might ask (err… type in a search bar) about Tesla’s Cybertruck, including details
on the vehicle’s specs, availability and design of the vehicle. The first deliveries, in which about 10 high-profile customers like Reddit co-founder Alexis
Ohanian took possession of the truck, occurred November 30 at the Tesla Gigafactory in Austin.
</item 184>

<item 185>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
I think the leadership at Hyundai — the chairman visited me last week, and we’re in close touch with him and the people who work with him — think that getting
into the 22nd century is an important thing to do and we’re getting started on it now.”

Pratt adds, “There’s actually this alignment that’s happening between cars and robotics, as well. Rod Brooks was the one who a few years ago said that modern
cars are eldercare robots. I think that’s really true. You think about the amount of computers in them, the amount of software that’s in them. TRI has different
divisions inside of it, one of which works on very advanced things in cars that is completely overlapping with some of the software and some of the concepts
that we’re using in the robotics space.”

For its part, the Boston Dynamics AI Institute lists three key pillars of its research: intelligence, dexterity and mobility. That’s effectively making robots
that are smarter, better at mobile manipulation and move more dynamically.
</item 185>

<item 186>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
As a result of today’s testimony, I am both more and less confused. I am clearer on what probably happened at FTX. What I don’t understand is why Gary Wang did
it.

Wang was the co-founder and chief technology officer of FTX, as well as the co-founder of Alameda Research. He owned only 10 percent of Alameda and 17 percent
of FTX. He got a $200,000 a year salary, with no performance bonuses. (Okay, sure, at times he was a billionaire on paper.) By contrast, Bankman-Fried owned 90
percent of Alameda and 65 percent of FTX.

Yet Wang’s testimony suggests he took bizarre risks for his own relatively small share. Bankman-Fried didn’t code, so none of his fingerprints are on the
technical changes that let FTX allegedly defraud its customers and investors. Meanwhile, Wang supervised the code behind a key prosecution claim: that Alameda
Research was afforded secret, special privileges with FTX’s funds.
</item 186>

<item 187>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
So far, its plan to forgo the gigafactory for local microfactories has proved anything but, writes Harri — thanks to missed production targets, low cash
reserves, layoffs and a pivot.

Audio

It’s winter, it ain’t getting warmer (at least here in NYC), and I’d argue that there’s no better place to be than snuggled up indoors with a podcast for
company. If you’re in need of material, TechCrunch has a few that should definitely be on your radar.

This week on Equity, the crew dove deep into the encouraging signs from the fintech startup market, starting with Klarna’s Q3 results. From there, they looked
at buy now, pay later consumer behavior and fintech fundraising results with a 2021 flavor.

Meanwhile, Found featured Nasrat Khalid of Aseel, which started as an e-commerce company making it possible for local artisans in Afghanistan to sell to
customers across the world.
</item 187>

<item 188>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Listen to TC+ editor Alex Wilhelm and I talk more about how there’s plenty of market share to go around in Friday’s episode of the Equity podcast below. — Mary
Ann

PayPal is being sued for alleged “Draconian” payment policies

On October 5, Mary Ann broke the news that PayPal has been hit with a class action lawsuit by consumers represented by law firm Hagens Berman alleging that the
fintech giant’s anti-steering rules stifle competition against lower-cost payment platforms such as Stripe and Shopify. Specifically, according to an
investigation conducted by the firm’s consumer rights attorneys, PayPal has subjected consumers to excess charges when purchasing from online merchants that
accept PayPal or Venmo.

Someone commented on social media that they didn’t see the problem with what PayPal is doing and questioned whether or not Visa and Mastercard do the same
thing. So I went back to the attorneys who filed the lawsuit, who noted that the “anti-steering rules” are not the first of their kind.
</item 188>

<item 189>
Tesla ‘digs its own grave with the Cybertruck,’ Convoy collapses and Rivian scores a win at Rebelle (TechCrunch, 2023-10-22T19:15:29+00:00)
Tesla’s shares, which are priced more as a tech stock than as an automaker’s stock, were down after Q3 earnings. Investors were clearly feeling skittish after
Tesla reported a gross margin of 17.9%, down from 25.1% in the same period last year. That’s also down from Q2’s margins of 18.2%. As a result, profits fell 44%
to $1.85 billion in Q3 from the same year-ago period.

Investors see the falling margins and Tesla’s price cuts as proof that demand is lessening for the vehicles as other EVs take market share and rising interest
rates make it difficult for many buyers to afford big ticket purchases. The company also reported that solar deployments slipped 48% in Q3 from the same period
last year. But the company made up for it by pulling in a 90% spike in energy storage deployments.

Tesla also gave some updates about its long-delayed Cybertruck.
</item 189>

<item 190>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
Prosecutor Danielle Sassoon had run an effective direct examination, creating an easy-to-follow narrative. By contrast, Cohen appeared to be bumbling around,
taking up one topic only to abruptly pivot. Sure, we’re still in the prosecution’s case, but Cohen had all night to prepare his lines of questioning.

Apparently, Alameda had a problem with retaining accountants

We established that Bankman-Fried had a much larger appetite for risk than Ellison. I thought perhaps it might be building to something, but this line of
questioning was quickly dropped. We established that Bankman-Fried and Ellison reacted differently to stress, and that they also had different approaches to
media: namely, that Ellison avoided it while Bankman-Fried sought it out. Okay?

We discovered that there was one accountant at Alameda in 2021, and two more junior accountants were hired in 2022. Apparently, Alameda had a problem with
retaining accountants, which didn’t surprise me much; CEOs generally don’t do the balance sheets for their companies.
</item 190>

<item 191>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Also reporting: Science Applications International Corporation (SAIC), Fusion Fuel Green PLC (HTOO), IDT Corporation (IDT), JOANN (JOAN), RGC Resources(RGCO),
and more.

Tuesday, December 5

NIO (NIO)

NIO (NIO) is all set to release its Q3 earnings before the bell on Tuesday. The Wall Street consensus remains at Buy, while Seeking Alpha’s Quant Ratings
maintain a Hold rating on the stock due to concerns about profitability and valuation.

On Friday, the EV maker announced that deliveries rose 12.6% Y/Y but dipped roughly 1% M/M to 15,959 vehicles in November.

Stone Fox Capital, an SA Investing Group leader, notes that NIO's stock has fallen below $8, attributing the move to fluctuating monthly delivery numbers and
inconsistent EV deliveries. Despite achieving an electric vehicle delivery record in Q3, the recent 10% workforce reduction raises concerns for Q4, Stone Fox
Capital noted.
</item 191>

<item 192>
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
</item 192>

<item 193>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
In business segment terms, Uber generated $17.9 billion in ride-hailing bookings (+31% year over year), and $16.1 billion worth of delivery bookings (+18%).
Those key business groups at the company generated $5.1 billion and $2.9 billion in revenue, respectively, during the September quarter.

There’s nuance to the revenue figures that we need to consider as the rule-changes in question do affect startups that operate in related categories. On the
ride-hailing front, Uber told its investors that its Q3 2023 revenue was “negatively impacted by business model changes in some countries that classified
certain sales and marketing costs as contra revenue by $161 million.” That was not the only legal change that led to Uber’s results changing shape. Under its
delivery business results, the company added that its revenue result was “negatively impacted by business model changes that classified certain sales and
marketing costs as contra revenue by $360 million.”

The combined impact of those two items was 8 percentage points of growth.
</item 193>

<item 194>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
(TDOC), Dow (DOW), Snap (SNAP), Texas Instruments Incorporated (TXN), Halliburton Company (HAL), Corning Incorporated (GLW), Novartis AG (NVS), Waste Management
(WM), Spotify Technology S.A. (SPOT), Kimberly-Clark (KMB) and more.

Wednesday, October 25

Meta Platforms (META)

Facebook parent Meta Platforms (META) is scheduled to announce its Q3 results after the close on Wednesday. After exceeding expectations in Q2, the social media
giant forecast Q3 revenue in the range of $32B–$34.5B.

SA contributor Dair Sansyzbayev, who is extremely optimistic about the company's near-term prospects, says, "Meta Platforms stock remains undervalued despite a
tripling price since November 2022. Quarterly earnings show revenue growth, profitability, and solid cash flow, while Meta's expansion and large user base
present potential revenue streams."
</item 194>

<item 195>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
September 2023

IronNet

In a regulatory filing published September 29, the cybersecurity startup has ceased all business activities as it prepares for Chapter 7 bankruptcy and has laid
off its remaining staff.

Naughty Dog

Is reportedly cutting at least 25 contract developers, two sources familiar with the situation told Kotaku.

Epic Games

Announced on September 28 that the Fortnite maker is laying off 16% of its workforce, amounting to 870 people.

Talkdesk

An impacted employee confirmed on September 27 that at least 140 people, if not more, were affected by Talkdesk’s third round of layoffs in less than 14 months.

Byju’s

Announced on September 26, the company plans to cut 5,000 jobs due to restructuring efforts. The startup has eliminated more than 10,000 positions in the past
two years.

Roblox

Confirmed to TechCrunch on September 21, Roblox let go of 30 employees in its talent acquisition organization. No other teams are impacted.
</item 195>

<item 196>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
That was the basis of the worst of her testimony — and the spreadsheet from hell.

Ellison said she’d prepared the spreadsheet at Bankman-Fried’s request in the fall of 2021 and shared it with him. The point was risk analysis around paying
back Alameda’s loans if they were abruptly recalled by Genesis, their lender. Bankman-Fried wanted to use $3 billion for venture investments, so Ellison was
ballparking what that would do to Alameda’s risk. In the as-is scenario, if things went south, she figured there was a 30 percent chance they wouldn’t be able
to meet the loan recalls. If Bankman-Fried used $3 billion to make investments, there was a 100 percent chance they couldn’t meet the recalls, even with FTX
customer funds.

Echoing Bankman-Fried and Ellison’s romantic relationship, FTX was keeping cozy private ties with Alameda yet publicly holding it at arm’s length

The problem here wasn’t really the math, which seemed pretty arbitrary.
</item 196>

<item 197>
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
</item 197>

<item 198>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.

If Flexport acquires the technology, the company plans to restore Convoy’s trucking services for as many customers and partners as possible, according to WSJ’s
source. And folks, that’s going to cost money. Is Petersen’s reign of financial frugality already over?

Other deals that got my attention …

Faction, the driverless tech developer, raised an undisclosed amount in a round led by TDK Ventures. Ducera Partners, Trucks Venture Capital and Fifty Years
also joined the round.

Ola Electric raised $384.4 million in a funding round, which included about $240 million in debt. Singapore’s sovereign wealth fund Temasek led the funding
round and Indian government-backed lender State Bank of India bankrolled the debt.
</item 198>

<item 199>
A comprehensive list of 2023 tech layoffs (TechCrunch, 2023-09-28T20:04:20+00:00)
February 2023

Twitter

Announced on February 26, the company laid off more than 200 employees, including Esther Crawford, Haraldur Thorleifsson and Leah Culver. Since Musk took over
Twitter in October last year, the company’s headcount has fallen by more than 70%.

Poshmark

Announced February 24, Poshmark confirmed with TechCrunch that less than 2% of its workforce was affected, primarily in the U.S. The company employs roughly
800+ employees.

Green Labs

We do not have an exact figure of how many Green Labs plans to lay off its staff. Green Labs confirmed to TechCrunch that it is conducting a round of layoffs
that could impact at least 50% of its workforce.

Chipper Cash

Announced on February 20, the African cross-border payments platform conducted a second round of layoffs just 10 weeks after it cut approximately 12.5% of its
workforce. Chipper Cash relieved almost one-third of its workforce, about 100 employees.
</item 199>

<item 200>
Sam Altman ousted as OpenAI’s CEO (TechCrunch, 2023-11-17T20:41:13+00:00)
Microsoft has poured $13 billion into OpenAI so far and has what amounts to a 49% stake in the company. The former’s stock price fell more than 1% in the last
30 minutes of trading, after Altman’s departure was announced; Axios reports Microsoft was notified Altman would be leaving “minutes” before the public
announcement.

OpenAI was founded as a nonprofit in 2015, but restructured in 2019 as a “capped-profit” company to raise capital — an acknowledgement of the huge costs
associated with training cutting-edge AI systems. Underlining the point, Altman said in an interview this week with the Financial Times that he “hoped”
Microsoft would increase its investment to help pay for “huge” imminent model training costs.

When contacted via email, OpenAI’s press relations declined to comment beyond the official blog post.
</item 200>
=== END ITEM id=97fd2e7ed4c7ac55 ===
