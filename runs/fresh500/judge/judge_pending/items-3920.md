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

This file has 2 items.

=== ITEM id=22f8b27c0c3fc61a ===
Gold sentences and facts:
Sentence 0: The company's reported net income for the three-month period that ended August 31 was $1.45 billion, or 94 cents per share, compared with $1.47 billion, or 93 cents per share, a year earlier.
  Fact 0.0: The company reported net income of $1.45 billion for the three-month period that ended August 31.
  Fact 0.1: The company's net income for that period was 94 cents per share.
  Fact 0.2: A year earlier, the company's net income was $1.47 billion.
  Fact 0.3: A year earlier, the company's net income was 93 cents per share.
Sentence 1: In its recent earnings report, the Nasdaq-listed company mentioned a 10.2% year-on-year drop in its revenue of $91.8 million, resulting in a net loss of $3.1 million, down from a net income of $56.4 million in the same quarter last year.
  Fact 1.0: The company is Nasdaq-listed.
  Fact 1.1: In its recent earnings report, the company mentioned a 10.2% year-on-year drop in its revenue.
  Fact 1.2: The company's revenue was $91.8 million.
  Fact 1.3: The company reported a net loss of $3.1 million.
  Fact 1.4: The net loss was down from a net income of $56.4 million.
  Fact 1.5: The $56.4 million net income was in the same quarter last year.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Following a sluggish July, retail sales picked up during the month of August to rise 4.6% compared to the prior year, beating expectations of a 3% growth
forecast by Reuters.

"We feel good about the market there and our position," said CEO John Donahoe, adding he's traveled to China twice in the last four months. "Frankly, a couple
things stand out. One, sport is back in China, you can just feel it, and that gives us great confidence about the future and the Chinese consumer in our
segment, regardless of the macroeconomic outlook there."

Nike saw sales jumps in every region besides North America, its largest market by revenue. Sales in North America fell 2% from the year-ago period to $5.42
billion, just above the $5.39 billion analysts had expected, according to StreetAccount.

In Europe, the Middle East and Africa, sales were up 8% at $3.61 billion.
</item 2>

<item 3>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
Uber reported third-quarter earnings on Tuesday that show a profitable ride-hail and delivery company that’s chugging along in spite of slowing growth in some
sectors.

The company reported revenue of $9.3 billion, an 11% increase year over year. Investors had expected Uber to report revenues of around $9.5 billion (FactSet,
Refinitiv), meaning that despite the company’s growth, it fell short of estimates. Turning to profitability, Uber reported net income of $221 million in the
third quarter, or 10 cents per share, compared with a net loss of $1.2 billion, or 61 cents per share, in the same quarter last year. Again, the company fell
short of expectations that it would generate 12 cents in per-share profit.

Looking ahead, Uber anticipates gross bookings of $36.5 billion to $37.5 billion, up just 6% at the top-end from its Q3 result.
</item 3>

<item 4>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
That compared with the $3.51 billion analysts had expected. Sales in its Latin America and Asia Pacific unit came in 2% higher at $1.57 billion, just shy of the
$1.59 billion analysts had expected, according to StreetAccount.

The Converse brand, on the other hand, fell well short of expectations for a second quarter in a row. Sales came in at $588 million, down 9% compared to the
year-ago period. Analysts had expected sales to be about $660 million, according to StreetAccount.

Nike's direct channel, which includes its owned stores and its digital channel, led the retailer's growth during the quarter and was up 6% compared to the prior
year. In June, the company noticed that shoppers were shifting towards its stores over its digital channels, signaling consumers are getting closer to
pre-pandemic shopping habits.
</item 4>

<item 5>
Uber’s Q3 numbers include impressive profitability gains, slower-than-expected growth (TechCrunch, 2023-11-07T17:03:41+00:00)
After reporting, shares of Uber are up 1.6% in trading, after an up-and-down morning of shares exchange.

Against a backdrop of macroeconomic uncertainty, the former startup darling’s results can be viewed as an indication that its business model has matured and is
now in a stable, profitable and cash-generating position. On the other hand, under-performing demand results from a company as global as Uber could indicate
that consumer spend is coming in lighter than anticipated.

For startups in the transport and on-demand sectors, Uber’s earnings are a regular informational zeitgeist. So let’s work to understand where Uber’s revenue
came from in the third quarter, and how each of its top-line sources converted — or not — to bottom-line results.

Where did the money come from?

In the third quarter, Uber saw total bookings rise from $29.1 billion to $35.3 billion, a gain of around 21%.
</item 5>

<item 6>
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
</item 6>

<item 7>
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
</item 7>

<item 8>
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
</item 8>

<item 9>
Nike’s fiscal Q1 revenue rose 2% to $12.94 billion, narrowly missing estimates ($12.98 billion)—its first revenue miss in two years. EPS beat at 94 cents versus
75 cents expected; net income was $1.45 billion. Gross margin slipped 0.1 points to 44.2%, above forecasts, and shares climbed about 8% after hours. China sales
rose 5%, North America fell 2%, and Converse dropped 9
</item 9>

<item 10>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
With no single partner representing more than a mid-single digit of Nike's total business," said Friend.

"While the ultimate landing spot of digital and direct isn't as clear, we do believe we're going to be a more direct and a more digital company, and a more
profitable company," he said. "And there's a channel mix and channel profitability opportunity that comes with that as well."

Meanwhile, inventories fell 10% to $8.7 billion. The drop was driven by a decrease in units but offset by product mix and higher manufacturing and production
costs.

"On the whole, we're very comfortable with the level of inventory in the marketplace in relation to the retail sales that we're seeing as we begin increasing
levels of wholesale sell in our second half," said Friend.

Amid decades-high inflation rates, consumers have been pulling back on apparel and footwear. With the resumption of student loan payments looming ahead, some
analysts expect those sectors to take an even greater hit.
</item 10>

<item 11>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
The company is not limited to two-wheelers in its home country but also offers its swapping-battery technology to players that run auto-rickshaws.

Nonetheless, the growth of Gogoro is stagnant and is even dropping in Taiwan, as Luke admitted to TechCrunch.

In its recent earnings report, the Nasdaq-listed company mentioned a 10.2% year-on-year drop in its revenue of $91.8 million, resulting in a net loss of $3.1
million, down from a net income of $56.4 million in the same quarter last year.

He underlined there were a couple of reasons for seeing a decline in its financials and dropping its business in Taiwan. First, he said, it was due to a
lobbying effort against the speed of electric vehicle adoption after the 2020 elections. Second, the country took some time to return from the COVID-19
pandemic.

“Taiwan has always been a pilot for us,” Luke stated.
</item 11>

<item 12>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
"We continue to see that consumers want to connect directly and personally with our brands and in fact, member engagement within our direct business is up
double digits versus the prior year with increasing average order values," said Friend.

"Our stores delivered an especially strong quarter with traffic up double digits from last year, and members driving an increasing share of our business as
consumers shifted from our digital to physical channels... Our team was nimble in transitioning inventory to capture higher full-price sales across our entire
store fleet," he said.

When it comes to its wholesale revenues, Nike's relationship with those partners have been rocky. As the company has pivoted to a direct-to-consumer model, it
has focused on driving sales online and in its stores at the expense of its wholesale accounts.

However, as Nike grappled with excess inventories throughout 2023, it relied on those partners to move through that merchandise. It has now restored its
relationship with both Macy's and DSW – accounts that it previously cut in favor of its DTC strategy.
</item 12>

<item 13>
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
</item 13>

<item 14>
Earnings week ahead: DocuSign, NIO, Broadcom, GameStop and more (Seeking Alpha, 2023-12-03T13:02:00+00:00)
Also reporting: Lululemon Athletica (LULU), Dollar General Corporation (DG), Ciena Corporation (CIEN), Smartsheet (SMAR), Vail Resorts (MTN), Planet Labs PBC
(PL), Guidewire Software (GWRE), The Cooper Companies (COO), HashiCorp (HCP), Lakeland Industries (LAKE), Greif (GEF), Liquidity Services (LQDT), GMS (GMS),
Methode Electronics (MEI), Hooker Furnishings Corporation (HOFT), DLH Holdings (DLHC), SecureWorks (SCWX), and more.

Friday, December 8

Hello Group (NASDAQ:MOMO) will release its Q3 earnings results before the opening bell on Friday. Following upbeat Q2 results, the company saw a softer Q3 and
anticipated a drop in revenues of 10.3% to 7.2% Y/Y.

The Seeking Alpha's Quant Ratings moved to a Hold recommendation just days before the earnings announcement.
</item 14>

<item 15>
The ASX was set to open lower after Wall Street ended September with further losses; Brent crude also weakened. US student-loan repayments could curb consumer
spending, while possible delays to jobs and inflation reports may complicate the Fed’s data-led rate decisions ahead of its November 1 meeting. Nike rose 6.7%
on stronger-than-expected quarterly profit, supported by overseas sales. Blue Apron surged 134.5% after agreeing to a $US103 million cash takeover by Wonder
</item 15>

<item 16>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Jefferies conducted a survey on U.S. consumer spending and found 54% of respondents plan to spend less on apparel and accessories. Meanwhile, 46% plan to spend
less on footwear, which doesn't bode well for Nike.

It's still too early to gauge the impact of student loan payments on Nike. Its first quarter ended in late August, and payments aren't set to resume until
October.

During the quarter, footwear sales rose 4% to $8.4 billion, making up about 68% of Nike's total sales. Apparel was down 1% at $3.4 billion.

Correction: Nike's gross margin fell 0.1 percentage points. An earlier version of this story misstated that figure.
</item 16>

<item 17>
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
</item 17>

<item 18>
The Dec. 4–8 earnings calendar includes GitLab, NIO, GameStop, DocuSign, Broadcom, Dollar General, Lululemon, MongoDB and others. Highlights: NIO reports
Tuesday amid weak profitability concerns and uneven deliveries; GameStop reports Wednesday after a sharp stock rally, with analysts expecting a $0.08 loss and
$1.18B revenue; DocuSign and Broadcom report Thursday. DocuSign’s outlook is $690M revenue; Broadcom’s $
</item 18>

<item 19>
Relative valuation compares stock multiples with growth, peers, history and rates; align equity and enterprise metrics appropriately. Nike Q1 revenue was
$12.94B (+2%), slightly below forecasts, but EPS beat; shares rose 8%. NTPC’s contracted, cost-plus model and renewable expansion support growth. Cybersecurity
demand rises; Check Point beat estimates, while Palo Alto is buying Talon and Dig. SoftBank bought 51% of connected-vehicle firm Cubic Telecom. Big-tech and
</item 19>

<item 20>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Some analysts expected Nike's wholesale revenue to be sluggish during the quarter because excess inventories have been a problem throughout the retail industry
– and some wholesalers are being more particular in what they order to avoid another backlog.

Wholesale revenue during the quarter was flat compared to the year-ago period at $7 billion.

Both Donahoe and Friend made it clear to analysts that Nike is ready to meet customers in all channels — including through wholesalers and directly. The
retailer shouted out Dick's Sporting Goods as one of its key partners and noted that it's still in the process of resetting its business with Footlocker , which
has seen two quarters in a row of plunging sales and profits.

Despite the shift in how it's working with wholesalers, Nike insisted that direct sales will pave the way to its future growth.

"Ultimately, we have a segmented portfolio of strong partners across price points and channels. With no single partner representing more than a mid-single digit
of Nike's total business," said Friend.
</item 20>
=== END ITEM id=22f8b27c0c3fc61a ===

=== ITEM id=c3b41d91fccea91b ===
Gold sentences and facts:
Sentence 0: But “all of that, all of it, was built on lies,” Rehn declared to the jury.
  Fact 0.0: Rehn declared to the jury that 'all of that, all of it, was built on lies'
Sentence 1: Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front, Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.
  Fact 1.0: Caroline Ellison is Bankman-Fried's on-again off-again girlfriend
  Fact 1.1: Caroline Ellison is the CEO of Alameda
  Fact 1.2: Bankman-Fried used Caroline Ellison as a front to have 'secret access' to customer money, both cash and crypto, the government claimed
Sentence 2: He was the richest person in the world under 30 [and] he was going to spend it to save humanity from extinction,” he said.
  Fact 2.0: A speaker said that a person was the richest person in the world under 30
  Fact 2.1: A speaker said that the person was going to spend his wealth to save humanity from extinction
Sentence 3: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 3.0: The prosecution portrayed Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence
  Fact 3.1: The defense argued that the FTX founder acted in good faith
  Fact 3.2: The defense argued that the FTX founder never meant to commit fraud or steal
  Fact 3.3: The defense argued that the FTX founder basically got in over his head

Retrieved items:
<item 1>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
I’ve got some shitty ex-boyfriends, but none of them made me the CEO of their sin-eater hedge fund while refusing to give me equity and bragging about how there
was a 5 percent chance they’d become the president of the United States, you know? Absolutely counting my blessings after Caroline Ellison’s first day on the
stand. I wonder how many of the nine women on the jury are doing the same.

Ellison was the head of Alameda Research, the aforementioned hedge fund, during the implosion of it and FTX. She’s already pleaded guilty to criminal charges
stemming from one of the worst romantic relationships I’ve ever heard of, and her testimony was widely anticipated before the trial. Today, that took the form
of discussing a damning spreadsheet — one she prepared for her ex and boss Sam Bankman-Fried, now the defendant in a criminal fraud trial.

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy.
</item 1>

<item 2>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
It is easy to lie with words and harder to lie with money. Bankman-Fried went around telling people that he wanted to make a lot of money to give it away, an
idea of the Effective Altruism movement that Bankman-Fried affiliated himself with — but the amount of money he funneled to his Paper Bird vehicle alone was ten
times the size of his philanthropic spending as outlined by Easton. And it was all vastly outweighed by his investments — the places where he could prove he was
very smart by investing in the right companies early.

And in brief, explosive testimony, former FTX lawyer Can Sun demonstrated what Bankman-Fried’s tactic was. During the days in November when the exchange
imploded, Bankman-Fried was trying to raise money from Apollo, the private equity group. Apollo wanted an explanation for what had happened, and so
Bankman-Fried came to Sun to ask him to come up with justifications for the missing funds.
</item 2>

<item 3>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Come Tuesday, our eyes will be trained on the Manhattan Federal Court for the trial of Sam Bankman-Fried, the disgraced cryptocurrency entrepreneur accused of
orchestrating “one of the biggest financial frauds in American history”: the multibillion-dollar collapse of FTX, the crypto exchange he founded and led.

SBF, as he’s known, has pleaded not-guilty to some seven charges of fraud and conspiracy. But, as we wait to hear both his version and the government’s version
of what happened, there will be another tale recounting how things played out: “Going Infinite,” a book by Michael Lewis chronicling the rise and fall of SBF,
is set to debut on the first day of the trial.

The episode has fired up a lot of people, indignant at what they feel was too-easy treatment for someone who many believe brought down the whole crypto house.

60 Minutes got rightly community noted here.
</item 3>

<item 4>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Rather, he was willing to give up his personal wealth to make customers whole, Cohen argued.

“In the end, Sam started and built two billion-dollar businesses,” he concluded. “He didn’t steal any money.”

A Frenchman who lives in London testifies in New York

After lawyers from both sides depicted two very different Bankman-Frieds, the prosecution called its first two witnesses to the stand—and they weren’t
blockbuster names or former lieutenants-turned-government-cooperators, like Ellison.

The first was a victim: Marc-Antoine Julliard, a Paris-born cocoa trader who lives in London. In 2021, Julliard, who had coiffed hair and spoke with a strong
French accent, decided to invest in crypto and landed on FTX as his exchange of choice, where he traded cryptocurrencies like Bitcoin and Dogecoin.

On Nov. 8, in the crypto exchange’s final few days, he tried to pull out his cash and crypto.
</item 4>

<item 5>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 5>

<item 6>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Assistant United States Attorney Nicolas Roos questions Gary Wang during Sam Bankman-Fried's fraud trial over the collapse of FTX, the bankrupt cryptocurrency
exchange, at Federal Court in New York City, U.S., October 6, 2023, in this courtroom sketch. Jane Rosenberg | Reuters

An $8 billion bug

Adam Yedidia, who was the prosecution's second witness on Wednesday, continued his testimony on Thursday. Yedidia met Bankman-Fried in college at MIT, and the
pair remained close friends. Yedidia, assuming a robotic posture on the stand, worked out of FTX's Hong Kong office from January to October of 2021 and then in
the Bahamas until last year's collapse. In his testimony, he referred to a group Signal thread called "People of the House," referring to Bankman-Fried's $35
million penthouse, where many employees lived.
</item 6>

<item 7>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
I have never seen Sam Bankman-Fried so still as he was during the prosecution’s opening statement. The characteristic leg-jiggling was absent. He barely moved
as the prosecutor listed the evidence against him: internal company files, what customers were told, the testimony of his co-conspirators and his own words.

His hair was shorn, the result of a haircut from a fellow prisoner, the Wall Street Journal reported. He wore a suit bought at a discount at Macy’s, per the
Journal; it hung on him. He appeared to have lost some weight.

“All of that was built on lies.”

Bankman-Fried, at this time last year, had a luxury lifestyle as the CEO of crypto exchange FTX, said the assistant US attorney, Thane Rehn, in the cadence of a
high schooler delivering his lines in a student play. Bankman-Fried hung out with Tom Brady. He was on magazine covers, lived in a $30 million penthouse, and
spent time with world politicians.
</item 7>

<item 8>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“One year ago, it looked like the defendant was on the top of the world,” began Thane Rehn, a prosecutor for the government, in his opening statement. The
former CEO of FTX oversaw a supposedly thriving crypto exchange, jetted between international locales, and hobnobbed with celebrities like Tom Brady and Larry
David. He repeatedly emphasized to customers that their money was safe and secure.

But “all of that, all of it, was built on lies,” Rehn declared to the jury. “Behind the curtains, he was not what he appeared to be.” What followed was a
roughly 30-minute story that repeatedly emphasized how Bankman-Fried allegedly stole customer funds to facilitate his jet-setting lifestyle, donate millions to
political candidates, and finance risky bets.

The key to his alleged scheme? Alameda Research, a crypto hedge fund he also owned, argued Rehn.
</item 8>

<item 9>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
All the co-conspirators seem oddly younger than their years, as though they got stuck in the “math camp forever” environment Bankman-Fried created for them and
simply failed to grow up.

The prosecution has made a strong case that Bankman-Fried presided over the various forms of fraud that played out at Alameda Research and FTX, orchestrating
some of it and engaging in some of it directly. In the process of making this case, there is a simultaneous drama of ruined lives playing out in the courtroom.

Everyone who loved Bankman-Fried most in the world is now caught up in the case. We have:

Adam Yedidia, Bankman-Fried’s college roommate, who testified with immunity because he was concerned he may have unknowingly worked on code that contributed to
the fraud. “I love you Sam,” he texted at one point. “I’m not going anywhere.” That was before he realized FTX had stolen customer funds — at which point, he
resigned.
</item 9>

<item 10>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Witness Adam Yedidia answers questions during Sam Bankman-Fried fraud trial over the collapse of FTX, the bankrupt cryptocurrency exchange, at Federal Court in
New York City, October 5, 2023, in this courtroom sketch. Jane Rosenberg | Reuters

Two of Sam Bankman-Fried's former friends from MIT, who also worked at crypto exchange FTX while living with the company's founder in the Bahamas, took the
stand in a Manhattan courtroom this week to testify against their former classmate, confidant, and boss — a man who allegedly ran a crypto empire that defrauded
thousands of customers out of billions of dollars. Gary Wang, the lesser-known co-founder of FTX, was asked by Assistant U.S. Attorney Nicolas Roos on Thursday,
"Did you commit financial crimes while working at FTX?" "Yes," responded Wang.
</item 10>

<item 11>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Sam Bankman-Fried, the founder of bankrupt cryptocurrency exchange FTX, is seen during a hearing as a U.S judge revoked his bail, at a courthouse in New York,
U.S., August 11, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

$65 billion line of credit

For months, Bankman-Fried has known that Wang and Ellison, who were integral members of his personal and professional inner circles, had turned on him. Both
pleaded guilty in December and have since been cooperating with the U.S. attorney's office in Manhattan. Wang's testimony, which stretched into Friday, was
given under a cooperation agreement with the government. Ellison is expected to take the stand under a similar arrangement.

U.S.
</item 11>

<item 12>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Who is Sam Bankman-Fried, the former CEO of crypto exchange FTX? Is he a liar and a fraud? Or did he act in good faith, and like many a startup founder, fly too
close to the sun?

That answer ultimately lies with the jury, which was selected on Wednesday morning before lawyers for the government and then Bankman-Fried swapped two very
different stories of the former crypto mogul’s sudden rise and almost instantaneous fall.

Here’s what happened on the second day of the trial, which featured pointed allegations, a friend from MIT, and an audience replete with big names, including
Bankman-Fried’s professorial parents and Damian Williams, U.S. attorney for the Southern District of New York.

A conscious criminal…

The prosecution’s account of the alleged crimes by Bankman-Fried, who spent most of his day in court staring into a laptop while seated between his two
attorneys, featured a study in contrasts.
</item 12>

<item 13>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Bankman-Fried is accused of using “billions of dollars in misappropriated FTX customer deposits” to help buy more than $200 million of real estate for himself,
make billions of dollars of investments for his own interest, and repay Alameda’s lenders, according to the indictment, Additionally, Bankman-Fried allegedly
used more than $100 million of customer funds to make political contributions; prosecutors can show evidence of those contributions in this trial, even though
they aren’t part of the charges brought. A second trial is scheduled for March 2024, with additional charges.

Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry. He was also very interested
in publicity, sitting for many interviews both before and after the fall of FTX. The quick rise of FTX as an industry force was at least in part due to
Bankman-Fried’s appetite for attention.
</item 13>

<item 14>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Sure, Sam Bankman-Fried’s trial has revealed that FTX was basically a seething mass of scams. But it has also revealed how Bankman-Fried blew up the lives of
the people who are closest to him.

Of course everyone who had money trapped on the FTX exchange when it collapsed — as the result of Bankman-Fried’s trading firm Alameda Research purloining its
customers’ funds — had their lives altered. Even if they are made whole by the bankruptcy proceedings, that’s still money that they should have had access to at
any time they wanted it. That may mean houses that weren’t purchased, medical procedures that were left undone, and life savings lost.

There is a simultaneous drama of ruined lives playing out in the courtroom

Bankman-Fried is charged with seven counts: two counts of wire fraud and five conspiracy charges. As we near the end of the prosecution’s case, I have been
struck by how bizarre it all is.
</item 14>

<item 15>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Alameda Research, a crypto hedge fund he also owned, argued Rehn. Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front,
Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.

Moreover, Bankman-Fried allegedly directed employees to conceal the flow of money into FTX’s coffers and forged financial documents distributed to lenders and
investors. “The defendant lied to the world,” Rehn alleged.

And who was this defendant? Not a crypto “boy” genius, as so many in the media (Fortune included) have written, but a “man” who “stole billions of dollars from
thousands of victims,” Rehn said. “You will see the full picture.”

…or a well-meaning founder?
</item 15>

<item 16>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
“All of that was built on lies,” Rehn said.

In his opening statement, Rehn dodged explaining cryptocurrency to the jury. Instead, he punched hard on Bankman-Fried lying and stealing.

Bankman-Fried sat almost motionless, occasionally glancing at Rehn, as the prosecutor told the jury that Bankman-Fried sold stock in FTX and borrowed millions
from lenders by lying.

The story Rehn told is familiar to anyone following the news. In May and June of 2022, Alameda Research — the crypto trading company ostensibly helmed by
Caroline Ellison — didn’t have enough to pay its bills, so it pulled customer money to repay loans. By September, the hole in the FTX balance sheet was so big
that customers could never be repaid.

FTX “didn’t have a chief risk officer, which became an issue when the storm hit.”

When CoinDesk published its article in November 2022, people realized FTX was a house of cards, Rehn said. Meanwhile, Bankman-Fried tweeted.
</item 16>

<item 17>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
That was before he realized FTX had stolen customer funds — at which point, he resigned.

Gary Wang, the co-founder of FTX and Alameda Research and another college roommate. He took the stand after Yedidia and sang like a canary about the secret
privileges he’d created for Alameda in the FTX code.

Nishad Singh, a longtime family friend, who copped to what sounded an awful lot like classic embezzlement. He said he’d backdated transactions on FTX to help
create doctored balance sheets to show to investors. He pleaded guilty to six charges, including wire fraud, money laundering, and conspiracy counts around his
political donations.

Caroline Ellison, Bankman-Fried’s ex-girlfriend. She told us about the seven phony balance sheets she’d created. She was clear: Alameda took customer funds;
Bankman-Fried knew about it and even invested them against her advice.

Joe Bankman, Bankman-Fried’s father.
</item 17>

<item 18>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
It is honestly kind of incredible to watch a man torpedo his own credibility on direct testimony. We’re not even at the cross yet, and the judge has already
instructed him to answer the question he’s being asked by his own lawyer.

The jury is watching all of this intently.

The main thing that’s been clear so far from Bankman-Fried’s testimony is that the man really loves the sound of his own voice. So far, the count of “Objection,
narrative!” to Bankman-Fried’s answers, followed by “Sustained” is at three.

Also, sometimes when Bankman-Fried says “we,” he only means himself.

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, has been found guilty on seven counts including charges of wire fraud. FTX was a fraud
“from the start,” the Securities and Exchange Commission alleged — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer
funds.” Follow along for all the latest news and regular updates from the trial.
</item 18>

<item 19>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
FTX was no Ponzi scheme. It was a “very innovative, successful company.” And the business practices between the two were reasonable, he argued, claiming that
Alameda acted legally as an FTX customer, payment processor, and market maker, or financial entity that acts as a trading partner for customers looking to buy
and sell cryptocurrencies.

In an analogy he employed throughout his opening statement, he said that “working at a startup is like building a plane as you’re flying it” and that businesses
sometimes fail. In fact, he specifically pointed the finger at Ellison, the former CEO of Alameda, who, he said, did not adequately protect her hedge fund from
the inherent risk of the crypto markets.

When the walls came closing in and the aforementioned plane approached the “eye of the storm,” Bankman-Fried did not act like someone who was guilty. Rather, he
was willing to give up his personal wealth to make customers whole, Cohen argued.
</item 19>

<item 20>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
SBF’s trial has started, this is how he and FTX got here

The highly anticipated criminal trial for Sam Bankman-Fried, former CEO of bankrupt crypto exchange FTX, started Tuesday to determine whether he’s guilty of
seven counts of fraud and conspiracy. And as one former federal prosecutor put it: “The odds seem to be stacked against him at this point.”

The 31-year-old co-founded FTX in 2019; within a few years the once third-largest crypto exchange’s valuation hit $32 billion at its peak. It’s now trying to
claw back any funds to distribute to creditors.

But how did the once third-largest crypto exchange get here?

Before FTX, Bankman-Fried co-founded crypto-trading firm Alameda Research in 2017. He co-founded FTX in 2019 as a complement to Alameda, to help bring in
revenue and liquidity for the trading arm.
</item 20>
=== END ITEM id=c3b41d91fccea91b ===
