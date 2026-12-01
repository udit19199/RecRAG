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

=== ITEM id=53c931e83d25675e ===
Gold sentences and facts:
Sentence 0: If the debt continues to rise more than the economy, risks will increase, and the government may “crowd out” private investment as it competes with the private sector for funds to service its debt.
  Fact 0.0: If the debt continues to rise more than the economy, risks will increase.
  Fact 0.1: If the debt continues to rise more than the economy, the government may 'crowd out' private investment.
  Fact 0.2: The government may crowd out private investment as it competes with the private sector for funds to service its debt.
Sentence 1: And yet, “We worry about our debt-to-GDP ratio in the Philippines, as it stands at about 63% and that’s a little high for us and it is not ideal,” President Ferdinand Marcos, Jr. told members of the US-ASEAN Business Council who visited Malacañang (ABS-CBN, Aug. 9, 2023).
  Fact 1.0: President Ferdinand Marcos, Jr. said 'We worry about our debt-to-GDP ratio in the Philippines, as it stands at about 63%'.
  Fact 1.1: President Ferdinand Marcos, Jr. said the Philippines' debt-to-GDP ratio of about 63% is a little high for the country and is not ideal.
  Fact 1.2: President Ferdinand Marcos, Jr. said this to members of the US-ASEAN Business Council who visited Malacañang.
  Fact 1.3: ABS-CBN reported this on Aug. 9, 2023.

Retrieved items:
<item 1>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
We find out that the gravitational pull of cargo shorts was a tough one to pull away from: The suit SBF brought to wear to the McConnell meeting was tightly
balled up under his arm with his dress shoes falling out of the middle of the bundle. We’ve all been there, Sam. (Well, perhaps not Anna.)

Lewis also claimed that SBF had concocted a plan to buy off Trump, to get him not to run again for president.

“Like how much would it take to get an answer?” Lewis recounted. “There was a number that was kicking around… this was $5 billion.” He said that Sam was never
sure whether that figure came directly from Trump. And no, we don’t find out if he ever did wire anything to camp Trump. That would be a wonderful detail to get
teased out in the trial, though.
</item 1>

<item 2>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
Energy was among the laggards after its more than 3 per cent rally on Monday. A measure of US-listed Chinese shares added 3 per cent amid reports that the Asian
nation is considering new economic stimulus. “Policymakers have begun to acknowledge a lesser need for further policy action given financial conditions have
tightened considerably after the recent surge in Treasury yields,” said Ben Jeffery at BMO Capital Markets. “This acknowledgment may have reduced angst around
the need for additional rate increases.” Loading Investors will be watching for any hints in the September Fed meeting minutes due on Wednesday that would
suggest the Fed may not follow through with the last rise indicated in its economic projections, according to Anna Wong at Bloomberg Economics. Two critical
coming indicators for the US economy — Thursday’s consumer price index and Friday’s University of Michigan consumer-sentiment survey — may give a more
definitive read, she noted.
</item 2>

<item 3>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Kovatchev said what’s emerging is a standoff between the strong and the weak. “The bigger companies such as Maersk and Hapag-Lloyd have the cash to wait and
focus on cost-cutting, as opposed to aggressive capacity reductions — for now,” he said. “It all boils down to supply, demand and who will blink first.”

Of course, the flipside of shipping’s pain are lower costs for the manufacturers and retailers that own the cargo being transported, which ultimately helps
central bankers tasked with bringing down still-elevated inflation across many developed economies.

“A couple years ago, it was double-digit inflation in goods prices and maybe a 4% or 5% increase in services,” said Phil Levy, chief economist at Flexport Inc.,
a San Francisco-based digital freight-forwarding company. “To the extent you were getting inflationary pressure from goods, or in a very tight goods market —
that has disappeared.”
</item 3>

<item 4>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
The average 30-year fixed mortgage rate, the most common type of mortgage in the U.S., has soared from 3.8% in March 2022 to over 7.5% today as a result. This,
in turn, has slowed mortgage purchase applications and caused home sales to plummet, just as it did in the ’80s; but home prices, echoing the dynamic of that
era, have yet to collapse.

One of the key reasons for the resilience of the housing market in both of these periods is demographics. “Noticeably, demographics were favorable back then,
with baby boomers having entered the prime homebuying age,” Park and her team wrote Thursday, arguing millennials are in a similar position today. “Some sales
activity should be supported by millennials reaching the prime homebuying age, and single-family building permits have steadily held up. This can help the
housing market retain some of its momentum without falling apart.”
</item 4>

<item 5>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
The failure is indisputable: The jury will now have to decide how criminal, and how far, his intentions were around that.
</item 5>

<item 6>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
The inflation bill is responsible for about a quarter of that projected decrease.)

“He brags about how he thinks we should consider him a climate champion because he reentered the Paris accord. That Paris Agreement will take us to about 3
degrees Celsius of global heating,” Kalmus said. “I don’t think we’ll have a civilization at 3 degrees Celsius.”

(A 2022 United Nations report estimated global temperatures would rise between 2.1 and 2.9 degrees Celsius by 2100 if countries held to their climate
commitments. Many countries remain off that pace.)

Climate change is weighing on scientists, but also everyday Americans.

A 2022 poll found almost two-thirds of Americans say they have been affected by extreme weather they believe was at least partially due to climate change.

About 27% of Americans say they are “very worried” about climate change; another 27% just avoid the subject as best they can. One in 10 reported feeling
symptoms of anxiety or depression over climate change.
</item 6>

<item 7>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
This can help the housing market retain some of its momentum without falling apart.”

Bank of America economists believe that low inventory of existing homes for sale combined with solid home sales to millennials could help put a “floor beneath
home prices,” but that doesn’t mean there won’t be some near-term pain due to higher mortgage rates.

“With rates likely staying higher for longer, we are cautious of potential turbulence ahead,” the group warned. Bank of America has previously forecast 0% home
price growth and falling home sales for the full year 2023, but it didn’t offer a new prediction in its latest note.

Eventually, as inflation fades leading the Fed to cut interest rates, housing affordability will improve. “At that stage, we should see a more stable and
healthy housing market,” Park and her team wrote. “Until then, hang tight, it may be a bumpy ride.”

This article has been updated to correct a mistaken term used to refer to Jeseo Park.
</item 7>

<item 8>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
The ECB faces an extra legal burden on bond holdings that comes with operating in a currency union of 20 countries. Concerns around illegally financing
governments and debt mutualization have already landed the central bank in court several times.

Mixing Policies

Low interest rates and large-scale QE programs allowed treasuries to borrow on the cheap to finance stimulus campaigns, protecting labor markets, businesses and
consumers from collapse. But the spending blowout throughout and since the pandemic — part critical emergency funding, part political need to show an
all-hands-on-deck approach in crisis — contributed to the latest outbreak in inflation.

While the same kind of pulling in the same direction is needed to restrain demand, many governments are concerned that if they tighten policy too hard, voters
will kick them out and replace them with populists or extremists. That’s reviving questions about whether central banks can deliver price stability all on their
own.
</item 8>

<item 9>
ASX set to open lower as Wall Street closes September with more losses (The Sydney Morning Herald, 2023-10-01T18:19:08+00:00)
The National Australia Bank has forecast another rate hike to 4.35 per cent in November. Elsewhere, Wall Street closed out its worst month and quarter of the
year with more losses on Friday. The S&P 500 slipped 0.3 per cent and the majority of stocks within the index sank. The Dow Jones fell 0.5 per cent and the
Nasdaq composite edged 0.1 per cent higher. The Australian sharemarket is set to retreat, with futures pointing to a fall of 38 points, or 0.5 per cent, at the
open. Solid gains for stocks early on faded as pressure built from within the bond market. After easing earlier in the day on encouraging signals about
inflation, Treasury yields got back to rising as the day progressed. The yield on the 10-year Treasury yield returned to 4.58 per cent, where it was late
Thursday, after dipping to 4.52 per cent. It’s again near its highest level since 2007.
</item 9>

<item 10>
ASX set to drop as Wall Street’s September slump deepens (The Sydney Morning Herald, 2023-09-26T19:11:30+00:00)
“Considering the damage overnight in the US, Australian markets held on pretty well,” he said. “I thought it would be a bigger down day across the board.”
Glover said the market was volatile but quite range-bound, similar to previous periods of high inflation in the 1940s and 1970s. Elsewhere, Wall Street’s ugly
September got even worse on Tuesday, as a sharp drop for stocks brought them back to where they were in June. The S&P 500 tumbled 1.5 per cent for its fifth
loss in the last six days. The Dow Jones dropped 1.1 per cent, and the Nasdaq composite lost 1.6 per cent.

Loading September has brought a loss of 5.2 per cent so far for the S&P 500, putting it on track to be the worst month of the year by far, as the realisation
sets in that the Federal Reserve will indeed keep interest rates high for a long time.
</item 10>

<item 11>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Michael Lewis

Friendships and lucrative marketing deals followed, with sports icons like Tom Brady (who was paid $55 million) and Steph Curry ($35 million) to “lend FTX
legitimacy and edge.” Even Anna Wintour, the icy fashion doyenne, was in contact: She reached out, over what must have been a hell of a Zoom meeting, to ask SBF
— whose preferred get-up is/was wildly curly hair, t-shirts and cargo shorts — to sponsor her very fancy Met Costume Ball. Desperate times!

As trades on FTX climbed up to $15 billion/day, SBF, of course, also got tied up in the corridors of political power.

Lewis said that he met with the young crypto king ahead of him seeing Mitch McConnell to discuss how he could fund political candidates who were looking to
offset Trump’s influence in the Republican Party.
</item 11>

<item 12>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The acceleration of foreign direct investment inflows into India over the past decade reflects the favourable long-term growth outlook for the Indian economy,
helped by a youthful demographic profile and rapidly rising urban household incomes.

India's nominal GDP measured in USD terms is forecast to rise from $3.5 trillion in 2022 to $7.3 trillion by 2030. This rapid pace of economic expansion would
result in the size of the Indian GDP exceeding the Japanese GDP by 2030, making India the second largest economy in the Asia-Pacific region.

By 2022, the size of the Indian GDP had already become larger than the GDP of the UK and also France. By 2030, India's GDP is also forecast to surpass Germany,
the research said.

The long-term outlook for the Indian economy is supported by a number of key growth drivers. An important positive factor for India is its large and
fast-growing middle class, which is helping to drive consumer spending.
</item 12>

<item 13>
ASX set for bright start despite Wall Street slip; $A drops (The Sydney Morning Herald, 2023-12-05T21:51:55+00:00)
It had been above 5 per cent, and at its highest level in more than a decade, during October. The yield on the two-year Treasury, which more closely tracks
expectations for the Fed, went on a jagged run following the economic reports. It fell from 4.61 per cent just before the reports’ release to 4.57 per cent and
then yo-yoed before easing back to 4.57 per cent.

Loading Traders widely expect the Federal Reserve to hold its key interest rate steady at its meeting next week, before potentially cutting rates in March,
according to data from CME Group. Fed officials have recently hinted that the federal funds rate may indeed already be at its peak. It’s above 5.25 per cent, up
from nearly zero early last year. But Fed Chair Jerome Powell and others have also warned Wall Street about being overzealous in its predictions about how early
a cut could happen. Lower yields have been one reason prices for cryptocurrencies have been rising recently.
</item 13>

<item 14>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
“The bond market is retracing,” he said. “There’s also been strength in resource stocks amid rumours that the Chinese government might launch a substantial
stimulus package.” Clark said interest-rate sensitive sectors climbed on increased probabilities of an easing in interest rates. “Consumer discretionary and
information technology companies are winners in lower-interest rate environments,” he said. As more annual general meetings kick off in the next few weeks,
Clark said he would be looking at trading updates, especially of companies that didn’t give solid guidance in their last update.

Elsewhere, Wall Street advanced overnight, with the S&P 500 and Nasdaq touching three-week highs as dovish comments from the Fed officials pushed Treasury
yields lower. Following remarks from other top Fed officials on Monday, Atlanta Fed President Raphael Bostic said the US central bank did not need to raise
interest rates any further, and that he saw no recession ahead. Oil edged lower, with West Texas Intermediate settling below $US86 a barrel following its
biggest rally since April.
</item 14>

<item 15>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“So people looking at the region are finding Japan incrementally more attractive. I’ve never seen such a consensus around what needs to be done for Japanese
companies to improve capital efficiency and returns on capital,” he adds.

Efforts by Japanese businesses to demonstrate better governance are aided by government initiatives to make Tokyo more attractive for foreign asset managers.
Kishida has promised major reform of the country’s $5tn asset management industry, which would ease regulations that had made it difficult for foreign and new
players to enter.

The government plans to expand the Nippon Individual Savings Account (Nisa) tax-free investment scheme from next year in a bid to unlock $14tn in household
financial assets that has long sat in cash and bank deposits.

“This is completely different from before,” says Stefanie Drews, president of Nikko Asset Management. “In the past, allocation to Japan had been tactical but
this time it is strategic and that is why it is much more meaningful.”
</item 15>

<item 16>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Enterprise value multiples

Enterprise value refers to total value of a company/business. This total value as perceived by the market is represented by the sum of its market cap + net debt
(includes minority interest). What works in the case of EV is that it helps in doing a capital-agnostic analysis of a company. Whether a company is funded only
with equity, or a combination of equity and debt, the total value of the business is the same. Sources of funding don’t matter.

Using EV, the value of equity (share price) is derived from the value of the business. Since the capital structure of companies varies significantly, an EV
approach enables valuing them on similar terms. One can arrive at the value of the business first and then subtract net debt, to arrive at the equity value. The
advantage with EV-based metrics is that you have more options to value a company.

Bear in mind, valuation accuracy is better the lower down the P&L and cash flow statement one can get to.
</item 16>

<item 17>
ASX set to open lower as Wall Street closes September with more losses (The Sydney Morning Herald, 2023-10-01T18:19:08+00:00)
Brent crude, the international standard, also weakened. The resumption of US student-loan repayments, meanwhile, may funnel more dollars away from the spending
by consumers that has helped to keep the economy afloat. The latest monthly update on the US jobs market is due next week, with a couple of important reports on
inflation coming the following week. Postponements of such reports could complicate things for the Fed, which has insisted it will make upcoming decisions on
interest rates based on what incoming data say about the economy. The Fed’s next meeting on rates ends on November 1. On Wall Street, Nike jumped 6.7 per cent
after reporting better profit for the latest quarter than analysts expected. Strength overseas helped it make up for some declines in North America.

Loading Blue Apron soared 134.5 per cent after the meal kit company said it was being bought by Wonder Group for $US13 per share in cash in a deal valued at
$US103 million ($160.2 million).
</item 17>

<item 18>
ASX set to drop as Wall Street’s September slump deepens (The Sydney Morning Herald, 2023-09-26T19:11:30+00:00)
Big Tech stocks tend to be among the hardest hit by high rates, and they were the heaviest weights on the index. Apple fell 2.3 per cent and Microsoft lost 1.7
per cent. Amazon tumbled 4 per cent after the Federal Trade Commission and 17 state attorneys general filed an antitrust lawsuit against it. They accuse the
e-commerce behemoth of using its dominant position to inflate prices on other platforms, overcharge sellers and stifle competition. In China, concerns continued
over heavily indebted real estate developer Evergrande. The property market crisis there is dragging on China’s economic growth and raising worries about
financial instability. France’s CAC 40 fell 0.7 per cent, and Germany’s DAX lost 1 per cent.

Crude oil prices rose, adding to worries about inflation. A barrel of benchmark US crude climbed 71¢ to $US90.39. Brent crude, the international standard, added
67¢ to $US93.96 per barrel.
</item 18>

<item 19>
ASX set to open lower as Wall Street closes September with more losses (The Sydney Morning Herald, 2023-10-01T18:19:08+00:00)
Treasury Wine Estates (down 1.9 per cent) and Woolworths (down 1.2 per cent) dragged the consumer staples sector (down 1.1 per cent) lower. Pilbara Minerals
(down 2.1 per cent) and Qantas (down 1.5 per cent) were also among the biggest large-cap decliners. The lowdown Stronger iron ore prices helped to bolster the
local bourse on Monday but not enough to offset the prospect of higher-for-longer interest rates ahead of the Reserve Bank’s meeting on Tuesday. Iron ore
heavyweights advanced after the iron ore price increased 1.4 per cent overnight with lithium miner Liontown resisting the downward momentum of lithium prices,
which dropped to the lowest level in two years.

Most sectors traded lower but interest-rate sensitive sectors including healthcare and consumer companies were among the weakest amid expectations that the RBA
will keep rates on hold in October. The National Australia Bank has forecast another rate hike to 4.35 per cent in November.
</item 19>

<item 20>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
60 Minutes got rightly community noted here. How is it that SBF is _still_ getting super positive media coverage when the media has nothing good to say about
the founders that have actually created things and brought value into the world? https://t.co/VPV1ORVHqf — tobi lutke (@tobi) October 2, 2023

The germination of “Going Infinite” sounds as unlikely as the story of SBF himself.

In an interview broadcast yesterday on 60 Minutes, Lewis, the famed chronicler of financial adventure and misadventure — his books include “Liar’s Poker,”
“Moneyball” and “The Big Short” — said that he didn’t set out to write a book about SBF. Rather, Lewis claims he was introduced to him in early 2021 by a friend
who wanted to back FTX. Before any financial commitment, that friend asked Lewis to meet the young billionaire — both lived in Berkeley — to “evaluate his
character.”
</item 20>

<item 21>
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
</item 21>

<item 22>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
Chinese Vice Premier He Lifeng also raised the issues during preparatory meetings with U.S. Treasury Secretary Janet Yellen in San Francisco on Nov. 10,
according to state media. "Aside from Taiwan, export controls are Beijing's top concern, but there is no political space in Washington roll back existing
controls," Gabriel Wildau, managing director at consulting firm Teneo, said in a note. "The immediate aftermath of the [Biden-Xi] meeting is likely to mark a
cyclical high point for bilateral relations," he said. "The key question is whether this high point extends into a plateau or whether political pressures
trigger a new cycle of deterioration," he said. "As previously discussed, the period since June has offered a window of opportunity to stabilize relations;
following the meeting, this window may close." Taiwan is set to hold its presidential election in January, and a more pro-independence winner could stir more of
Beijing's ire.
</item 22>

<item 23>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Throughout September, in Tokyo, New York, Hong Kong and London, the world’s biggest investment banks hosted a series of conferences for the world’s biggest
investors, all gravitating around the same theme: is Japan really back?

And, according to both the attendees and hosts of those events — which were run by JPMorgan, Goldman Sachs, Bank of America, Mizuho, BNP Paribas, and Jefferies
— the answer is now clearer than it has been in a very long time. Japan is back, but global investors may take a little more persuasion that it is truly back
for the duration.

So, this week, prime minister Fumio Kishida will make his strongest ever push for a bet on Asia’s biggest advanced economy — as BlackRock founder Larry Fink,
and other heads of global funds, gather in Tokyo for a series of events to attract investment.
</item 23>

<item 24>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
It’s important to talk to the private sector, and to understand in every place and every industry what the main damage is and what they need in order to get
back to normal. It should be done professionally, preferably with no politicization of the recommendations."

What do you think the Bank of Israel should do in its next interest rate decision, on October 23?

"It’s still to early to tell how the war will affect the rate of inflation in the short and medium term. Just as there are new inflationary factors, such as the
depreciation of the shekel, there will also be factors working in the opposite direction, given the expected decline in private consumption, tourism, and other
items.

"As with fiscal policy, here too a country at war is allowed to deviate temporarily from the set inflation target. At the moment there is no surge in inflation
expectations, and the investment community is aware of the existence of index-linked assets and the exchange rate that can assist in hedging inflation risk.

"As for cutting the interest rate, it’s too early to consider that.
</item 24>

<item 25>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
may again get impacted on account of higher input costs and higher freight and fuel costs.

Rural India is a key engine that is not firing at the moment. Valuations also are rich and do not offer margin of safety in the near to medium term. Near-term
attractiveness of equities will reduce, as investors will demand a higher risk premium. The Indian stock market will likely correct materially, as FIIs look to
withdraw funds from risk assets and seek safe havens in US Dollar, US treasuries offering high yields and Gold.

Sectors which will be negatively impacted include Petrochemicals, Oil Marketing, Paints, Packaging, Textiles and Chemicals.

The writer is Group President & Head - Institutional Equities, YES Securities India

SHARE Copy link

Email

Facebook

Twitter

Telegram

LinkedIn

WhatsApp

Reddit
</item 25>

<item 26>
ASX to open lower; Wall Street falls as the clamp tightens from rising bond yields (The Age, 2023-10-12T20:00:32+00:00)
The stock market has largely been taking its cue from the bond market recently, and weak results announced in the afternoon for an auction of 30-year Treasury
bonds sent yields of all kinds higher. Higher yields can knock down prices for stocks and slow the economy by making borrowing more expensive. Yields had
already been on the rise in the morning after a report that showed inflation at the consumer level was a touch higher last month than economists expected. That
raises worries about the Federal Reserve keeping its main interest rate high for a long time, as it tries to undercut inflation by knocking down investment
prices and slowing the economy. Nothing in Thursday’s inflation report should sway the Fed one way or the other when it comes to what it will do on November 1.
The inflation report, though, also had some encouraging nuggets for financial markets underneath the surface. After ignoring prices for food and fuel, which Fed
officials see as a better predictor of where inflation is heading, prices that consumers had to pay last month were in line with expectations.
</item 26>

<item 27>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
The rise in the consumer price index peaked at around 14% in 1980 before then–Fed Chair Paul Volcker’s hawkish policies sent mortgage rates to 18% in a year’s
time, cooling inflation, but sparking a recession. This caused a serious downturn in the housing market in which home sales and building levels cratered.
However, national home prices actually remained stable.

At the start of Volcker’s term as Fed chair in August 1979, the median U.S. home sales price was $64,700. And even after a near doubling of mortgage rates, that
figure rose to $69,400 by the second quarter of 1981.

Over the past 18 months, the Fed’s current chair, Jerome Powell, has been following a very similar game plan to Volcker’s, raising interest rates aggressively
to quash inflation.
</item 27>

<item 28>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
But it’s also likely that the association with Trump would turn off some buyers. Trump Park Avenue Trump’s valuation (2021): $US90.9 million, Bloomberg
valuation (2023): $US86.4 million, New York’s valuation (2021): $US80 million The residential condo tower on Manhattan’s Upper East Side, formerly the Hotel
Delmonico, isn’t one of Trump’s best-known buildings, but it’s been the source of some significant asset inflations, according to the prosecution.

Its value to Trump mostly stems from unsold condo units that are owned by the Trump Organisation and rented out. A varying number have been rent-stabilised,
meaning tenants pay below market rates. Typically, these apartments are valued at a discount because tenants can stay indefinitely, sometimes even passing them
on to children. In 2010, 12 rent-stabilised apartments owned by Trump were valued at an average of $US62,500 each in an appraisal provided by a real estate
company.
</item 28>

<item 29>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
The Department of Budget and Management (DBM) defines the government budget as “the financial plan of the government…which shows what its resources are, and how
they will be generated and used over the fiscal period. It refers to the income, expenditures and sources of borrowings of the National Government (NG) that are
used to achieve national objectives, strategies and programs.”

Section 22, Article VII of the Constitution states that: “The President shall submit to the Congress within 30 days from the opening of every regular session,
as the basis of the general appropriation bill, a budget of expenditures and sources of financing including receipts from existing and proposed revenue
measures.”

The National Government (NG) budget is the totality of the budgets of all government entities, namely the National Government, the non-financial
government-owned and -controlled corporations (which usually includes only the 14 major GOCCs), government financial institutions (GFIs), local government units
(LGUs), the social security institutions (the Government Service Insurance System or GSIS, the Social Security System or SSS, the military pensions, PhilHealth,
etc.
</item 29>

<item 30>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Large global funds are not the only ones to have had their interest in Japan piqued, says Keith Truelove, head of global markets at UBS Securities Japan.

“There is still a lot of dry powder on the sidelines,” he observes. “There is a lot of interest in Japan from family offices and from high net worth individual
investors, who value wealth preservation more highly than institutional investors — it’s really taking off now.”

“They took their time to decide if it was safe to invest in Japan again, because they need to get confidence in the idea that the Japan story will be more
sustainable this time,” Truelove adds. He notes that Japan has offered investors a number of false-dawns over the years, and the bar for deciding that ‘this
time is different’ remains high.

One of the most significant changes, say asset managers, is the fundamental shift in the way global funds now look at China.
</item 30>

<item 31>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
I have come to believe that if you know the meaning of the word “epistemology,” you absolutely should not testify in your own defense

“So it’s your testimony that your supervisees told you to stop asking questions?” Sassoon asked. She could have been filing her nails, her tone was so level.
Had Bankman-Fried called anyone in to ask who spent $8 billion? “I wasn’t trying to build out blame for it,” he said. He was focused on solutions! Did he fire
anyone? Nope!

We also saw an Alameda balance sheet from June 13th, 2022, that included the money it was borrowing from FTX as “ftx borrows.” Bankman-Fried seemed pretty hazy
on this, too.

If you are wondering how Bankman-Fried’s parents reacted to this, I can’t tell you — they weren’t there. I couldn’t really blame them. I wouldn’t want to watch
my child be vivisected, either.
</item 31>

<item 32>
ASX set to open higher as Wall Street rebounds; $A rises (The Age, 2023-10-04T21:01:01+00:00)
Stocks have struggled under the weight of soaring Treasury yields in the bond market. High yields undercut stock prices by pulling investment dollars away from
stocks and into bonds. They also crimp corporate profits by making borrowing more expensive.

The yield on the 10-year Treasury, which is the centrepiece of the bond market, pulled back from its highest level since 2007, down to 4.73 per cent from 4.80
per cent late on Tuesday. Shorter- and longer-term yields also eased to allow more oxygen for the stock market. Yields fell following a couple of reports
indicating a slowing US economy. The first suggested hiring by employers outside the government was much weaker last month than expected. On Wall Street, that’s
currently good news because a cooling job market could mean less upward pressure on inflation. That in turn could convince the Federal Reserve to take it easier
on interest rates.
</item 32>

<item 33>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
You may have missed Corporate leaders caught underpaying staff should expect zero sympathy from new Fair Work Ombudsman Anna Booth, who believes chief
executives and board directors are directly responsible for any failures to pay correct wages. With Bloomberg/Reuters
</item 33>

<item 34>
ASX set for bright start despite Wall Street slip; $A drops (The Sydney Morning Herald, 2023-12-05T21:51:55+00:00)
This is what the market has priced in today.”

The local gains came after most stocks slipped on Wall Street overnight, although the US market stayed near its highest level in 20 months following a mixed set
of reports that kept alive questions about whether the world’s largest economy can pull off a perfect landing where it kills high inflation, but avoids a
recession. The S&P 500 edged down by 0.1 per cent for its first back-to-back loss since October. The Dow Jones slipped 0.2 per cent and the Nasdaq composite
rose 0.3 per cent. Stocks were down more sharply in Asia amid worries about the health of China’s economy, the world’s second largest. US stocks and Treasury
yields wavered after reports showed that US employers advertised far fewer jobs at the end of October than expected, while growth for services businesses
accelerated more last month than expected. Hope has been rising on Wall Street recently that the US economy is slowing from its recent hot pace by just the
right amount.
</item 34>

<item 35>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
Beijing considers Taiwan part of its territory, with no right to independently conduct diplomatic relations. The U.S. recognizes Beijing as the sole government
of China but maintains unofficial relations with Taiwan, a democratically self-governed island. While speaker of the U.S. House of Representatives in August
2021, Nancy Pelosi became the highest-ranking U.S. official to visit Taiwan in 25 years. The trip prompted Beijing to suspend talks on climate with the U.S.,
one of the few areas of potential cooperation.

Areas of cooperation

The Biden administration has said the U.S. is in competition with China, while looking to ensure that it "does not veer into conflict." "The Biden-Xi meeting
might include a pledge to cooperate or establish a new formal bilateral working group on safe use of artificial intelligence," Teneo's Wildau said.
</item 35>

<item 36>
With hopes of victory fading, Ukraine's fight against Russia could get even harder in 2024 (Cnbc | World Business News Leader, 2023-12-25T23:36:00+00:00)
Aid and politics

Another year of war in Europe has undoubtedly drained Western military resources and the political appetite to maintain massive amounts of military aid for
Ukraine. Ongoing funding for Ukraine is far from secure in 2024 given the fact that the U.S. presidential election could herald a seismic change in the attitude
toward and support for Kyiv. Specifically, all eyes are on former U.S. President Donald Trump, the Republican front-runner, who cultivated close relations with
his Russian counterpart Vladimir Putin during his presidency. There are concerns that, given Trump's previous good relations with Moscow and "America First"
policy, aid for Ukraine could be shelved rapidly. Defense analysts agree that much of the outlook for Ukraine is dependent on the outcome of the U.S. vote. "I
think it's important to understand the extent to which Ukraine is reliant on the U.S. right now, because it's quite significantly more reliant on the U.S.
</item 36>

<item 37>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
Psagot doesn’t specialize in long-term savings, in which most of the money is invested outside Israel, but mainly in investment in the local market, in products
such as portfolio management, mutual funds, and a little brokerage. These are investment channels that are very vulnerable when Israel takes a hit. Finally, the
war that broke out on October 7 was a blow to the finance industry, certainly in the short term."

Now, Group Psagot is setting out to raise NIS 220 million debt, to be secured by the company’s shares in subsidiary Psagot Investment House. To that end, the
company’s management has held meetings in the past few days with several financial institutions, to present to them the investment house’s activities and
business plans. The sum that Group Psagot seeks to raise is intended both to cover the balance of its debt to Mizrahi Tefahot Bank, and to replace NIS 120
million in marketable bonds due for redemption in the coming eighteen months.
</item 37>

<item 38>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
The banking system is stable, and there is enough liquidity in the system. The behavior of the investment community in Israel, including the financial
institutions, indicates high confidence in the economy’s resilience and financial strength. It’s important to maintain a level-headed, correct economic policy
that will preserve this ‘asset.’"

What about the economic cost of the war?

"As with any war, the current war has and will have direct and indirect impacts. The war will substantially raise defense spending in the coming years, for
procurement of equipment, ammunition, and advanced systems in accordance with the new needs. Another direct expense is payment for the reserve duty days of
those mobilized. Given current interest rate levels around the world, the cost of servicing public debt as a proportion of GDP will rise. Besides all this,
there will be a decline in state revenues from taxation and a rise in the fiscal deficit."

How can this larger deficit be financed?
</item 38>

<item 39>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
Adjusted for debt, its valuation is around $200 billion, which matches its current market cap. Adding value of E&P, and high potential for large-scale value
creation from green energy business, there is some money left on the table for long-term investors who can accumulate the stock on dips.

At a time when small and mid-cap stock valuations are trading at dizzying valuations, large caps like RIL may be safer bets for the long term.

Why Growth engines intact Valuation reasonable Potential value of green energy business not reflected
</item 39>

<item 40>
With hopes of victory fading, Ukraine's fight against Russia could get even harder in 2024 (Cnbc | World Business News Leader, 2023-12-25T23:36:00+00:00)
right now, because it's quite significantly more reliant on the U.S. than it is on the EU," Sam Cranny-Evans, defense analyst at the Royal United Services
Institute defense think tank, told CNBC. "If the U.S. election goes in a way that is not in Ukraine's favor, coupled with the fact that the EU is not really
stepping up to the plate — it's ammunition production is so far off what it should have been by now to give Ukraine a hope of surviving and a hope of victory —
it's not a very cheery prediction for 2024."

Good chemistry: President Donald Trump and Russian President Vladimir Putin shake hands during a joint press conference after their summit on July 16, 2018 in
Helsinki, Finland. Chris McGrath | Getty Images News | Getty Images

Rumblings of discontent over continuing Ukraine aid have been heard in some Republican quarters for months now, as well as in Eastern Europe. Former U.S.
</item 40>

<item 41>
ASX set for bright start despite Wall Street slip; $A drops (The Sydney Morning Herald, 2023-12-05T21:51:55+00:00)
Too much strength would give inflation more fuel, but too little would mean a recession.

With inflation down from its peak two summers ago, Wall Street is hopeful that the Federal Reserve may finally be done with its market-shaking hikes to interest
rates and could soon turn to cutting them. That could help the economy avoid a recession and give a boost to all kinds of investment prices. Investors have been
looking for a slowdown in the job market in particular. The hope is that it can cool more through employers cutting back on open positions than on employers
laying off workers. Tuesday’s report showed that employers advertised just 8.7 million jobs on the last day of October, down by 617,000 from a month earlier. In
the bond market, US Treasury yields continued to sag further from the heights they reached during late October. The yield on the 10-year Treasury fell to 4.18
per cent from 4.26 per cent late on Monday, offering more breathing space for stocks and other markets.
</item 41>

<item 42>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
The National Government plans to raise more revenue to finance the country’s socio-economic needs, largely through a progressive and simplified tax system, more
efficient and effective tax collection measures through digitalization and, to some extent, from policy measures such as value-added tax on digital service
providers and excise tax on sweetened beverages and junk food.

Achieving fiscal stability presupposes the sustainability of fiscal policy, and fiscal stability helps “crowd in” private investment.

PRICE STABILITY AND INFLATION

In his second State of the Nation Address (SONA), President Ferdinand Marcos, Jr. singled out inflation as the country’s most pressing problem. In the first
nine months of 2023, inflation averaged 6.6% — far above the upper end of the target range of 2-4% set by the BSP. If left unchecked, inflation could undermine
growth. Not only does this increase costs to organizations, but it also sets in motion second-round effects as workers start demanding higher wages,
consequently increasing business costs and discouraging investments.
</item 42>

<item 43>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
The world can ill-afford another full-fledged war, when economies are already battling high inflation and interest rates, an ongoing Russia-Ukraine war and now,
a slowing China. This is precisely why many countries are trying to restrict any escalation in the ongoing Israel-Hamas conflict. The non-escaltion of the
current hostilities seems to be the base case presumed by the Indian stock market presently, going by the market movement in the last week.

The US treasury secretary also stated that the current conflict is not likely to significantly impact global economic outlook. History too shows that the these
conflicts tend to have limited impact on markets. We studied the history of conflicts between Israel and Hamas, and found that these tend to have limited impact
on global financial markets, across crude oil, US 10-year yields, US equities and market volatility (see charts).

However, as far as trade goes, there may be some impact. In 2022-23, Israel’s share in exports from India stood at 1.87 per cent.
</item 43>

<item 44>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Likewise the role of PhilEd would be to fund the education dreams of all Filipinos especially the neediest and most deserving.

Filipinos have three dreams in education. The first is to enroll in a chosen course in the school of their choice. This dream will be funded by the School
Vouchers Program which will now be transferred from DepEd to PhilEd.

The second dream, especially for Filipino parents, is to save enough money to fund the college education of their children, hence the prevalence of pre-need
Educational Plans. Unfortunately, most of the pre-need companies went into bankruptcies causing financial ruin and emotional distress to their plan holders.
There has been a massive market failure and so government must intervene. But intervention should not involve the government offering educational plans but
rather in insuring these plans. Just as the Philippine Deposit Insurance Corp. (PDIC) insures the bank deposits of Filipinos, so will the PhilEd insure their
educational plans.
</item 44>

<item 45>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Inflation is partly driven by supply-side issues and the government is allocating more resources to the agriculture sector to boost production. Mr. Marcos also
mentioned that the National Government had distributed 28,000 new tools and machinery to farmers. An additional 600 km of farm-to-market roads were laid down to
support the 14 million hectares of farmland, enhancing farmer access to markets. In addition, he signed Executive Order No. 28 in May, forming the Inter-Agency
Committee on Inflation and Market Outlook, which is tasked to keep inflation within government targets and boost the economy.

ENHANCING CLIMATE RESILIENCE

While price stability and fiscal sustainability are important macroeconomic issues, environmental sustainability is increasingly gaining importance. Climate
change uncertainties and challenges need to be managed and both the Philippine government and the private sector are hard-pressed to deliver their commitments
to addressing them. Despite climate change risks, the Philippines has the opportunity to position itself as a prime destination of foreign investments against
climate change or environmental, social, and governance (ESG) investments.
</item 45>

<item 46>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
Plus, the raising of interest rates in an effort to combat inflation is strikingly similar to the ’80s. Back then, Fed Chair Paul Volcker fought inflation
through aggressive interest rate hikes, with the average 30-year fixed mortgage peaking at about 18% by late 1981. Sound familiar? Current Fed Chair Jerome
Powell has set the tone for the most aggressive global hiking of rates in the modern era. And in due course, this week, mortgage rates hit 8%, the highest
they’ve been in more than 20 years.

All things considered, home sales activity also plummeted from 1978 to 1982. Existing-home sales dropped 50% during that period, according to the Office of
Policy Development and Research.
</item 46>

<item 47>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
But a spread of the crisis to the whole Middle East can risk trade through this route, which accounts for 20 per cent of global oil trade passage. If Iran is
embroiled into this conflict, then trade with landlocked Central Asia, which is a big agricultural producer, raw materials and minerals like copper, cotton,
uranium, gold, natural gas, gets disrupted. Central Asia also hosts a network of road, rail, and air routes that link China, Europe, and South Asia.

Impact on Indian markets

In the above scenario, supply disruption will lead to higher inflation and central bankers will have to adjust their policies and hold rates higher for longer
than anticipated. We may witness a scenario where rates are held higher till the year 2025. Higher crude oil bill and higher global rates will prompt the RBI to
also remain hawkish in its approach with regards to rates and liquidity measures. EBITDA margins of India Inc. may again get impacted on account of higher input
costs and higher freight and fuel costs.
</item 47>

<item 48>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Beyond mere bragging about his riches, Trump, his company and key executives repeatedly lied about them on his annual financial statements, reaping rewards such
as favorable loan terms and lower insurance premiums, Engoron found.

Those tactics crossed a line and violated the law, the judge said, rejecting Trump’s contention that a disclaimer on the financial statements absolved him of
any wrongdoing.

“In defendants’ world: rent regulated apartments are worth the same as unregulated apartments; restricted land is worth the same as unrestricted land;
restrictions can evaporate into thin air; a disclaimer by one party casting responsibility on another party exonerates the other party’s lies,” Engoron wrote in
his 35-page ruling. “That is a fantasy world, not the real world.”

Manhattan prosecutors had looked into bringing a criminal case over the same conduct but declined to do so, leaving James to sue Trump and seek penalties that
could disrupt his and his family’s ability to do business in the state.
</item 48>

<item 49>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
The laggards On the losing end, energy companies (down one per cent) weighed down the index. Woodside (down 0.8 per cent), Santos (down 0.4 per cent) and Ampol
(down 1.2 per cent) dropped, along with coal miners Yancoal (down 1.7 per cent) and Whitehaven (down 2 per cent). Lynas Rare Earths (down 3.1 per cent) was the
biggest large-cap decliner, while industrials companies (down 0.2 per cent) including Computershare (down 2.9 per cent), Seven West Holdings (down 1.9 per cent)
and Worley (down 1.3 per cent) were also weaker. The lowdown

TMS Capital portfolio manager Ben Clark said the big news for markets on Monday was the trading update from Westpac, which he said led a resurgence in the
banking sector’s performance.
</item 49>

<item 50>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Over the years, PEAC has evolved into co-implementing externally funded programs, namely the DepEd’s Education Service Contracting (ESC), Teachers’ Salary
Subsidy (TSS), the SHS Voucher Program (SHS VP), the In-Service Training (INSET), and the Bayanihan for Basic Education (BBE) as well as implementing internally
funded programs of assistance for private education in the areas of training, school quality assurance, school improvement programs, and grants programs.

In sum, the PEAC has been an effective instrument to operationalize “complementarity” between private and public schools as provided in the Philippine
Constitution. It has also been an incorruptible partner of the education agencies in efficiently co-implementing national subsidy programs for students and
teachers in private schools.

We propose that FAPE/PEAC structure and organization be moved to PhilEd. Operationally this would mean folding into PhilEd, the roles and responsibilities of
FAPE and PEAC as well as their financial resources.
</item 50>

<item 51>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Worth remembering: The HSF board has known about Citrin Cooperman’s latest valuation (as of September 30) for at least the past eight days.

We know this because, as mentioned, on December 11, HSF announced that the $23.1 million price of an agreed HSF ‘non-core’ asset sale represented a 14.2%
discount vs. Citrin Cooperman’s latest valuation of the portfolio (i.e. the HSF board had seen this latest valuation).

Yet it took until today (December 19) for HSF to alert its investors to its dissatisfaction with this valuation.

WHAT does JP Morgan make of it all?

One of the closest watchers of Hipgnosis Songs Fund in recent years has been JP Morgan and its analyst Christopher Brown.
</item 51>

<item 52>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
Billionaire investor Paul Tudor Jones told CNBC the current geopolitical environment was the “most threatening and challenging” he’d ever seen following Hamas’s
attack on Israel over the weekend and predicted the US will enter into a recession early next year. The shekel regained its footing as the central bank duelled
short sellers to contain the market fallout from Israel’s conflict with militant group Hamas. European gas prices jumped, with Finland on high alert as it
suspects a gas pipeline leak in the Baltic Sea was caused by a deliberate act of destruction, fuelling concerns about the safety of Europe’s energy
infrastructure. Base metals sank amid fresh fears over property turmoil in China. Tweet of the day

Quote of the day “This is as strong a level of confidence in the market that we have seen since before COVID,” said The Leasing Agency group managing director
Terence Yeh as the return of international students and a growing number of apartments in inner-city Melbourne provides a shot in the arm for CBD hospitality
businesses.
</item 52>

<item 53>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
“[It] is up to the [Hipgnosis Songs Fund] Board to satisfy itself that the independent valuer, whom it hires, is up to the job, rather than try and pin the
blame on [Hipgnosis Songs Management].” Christopher Brown, JP Morgan

Concluded Brown: “[It] is up to the [Hipgnosis Songs Fund] Board to satisfy itself that the independent valuer, whom it hires, is up to the job, rather than try
and pin the blame on [Hipgnosis Songs Management].

“Our view is that a breakdown in the relationship between Board and manager would not be optimal for maximising shareholder value.”

Brown further noted that JP Morgan would “not be surprised to see Citrin Cooperman resign, having been very publicly undermined by the [HSF] Board today”.

JP Morgan retained its ‘overweight’ rating against HSF’s share price “in spite of yet another [HSF] own goal”.
</item 53>

<item 54>
ASX set to open higher as Wall Street rebounds; $A rises (The Age, 2023-10-04T21:01:01+00:00)
That will arrive on Friday. But “if Friday’s report also shows the labour market is cooling, stock investors may worry a little less about indefinitely higher
interest rates,” said Mike Loewengart, head of model portfolio construction at Morgan Stanley Global Investment Office. A second report on the economy said
growth in US services industries slowed in September by a touch more than economists expected.

It also offered some hints of sticky pressure on inflation, with prices paid by services companies rising last month at a similar rate as in August. Oil prices
tumbled on Wednesday to take some heat off inflation. Benchmark US crude fell $US5.01 to settle at $US84.22 per barrel for its worst drop in just over a year.
It’s been pulling back since, topping $US93 last week. Brent crude, the international standard, lost $US5.11 to $US85.81. Loading Prices for crude had been
generally charging higher from $US70 during the summer, following announcements of cuts to production by some oil-producing countries.
</item 54>

<item 55>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
She recommends they be ready to react preemptively, even when inflation hasn’t yet spun out of control.

They may be called into action soon on that front, should an escalation in the conflict in the Middle East hit oil deliveries.

When the next big global slowdown comes, though, flexibility may be needed the other way. Europe’s eight-year experiment with negative rates ended with mixed
reviews last summer as to whether it was all worth it.

The Bank for International Settlements argues that there’s room for greater tolerance for moderate shortfalls even if they’re persistent, because “low-inflation
regimes, in contrast to high-inflation ones, have self-stabilizing properties.”

Rethinking Quantitative Easing

With a more flexible approach to those 2% targets, monetary policy after the 2008 financial crisis would have looked very different in many parts of the world.
</item 55>

<item 56>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Well, Bankman-Fried remembers it differently. See, Yedidia was just asking about Alameda’s risk profile, and Bankman-Fried wasn’t talking about insolvency at
all.

Also, when Singh and Bankman-Fried had the dramatic balcony conversation at their penthouse, it was just that Singh thought Alameda’s liabilities had gotten too
high, and FTX was spending too much money on marketing. But Bankman-Fried still thought that Alameda had more assets than liabilities, so it was all fine, and
besides, if Singh thought he was going to be better at marketing, he could take it over. It didn’t have anything to do with the money Alameda owed FTX at all.

Of course not! Bankman-Fried didn’t learn about the $8 billion liability associated with Alameda until October 2022, he said. And he learned it all by himself,
by looking at a computer database. When he found it, he was “very surprised!”
</item 56>

<item 57>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Gross direct tax revenue experienced a substantial increase of 18 per cent y/y up to October 9, allaying concerns of fiscal slippage, the note said.
</item 57>

<item 58>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
This plan gradually narrows the deficit to 3% of GDP by 2028, down from 7.3% in 2022, such that the debt-to-GDP ratio is reduced from nearly 61% in 2022 to a
more sustainable level of at most 53% by 2028.

DEBT MANAGEMENT

The National Government’s debt was less than 40% before the pandemic struck. It expended much of its fiscal space combatting the pandemic, incurring debt and
large budget deficits. While the current 61% debt-to-GDP ratio may be manageable for an emerging economy like the Philippines for some time, the country may not
have the fiscal space to respond to another potential domestic or external shock. If the debt continues to rise more than the economy, risks will increase, and
the government may “crowd out” private investment as it competes with the private sector for funds to service its debt.

The planned fiscal consolidation entails harmonizing the revenue needs with the promotion of investment through the structure and administration of the reformed
incentive system.
</item 58>

<item 59>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Emerging market economies with large volumes of USD denominated debt are especially vulnerable as they could be caught in a vicious circle of their external
debt (in local currency terms) ballooning due to strong DXY and their servicing ability being impaired by tepid economic activity owing to high rates. Even
advanced economies have felt the heat, and the ECB etc. have maintained a hawkish narrative, Jain said.

Another developing story seems to be the greenshoots of recovery in China backed by domestic consumption in the Golden week, and tourism related to the Asian
Games. For now, these seem to buttressed on stimulus and base effects as China is now fully open.

The long-term trajectory remains to be seen. In any case, for now this has provided a floor for commodity prices, especially base metals. Fickle commodity
prices will also be victims of fresh geopolitical tensions in West Asia, which has pushed up Brent crude. Food prices could also play truant with climate change
affecting cropping area worldwide: sugar and rice prices are booming, the note said.
</item 59>

<item 60>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Public policies attempt to fulfill one or more of the following objectives: efficiency, equity, and stability. Efficiency and stability are necessary conditions
for sustainable growth while equity helps make development inclusive.

This is the second article in our series following the 2nd SGV Tax Symposium, which focused on how a sustainable and effective tax ecosystem can advance the
sustainability agenda for both the public and private sectors.

In this article, we will discuss the Philippine strategy for sustainable development.

GROWTH THROUGH TRADE AND INVESTMENT

The Philippine Development Plan (PDP) 2023-2028 aims for a deep economic and social transformation to reinvigorate job creation and accelerate poverty reduction
by steering the economy back to a high-growth path. In this regard, two main performance indicators are identified and will be monitored by the National
Government.

The first is for the country to graduate into upper middle-income class status within the term of the current administration.
</item 60>

<item 61>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Folding FAPE/PEAC into PhilEd would mean the transfer of the funds of FAPE amounting to P277 million as of May 31, 2022 as well as the assets and liabilities of
PEAC amounting to P567 million as of May 31, 2022.

The DepEd programs presently being managed by PEAC and lodged in the DepEd budget such as the Educational Service Contracting (ESC) of P9.3 billion in School
Year 2021-2022, the Senior High School Voucher Program of P20.3 billion in School Year 2021-2022, and the Teachers Salaries’ Subsidy of P793 million in School
Year 2021-2022 will now be lodged in PhilEd.
</item 61>

<item 62>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
That’s reviving questions about whether central banks can deliver price stability all on their own.

“If we were designing optimal policy arrangements from scratch, monetary and fiscal policy would both have a role in managing the economic cycle and inflation,
and that there would be close coordination,” Philip Lowe said in his last speech as Australian central bank governor in September.

Economists surveyed by Bloomberg predict fiscal policy will somewhat counteract the Fed’s efforts to rein in inflation in the US.

“It’s true that there are circumstances where working hand in hand and supporting each other has proved helpful,” ECB President Christine Lagarde told a panel
discussion in June at the institution’s annual economic forum.

Fed Chair Jerome Powell, who sat to her right, signaled he wasn’t ready to rely on that kind of cooperation. “Our assignment is to deliver price stability kind
of regardless of the stance of fiscal policy.”

Central bankers warn that any failure to scale back fiscal spending risks coming at the cost of yet higher interest rates.
</item 62>

<item 63>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Rising rates have made already stretched big tech valuations look increasingly expensive, with the group remaining the most-crowded trade among fund managers,
according to Bank of America. That’s prompted some investors to pay up for protection against a sell-off in Alphabet and Microsoft — two of the handful of
heavyweights responsible for all of the S&P 500 Index’s advance this year. The pain in long-duration growth stocks, fuelled in recent weeks by a relentless
surge in Treasury yields, is finally on the verge of subsiding. The yield on 10-year Treasuries was little changed at 4.85 per cent overnight. Oil closed at the
lowest in more than a week amid signs the crude market’s tightness has slackened and the Israel-Hamas war will remain contained for the time being. West Texas
Intermediate extended Monday’s drop with a 2.2 per cent fall to $US83.59 a barrel, paring most of the gains made after Hamas’ attack on Israel on October 7.
</item 63>

<item 64>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Menendez pleaded not guilty.

The Consumer Financial Protection Bureau is facing legal challenges of its own. The watchdog, created in 2011 in the wake of the 2008 Financial Crisis, is
facing a Supreme Court case that could determine its future. The Community Financial Services Association of America, a trade organization that represents
payday lenders, alleges the CFPB is unconstitutional because it is not subject to annual appropriations from Congress.

“The lawsuit currently before the Supreme Court over the CFPB’s funding structure has the potential to upend every rule, guidance and order the CFPB has ever
issued, tossing over a decade of consumer protection law out of the window,” Menendez said during the hearing to defend the CFPB. “That’s not just harmful for
consumers. I think it’s dangerous to the financial system.”

The annual Senate hearing featured eight executives, including the four Menendez questioned, from the biggest financial institutions.
</item 64>

<item 65>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
But both sides are still waiting for more action. "The current trend in China-U.S. relations is one of easing," said Shen Yamei, director of the department for
American Studies and an associate research fellow at the China Institute of International Studies. "This easing is a relaxation of the atmosphere," she said in
Mandarin, translated by CNBC. "No actual changes have occurred." She pointed out, however, that the establishment of many new communication channels means there
is much to look forward to.

Export controls

During this week's meeting, Shen expects the Chinese side to bring up U.S. export controls and investment restrictions. The Biden administration has restricted
U.S. companies from selling high-end tech, primarily in semiconductors, to Chinese companies and sought to curb U.S. investments in such Chinese tech. U.S.
Commerce Secretary Gina Raimondo in a trip in August had "said no" to China's requests to reduce the controls and called the them "matters of national
security."
</item 65>

<item 66>
With hopes of victory fading, Ukraine's fight against Russia could get even harder in 2024 (Cnbc | World Business News Leader, 2023-12-25T23:36:00+00:00)
Those things have to happen. And I think we have to try to give the Ukrainians more of a technological advantage," he noted.

The United States has said that it will begin flight training for Ukrainian pilots on F-16 fighter jets. Anadolu Agency | Getty Images

Volker believes that a Trump presidency might not be the catastrophe for Ukraine that is feared, but said it would make future funding uncertain. "I doubt that
even if Trump were elected that he would abandon support for Ukraine overall, because it would be a disaster for U.S. interests, and it would appear to be a
failure. You'd have these images of Russians overrunning places, and brutality and so forth, so I don't think he wants that. But it's not clear exactly what he
would do to try to end the war."
</item 66>

<item 67>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
VC activity with U.S. participation in China during 2023 will hit a nine-year low, followed by a decade low in 2024.

Besides the low-hanging fruit of the diaspora community, Chinese VCs flying in from Beijing and Shanghai have limited avenues to source deals in the U.S.
American startups are courted by a plethora of local investors, let alone the geopolitical risks of accepting Chinese-managed money. These parachuting investors
also run into competition from local investors already tailored to U.S.-China cross-border opportunities, most famously UpHonest Capital.

“VCs thrive on information arbitrage. In the U.S., we don’t really have that same extensive network as at home,” said an investor from the China arm of a global
VC firm who now spends a third of their time abroad.

A transitory phase

Venturing out of China is not a “pivot” for the USD fund managers, said one of the investors we spoke to.
</item 67>

<item 68>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
Park and her team noted that there are no “noticeable signs” of excess housing development today like there were back then, and households aren’t nearly as
burdened by mortgage debt. Household mortgage debt represented roughly 65% of U.S. consumers’ disposable income in the second quarter, compared to 100% before
the GFC. And the ratio of Americans’ mortgage debt to their real estate assets—also called loan-to-value—was just 27% in the second quarter, compared to over
40% in 2008 and roughly 50% in 2010, Bank of America’s data shows.

New legislation was also enacted since the GFC to help prevent worst-case scenarios in the housing market. One of the most obvious effects of these new laws is
that there are far fewer risky adjustable-rate mortgages today.
</item 68>

<item 69>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
The first week of fighting in the bitter war in Israel’s south is almost over, with the financial markets trying to gauge the damage that the Israeli economy
will sustain. Clearly, we are talking about a very significant event, but the fog of war makes it hard to estimate its full consequences. The main index on the
Tel Aviv Stock Exchange, the Tel Aviv 35, fell 6.4% over the week.

Prof. Leo Leiderman, chief economic adviser at Bank Hapoalim and a professor of economics at Tel Aviv University, sets out for "Globes" his proposals for
rehabilitating the economy and repairing the damage that the war will cause.

What has been going through your mind in these first days of the war?

"What most preoccupies me is not the economy but concern for the families of the soldiers, the wounded, and the captives, and solidarity with them. I have four
relatives from Kibbutz Nir Oz who are still missing, and we have no information about them.
</item 69>

<item 70>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
For this, the economy must grow its per capita income above the threshold set by the World Bank, which means a gross national income (GNI) per capita of at
least $4,466. In 2022, the Philippines achieved a GNI per capita of $3,950.

The second is to lower the poverty level from 18.1% in 2021 to single digits by 2028 — the end of the term of the current administration. Both indicators
require high growth rates. For the next year through 2028, the government pencils the growth rate between 6.5% and 8%.

Growth is expected to be investment-led with the implementation of structural changes such as the Corporate Recovery and Tax Incentives for Enterprises (CREATE)
law, which lowered the corporate income tax rate, and the amendments to the Public Service Act (PSA), Foreign Investment Act (FIA), and Retail Trade
Liberalization Act (RTLA), which further liberalized the economy. The new legislation is expected to attract more local and foreign investment, especially in
the liberalized sectors.
</item 70>

<item 71>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
There are a few clues in HSF’s latest public statement to this end, perhaps including its rare – not to mention conspicuous – mention of HSM being
“majority-owned by funds managed and/or advised by Blackstone“.

In addition, today’s statement is also a clear signal from the HSF board that it has understandable concerns over the now-infamous ‘discount rate’ used by
Citrin Cooperman to value HSF’s portfolio (as MBW covered in depth through here).

Citrin Cooperman continues to stick to an 8.5% discount rate in its valuations, despite interest rate rises over the past 12-18 months – and has long refused to
move this 8.5% figure upwards to, say, 9% or 9.5%.

If Citrin Cooperman ever did raise this discount rate, the independent valuation of Hipgnosis Songs Fund’s portfolio would, in turn, instantly fall.
</item 71>

<item 72>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode. In fact, I’d say it’s not that clear at all if SBF is getting a kicking or
a coat of polish in this interview when you consider Lewis’s celebration of SBF’s self-proclaimed (yet not quite proven) idealism, and the “Bankman-Fried-shaped
hold in the world” that exists.

You could say that confused message is very apt for cryptocurrency, where the process by which it works is forever murky and often misrepresented, at least to
most people.

If SBF didn’t intentionally aim to cynically defraud a bunch of people, in the long run he became one of the many who disastrously failed to manage the risk
inherent in crypto speculation. That’s ultimately what happened with FTX, as financial discrepancies racked up between the exchange and its sister company
Alameda Research (a trader itself on the platform).
</item 72>

<item 73>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
Trillions of dollars, euros, yen and pounds of asset purchases did little to raise prices in the face of global disinflationary forces until governments used
the money they raised to stuff cash into consumers’ pockets during Covid lockdowns.

But that’s also been blamed for distorting financial markets. Episodes such as the Silicon Valley Bank blow-up are seen by some as a direct result of central
bank reserves creation under QE, along with regulatory and supervision failures.

Only 40% of economists surveyed predict central banks will use QE the same way as they did before. A quarter expect them to deploy it more sparingly, about 30%
see its only role going forward as a tool to address financial-stability concerns and a small minority doesn’t see it being used again at all.

There are other problems with bond-buying that may affect how it’s used in the future. QE effectively swaps long-term borrowing costs for short-term ones.
</item 73>

<item 74>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“I would urge you to evaluate what we are doing in my country, look at the underlying strength of our economy and our plans for the future and then invest in
Japan,” Kishida said in a recent speech at the Economic Club of New York.

On the face of it, the Tokyo conference guests have been told by various experts that the stars do appear aligned in Japan’s favour, both on its own merits and
in comparison with what is happening around it. But, because so many global funds have diverted expertise away from Japan in recent years, they are concerned
that they need to know more, as a matter of urgency.

“There is heightened interest in Japan after what has been, for many, a long period of not being focused on that country,” says Paul Hitchens, the head of the
Japan research department at Jefferies, which hosted a major investor conference in Hong Kong.
</item 74>

<item 75>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Engoron rejected that argument when the defense previously sought to have the case thrown out.

The judge said the disclaimer on the financial statements “makes abundantly clear that Mr. Trump was fully responsible for the information contained within”
them and that “allowing blanket disclaimers to insulate liars from liability would completely undercut” the “important function” that such statements serve “in
the real world.”

James’ lawsuit is one of several legal headaches for Trump as he campaigns for a return to the White House in 2024. He has been indicted four times in the last
six months — accused in Georgia and Washington, D.C., of plotting to overturn his 2020 election loss, in Florida of hoarding classified documents, and in
Manhattan of falsifying business records related to hush money paid on his behalf.

The Trump Organization was convicted of tax fraud last year in an unrelated criminal case for helping executives dodge taxes on extravagant perks such as
Manhattan apartments and luxury cars.
</item 75>

<item 76>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Mar-a-Lago Trump’s valuation (2021): $US612.1 million , Bloomberg valuation (2023): $US240 million, New York’s valuation (2021): $US27.6 million It’s fair to
say that Trump’s most famous property these days is no longer New York’s Trump Tower but his Mar-a-Lago Club, the historic Palm Beach estate built by Marjorie
Merriweather Post in the 1920s that he now calls home. New York’s valuation of Donald Trump’s Mar-a-Lago estate has raised eyebrows. Credit: AP The sprawling
resort has been at the centre of some publicised post-presidency scandals, from classified documents being kept in one of its bathrooms to the location where
Trump is said to have shared nuclear submarine secrets with Australian businessman Anthony Pratt — something that Trump denies.

It’s also a major focus in Trump’s fraud lawsuit. Trump made a series of agreements with Palm Beach County and the National Trust for Historic Preservation for
Mar-a-Lago to be used only as a club, giving up any development rights.
</item 76>

<item 77>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“Deployment of capital to China has been a bit more risky in terms of eventual outcome of investment decisions, given that lack of clarity.” But interest in
Japan has not only come about because of the push away from China, he adds.

Japanese companies are increasingly aligning themselves with the interests of shareholders in a way that once seemed unlikely. Part of that, he says, is
generational. Companies that replace their chief executive on five or seven year cycles now have leaders that reached their positions after the establishment of
Japan’s stewardship code (in 2014) and corporate governance code (2015). Many have a very different view of the role of a chief executive than their
predecessors did.

“I think that Japan, in terms of the unifying message that companies and the Tokyo Stock Exchange are sending out, now gives a lot more confidence about where
they are deploying capital,” says Neureiter. “So people looking at the region are finding Japan incrementally more attractive.
</item 77>

<item 78>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Trump’s Fifth Avenue penthouse Trump’s valuation (2021): $US131.3 million, Bloomberg valuation (2023): $US40 million, New York valuation: No current estimate
available Trump’s penthouse apartment at Trump Tower has been an integral part of his image for 40 years, so it’s not surprising that one of the world’s masters
of hyperbole exaggerated its size for most of that time. Trump’s penthouse apartment at Trump Tower has been an integral part of his image for 40 years. Credit:
AP Between 2011 and 2016, Trump valued his apartment based on it being 30,000 square feet (2,787 square metres) in size — almost triple its actual measurement
of 10,996 square feet. Because of this, New York State arrived at a valuation that was about a third of Trump’s in those years. They haven’t provided a more
recent estimate.

Space inflation wasn’t the only issue.
</item 78>

<item 79>
ASX set to open higher as Wall Street rebounds; $A rises (The Age, 2023-10-04T21:01:01+00:00)
That in turn could convince the Federal Reserve to take it easier on interest rates. After already raising its main interest rate to the highest level since
2001, the Fed has indicated it may keep its overnight rate higher next year than it had earlier expected. Treasury yields have correspondingly snapped higher as
traders accept a new normal for markets of high rates for longer. The Fed is paying particular attention to the job market because too much strength there could
drive wages for workers much higher, which it fears could keep inflation well above its target of 2 per cent.

Oil prices slumped overnight. Credit: AP Wednesday’s report from ADP suggested private employers added 89,000 jobs last month, a much sharper slowdown in hiring
than the 140,000 that economists expected. The report doesn’t have a perfect track record in predicting what the more comprehensive jobs report from the US
government will say. That will arrive on Friday.
</item 79>

<item 80>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
“Westpac’s results were better than expected, especially because it’s been a bit of a perennial underperformer in the past few years,” he said, adding that it
set the tone for results from NAB and ANZ, which are due to report in the next week. Loading Clark also said there was a reversal of the interest-rate trade
seen in recent weeks. “Long-term bond yields came off quite significantly in the last few days following weaker than expected employment data on Friday, which
has seen some investors swivel back into growth stocks,” he said. The market has now switched from pricing in an 80 per cent chance of a rate rise on Tuesday to
50-50, Clark said.

On Wall Street, the S&P 500 climbed 40.56 points on Friday, or 0.9 per cent, to 4,358.3.
</item 80>

<item 81>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
This article has been updated to correct a mistaken term used to refer to Jeseo Park. We regret the error.
</item 81>

<item 82>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Though the executives didn’t know the answer, the numbers are large, even for top Wall Street firms: $360 million for JPMorgan Chase, $819 million for Bank of
America, $1 billion for Citigroup, and “over $2 billion” for Wells Fargo. All in all, it amounts to nearly $4 billion.

“It’s amazing you don’t know the number because they’re not small in nature,” Menendez said. “It’s over $4 billion returned to hardworking consumers in the past
dozen years.”

Menendez’s own adherence to the law happens to also be in question. In September, the Justice Department charged him and his wife Nadine with accepting bribes
and allegedly using his Senate seat to improperly aid the Egyptian government. A raid of Menendez’s house turned up $100,000 in gold bars and bundles of cash
stuffed into jacket pockets. Menendez pleaded not guilty.

The Consumer Financial Protection Bureau is facing legal challenges of its own.
</item 82>

<item 83>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
U.S. President Joe Biden shakes hands with Chinese President Xi Jinping as they meet on the sidelines of the G20 leaders' summit in Bali, Indonesia, November
14, 2022. Kevin Lamarque | Reuters

BEIJING — After another rocky year of U.S.-China tensions, the two countries' presidents are set to meet this week in person for the second time since Joe Biden
took office. It will be a rare summit before the U.S. presidential election cycle kicks off in earnest. Taking a tough stance on China, the second-largest
economy in the world, has become one of the few areas of bipartisan agreement. Biden plans to run for reelection. "The focus will be on expanding dialogue in
order to low[er] tail risks in the relationship and prevent a crisis that neither leader is looking for," said Michael Hirson, head of China Research at 22V
Research. "Flashpoints such as Taiwan and the South China Sea need to be managed carefully," he said.
</item 83>

<item 84>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
When other assets get more attractive one must assess scope for valuation change in equities as well. For example, interest rates and bond yields in many
developed markets, including the US, are at their highest levels since 2007. This means investors may have to assess current valuations not just against last 10
years’ valuations, but of prior periods as well.

Why? Near zero interest rates and low bond yields made stocks with earnings yield of mere 1-2 per cent attractive for an FPI — for example stocks such as Asian
Paints, Nestle India and ABB India which today trade at PE of 65, 83 and 85 times respectively. This implies earnings yield of 1.5 per cent for Asian Paints and
1.2 per cent for Nestle and ABB. Such earnings yields of these stocks were fine for FPIs to hold when compared to zero interest income in their domestic market.
But now, with US bond yields offering 5 per cent, these may not be so attractive even when considering the growth prospects.
</item 84>

<item 85>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
PhilEd will be the “bastonero” or project manager, managing the project as well as mobilizing government support and assistance.

FAPE or the Fund for Assistance to Private Education was a part of the Special Fund for Education set aside by the American government in 1963 from the surplus
funds authorized by the War Damage Act of 1962 and organized under Executive Order 156 issued by President Ferdinand Marcos on Nov. 5, 1968.

From the initial seed money of $6,154,000 or P215 million (based on the 1968 peso to dollar exchange rate), the FAPE fund in 55 years had barely grown to P277
million. In contrast the trustees managing the fund have expanded their services, basically as service provider to the DepEd. As a consequence, it has been spun
off as a separate organization, the Private Education Assistance Committee (PEAC).
</item 85>

<item 86>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Congress enacted Republic Act 7875, known as “The National Health Insurance Act of 1995,” which created PhilHealth. We are hoping some members of Congress would
file a Universal Education Financing Law which would create PhilEd.

Dr. Victor S. Limlingan is a retired professor of AIM and a fellow of the Foundation for Economic Freedom. He is presently chairman of Cristina Research
Foundation, a public policy adviser and Regina Capital Development Corp., a member of the Philippine Stock Exchange.
</item 86>

<item 87>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
To this end, the first goal of the PDP is social transformation which includes, among others, sustained expenditure on social services, mainly education,
health, and social protection.

The first two goals of the PDP help attain the developmental objectives of efficiency and equity, which rest on the pillars of sustainability and resilience.
The third fosters societal resilience: an enabling environment encompassing institutions, macroeconomic stability, and the physical and natural environment.

Institutions are vital to economic acceleration, which is why the government’s steps to enhance the ease of doing business are most welcome. Infrastructure
development also enables an economy to sustain higher levels of growth, which, in turn, catalyzes yet more investment. The Public-Private Partnership (PPP) Act
is up for the signature of President Marcos and, if approved, is expected to further enhance the business atmosphere in mobilizing private resources for
infrastructure development.

The government aims to sustain its infrastructure program at 5-6% of GDP through 2028 amid a six-year medium-term fiscal framework.
</item 87>

<item 88>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
Trump’s figure for the private club and residence was based on the idea that the property could be developed for residential use, but deed terms prohibit that,
James said.

Trump has denied wrongdoing, arguing in sworn testimony for the case that it didn’t matter what he put on his financial statements because they have a
disclaimer that says they shouldn’t be trusted. He told James at the April deposition, “You don’t have a case and you should drop this case.”

“Do you know the banks were fully paid? Do you know the banks made a lot of money?” Trump testified. “Do you know I don’t believe I ever got even a default
notice, and even during COVID, the banks were all paid? And yet you’re suing on behalf of banks, I guess. It’s crazy. The whole case is crazy.”

Engoron rejected that argument when the defense previously sought to have the case thrown out.
</item 88>

<item 89>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
embassy in Beijing. China's Ministry of Commerce last week announced it was gathering information in an effort to address unequal treatment of foreign
businesses in China versus domestic ones — a longstanding business complaint. However, on the cultural front, the three remaining giant pandas in the U.S. on
loan from Beijing returned to China last week due to an expiring contract. China has lent pandas to countries around the world as a diplomatic tool.
</item 89>

<item 90>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Consequently, Palm Beach values the property as a business on its tax rolls. In 2021, the county assessed it at $US27.6 million, lower than comparable
residential properties. New York State argues that this appraisal is the one Trump should have been using. New York’s estimated value “was a shock to the real
estate community and anybody with any understanding of the island and its values,” said Liza Pulitzer, a real estate agent at Brown Harris Stevens and a Palm
Beach native. “It could easily fetch $US500 million or more.”

That assumes a buyer views it as a single-family residence. It’s currently not zoned for such use, though Trump is able to reside there through a loophole
designating himself an employee. Trump’s legal team engaged an expert witness who argued that a future buyer could do the same thing. And if they didn’t like
the idea of sharing their property with others, they could reduce the club to a membership of one.
</item 90>

<item 91>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
But 40 Wall Street has its own unique problems. Tenant departures meant occupancy slid to 77 per cent in June, down from 98 per cent in 2015. Its net operating
income is only 61 per cent of what was projected by underwriters. Loading “There’s not a lot of leasing velocity down there,” said Albert Sultan, a broker at
Kassin Sabbagh Realty. The financial district used to offer a lower cost for tenants, but with Midtown rents declining, “there’s no reason to go downtown.” The
property is also subject to a ground lease that resets in 2032 at either 6 per cent of the land value or 85 per cent of its rent in the prior year. Based on
current rent, that means the ground lease would jump to $US30 million from about $US2.6 million now.
</item 91>

<item 92>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Portfolio Management Services (PMS)

PMS guidelines in India date back to 1993, but this investment avenue has grown in popularity with HNIs recently. The growing financialisation of savings, the
formalisation of the economy, and the growing prosperity of tier 2 and 3 cities have resulted in an increase in AUM (excluding EPFO/PF), which stood at ₹5.28
lakh crore as of July 2023. Because the minimum investment is ₹50 lakh, this option is also only available to HNIs. Both PMS and mutual funds provide expert
guidance in navigating volatile markets and seizing investment opportunities that help create wealth. Because mutual funds cater to retail investors, their
guidelines are relatively stringent, and compliance is rigorous.

Regarding PMS, the investment guidelines are somewhat more flexible, allowing portfolio managers to outperform mutual funds. Another feature that appeals to
HNIs is that the beneficial ownership of securities is that of the investors, as opposed to mutual funds, where the ownership is that of the fund.
</item 92>

<item 93>
ASX set to drop as Wall Street’s September slump deepens (The Sydney Morning Herald, 2023-09-26T19:11:30+00:00)
That growing understanding has sent yields in the bond market to their highest levels in more than a decade, which in turn has undercut prices for stocks and
other investments. Treasury yields rose again on Tuesday following a mixed batch of reports on the economy. The yield on the 10-year Treasury edged up to 4.55
per cent from 4.54 per cent late on Monday and is near its highest level since 2007. It’s up sharply from about 3.5 per cent in May and from 0.5 per cent about
three years ago. One economic report on Tuesday showed confidence among consumers was weaker than economists expected. That’s concerning because strong spending
by US households has been a bulwark keeping the economy out of a long-predicted recession.

Besides high interest rates, a long list of other worries is also tugging at Wall Street. The most immediate is the threat of another US government shutdown as
Capitol Hill threatens a stalemate that could shut off federal services across the country.
</item 93>

<item 94>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
The present Board of Trustees of the Fund which consists of the Secretary of Education as Chairman with the Director-General of the National Economic and
Development Authority, the three Presidents of the Association of Christian Schools, Colleges and Universities (ACSCU), the Catholic Educational Association of
the Philippines (CEAP) and the Philippine Association of Colleges and Universities (PACU) shall also constitute the proposed Board of Trustees of the PhilEd.

The management team of PEAC will be the incoming management team of PhilEd.

Interestingly, PhilHealth, in addition to premiums collected from members as well as subsidies from local governments who have enrolled indigents in the
program, receives a share of the “sin taxes” collected from Tobacco and Sugar Sweetened Beverage. The justification for this is that tobacco smokers and sugar
sweetened beverage drinkers impose an additional burden on the healthcare system of the Filipinos and so must contribute to their health services. In Fiscal
Year 2022, this amounted to P74 billion.
</item 94>

<item 95>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
The existing bonds (series C) are currently traded at junk yields of around 16%, which makes it difficult to recycle the debt, hence the collateral required for
the bonds to be offered. Group Psagot believes that, once the move is completed, the yield on its bonds will fall to single-digit proportions, and that its
share price will rise accordingly.

"A rapid realization that it’s not for him"

So far, Zim has invested nearly NIS 130 million of his own capital in buying control of Psagot, including in a rights issue that the group made last summer. The
62% stake that Zim holds in Group Psagot, the public company (formerly called Value Capital) through which he bought the investment house, is currently worth
just NIS 64 million, meaning that he lost about half his investment within a short time.
</item 95>

<item 96>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
While Indian interest rates were always higher, investors in equities benefited from the global investors’ hunger for yields. That advantage is diminishing
today. This is not a recommendation on the stocks, but pointers on factors to consider to make your relative valuation process more foolproof.

With discipline and experience, the process will keep getting better.
</item 96>

<item 97>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Hence, they tend to rise and fall lower than their peers. Investors with stock and mutual fund portfolios can diversify with hedge funds to reduce volatility.

e) Performing credit funds: Many operating companies cannot raise funds from banks and NBFCs due to their size or credit ratings. This is where performing
credit funds come into play. These funds specialise in credit risk assessment and, after thorough due diligence, offer credit to such companies at relatively
higher rates, resulting in higher overall returns than AAA/AA-rated bonds. These funds are attractive for investors seeking higher returns on their fixed-income
portfolio, which includes debt funds and AA/AAA-rated bonds.

f) Infrastructure Funds: These funds invest in long-term infrastructure assets owned by PSUs or private companies, such as roads, power transmission lines, and
solar power plants. Most infrastructure projects provide essential societal services and thus have intrinsic value. These assets generate cashflows in the form
of annuities backed by Central and State governments, lowering the risk of future cash flows significantly.
</item 97>

<item 98>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The seventeenth round of the FICCI-IBA survey was carried out for the period January to June 2023. A total of 24 banks including public sector, private sector
and foreign banks participated in the survey. These banks together represent about 79 per cent of the banking industry, as classified by asset size.

The Indian economy posted an impressive 7.2 per cent growth in the financial year ended March 2023 and 7.8 per cent in first quarter of current fiscal year.
Credit growth also continued to rise, signalling robust demand conditions in the Indian economy, as well as banks' improved appetite towards retail borrowers.

The health of the banking sector has witnessed an encouraging turnaround, marked by healthier bank balance sheets and gross NPA ratio at a decade low.

The survey findings show that long term credit demand has seen continued growth in sectors such as Infrastructure, textiles and chemicals. food processing and
metals.

Iron & steel have also witnessed accelerated long-term loan disbursements in the past six months.
</item 98>

<item 99>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
The Australian dollar was US64.20¢ at the close as the US dollar fell for a fifth straight day, its longest losing streak since July. ‘Everybody has one eye on
the Middle East conflict and one eye on what’s happening with bond yields.’ John Praveen, managing director at Paleo Leon The 10-year Treasury yield came off
its 16-year peak, on track for its steepest single-day drop since May, as trading resumed in the US bond market, which had been closed for a holiday on Monday.
Ten-year yields tumbled as much as 18 basis points to 4.62 per cent. Fed swaps currently show about a 60 per cent chance the Fed will stay on hold in December,
compared with 60 per cent odds on another interest rate rise by then, just a week ago. But while oil prices eased after Monday’s rally, investors were still
closely monitoring developments the Middle East.

Israeli air strikes attacked Gaza on Tuesday, razing entire districts in the densely populated and impoverished enclave.
</item 99>

<item 100>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Income multipliers and principal protection are common features of equity-linked MLDs. In the former case, the MLDs can generate a return that is a multiple of
the underlying index’s return. This increases the likelihood of a higher overall return for a more minor market movement. The latter option safeguards the
principal (up to the face value of the debenture) in the event of an adverse market movement. This feature allows even investors with a moderate risk tolerance
to easily participate in the market.

From the discussion above, it is amply evident that HNIs have various alternative avenues to grow their wealth. The distinct value proposition of AIF, PMS, and
MLDs, with unique features, distinctive risk-return profiles, and low correlation with traditional asset classes, makes them genuinely deserving of a place in
the portfolio of every HNI. Before investing, investors should conduct thorough research to understand how these investment options work. It’s important to
consider the past track record and management team before making investment decisions.
</item 100>

<item 101>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Noel P. Rabaja the strategy and transactions (SaT) service leader of SGV & Co.
</item 101>

<item 102>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
“No, Senator,” Fraser answered. “We work hard to protect our customers and make sure that they don’t fall into overdraft.”

Menendez used this line of questioning to encourage Scharff, Dimon, and Moynihan to learn from Fraser and Citigroup. “I suggest you call Mr. Fraser after this
hearing to figure out how you can still be able to eliminate the fees in their entirety and still run a profitable bank,” Menendez urged Scharff, Moynihan, and
Dimon.

The other banks have made some steps to ease overdraft fees but haven’t done away with them completely. In 2021, JPMorgan Chase eliminated fees for overdrafts
that were under $50. The new policy still led to an increase in revenue from overdraft fees, which rose 3% in 2022, a year after the policy was implemented,
according to Bloomberg.
</item 102>

<item 103>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Research points to the fact that overdraft fees disproportionately affect Black and Hispanic customers. A 2021 study found that Hispanic Americans paid $3.1
billion in overdraft fees a year Black Americans were hit with $1.4 billion in total. Another survey found they paid double the amount of fees than White people
did.

Menendez commended Citibank’s Fraser for her company eliminating such fees in 2022 after government officials urged an end to the practice. Big banks like Citi
also face competitive pressures from fintech startups and smaller banks, like Ally Bank, that offer bank accounts without overdraft fees.

“Is it fair to say that Citi is still a profitable bank?” Menendez asked Fraser.

“Yes, Senator,” Fraser replied.

Menendez pressed her further, asking if their elimination led to wholesale changes at the bank.

“Did [removing] overdraft fees upend your business model,” Menendez continued.

“No, Senator,” Fraser answered.
</item 103>

<item 104>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
The Dow Jones Industrial Average gained 222.24, or 0.7 per cent, to 34,061.32, and the Nasdaq composite jumped 184.09, or 1.4 per cent, to 13,478.28. Stocks
surged through the week on rising hopes that the Federal Reserve is finally done with its market-crunching hikes to interest rates, in order to get inflation
under control. A report on Friday underscored that pressure is easing on inflation after it showed employers hired fewer workers last month than economists
expected. It’s a stunning turnaround from just a week ago, when Wall Street was reeling after the S&P 500 had fallen 10 per cent below its high point for the
year. That sent Wall Street’s main index into what investors call a “correction.” Since then strong profit reports helped drive some stocks to towering gains.
Generac, a maker of back-up generators, soared nearly 28 per cent for its best week since its stock began trading in 2010.
</item 104>

<item 105>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
They also want elected officials to put in place policies that help deliver sustainable growth.

“A change in mindset needs to happen,” said Agustin Carstens, the former governor of the Bank of Mexico who’s now the general manager of the BIS. “Growth needs
to depend less on fiscal and monetary policy, it should depend more on structural policies.”
</item 105>

<item 106>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
"As for cutting the interest rate, it’s too early to consider that. The current interest rate is at the right level for the state of the economy, and together
with the policy on exchange rates, it contributes to ensuring financial stability," Leiderman concludes.

Published by Globes, Israel business news - en.globes.co.il - on October 12, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 106>

<item 107>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
On the topic of growth, this is something I haven’t heard you talk about since you went public. A big part of your growth narrative when you went public, it was
mentioned many times in the prospectus, for example, was this joint venture you had with Tencent in China. And less than a year after you went public, it got
shut down without explanation.

Yeah.

I saw that your head of China is now your head of Japan.

That’s right.

Where are you with China?

Tencent continues to be an amazing partner. We’re being very, very careful in China. The dynamics in China right now have gone to the point where, rather than
envisioning a fully connected-type network, we have to imagine an autonomous network. We’re, in a sense, modernizing our infrastructure to the point where we
can literally print a copy of Roblox in China and bring it to market there. So we continue to be very involved in China. We’re optimistic about it.
</item 107>

<item 108>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
The IMF. in its latest update. has said that India is one of the large emerging economies that has been doing better than expected.

The IMF said India has been doing better for a while now and that India is, in fact, one of the growth engines in the world economy at this point.

The IMF said important divergences are appearing. The slowdown is more pronounced in advanced economies than in emerging markets and developing economies. Among
the advanced economies, the US has been revised up, with resilient consumption and investment, while the euro area has been revised down, as tighter monetary
policy and the energy crisis took a toll.

There is divergence also among emerging markets and developing economies, with China facing growing headwinds, while Brazil, India. and Russia are revised up.

After two years of rapid economic growth in 2021 and 2022, the near-term economic outlook for India is for continued rapid expansion during 2023-24, underpinned
by strong growth in private consumption and investment, S&P Global Market Intelligence said in a recent update.
</item 108>

<item 109>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
After the most aggressive monetary-tightening campaign in four decades, academics and economic practitioners are running autopsies on what could have prevented
the cost-of-living crisis and how to ensure the same mistakes won’t be repeated.

Markets have scrambled to price in high-for-longer interest rates, with a new war in the Middle East adding yet more risk to an already uncertain outlook
confronting central bankers as they gather for their penultimate meetings of a tumultuous year.

The policy navel-gazing is centering around three debates. How much flexibility central banks can allow in reaching their inflation targets, the effectiveness
of asset purchases in the policy mix, and the merits of monetary and fiscal coordination.

Bloomberg surveyed economists from around the world to gather views on those three debates. Their verdict: Central banks won’t break their economies in a rush
to hit inflation targets, QE will be used more sparingly in the future, and fiscal policy risks countering the work of monetary authorities.
</item 109>

<item 110>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Jefferies conducted a survey on U.S. consumer spending and found 54% of respondents plan to spend less on apparel and accessories. Meanwhile, 46% plan to spend
less on footwear, which doesn't bode well for Nike.

It's still too early to gauge the impact of student loan payments on Nike. Its first quarter ended in late August, and payments aren't set to resume until
October.

During the quarter, footwear sales rose 4% to $8.4 billion, making up about 68% of Nike's total sales. Apparel was down 1% at $3.4 billion.

Correction: Nike's gross margin fell 0.1 percentage points. An earlier version of this story misstated that figure.
</item 110>

<item 111>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Any other metric could be wrong and misleading.

For example, price by revenue or price by EBITDA is incorrect. Why? How do you differentiate between two companies A and B — both having same market cap of ₹100
and similar in all means except for debt levels — same revenue (₹100) and same gross margin and same EBITDA margins of 20 per cent and thus same EBITDA of ₹20.
But A has zero debt, while B has debt of ₹10. Since revenue or sales and EBITDA are same, if you do a market cap/revenue or Price /Sales, or marketcap/EBITDA,
both companies will have the same valuation.

However, let’s assume depreciation is ₹10, interest cost is 10 per cent and taxes are zero. This means the net profit of A is ₹10, while that of B is ₹9.
</item 111>

<item 112>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
The following year, Trump valued them at $US4.1 million each — more than 65 times greater. Trump has continued to value stabilised apartments in the building at
market rates, including in his 2021 statement of financial condition. Rent-stabilised units “with a positive cash flow are often valued at 15-25 cents a dollar
of the open market value, versus single digits for negative cash flow,” said Jonathan Miller, president of appraiser Miller Samuel. Still, Trump’s optimism was
shown to be at least partially justified. By 2021, only five of the 12 apartments remained rent stabilised. The prosecution also claims two additional
non-stabilised apartments in the building were overvalued because Trump ignored an option his daughter, Ivanka Trump, had to buy them at a price lower than the
market value he used.
</item 112>

<item 113>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Driven by a confluence of factors, from China’s crackdown on the tech industry to escalating U.S.-China tensions, some of these investors are now turning their
gaze to opportunities abroad, tracing the footsteps of a new generation of Chinese-founded startups that are expanding overseas.

Between a rock and a hard place

Since their entry into China in the late 1990s, American venture capital firms, led by powerhouses like Sequoia Capital, IDG Capital and GGV, have played a
major role in funding high-risk, high-reward startups in the country’s consumer internet sector. This two-decade-long mutually beneficial relationship, however,
now hangs in the balance as changes at home and abroad diminish the pool of investment opportunities for outside financiers.

In recent years, Beijing’s sweeping tech crackdowns have introduced a new sense of uncertainty to investors.
</item 113>

<item 114>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
Housing market pessimists have been sounding the alarm for years about a pending crash in the U.S. residential real estate market. Even before the Federal
Reserve began hiking interest rates to fight inflation last year, pushing mortgage rates to a 23-year high this month, years of surging home prices left some
experts warning that the housing market was a massive bubble ready to pop.

However, despite a widely bearish outlook in the industry, most real estate veterans have avoided arguing that home prices will drop like they did during the
2008 crash that kicked off the Global Financial Crisis (GFC). And so far, that’s been a wise decision.

It took until June 2022 for national home prices to peak, even as mortgage rates soared and purchase applications plummeted amid the Fed’s first interest rate
hikes. And while prices fell more than 5% from that peak by January of this year, they returned to a record high in July.
</item 114>

<item 115>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
The geopolitics of US-China tensions, chip wars, decoupling and “friendshoring” seem, in particular, to be working significantly in Japan’s favour. Asia-focused
global investment is rotating out of China and into Tokyo stocks, real estate and other assets, just as large parts of corporate Japan are engaging more
actively with shareholders than at any time in the past.

China, after years of stunning growth and investor attention, is very rapidly losing that sheen. Its economy is growing more slowly and the expected
post-pandemic rebound is proving elusive. On top of that, Beijing’s policymaking — with its sudden crackdowns on entire industries, like video games and private
tutoring, has generated a series of nasty surprises — and the unshakeable fear that others could occur at any time.

“You are seeing more interest in Japan from investors, who were primarily invested in China, as China has slowed and some of its economic policies have been
confusing and opaque,” says Kirk Neureiter, president of Fidelity Management & Research Japan.
</item 115>

<item 116>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
That would be a wonderful detail to get teased out in the trial, though.

And lest you think Biden and the Democrats have their hands clean of SBF… think again: He also looked to back candidates on that side of the aisle. You never
know when you might need a friend!

The hard crash

All of that activity, of course, came to a crashing end: The value of cryptocurrencies on FTX was not banked to much more than speculation and the promise of
higher value, and so when those valuations fell, they fell very, very hard.

What we already knew was that SBF has been denied bail; his name is mud (or much worse) among those who have lost money in Alameda or FTX; and those who might
not have had positions in these still blame him for other crypto woes because he set off a ripple effect.

“He doesn’t come off good at all here. You can tell he had no experience in management or handling such big undertakings.
</item 116>

<item 117>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Sen. Bob Menendez (D-N.J.), charged with bribery, gave Wall Street bank executives a pop quiz about their own corporate misbehavior that they all failed.

On Wednesday, at a congressional hearing, the embattled Menendez grilled Wall Street executives about how much money the Consumer Financial Protection Bureau
ordered each of their firms to pay back to consumers for allegedly violating federal laws including charging illegal junk fees and opening fake customer
accounts. Through his questioning, the senator was attempting to show that, contrary to what the bank CEOs argued, new financial regulations do benefit everyday
customers.

Menendez directed his arrows at four retail bank CEOs—all of whom were unable to respond. He started with JPMorgan Chase CEO Jamie Dimon and moved down a long
table asking Bank of America’s Brian Moynihan, Citigroup CEO Jane Fraser, and Wells Fargo CEO Charles Scharff how much each had “returned to customers in the
form of redresses and payments at the direction of CFPB?”
</item 117>

<item 118>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
Such cuts can act like steroids for financial markets. For investors around the world, the “Fed matters more than other central banks,” and weak US data is “the
only game-changer for markets”, foreign-exchange strategists at Bank of America wrote in a BofA Global Research report. A separate report on Friday said growth
in US services industries, such as finance and construction, was weaker last month than economists expected. The report from the Institute for Supply Management
also suggested a slight easing in prices.

Excitement about a potentially easier Fed was more than enough to offset a fall for Apple, which is Wall Street’s most influential stock. The most valuable US
stock fell 0.5 per cent despite reporting stronger profit for the latest quarter than analysts expected. Analysts said investors were likely disappointed with
Apple’s forecast for revenue for the last three months of 2023.
</item 118>

<item 119>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Come Tuesday, our eyes will be trained on the Manhattan Federal Court for the trial of Sam Bankman-Fried, the disgraced cryptocurrency entrepreneur accused of
orchestrating “one of the biggest financial frauds in American history”: the multibillion-dollar collapse of FTX, the crypto exchange he founded and led.

SBF, as he’s known, has pleaded not-guilty to some seven charges of fraud and conspiracy. But, as we wait to hear both his version and the government’s version
of what happened, there will be another tale recounting how things played out: “Going Infinite,” a book by Michael Lewis chronicling the rise and fall of SBF,
is set to debut on the first day of the trial.

The episode has fired up a lot of people, indignant at what they feel was too-easy treatment for someone who many believe brought down the whole crypto house.

60 Minutes got rightly community noted here.
</item 119>

<item 120>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
The stock of India’s most valued company, Reliance Industries (RIL), after a decade-long underperformance — from 2007 to 2017 — has managed to treble over the
last six years.

However, when you look at the stock on a three-year basis, RIL with 11 per cent CAGR returns (including the value of demerged Jio Financial Services), has
underperformed Nifty 50 which has delivered CAGR returns of a little over 14 per cent in the same time period. This however is nothing to fret about. The stock
of RIL has typically tended to underperform whenever the company has been in a heavy investment phase, something that it has embarked on in its green energy
ventures.
</item 120>

<item 121>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
In Fiscal Year 2022, this amounted to P74 billion.

Moreover, under the Universal Health Care Law, PhilHealth receives 50% of the government share from the income of the Philippine Amusement Gaming Corp. (PAGCOR)
as well as 40% of the Charity Fund of the Philippine Charity Sweepstakes Office (PCSO). In 2022, this amounted to P188 billion.

In like manner, in addition to the school vouchers funded under the Expanded Government Assistance to Students and Teachers in Private Education Act, we suggest
that PhilEd be allocated a share of the taxes imposed on our extractive industries. This is based on the argument that the depletion of our natural resources
can only be justified if the taxes collected will enhance our human resources.

Like PhilHealth, PhilEd could also be mandated to receive a percentage from the collection of documentary stamps which have recently been raised.

Finally, PhilEd can be given access to the Special Education Funds of the local school boards of the Local Government.
</item 121>

<item 122>
ASX to open lower; Wall Street falls as the clamp tightens from rising bond yields (The Age, 2023-10-12T20:00:32+00:00)
Loading The big jump for the 10-year Treasury yield since the summer has pulled mortgage rates to their highest levels since the turn of the millennium, and
such moves could slow the economy without requiring more Fed hikes. Nothing in Thursday’s inflation report should sway the Fed one way or the other when it
comes to what it will do on November 1, when it announces its next move on interest rates, said Seema Shah, chief global strategist at Principal Asset
Management. She called the data “reassuringly uneventful”.

“The question around whether or not there will be one more interest rate hike is yet to be answered,” she said. Rising crude oil prices have put extra pressure
on inflation since the summer, and they were volatile again on Thursday. After jumping early in the day, a barrel of benchmark US crude slipped US58¢ to settle
at $US82.91. Brent crude, the international standard, rose US18¢ to $US86 a barrel.
</item 122>

<item 123>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
40 Wall Street Trump’s valuation (2021): $US664 million, Bloomberg valuation (2023): $US270 million, New York’s valuation: No current estimate available In
valuing his flagship lower Manhattan office tower, Trump consistently ignored more conservative appraisals he’d received from professionals, New York State
argues. Trump has been accused of significantly over-valuing his flagship downtown New York property. Credit: Bloomberg For example, 40 Wall Street was
appraised by a real estate company at $US200 million in 2011 and $US220 million in 2012. Despite this, Trump valued the property in financial statements at
$US524.7 million and $US527.2 million, respectively, for those years.

Bloomberg uses a capitalisation of net income approach in coming up with an estimate. Valuations for commercial offices across the board have taken a hit in the
past 18 months amid rising interest rates and a lacklustre corporate leasing market. But 40 Wall Street has its own unique problems.
</item 123>

<item 124>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Infratil (down 3.6 per cent), Meridian Energy (down 2.7 per cent) and Resmed (down 2 per cent) were among the biggest large-cap decliners. The lowdown The
Australian sharemarket shook off a positive lead from Wall Street on Wednesday after hotter-than-expected inflation data raised the prospect of another interest
rate rise at the Reserve Bank’s next meeting, which would weigh on the equity market. Interest-rate sensitive sectors, including REITS and consumer companies,
were among the weakest on the local bourse as investors digested the news.

GSFM investment strategist Stephen Miller said the inflation data, taken with the October Reserve Bank board meeting minutes, which revealed the board had “low
tolerance for a slower return of inflation to target than currently expected”, made the possibility of an interest rate rise from the central bank in November a
“near certainty”. However, commodity prices supported mining companies as iron ore prices increased 2.9 per cent overnight, bolstering Australia’s iron ore
giants.
</item 124>

<item 125>
Donald Trump defrauded banks with 'fantasy' to build his real estate empire, judge rules in a major repudiation against the former president (Fortune,
2023-09-26T21:11:15+00:00)
James, a Democrat, sued Trump and the Trump Organization a year ago, alleging a pattern of duplicity that she dubbed “the art of the steal,” a twist on the
title of Trump’s 1987 business memoir “The Art of the Deal.”

The lawsuit accused Trump and his company of routinely inflating the value of assets like skyscrapers, golf courses and his Mar-a-Lago estate in Florida,
padding his bottom line by billions.

Among the allegations were that Trump claimed his Trump Tower apartment in Manhattan — a three-story penthouse replete with gold-plated fixtures — was nearly
three times its actual size and valued the property at $327 million. No apartment in New York City has ever sold for close to that amount, James said.

Trump valued Mar-a-Lago as high as $739 million — more than 10 times a more reasonable estimate of its worth.
</item 125>

<item 126>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
"This translates into a stalemate—and, in fact, spiraling tensions—that go even further than the typical 'security dilemma,' in which each side takes steps to
defend itself which in turn generate insecurity for the other, who then responds in kind," the report said.

The immediate aftermath of the [Biden-Xi] meeting is likely to mark a cyclical high point for bilateral relations Gabriel Wildau Teneo

Sentiment began to improve over the summer after U.S. Secretary of State Antony Blinken finally made a high-stakes visit to Beijing in June, followed by visits
from several other senior officials. In early October, U.S. Senate Majority Leader Chuck Schumer and five other U.S. senators representing both the Republican
and Democratic parties had an 80-minute meeting with Chinese President Xi Jinping. But both sides are still waiting for more action. "The current trend in
China-U.S.
</item 126>

<item 127>
ASX set to drop as Wall Street’s September slump deepens (The Sydney Morning Herald, 2023-09-26T19:11:30+00:00)
Loading Wall Street has dealt with such shutdowns in the past, and stocks have historically been turbulent in the run-up to them, according to Lori Calvasina,
strategist at RBC Capital Markets. After looking at the seven shutdowns that lasted 10 days or more since the 1970s, she found the S&P 500 dropped an average of
roughly 10 per cent in the three months heading into them. But stocks managed to hold up rather well during the shutdowns, falling an average of just 0.3 per
cent, before rebounding meaningfully afterward. Wall Street is also contending with higher oil prices, shaky economies around the world, a strike by US
autoworkers that could put more upward pressure on inflation and a resumption of US student-loan repayments that could dent spending by households.

On Wall Street, the vast majority of stocks fell under such pressures, including 90 per cent of those within the S&P 500.
</item 127>

<item 128>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
Adjustable-rate mortgages can lead to higher default rates when interest rates rise, but they now represent less than 5% of total purchase and refinance loans,
compared with over 35% at the peak of the pre-GFC housing cycle.

“We reiterate that we do not expect another housing crash like 2008,” Park and her team concluded after presenting this evidence.

Is it a repeat of the ‘turbulence’ of the 1980s?

According to Bank of America, today’s housing market looks a lot more like the early 1980s than it does 2008. Back then, just like today, home prices had boomed
for years before Fed officials were ultimately forced to hike interest rates aggressively in an attempt to fight inflation.
</item 128>

<item 129>
ASX set to open lower as Wall Street closes September with more losses (The Sydney Morning Herald, 2023-10-01T18:19:08+00:00)
It’s again near its highest level since 2007.

Loading Treasury bonds are seen as some of the safest investments possible, and when they pay higher yields, investors are less likely to pay high prices for
stocks and other riskier investments. That’s a big reason why the S&P 500 dropped 4.9 per cent in September to drag what had been a big gain for the year down
to 11.7 per cent. Treasury yields have been climbing sharply as Wall Street accepts a new normal where the Federal Reserve is likely to keep interest rates high
for longer. The Fed is trying to push still-high inflation down to its target, and its main tool of high interest rates does that by trying to slow the economy
and hurting prices for investments. The Fed’s main interest rate is at its highest level since 2001, and the central bank indicated last week it may cut
interest rates next year by less than it earlier expected.
</item 129>

<item 130>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Executives and legislators discussed new regulations that would require the big banks to keep larger capital reserves. The big banks argued the new rules would
limit their ability to lend to lower and middle income buyers. In contrast, committee chair Senator Sherrod Brown (D-Ohio) disagreed and said any reduced
lending would be due to banks prioritizing riskier investments that have higher returns.

“You’d rather fund risky trading and derivatives bets than boring bread and butter small business lending,” Brown said in his opening remarks.

The indicted Menendez also framed some of the banks’ unpopular practices, like overdraft fees, as a decision rather than a necessity.

“Charging the fees is a choice—one that disproportionately harms Black and brown communities, Menendez said. Getting rid of overdraft fees would “change the
course of events for a significant part of [your] consumer base.”

Research points to the fact that overdraft fees disproportionately affect Black and Hispanic customers.
</item 130>

<item 131>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
“After extensive deliberations and negotiations, the House of Representatives on Wednesday (Sept. 27) approved on third and final reading the P5.768-trillion
national budget for next year, just before Congress adjourns for a month-long break,” the Press and Public Affairs Bureau of Congress announced on its website,
congress.gov.ph. The 310-strong legislative chamber voted 296 against three, with zero abstentions, to approve House Bill (HB) No. 8980 or the 2024 national
budget on third and final reading. Almost unanimously.

House Speaker Ferdinand Martin G. Romualdez noted that the budgeting process was marked by rigorous discussions, particularly concerning confidential and
intelligence funds, which the House meticulously scrutinized to ensure accountability and responsible utilization. He lauded “the timely passage of the 2024
General Appropriations Bill (GAB),” stating that it not only “demonstrated the commitment of the House to upholding its constitutional role but also underscored
its dedication to serving the Filipino people with transparency and accountability.”
</item 131>

<item 132>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
Tweet of the day

Quote of the day “Our view is that in the high likelihood there is another cash rate increase on Tuesday, that is going to be the nail in the coffin for
consumer confidence,” said CreditorWatch chief economist Anneke Thompson, amid warnings from some economists that another rate rise, as some market watchers are
predicting, will dampen spending intentions just in time for Christmas. You may have missed The men who built pubs and liquor juggernaut Endeavour Group into
the world’s largest poker machine operator have triggered a public spat over the future of a business that they say has lost its way.
</item 132>

<item 133>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
No, we don’t find out who that friend is, nor do we find out if that particular investment was ever made — SBF did raise some $2 billion, including $1 billion
in 2021, from backers that included Sequoia, Temasek, Tiger Global and dozens more.

But we do find out that another investment, of sorts, was made on that day: Lewis himself was so taken with the idea of SBF and his apparent brilliance that he
came away with the decision to write about him.

“Eighteen months earlier, he had nothing. Now he had $22.5 billion. He was the richest person in the world under 30 [and] he was going to spend it to save
humanity from extinction,” he said. “My jaw was on the floor.”

The two proceeded to meet more than 100 times over the next two years. As SBF’s fame and his company’s bank account grew, 60 Minutes itself even got involved.
</item 133>

<item 134>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
It’s your call whether you want us to do this, but we are more than happy to and would consider it the very least of our duty to the country, and could open it
up immediately if you reply saying you want us to. If we don’t hear back from you, we are going to go ahead and do it tomorrow.

Bankman-Fried did indeed open withdrawals for Bahamian customers. The upshot of this testimony seemed to be that Bankman-Fried had a cozy, perhaps even
inappropriately cozy, relationship with the Bahamian government — which isn’t what he’s on trial for but probably doesn’t make him look any better to a jury.

Sassoon successfully established yesterday that Bankman-Fried has a long history of dishonesty. Today, through a set of questions about what Bankman-Fried did
and didn’t do, she established that the story he told on direct examination was absurd.
</item 134>

<item 135>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
At Expedia Group, another stronger-than-forecast report sent its stock nearly 22 per cent higher for its best week since the market was surging out of the
coronavirus crash in early 2020. But it was interest rates, yields and inflation that were at the centre of all the wild movements for financial markets around
the world.

Before last week, stocks had been struggling under the weight of rapidly rising Treasury yields. Those yields were in turn catching up to the Fed’s main
interest rate, which is above 5.25 per cent and at its highest level since 2001. Loading Higher rates and yields slow the economy, hurt prices for investments
and raise the risk of something breaking within the financial system, such as the three high-profile US bank failures that rattled financial markets during the
spring. “It was really fear that the Fed was going to go too far,” said Katie Nixon, chief investment officer for Northern Trust Wealth Management. The Fed put
such pressure on the economy intentionally, hoping to starve inflation of its fuel.
</item 135>

<item 136>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
It’s important to consider the past track record and management team before making investment decisions. Consultation with investment advisors who are
knowledgeable in this area can undoubtedly be beneficial.

The author is President & Head, Nuvama Wealth
</item 136>

<item 137>
The new American Dream is to get MrBeast to pay off your debt (TechCrunch, 2023-12-21T14:00:20+00:00)
A 25-year-old named Jimmy Donaldson, aka MrBeast, must constantly up the ante in every video to keep his massive audience entertained. Oftentimes, MrBeast is
the one putting himself in these nightmarish situations, like when he buried himself alive for seven days (and while he was 10 feet underground in a coffin, he
celebrated hitting the milestone of 200 million YouTube subscribers). But his contestants’ goals have remained the same since the beginning. Americans are so
saddled with debt — medical bills, student loans, mortgages, credit card interest — that it seems like the only way out is to sign up for a massively unpleasant
YouTube stunt.

One of the 100 contestants in a video called “Last To Leave Circle Wins $500,000” cried when she earned a consolation prize of a few thousand dollars.

“This is going to change my life,” she said tearfully. “I’m going to take a lot of this to pay my bills.”
</item 137>

<item 138>
ASX set to open higher as Wall Street rebounds; $A rises (The Age, 2023-10-04T21:01:01+00:00)
Wall Street is also absorbing the ouster of Kevin McCarthy as the speaker of the House of Representatives. The unprecedented move to remove a speaker from the
position likely doesn’t change much in the short term, with funding for the US government set until November 17.

“That said, a leadership vacuum in the House raises the odds of a government shutdown when the current funding extension expires,” according to economists at
Goldman Sachs. A shutdown would drag on the US economy, raising the risk of a recession, though financial markets have held up relatively well through past
shutdowns. On Wall Street, big tech stocks helped to support the market after leading it lower a day earlier. They tend to move more sharply with expectations
for rates because high-growth stocks are seen as some of the biggest victims of high yields. In markets abroad, stock indexes were mixed across much of Europe.
</item 138>

<item 139>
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
</item 139>

<item 140>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Furthermore, PMS is available in two options: discretionary and non-discretionary. In the former case, the portfolio managers make all decisions; in the latter
case, the investor makes all decisions.

3. Market-linked Debentures (MLD)

For HNIs looking to invest a part of their investible surplus in debt, MLDs can be a prudent option. MLDs are non-convertible debt instruments whose returns are
tied to a specific financial market benchmark, such as the Nifty 50, the BSE Sensex, or the 10-year G-Sec. The maturity periods of MLDs can vary from one year
to five years.

Though the minimum investment for MLDs is ₹1 lakh, making it easier even for small investors to invest in them, they are more popular with the HNIs owing to the
complex structure of these debentures. MLDs, unlike traditional fixed-income securities, do not provide periodic interest payments before maturity. Income
multipliers and principal protection are common features of equity-linked MLDs.
</item 140>

<item 141>
With hopes of victory fading, Ukraine's fight against Russia could get even harder in 2024 (Cnbc | World Business News Leader, 2023-12-25T23:36:00+00:00)
But it's not clear exactly what he would do to try to end the war." For his part, Trump has said that he'd be able to resolve the Ukraine war "in one day" if he
was reelected, saying he'd convince the leaders of Ukraine and Russia to make a deal.

More stalemate or negotiations?

Ukraine's Defense Ministry said last week that its main goal in 2024 is to boost its domestic defense industry in the face of uncertain future supplies from its
Western allies. It has also changed conscription laws, foreseeing the need to bolster its forces, which are dwarfed in size by Russia's but are more highly
trained and equipped. Ukrainian President Volodymyr Zelenskyy said last week that the military had asked for up to 500,000 additional conscripts but said he
needed to hear "more arguments" to support the sensitive and costly proposal.
</item 141>

<item 142>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
I’m also sure that there are various budget items that were approved that don’t support economic growth, and that don’t need to be implemented in the new
reality. Such a policy will be accepted with complete understanding by investors overseas and in Israel, and also by the credit rating agencies."

What else do you propose on the economic policy plane?

"Despite the uncertainty over how the war will develop, alongside an emergency budget, this is the time to start preparing a general economic plan with a
strategy for rehabilitating the economy after the war. It’s important to start planning professionally and in detail all aspects of rehabilitating the
settlements that have been damaged or destroyed in the south, rehabilitation of infrastructure, the health system, and the civilian systems that need
attention."

How do you propose doing this?

"One possibility is to task the Bank of Israel and the Ministry of Finance Budgets Division with coordinating the work, with help from the various research
institutes and economists, engineers, and professionals in academic institutions and in the private sector.
</item 142>

<item 143>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
There are no signs that USD funds’ dealmaking in China will bounce back to its heights in the foreseeable future. The PitchBook report predicts that VC activity
with U.S. participation in China during 2023 will hit a nine-year low, followed by a decade low in 2024. Many Chinese general partners have already been
sourcing capital from the Middle East, which might eventually limit the impact of U.S. investors’ pullback. But the question is whether Chinese tech firms, now
under a new stringent regulatory regime, can deliver the same level of strong growth and returns they experienced in the previous laissez-faire era.

If the U.S. market turns out to be too challenging to penetrate due to competitive and geopolitical factors, there are still other markets to explore. Japan,
known for its openness to new technologies, has been particularly popular among China’s SaaS startups venturing abroad.
</item 143>

<item 144>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
During the Congressional budget hearing, Finance Secretary Benjamin Diokno optimistically provided updates on the government’s fiscal and revenue collection
performances and presented sources of funding for the national budget. Tax revenue is projected to increase from P3.5 trillion in 2023 to P6.5 trillion in 2028,
while non-tax revenues are expected to decline from P191 billion in 2023 to P184 billion in 2028, Diokno told the Philippine News Agency (pna.gov.ph, Aug. 10).

Diokno said the Finance department aims to gradually reduce net financing or new debt from P1.42 trillion in 2022 to P1.22 trillion in 2024, which will help
bring the country’s debt-to-GDP ratio to almost below 60% by 2025. And yet, “We worry about our debt-to-GDP ratio in the Philippines, as it stands at about 63%
and that’s a little high for us and it is not ideal,” President Ferdinand Marcos, Jr.
</item 144>

<item 145>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
How can this larger deficit be financed?

"It’s reasonable to argue that besides the hope of financing part of the deficit through aid from the US (President Biden approved $8 billion military aid this
week, H. S.), and that will happen, it’s permissible for a country at war to raise its fiscal deficit by what is seen as the right amount. This is in order to
ensure that the economy functions properly, to carry out rehabilitation actions, and to prepare for recovery and a return to growth in the near future."

How high should the deficit go?

"I mean a deficit of 3% of GDP, or 5%, or 8% - there are no sacred numbers. As was said during the Covid pandemic, the state has to do whatever it takes to
achieve these goals. Nevertheless, it’s important to make sure that the growth in expenditure and in the deficit is temporary, until economic activity gets back
to normal.
</item 145>

<item 146>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
At the same time, domestic RMB funds play an increasing role in funding critical tech sectors. Zhipu AI, one of China’s most ambitious challengers to OpenAI,
for instance, raised financing in RMB instead of USD.

Even having the Chinese branches of famed American VCs listed on the cap table might deter U.S. investors from funding Chinese founders in their backyard. Local
investors are now shunning Chinese “links”, of which definition is ever evolving and broadening, at all costs.

The country’s USD investors continue to deploy capital in industries that aren’t in the crosshairs of U.S.-China competition, but overall, their activity has
dwindled significantly due to the changing regulatory and geopolitical currents, coupled with a slowing economy. The year 2022 saw just $14.5 billion invested
in Chinese companies by U.S.-headquartered VCs, compared to $45.4 billion the year before, according to a report from research firm PitchBook.
</item 146>

<item 147>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Wells Fargo also loosened its rules without getting rid of the fees entirely, affording customers a 24-hour grace period to pay back any overdrafted accounts.
Meanwhile, Bank of America cut its overdraft fees from $35 to $10.
</item 147>

<item 148>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
The surplus budget policy is important to encourage economic growth,” the DBM said.

The exhortations of the national budget managers must be quoted word for word to educate the non-economists and questioning common people about how a surplus
budget is necessary versus a deficit budget:

“The less the government borrow from the public, the lesser the pressure on interest and inflation rates and the more funds are made available in the financial
market. Such funds may be used by businessmen to build factories, hire workers, buy equipment and open more employment opportunities. By keeping more funds in
the hands of the private sector rather than competing for credit, the government helps make financing available for families who want to own homes, buy cars, or
support their children’s education. The government also needs to generate a budget surplus to repay the huge debt it has accumulated over the years. The
reduction of the national budget debt will correspondingly lessen government’s requirements for interest and principal payments. This becomes important
particularly during periods of rising interest rates and unstable exchange rates” (dbm.gov.ph).
</item 148>

<item 149>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
), the Oil Price Stabilization Fund, the Bangko Sentral ng Pilipinas, and the Central Bank-Board of Liquidators. It is allocated for the implementation of
various government programs and projects, the operation of government offices, payment of salaries of government employees, and payment of public debts. These
expenditures are classified by expense class, sector and implementing unit of government (dbm.gov.ph).

The sources of appropriations of the annual budget are: 1.) new general appropriations legislated by Congress for every budget year under the General
Appropriations Act (GAA); and 2.) existing appropriations previously authorized by Congress. Under the Constitution, Article VI, Section 29, no money can be
withdrawn from the Treasury except in pursuance of an appropriation made by law.

The DBM calls a budget balanced when revenues match expenditures or disbursements. When expenditures exceed revenues, the government incurs a deficit which may
result in the following situations: a.)
</item 149>

<item 150>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
Roughly 60% of Gen Zers say they are stressed about money this year more than last year, according to a Bankrate survey from July. It’s no surprise either—85%
of Gen Zers say that they couldn’t afford one month’s expenses if they lost their job today.

And since young people are typically affected by inflation the most, as they are the most likely to work part-time or low-paying jobs, this economic climate may
have left Gen Z with permanent “psychological scars,” one expert says.

“How can young people build careers or wealth if they don’t have jobs, and prices of goods and services continue to increase?” Dayo Abinusawa, founder of
London’s Awa Business School and a former lecturer at Cambridge University’s Judge Business School, previously told Fortune.

One Fidelity survey backs this argument: 45% of 18- to 35-year-olds “don’t see a point in saving until things return to normal.”
</item 150>

<item 151>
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
</item 151>

<item 152>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 152>

<item 153>
The housing winter arrives early as existing home sales crash to Great Recession levels and the long-feared ‘deep freeze’ sets in (Fortune,
2023-10-20T20:30:29+00:00)
housing market set off the dominoes that became the Great Financial Crisis that defined a whole decade economically—and in some ways, our current predicament.

In 2010, the last time existing home sales were so low, the global economy was on life support and the Fed slashed interest rates down to zero to revive the
flatlining patient—fueling an “everything bubble” that inflated all kinds of assets along the way, not the least, housing. The zero-rate regime persisted until
the highest inflation in 40 years surprised many economists and prompted the massive series of rate hikes that have brought us to the once-unthinkable 8%
mortgage.

Some onlookers saw what was coming, for instance Zillow, which warned in May that housing would enter a “deep freeze” if the debt limit standoff failed to
resolve and America defaulted, as that would send mortgage rates up to 8%. Of course, the default was averted, but here we have arrived at 8% mortgage rates
anyway.
</item 153>

<item 154>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
They haven’t provided a more recent estimate.

Space inflation wasn’t the only issue. Between 2014 and 2015, Trump increased the value of the apartment to $US327 million from $US200 million. The prosecution
argues that was to mask a drop in the value of one of his other properties. “A discrepancy of this order of magnitude, by a real estate developer sizing up his
own living space of decades, can only be considered fraud,” Judge Arthur Engoron wrote in a September ruling. ‘The company has never been stronger and never
been better.’ Eric Trump Bloomberg values the property using recent Trump Tower sales, as well as those of comparable Manhattan penthouses. While some splashy
residences in much newer buildings on so-called Billionaires Row have listed for well in excess of $US100 million, they typically boast higher ceilings, more
up-to-date finishes, contemporary layouts, outdoor space and better views.
</item 154>

<item 155>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Iron & steel have also witnessed accelerated long-term loan disbursements in the past six months. Infrastructure is witnessing an increase in credit flow with
67 per cent of the respondents indicating an increase in long-term loans as against 57 per cent in the previous round.

The survey suggests that the outlook on expectation on growth of non-food industry credit over next six months is optimistic with 42 per cent of the
participating banks expecting non-food industry credit growth to be above 12 per cent (as compared to 36 per cent in the previous round).

Rajan Jain, Head, Credit Research, SBI Caps, said in a note that whether the yield curve dynamics mean the US is moving to a structurally higher-rate economy
vs. post GFC normal remains a moot question, with important implications for investment demand and system risk.

These movements have had a cascading effect on global economies, which have seen routs in their respective bond markets, besides a fresh round of currency
depreciation.
</item 155>

<item 156>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Japanese prime minister Fumio Kishida will appear this week at a series of events aimed at attracting foreign investment © AFP via Getty Images

There are distinctive catalysts for that, he adds — noting a recent push by the Tokyo Stock Exchange for companies to improve their capital efficiency, and the
high profile decision of Warren Buffett to invest heavily in five of Japan’s largest trading houses.

Hitchens says: “Is there some healthy scepticism? Yes. However, global investment firms know that they need to invest and build their offerings in Japan to meet
the growing appetite, and that they need to pay attention to an equity market at a 33-year high.”

Topix, Japan’s main stock index, has risen more than 25 per cent this year, outperforming almost all the world’s developed market indices and, as some
conference attendees admit, creating a “fear of missing out” on a rally that may have significantly further to go.
</item 156>

<item 157>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
VCs fear that their portfolio companies might encounter a fate akin to that of Ant Group, whose colossal initial public offering was called off, and Didi, which
weathered an extensive data security probe that eventually led to its delisting from New York. With China tightening its grip on overseas IPOs, investors who
once relied on taking Chinese firms public in the U.S. are no longer assured of an exit channel.

In the meantime, Washington has stepped up restrictions on the flow of U.S. money into China amid an escalating tech war between the two superpowers. In August,
President Joe Biden signed an executive order barring U.S. investments in three strategically critical sectors in China — artificial intelligence, quantum
computing and semiconductors.

As USD funds in China await further clarity on the scope of the ban, they are practicing more discretion than ever before. They slow down capital deployment
even amidst a global AI fervor that has given rise to a parallel AI universe in China.
</item 157>

<item 158>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
We recently presented a paper at the 5th Paderanga-Varela Memorial Lecture entitled “Alternate Service Delivery Systems: Health and Education.” In that lecture,
we looked at the Department of Health (DoH) and the Department of Education (DepEd) as service delivery systems, delivering healthcare and education
respectively.

We concluded that the service delivery system of the DoH is far superior to the DepEd for two main reasons. The first is that the DoH has devolved its hospitals
to the local government units while the DepEd has not. Secondly, the DoH has spun off its health financing into the Philippine Health Insurance Corp.
(PhilHealth) while the DepEd has not. In this article we argue for the creation of the Philippine Education Development Fund (PhilEd).

When Isidro Consunji, President of DMCI Holdings, Inc. was asked by his officers what the role of his Chief Financial Officer (CFO) would be, he gave a
three-word answer, “Fund my dreams.”
</item 158>

<item 159>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Sniffing opportunity, China’s USD fund managers, still anchored in the Middle Kingdom, will likely follow them to the neighboring country or any other market
that will help hedge against uncertainties presented at home and abroad.
</item 159>

<item 160>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Consumers gearing up to buy the latest imported appliances, clothes or electronic gadgets this holiday season might want to spare a thought for the companies
that will struggle to make money for the next few years hauling products across the ocean.

That’s because the container shipping industry, cast as the Grinch that spoiled Christmas over the past two years with record-high freight rates and slow
deliveries, is returning to its pre-pandemic place in the corporate world: perennial underachiever Charlie Brown.

The biggest carriers posted net income totaling $364 billion in 2021 and 2022, according to figures compiled by industry veteran John McCown, after a decade of
scant profits. They’ll likely drift back into the red this quarter as the rates they charge fall below costs and look to stay there for the foreseeable future.
</item 160>

<item 161>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
For the energy sector in particular, amendments to the PSA are envisioned to help raise the capital needed to speed up the energy transition of the country to
renewables.

In addition, the Regional Comprehensive Economic Partnership (RCEP), a trading bloc that encompasses the ten members of the Association of Southeast Asian
Nations (ASEAN) and the ASEAN Plus One Free Trade Agreement (FTA) partners Japan, China, South Korea, Australia, and New Zealand, is already in force for the
Philippines, helping ease market access through trade and investment rules and supporting global and regional supply chains. The Philippines can potentially
position itself as a regional manufacturing hub if the right incentives and policy measures are put in place to encourage local and foreign investors to
participate. Together, trade and investment are expected to play an important role in attaining economic transformation, the second goal of the PDP.

HUMAN CAPITAL AND INFRASTRUCTURE

The ability of people to take advantage of market opportunities arising from investment rests on human capital.
</item 161>

<item 162>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
“Everybody has one eye on the Middle East conflict and one eye on what’s happening with bond yields. The decline in bond yields is the key driver today,” said
John Praveen, managing director & co-chief investment officer at Paleo Leon. Loading While the Fed’s dovish comments were helping stocks on Tuesday and
investors were being sanguine about the Middle East, Praveen said that view could change if, for example, the fighting spread to other countries in the region.
“If tensions escalate bond yields might decline further because they’re a safe haven, but equities would sell off in that instance because of increased
uncertainty and risk aversion,” he said.

The Dow Jones Industrial Average rose 0.4 per cent, to 33,739.30, the S&P 500 gained 0.5 per cent and the Nasdaq Composite added 0.6 per cent. All 11 major S&P
500 sectors were advancing with materials and consumer staples leading gains, while technology was the slowest gainer.
</item 162>

<item 163>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Thousands of pages of exhibits detailing the performance of his assets made available during the trial have provided a deeper look into his fortune. The former
president’s 2021 statement of financial condition, filed as part of the lawsuit, pegged his net worth at $US4.5 billion. Bloomberg’s calculation has
consistently been below Trump’s figures. At the same time, Bloomberg measured the value of some Trump properties higher than what New York state claims. Trump
took the stand and testified that the properties whose values he’s accused of inflating were actually undervalued, based on the premium his “brand” adds. He
also said that banks didn’t rely on his statements of financial condition when weighing loans. “They just weren’t a very important element in banks’
decision-making process,” Trump told the court. “And we’ll explain that as this trial goes along.” Here’s a look at New York state’s valuation of four
high-profile Trump properties where the prosecution alleges fraud occurred, along with Bloomberg’s own approach to assessing the assets.
</item 163>

<item 164>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
the government borrows money either from foreign sources or from the domestic capital market which increases the debt stock of the NG and its debt servicing
requirements; b.) the government borrows money from the Bangko Sentral ng Pilipinas; or, c.) the government withdraws funds from its cash balances in the
Treasury. Historically, National Government expenditures have always exceeded total revenues resulting in annual budget deficits, the DBM declared. “Thus, the
National Government had to resort to borrowing to cover said deficits which resulted in the ballooning of foreign and domestic debts,” the budget office
admitted.

“However, in 1994, the government broke the deficit trend by posting a budget surplus of P16 billion through an aggressive privatization and revenue generation
program and a prudent expenditure program. Since then, the government has been exerting efforts to maintain the surplus budget policy. The surplus budget policy
is important to encourage economic growth,” the DBM said.
</item 164>

<item 165>
ASX to open lower; Wall Street falls as the clamp tightens from rising bond yields (The Age, 2023-10-12T20:00:32+00:00)
The lowdown

Hotter-than-expected inflation data and the prospect of more rate rises in the world’s biggest economy weighed on sentiment in the Australian sharemarket as
interest-rate sensitive sectors such as IT and consumer discretionary dragged the index lower on Friday. While commodity prices boosted iron ore players,
company specific news was behind some of the biggest swings. Resmed extended its losses after brokers at RBC downgraded the stock and gold miner Newcrest
stepped up after investors approved its merger with US gold mining giant Newmont. US stocks slipped on Thursday as the clamps tighten on Wall Street from rising
yields in the bond market. The S&P 500 was 0.7 per cent lower in afternoon trading and on track to break a four-day winning streak, its longest since August.
The Dow Jones Industrial Average was down 204 points, or 0.6 per cent, as of 3pm Eastern time, and the Nasdaq composite was 0.8 per cent lower.
</item 165>

<item 166>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
"For that reason the meeting is still important, especially ahead of a politically charged 2024 that will begin with an important presidential election in
Taiwan in January and end with the U.S. presidential election." U.S.-China tensions have escalated over the last several years, beginning with tariffs under the
Trump administration and spilling over into broader tech restrictions under the Biden administration.

watch now

Controversy in early February over an alleged Chinese spy balloon flying in U.S. airspace revealed how fragile relations have become — the incident pushed the
two countries to suspend already limited high-level talks. In April, during that period of estrangement, Washington, D.C.-based think tank Center for Strategic
and International Studies published a report that described U.S.-China relations as seemingly "caught in a worsening vicious cycle."
</item 166>

<item 167>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
In this challenging environment, Indian real GDP growth, estimated to be 6.2 per cent y/y in real terms in FY24, is resilient. High frequency indicators suggest
strong construction and infrastructure activity, and soaring urban demand.

Manufacturing production has been unusually strong in Q2FY24, especially in infrastructure-oriented structures such as cement and steel. Power supply grew
vastly in Q2 after a tepid Q1, helped by a dry August 2023 and buzzing industrial activity.

Both the Union and States have front ended capex in H1FY24, and this remains the engine of expansion. Capital expenditure was up 48 per cent y/y for the Union
in the same period. Reports suggest capex of major states was also up 45 per cent y/y in 5MFY24.

Carrying forward this capex in H2FY24 would be important to sustain the multiplier. The fiscal deficit for the 5MFY24 stood at 36% of the FY24BE.
</item 167>

<item 168>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
WHAT’S HAPPENED?

MBW Explains is a series of analytical features in which we explore the context behind major music industry talking points – and suggest what might happen next.
MBW Explains is supported by JKBX , a technology platform that offers consumers access to music royalties as an asset class.

The drama at Hipgnosis Songs Fund isn’t letting up for the Holidays, it seems.

This morning (December 19), the company’s board – now led by Chairman, Rob Naylor – issued a statement announcing that HSF would no longer, as previously
expected, be issuing its latest financial results today.

Instead, the results (covering the six months to end of September 2023) are now expected to be published sometime before the close of December 31.

The reason for the delay?
</item 168>

<item 169>
Buckle up for more ‘turbulence’ in the housing market, BofA says—it’s a housing recession, 1980s style (Fortune, 2023-10-06T20:05:26+00:00)
Still, a Bank of America team led by U.S. economist Jeseo Park warned this week that there’s more “turbulence” coming for the housing market due to high
mortgage rates. They explained that they’re getting an eerie feeling of “déjà vu,” but it’s not 2008 that is coming to mind, it’s the 1980s.

“Looking back at previous housing recessions, we think the 1980s are a better analogy for today’s market than the 2008 housing crash,” they wrote in a Thursday
note.

This isn’t 2008

While the housing crash of 2008—fueled by the collapse of subprime mortgages—haunts the memories of many Americans, the real estate market of that era was very
different from what Bank of America’s experts see today.
</item 169>

<item 170>
ASX to open lower; Wall Street falls as the clamp tightens from rising bond yields (The Age, 2023-10-12T20:00:32+00:00)
The laggards Meanwhile, Harvey Norman (down 4.4 per cent) dropped as it went ex-dividend, weighing on the consumer discretionary sector (down 1 per cent).
Wesfarmers (down 0.2 per cent), Lottery Corporation (down 3.6 per cent) and IDP Education (down 1.3 per cent) also fell. Gold miners Evolution (down 3.4 per
cent) and Northern Star (down 2.6 per cent), along with NEXTDC (down 2.9 per cent) and REA Group (down 2.7 per cent) were among the biggest large-cap decliners.
Healthcare player Resmed (down 2.8 per cent) and lithium miner Liontown Resources (down 2.8 per cent) both bucked the trend among their respective sectors.
</item 170>

<item 171>
ASX set to drop as Wall Street’s September slump deepens (The Sydney Morning Herald, 2023-09-26T19:11:30+00:00)
Meanwhile, healthcare heavyweight CSL shed 1.4 per cent, weighing down the healthcare sector and insurance companies IAG (down 2.6 per cent) and Suncorp (down 2
per cent) gave back some of their gains from Tuesday. Gold miners Newcrest (down 2.1 per cent) and Evolution (down 3.5 per cent) were also among the biggest
large-cap decliners after the spot gold price dropped 0.9 per cent overnight. Information technology (down 1.1 per cent) was the weakest sector on the local
bourse with WiseTech losing 1.4 per cent. The lowdown

Novus Capital senior client adviser Gary Glover said the Australian sharemarket was surprisingly resilient following a negative lead from Wall Street and the
latest inflation data, with markets starting to wake up to the fact that interest rates could stay higher for longer. “Considering the damage overnight in the
US, Australian markets held on pretty well,” he said.
</item 171>

<item 172>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
The program shot (and it shows here) one segment with SBF talking as he shuffles cards with his leg twitching nervously behind his desk (why? we don’t find this
out, either) as Lewis, with a flourish of his pen and a look of concentration on his face, dashes off notes on his yellow legal pad.

Later in the show, you get other behind-the-scenes, unnerving glimpses of how the wizard operated behind the curtain. For instance, Lewis recounts how he was in
the room when SBF made his first television appearance.

“If you watch the clip, you’ll see his eyes going back and forth,” he said. “It’s because he’s trying to win his video game at the same time he’s on the air.”

“If you watch the clip, you’ll see his eyes going back and forth. It’s because he’s trying to win his video game at the same time he’s on the air.”
</item 172>

<item 173>
Reliance Industries: With the stock having underperformed Nifty 50 in last three years, is it time to buy? (Business Line, 2023-12-09T13:15:42+00:00)
RIL has an 83 per cent stake in it.

Reliance Jio, which is the other important segment of Reliance’s business, was valued at $63 billion back in 2020. Market assigned value is $80–90 billion range
- 10 to 11x one-year forward EBITDA, which is not expensive. RIL has 67 per cent stake in it.

Adding the value of RIL’s stake in the above businesses and around $75 billion (conservative and assumes no change in value in last 5 years) for its O2C
business, the enterprise value for Reliance works out to around $214 billion. This excludes value of its E&P business and its media businesses and some value in
its monetisable real estate. This also assigns zero value for its green energy business. RIL has net debt of around $15 billion. Adjusted for debt, its
valuation is around $200 billion, which matches its current market cap.
</item 173>

<item 174>
The $777 million surprise: Donald Trump is getting richer (The Age, 2023-11-07T22:22:05+00:00)
Still, it’s unclear if Palm Beach would allow that without a change to its zoning status. Historically, Mar-a-Lago never made much money for the Trump
Organisation, but that seems to be changing. It took in about $US41 million in revenue last year, according to Trump’s most recent ethics disclosure, compared
with $US21 million in 2019. Bloomberg values Mar-a-Lago at $US240 million, based on a combination of comparable residential property sales in the area as well
as its value as a business, reflecting some uncertainty around its future status. That uncertainty isn’t shared by everyone. If the city and county allowed it,
“there is no reason why it wouldn’t be able to converted to a full-time private residence,” said Eli Beracha, director of the Hollo School of Real Estate at
Florida International University.
</item 174>

<item 175>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
Why then, do we have a deficit budget for 2024?

The national budget for 2024 is at P5.768 trillion, 9.5% higher than the current (2023) budget of P5.268 trillion. Observers note that this first budget fully
prepared by the current administration accounts for 21.7% of gross domestic product (GDP). The 2024 expenditure program is higher by P499.6 billion or a
year-on-year growth rate of 9.5% as compared to the 2023 level of P5.268 trillion. The P5.768-trillion budget, to be supported mainly by P3.5-trillion tax
revenues (based on 2023 tax revenue projections), would mean a budget deficit of some P2.268 trillion, to be funded by additional borrowings. This could
increase government debt from the current P14.24 trillion (as of July) to P16+ trillion by the end of 2024.
</item 175>

<item 176>
U.S.-China relations are now more about crisis prevention (Cnbc | World Business News Leader, 2023-11-13T23:46:00+00:00)
He added that "the two leaders may pledge to cooperate and coordinate on providing humanitarian aid to Gaza, ensure smooth passage of grain through the Black
Sea, and support postwar reconstruction in Gaza and Ukraine." The U.S. remains China's largest trading partner on a single-country basis. However, Shen pointed
out that trust between the U.S. and China is still quite low. "No one believes what [the other] says now," she said.

watch now

Paving the way

Goodwill efforts have increased in the weeks leading up to the planned summit on Wednesday local time between Biden and Xi in San Francisco, alongside the
Asia-Pacific Economic Cooperation meeting. For example, more direct flights between the U.S. and China are resuming from a low base. Chinese commodity importers
in October signed the first agreements since 2017 to buy U.S. agricultural products in bulk, according to a release from the U.S. embassy in Beijing.
</item 176>

<item 177>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
The second-generation scion Rodolphe Saade, who leads the company started by his father, has used the pandemic windfall to invest in an airline, ports and
logistics operations and even the media.

The Saade family is worth about $19 billion, according to the Bloomberg Billionaires Index. That compares with $33 billion in April.
</item 177>

<item 178>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
workforce, but they’re already radically redefining the meaning of work.

Gen Zers want a sense of purpose, so they prioritize environmental, social, and governance (ESG) in the workplace, which encompasses their companies taking
accountability for their sustainability and environmental impacts, providing education and awareness for social issues, and ensuring diverse and inclusive
boards and teams.

And it tracks: Roughly two-thirds of Gen Zers say they frequently speak about important societal issues while at work, according to the Edelman report. They’re
also influencing their older coworkers when it comes to areas like work-life balance, fair pay, and employers’ involvement on social issues.

Gen Z’s financial stress

But don’t forget, Gen Zers have also lived through a global pandemic that shuttered the world for nearly two years, two recessions, and a mounting student debt
crisis, leaving them with little savings but an abundance of financial despair.
</item 178>

<item 179>
NTPC: Why investors can accumulate this stock (Business Line, 2023-11-11T16:26:58+00:00)
For FY25 and FY26 it will be on similar lines while capex will shoot up on account on growth in renewable-related capex post then as per the management.

During our previous call, we highlighted that NTPC was attempting to monetise its stake in its renewable energy arm NTPC Green Energy Ltd (NGEL) by way of
selling stake to a strategic partner. However, during Q1FY24 earnings call, management highlighted that the company is now looking to unlock value by way of IPO
rather than onboarding strategic investor. However, the timeline is not yet certain as it will depend on market-based factors and within how much time
substantial RE capacity is there on the ground.

The company has a D/E of around 1.24 times as on H1FY24 and can, on account of its stable business model, access debt at a cheaper rate as compared to private
power generation companies. The reasonable D/E gives NTPC scope for further debt financing to fund its capex requirements.
</item 179>

<item 180>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
It comes as Chinese President Xi Jinping stepped up support for the world’s second-biggest economy and major commodity trading partner for Australia, issuing
additional sovereign debt, raising the budget deficit ratio and even making an unprecedented visit to the central bank. Loading Elsewhere, on Wall Street, the
benchmark S&P 500 index closed 0.7 per cent higher ahead of tech giants Microsoft and Google’s parent company Alphabet reporting their results after the close.
The Dow Jones Industrial Average added 0.6 per cent and the tech-heavy Nasdaq 100 gained 0.9 per cent. Shares in Microsoft climbed 5 per cent in after-hours
trading after the tech company said its sales jumped 13 per cent to $US56.5 billion ($88.9 billion) and profits climbed 27 per cent to $US22.3 billion in the
three months through September.

Meanwhile, shares in Alphabet fell 6 per cent after hours, after the Google parent delivered a mixed result.
</item 180>

<item 181>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
What Bloomberg Economics Says… “A long period of galloping price gains, and fears that the last yards back to target could be most painful for workers, have
reignited the debate about whether central banks should aim for a higher rate of inflation. That’s a conversation worth having. But for monetary policymakers,
the imperative of retaining credibility means the right time for it is after inflation is back at target, not before.” — Tom Orlik, chief economist

Rethinking Targets

So long as people believe prices will get back toward 2%, central bankers have some leeway in deciding how aggressive they need to be in pursuing that goal.

Economists covering 16 of the world’s most important central banks say policymakers will allow more time to bring inflation back to target if it means less
damage to their economies. The Bloomberg special survey also shows that a sizable minority sees them going even further, accepting price pressures that are
either slightly too strong or too weak — as long as expectations remain anchored.
</item 181>

<item 182>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Shares of the now-Virginia-based industrial and defense giant have dropped over 7% over the past 6 months, attracting a cautious view of Hold from Seeking
Alpha's Quant Rating system, pointing to valuation concerns. Meanwhile, Wall Street analysts rate the stock a Buy.

During the third quarter, Boeing and its supplier Spirit AeroSystems (SPR) determined that the aft pressure bulkhead on many Boeing 737 MAX airplanes had
erroneously drilled fastening holes. At the 2023 Industrial Conference, CFO Brian West claimed that the current issue will affect 75% of the 220 planes in
inventory, or 165 planes. Despite persistent 737 manufacturing problems, the firm reiterated its ambitions to boost 787 production from three to four per month
by the end of 2023.

The company delivered 27 commercial jets to customers in the month of September, raising its yearly total to 371 planes.
</item 182>

<item 183>
ASX to open lower; Wall Street falls as the clamp tightens from rising bond yields (The Age, 2023-10-12T20:00:32+00:00)
They also continued to decelerate from earlier months. A second economic report from the morning likewise offered both encouragement and caution for financial
markets. It said slightly fewer US workers than expected applied for unemployment benefits last week. On one hand, it indicates a job market with few lay-offs,
which means strength for the overall economy. But it could also be adding fuel to keep upward pressure on inflation.

After the reports, the 10-year Treasury yield rose to 4.7 per cent from 4.56 per cent late Wednesday. The two-year Treasury yield, which more closely tracks
expectations for the Fed, climbed to 5.06 per cent from 4.99 per cent. Yields are still down slightly for the week so far. After jumping last week to their
highest levels in more than a decade, yields regressed following speeches that investors saw as hints that the Fed may not raise its main overnight interest
rate further.
</item 183>

<item 184>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Just like PDIC which is funded from the premiums paid by the banks, PhilEd will fund this program from the premiums by the educational plan companies. PhilEd
will be ideally suited to do this as it could swap the failed educational plans with school vouchers from its repository of school vouchers.

The third dream is based on the realization of Filipino school graduates that their learning must continue even as they leave their alma maters. For in this
modern age, the fount of personal knowledge must continuously be replenished. In healthcare, we have the Health Maintenance Organizations (HMOs) which
continuously monitor and minister to our health. We need Lifelong Learning Organizations (LLOs) to continuously monitor and minister to our learning. HMOs exist
in the Philippines. LLOs do not. In partnership with the international development agencies and the private sector, PhilEd will create this industry. The
international development agencies will provide the technical assistance grants that will create the developmental and regulatory framework for the industry
while the private sector will organize the LLOs.
</item 184>

<item 185>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
The government calls for embedding resilience, sustainability, and nature-based solutions in infrastructure planning and investment to enhance climate
resilience. Likewise, investments in renewable energy are expected not only to enhance energy security but also reduce greenhouse gas (GHG) emissions.

From an economic vantage point, GHG emissions are economic “bads” and are a cause of inefficiency as they get over-produced. Their effects, however, go beyond
national borders, and while the Philippines contributes minimally to global GHG emissions, the World Risk Index 2022 report identifies the Philippines as the
most disaster-prone country in the world.

The government envisions that by 2028: (1) Climate and disaster risk resilience of communities and institutions will increase (2) Ecosystem resilience will be
enhanced, and (3) A low-carbon economy transition is enabled.

To ensure that these are realized, the government is set to safeguard cross-sectoral convergence and implement a comprehensive risk management approach to
address the adverse consequences posed by climate change.
</item 185>

<item 186>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
QE effectively swaps long-term borrowing costs for short-term ones. What’s been a lucrative deal for taxpayers when official interest rates were low has now
turned into a disastrous trade.

The clearest depiction of the problem is in the UK, where the BOE secured taxpayer indemnity for any losses on QE. Over the next decade, it estimates, its
purchases will cost the government over £200 billion ($243 billion).

And policymakers have little experience in unwinding their balance sheets, where small mistakes can trigger big market turbulence.

The Fed experienced some of that when it tried to shrink bond holdings between 2017 and 2019. More recent efforts to reduce portfolios have progressed rather
smoothly, partially because central banks have amassed so much debt over the years that they’re far away from any thresholds that would trigger a squeeze.

But the fact that they’re treating quantitative tightening as a technical adjustment rather than a part of their efforts to conquer inflation raises questions
about the future use of a tool that’s only trusted to work one way.
</item 186>

<item 187>
Economists, central bankers are rethinking the quantitative easing strategy that saved the world but created bubbles and distortions (Fortune,
2023-10-22T15:26:11+00:00)
Olivier Blanchard, a former IMF chief economist, has long argued in favor of raising the inflation target, and former European Central Bank Vice President Vitor
Constancio has also embraced the idea. But it’s a controversial view and only possible from a position of credibility, which means central banks would likely
have to get inflation back to 2% first.

“It would be a mistake of the first order to think you can change a goal you have set if you can’t achieve it,” according to Bundesbank President Joachim Nagel.

Global trends suggest inflation will be stronger than in the past, with former Bank of England Governor Mark Carney among those saying rates won’t return to
pre-pandemic lows.

One lesson Gita Gopinath, the IMF’s No. 2 official, draws from the latest inflation episode is that policymakers mustn’t assume that looking through supply
shocks — as text books suggest — is the optimal response.
</item 187>

<item 188>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
told members of the US-ASEAN Business Council who visited Malacañang (ABS-CBN, Aug. 9, 2023).

Whom are we to believe, but inflation — which independently says it as it is.

“While inflation in the Philippines has been on a downward trend since January, the country needs to achieve a 3.7% average inflation rate for the next five
months for the country to hit the BSP’s forecast of 5.5% inflation for 2023, Assistant National Statistician Rachel Lacsa said (Ibid.). Some economists say that
deficit budgets and the remedies — monetary (borrowings increasing money supply) and fiscal (like raising taxes) increase inflation, and stubborn inflation
further entrenches structural deficits in the system. It is a vicious cycle.”

National budgets might not be innocent of political agendas (call them plans and programs) that can divert money from the proper socio-economic goals of
equilibrium as a balanced budget might work towards.
</item 188>

<item 189>
The new American Dream is to get MrBeast to pay off your debt (TechCrunch, 2023-12-21T14:00:20+00:00)
And, to be extremely on the nose, MrBeast created his very own Squid Game challenge, where 456 people competed for $456,000. Then, Netflix also created a
reality competition show based on the dystopian thriller.

Of course, the contestants on Netflix or in MrBeast videos are participating voluntarily and are not in mortal danger. Still, we’re living in a country where
the total amount of student debt has almost tripled in the last 15 years to over $1.77 trillion dollars. And according to a study from Kaiser Health News and
NPR, 41% of American adults have some form of medical debt.

If getting sick can render you bankrupt, why not live inside a grocery store for 45 days if it could eliminate your financial burdens? The American Dream is no
longer the promise that anyone can get rich if they just work hard enough.
</item 189>

<item 190>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
We have a great deal of information about loss of growth and product in various episodes in the past, such as the Yom Kippur War, the Lebanon War, two
intifadas, various military operations, and the Covid pandemic.

"We see this is a completely different episode, however. This is a new situation that has no precedent as far as the damage to the economy is concerned. There’s
a whole spectrum of possible scenarios, from a short war on the southern front only, to the nightmare scenario of a prolonged war with additional sectors
involved. We are only in the fifth day of the war, and it’s to be hoped that the picture will start to become clearer."

Which industries will be hit by the war?

"A substantial decline can be expected in private consumption, particularly of services. This is not just because of the damage to output and income, but also
for psychological reasons. Distress, uncertainty, the possibility of prolonged reserve duty by some of the public - all these things will affect consumer
sentiment.
</item 190>

<item 191>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
The PE (price to earnings ratio) of a stock is 18. Is that cheap or expensive? Well, it depends. On what? Many things! Welcome to the world of relative
valuation.

The findings from research done a decade earlier by Aswath Damodaran indicated that around 85 per cent of valuation done by equity research analysts and 50 per
cent of corporate M&A transactions were based on relative valuation. So, what exactly is this relative valuation?

It is the art of attempting to determine the fair value of a stock based on how it is valued relative to many factors. So, whether the PE of a stock is 15 or 18
or 30, the only way you can make an assessment of whether it is cheap or expensive is by analysing this one number — against its growth prospects, peer company
multiples, industry trading range, historical average PE, the prevailing interest rates, etc.
</item 191>

<item 192>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
You can tell he had no experience in management or handling such big undertakings. I think he was in way over his head,” Ayelet Noff, the CEO and founder of
public relations firm Sliced Brand, which represents a number of cryptocurrency businesses, told TechCrunch. “I think he does a disservice to the whole
community. He pushed back crypto adoption by at least a year or two. Each time one of these things happens it brings back the whole market. It’s two steps
forward and one step back.”

The Michael Lewis interview is infuriating. SBF was a scumbag, and now we need to hear about his “tragic fall” in the MSM because Sam told them he was an
“effective altruist” and people like Michael Lewis were so far up his ass they couldn’t tell truth from fiction.
</item 192>

<item 193>
ASX set to rise ahead of inflation report after big tech lifts Wall Street (The Sydney Morning Herald, 2023-10-24T20:05:06+00:00)
Concerns about the conflict spreading more broadly have eased amid growing calls within Israel to rethink a ground invasion of Gaza because of fears about the
fate of some 200 hostages held there, the danger of retaliation by Hezbollah and the risk of Israeli military casualties. Tweet of the day Quote of the day “I
think when you get to those decisions, you can then sit on them for a while… or you can say let’s just deal with it [and] that’s what we have done today,” said
Magellan chairman Andrew Formica as the group’s chief executive stepped down abruptly amid the company’s efforts to turn around its performance.
</item 193>

<item 194>
The US Senate and Silicon Valley reconvene for a second AI Insight Forum (Engadget, 2023-10-25T14:31:28+00:00)
Per National Security AI Commission estimates, paying for that could cost around $32 billion a year. However, Schumer believes that those funding challenges can
be addressed by "leveraging the private sector by employing new and innovative funding mechanisms – like the Grand Challenges prize idea."

"We must prioritize transformational innovation, to help create new vistas, unlock new cures, improve education, reinforce national security, protect the global
food supply, and more," Schumer remarked. But in doing so, we must act sustainably in order to minimize harms to workers, civil society and the environment. "We
need to strike a balance between transformational and sustainable innovation," Schumer said. "Finding this balance will be key to our success."

Senators Brian Schatz (D-HI) and John Kennedy (R-LA) also got in on the proposed regulatory action Tuesday, introducing legislation that would provide more
transparency on AI-generated content by requiring clear labeling and disclosures. Such technology could resemble the Content Credentials tag that the C2PA and
CAI industry advocacy groups are developing.
</item 194>

<item 195>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
But traditional politicians (called “trapo” in the Philippines) might have it in their hearts to think about the country and the welfare of future generations.

How many generations will pay for the monstrous debt incurred for the dubious objectives and vanities of some today?

Amelia H. C. Ylagan is a doctor of Business Administration from the University of the Philippines.

ahcylagan@yahoo.com
</item 195>

<item 196>
The shipping industry’s boom-and-bust cycle is so severe carriers face going from bumper profits to losing money in the space of a few years: 'I'm certainly
concerned' (Fortune, 2023-11-12T17:51:37+00:00)
Companies including clothing brand Under Armour Inc. and furniture maker Lovesac Co. cited relief from lower ocean shipping expenses over the past quarter.

With inflation eating away at their paychecks, consumers are being cautious about spending and seeking cheaper ways to have parcels delivered.

“Our own data tells us that the wider economic picture may be having an influence on the services our customers opt for, with many looking for more
cost-effective shipping options,” said Karen Reddington, president of FedEx Express Europe. “We expect external business conditions to be challenging in the
near term, and there remains uncertainty with respect to the timing of demand recovery.”

Read More: Powell Says Fed to Be Careful, Won’t Hesitate to Hike If Needed

For the container carriers, the cost of moving merchandise can’t stay this low indefinitely, because their expenses are heading in the opposite direction.
</item 196>

<item 197>
The US Senate and Silicon Valley reconvene for a second AI Insight Forum (Engadget, 2023-10-25T14:31:28+00:00)
Senator Charles Schumer (D-NY) once again played host to Silicon Valley’s AI leaders on Tuesday as the US Senate reconvened its AI Insights Forum for a second
time. On the guest list this go around: manifesto enthusiast Marc Andreessen and venture capitalist John Doerr, as well as Max Tegmark of the Future of Life
Institute and NAACP CEO Derrick Johnson. On the agenda: “the transformational innovation that pushes the boundaries of medicine, energy, and science, and the
sustainable innovation necessary to drive advancements in security, accountability, and transparency in AI,” according to a release from Sen. Schumer’s office.

Upon exiting the meeting Tuesday, Schumer told the assembled press, "it is clear that American leadership on AI can’t be done on the cheap. Almost all of the
experts in today’s Forum called for robust, sustained federal investment in private and public sectors to achieve our goals of American-led transformative and
sustainable innovation in AI.

Per National Security AI Commission estimates, paying for that could cost around $32 billion a year.
</item 197>

<item 198>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
It will also promote a green and blue economy coupled with improved governance to guarantee long-term climate and disaster resilience.

BUILDING RESILIENCE THROUGH SUSTAINABLE DEVELOPMENT

Coming off from the pandemic and with the current global economic climate, it is opportune for the government to proactively drive for actionable policies and
programs that focus on building the resiliency of the economy through sustainable development with greater emphasis given to addressing climate change.

Navigating external and domestic economic headwinds will not be an easy feat for the administration, but the private sector will be an important catalyst for
sustainable development. With the private sector sharing industry knowledge, resources and potentially even leading certain socio-economic programs and projects
of the National Government, it is to be hoped that AmBisyon Natin 2040 of long and healthy lives for Filipinos that are strongly rooted, comfortable, and secure
will be achieved.

This article is for general information only and is not a substitute for professional advice where the facts and circumstances warrant. The views and opinions
expressed above are those of the author and do not necessarily represent the views of SGV & Co.
</item 198>

<item 199>
"There are no sacred numbers" (Globes English | Israel Business Arena, 2023-10-12T18:50:29+00:00)
I find it hard to understand how a war like this landed on us in a country as powerful as Israel. But we have no choice but to win."

As for the effect of the war on economic activity, Leiderman says: "First of all, the duration and character of the war will have a decisive impact on the depth
of damage to the economy. Many studies, as well as past experience, indicate that the longer the war lasts, the broader will be the impact on the economy. It is
also known that this connection between the length of the fighting and the economic damage might not be linear. And of course, the more the war widens to more
fronts, the greater will be the economic damage."

Do you have a forecast for the consequences of the war for economic growth?

"It’s too early to make a quantitative estimate of the effects on the growth of the economy in 2024 and 2025.
</item 199>

<item 200>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
The Fed put such pressure on the economy intentionally, hoping to starve inflation of its fuel. It wants the job market to cool, particularly pay raises going
to workers. The Fed fears too-strong pay gains could create a vicious cycle that keeps inflation high.

Analysts said Friday’s jobs report offered encouraging signals for the Fed, with average hourly earnings rising less in October from September than expected,
though it doesn’t mean the job is done. Treasury yields in the bond market tumbled immediately after the jobs report, releasing more of the pressure that had
built up on Wall Street. The yield on the 10-year Treasury eased to 4.52 per cent from 4.67 per cent late Thursday and from more than five per cent last week,
when it hit its highest level since 2007. In the US, traders are moving up expectations for when the first cut to interest rates by the Fed could happen,
potentially by the summer, according to data from CME Group. Such cuts can act like steroids for financial markets.
</item 200>
=== END ITEM id=53c931e83d25675e ===
