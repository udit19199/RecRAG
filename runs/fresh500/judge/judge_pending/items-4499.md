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

This file has 3 items.

=== ITEM id=97bdd01b223e78cb ===
Gold sentences and facts:
Sentence 0: Wang testified that he heard Bankman-Fried tell another trader that it was okay to continue withdrawing money from the account as long as the amount was less than FTX’s total trading revenue.
  Fact 0.0: Wang testified that he heard Bankman-Fried tell another trader that it was okay to continue withdrawing money from the account.
  Fact 0.1: Bankman-Fried said withdrawals were okay as long as the amount was less than FTX's total trading revenue.
Sentence 1: And after Bankman-Fried left Jane Street, the high-frequency trading firm where the former billionaire got his start in finance after MIT, he persuaded Yedidia to join him as a trader at Alameda and then as a developer at FTX.
  Fact 1.0: Bankman-Fried left Jane Street.
  Fact 1.1: Jane Street is the high-frequency trading firm where the former billionaire got his start in finance after MIT.
  Fact 1.2: After leaving Jane Street, Bankman-Fried persuaded Yedidia to join him as a trader at Alameda.
  Fact 1.3: Bankman-Fried later persuaded Yedidia to join him as a developer at FTX.
Sentence 2: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 2.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence.
  Fact 2.1: The defense countered that the FTX founder acted in good faith.
  Fact 2.2: The defense countered that the FTX founder never meant to commit fraud or steal.
  Fact 2.3: The defense countered that the FTX founder basically got in over his head.

Retrieved items:
<item 1>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
“We had him going out directly to the internet,” LaVigne says. If he wrote things on Twitter or said things in interviews that weren’t true, that’s more fodder
for the government’s case. “They can point to that and say, ‘This is what he said, this is what actually happened.’”

Other evidence may include Signal messages and testimony from co-conspirators who plead guilty to their own charges. Alameda Research CEO Caroline Ellison, who
was also sometimes Bankman-Fried’s girlfriend, may play an important role — Bankman-Fried leaked her diaries to The New York Times and was consequently jailed
for witness tampering. The government has indicated FTX co-founder Gary Wang and engineering head Nishad Singh will also be among the witnesses called to give
testimony about Bankman-Fried.

Bankman-Fried’s defense can also introduce risks for people who dealt with him

There may be testimony from lenders, venture capitalists, and customers in order to establish the basis for some charges.
</item 1>

<item 2>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
If it seems like his peer group supported him, or worse, fawned over him, that’s a real problem for the industry’s reputation.”

After FTX declared bankruptcy, Bankman-Fried went on an extensive media tour, doing interviews with The New York Times’ Andrew Ross Sorkin and Good Morning
America. Even under house arrest, he did interviews, including with The New Yorker. Bankman-Fried seemed to think that if he just explained things, everyone
would understand that what he did was a mistake, not a crime.
</item 2>

<item 3>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Here are the hits:

Bankman-Fried gave interviews freely — and quickly rose to public prominence in the industry. Though FTX hadn’t been in the business as long as competing
exchanges such as Coinbase, Kraken, or Gemini, Bankman-Fried positioned himself as an important, boyish face for crypto. (At one point, Bankman-Fried told a
colleague at FTX that “I honestly think it’s negative EV [this may mean “expected value,” as in poker] for me to cut my hair. I think it’s important for people
to think I look crazy.”)

Because he was so successful at this kind of public relations, his fall from grace was another mark against an industry that was already roiled by bankruptcies
and scandals. Some additional trouble for the crypto industry is likely to come from one crucial element of the fraud trial — the part where the government must
prove intent.

The first part of proving the government’s case is pretty simple and a little boring: prosecutors must show that certain transactions took place.
</item 3>

<item 4>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Using the effectively unlimited funds “allowed us to make profitable trades we couldn’t have made otherwise”

Bankman-Fried didn’t grant Ellison equity, even though she asked; he told her it would be too complicated. Instead, she got a $200,000 salary, even as CEO, and
bonuses twice a year, which ranged from $100,000 to $20 million.

Initially, Alameda and FTX were “very integrated,” Ellison said. They were run by the same team, from the same office. And when Alameda was scrounging for
funds, Bankman-Fried told Ellison that FTX would be a good source of capital. The $65 billion line of credit Alameda Research had meant that it did not have to
post collateral. There was no contract and no written terms, she testified. It also wasn’t visible to FTX’s auditors — she’d raised the question with
Bankman-Fried, and he told her not to worry about it.
</item 4>

<item 5>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
We have some inkling of what the government will be arguing thanks to the filings prosecutors are making in this case. They argue that Bankman-Fried lied about
consumer protection and that Bankman-Fried’s statements that FTX was “avoiding or managing conflicts of interest” and that “as a general principle FTX
segregates customer assets from its own assets across our platforms” were lies, in a superseding indictment filed August 14th.

The indictment also says that there were special features in FTX’s code that “permitted Alameda to spend and withdraw unlimited amounts of money from FTX,”
which were created at Bankman-Fried’s direction. That effectively exempted Alameda from the kinds of risk management other customers faced. At the same time,
the government alleges, “Bankman-Fried publicly and repeatedly asserted that Alameda did not have privileged access to FTX.”
</item 5>

<item 6>
Ahead of Sam Bankman-Fried’s fraud trial, Michael Lewis’s book *Going Infinite* and a 60 Minutes interview renewed debate over whether coverage portrays the FTX
founder too sympathetically. Lewis described SBF’s rapid rise, celebrity endorsements, political fundraising, and an alleged $5 billion figure for persuading
Trump not to run again; its source and whether any payment occurred are unclear. FTX and sister firm Alameda collapsed amid financial discrepancies, devastating
customers and damaging crypto’s reputation. S
</item 6>

<item 7>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
FTX was a fraud “from the start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of
customer funds.” Follow along for all the latest news and regular updates from the trial.

The day started off promisingly for the defense as it cross-examined Gary Wang, the chief technology officer of FTX and co-owner of both FTX and Alameda.
Christian Everdell, one of Bankman-Fried’s defense attorneys, couldn’t undo the damage of last week’s code review. But he managed to shake the rust off long
enough to make Wang sound less reliable, drowning the jury in confusing technicalities.

Last week, Wang testified that Alameda got access to a special credit line and an option to take its balance into the negative without triggering liquidation —
something he alleged other accounts at FTX didn’t get. Everdell tried to undermine this claim by talking about the spot margin program, which let users lend
each other assets for margin trading.
</item 7>

<item 8>
The Verge’s trial coverage portrays FTX as an alleged fraud from its founding: prosecutors said Bankman-Fried secretly gave Alameda unlimited access to customer
funds while publicly denying preferential treatment. Cooperating insiders Wang, Singh, Ellison, and Yedidia described code privileges, doctored accounts, and
misuse of deposits; expert testimony traced billions to loans, investments, real estate, insiders, and political causes. The collapse devastated customers and
Bankman-Fried’s friends and family, many now
</item 8>

<item 9>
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
</item 9>

<item 10>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
When he was evaluating the exchange, he thought the sheer volume of users was important, too — at the time, FTX was among the top three biggest exchanges. Plus,
major VC firms had invested, and “they don’t commit hundreds of millions without doing due diligence, checking the books, the accountancy of the firm, going
through several compliance process[es], so that was a vote of confidence for me,” Juilliard said. (Evidently he had not paid attention to the Elizabeth Holmes
trial.)

He also noted FTX’s glossy ads — featuring Gisele Bündchen, for instance — suggested a very high budget. It wouldn’t make sense to spend that much money unless
FTX had very strong financials, Juilliard figured. He opened an account, transferred in both regular money and cryptocurrency, and used the exchange to execute
his plan: buying Bitcoin to sell back in five to ten years at higher prices.
</item 10>

<item 11>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
Except, uh, he also said this: FTX “didn’t have a chief risk officer, which became an issue when the storm hit.”

I couldn’t stop thinking about the missing risk officer

The problem with this metaphor is that if FTX was a plane, it was a plane flying with a key component missing — namely, the risk officer, an executive whose job
it is to, well, manage risk. This is sort of an important thing, as risks can be anything from reputational to regulatory to financial.

FTX was named such as it was because it was a futures exchange, which, to borrow a phrase from Bloomberg’s Matt Levine, “sits between the winners and losers of
bets.” That means FTX can’t pay out what it owes the winners unless the losers pay up. Risk management is a crucial part of the business; risk officers exist to
identify business’ potential risks, monitor, and mitigate them. This is to say nothing of the regulatory risks around crypto.
</item 11>

<item 12>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Then, Nishad Singh, about a month after founding Alameda Research. Finally, Caroline Ellison.

Not having a risk team, when you are any kind of financial anything, is certainly a choice

Though Bankman-Fried was the CEO, and also the majority owner, he wanted to be clear: he did not supervise Wang’s direct work. Anyway, after a bunch of wildly
successful arbitrage — 50 percent to 100 percent annualized returns, per his testimony — he decided to found a cryptocurrency exchange, FTX. He figured he’d
fail; that there was only a 20 percent chance of success. Bankman-Fried did not define what he expected the time period to be on this estimate, but arguably 20
percent was a much higher chance of success than FTX would enjoy once Alameda dipped into the customer deposits.

By the way, because he was such a good guy, Bankman-Fried made a point of “periodically” handling support tickets himself.
</item 12>

<item 13>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
Oh, but he was testifying to Congress about keeping customer funds safe.

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.

Who was making decisions to spend $8 billion of customer funds? Bankman-Fried couldn’t recall knowing anything about it. Were there rules or requirements for
how money borrowed from FTX would be returned? Were there rules for risk management? “I was concerned with overall risk management,” Bankman-Fried said.

But it was the testimony about June 2022 that resonated the most to me. Didn’t Bankman-Fried ask what “fiat@ftx” was? He did.
</item 13>

<item 14>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 14>

<item 15>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
A substantial chunk had been spent on various investments, including in the celebrity-connected venture firm K5, trading firm Modulo (co-founded by one of
Bankman-Fried’s ex-girlfriends), and AI company Anthropic.

Another $413 million had gone directly to Bankman-Fried himself, through his wholly-owned company Paper Bird. “Outflows to insiders,” which suggested Singh’s
not-quite-loans were included, was $192 million; real estate was another $228 million; and the donations to Gabe Bankman-Fried’s Guarding Against Pandemics,
combined with the philanthropy from the FTX Foundation, totaled less than $40 million.

It is easy to lie with words and harder to lie with money.
</item 15>

<item 16>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Bankman-Fried is accused of using “billions of dollars in misappropriated FTX customer deposits” to help buy more than $200 million of real estate for himself,
make billions of dollars of investments for his own interest, and repay Alameda’s lenders, according to the indictment, Additionally, Bankman-Fried allegedly
used more than $100 million of customer funds to make political contributions; prosecutors can show evidence of those contributions in this trial, even though
they aren’t part of the charges brought. A second trial is scheduled for March 2024, with additional charges.

Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry. He was also very interested
in publicity, sitting for many interviews both before and after the fall of FTX. The quick rise of FTX as an industry force was at least in part due to
Bankman-Fried’s appetite for attention.
</item 16>

<item 17>
At his FTX fraud trial, Sam Bankman-Fried portrayed himself as overworked and largely unaware of Alameda’s finances, customer-fund borrowing, and an $8 billion
liability. The Verge contrasted these claims with testimony and evidence: Alameda alone had a code-enabled negative balance, avoided liquidation, and received a
credit line that grew to $65 billion. Former executives described customer money being used, losses concealed, and FTX’s insurance fund misrepresented.
Bankman-Fried’s
</item 17>

<item 18>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Alameda’s credit line — which was taken in increments of $100,000 to $10 million at a time — was used for trading. Using the effectively unlimited funds
“allowed us to make profitable trades we couldn’t have made otherwise,” Ellison testified.

Customer funds were also used when Bankman-Fried bought back FTX shares from Binance, an early investor, in the summer of 2021. Bankman-Fried told Ellison it
was “really important,” otherwise “Binance would do things to mess with FTX.” Ellison says she told him Alameda didn’t have the money. So Bankman-Fried took $1
billion of FTX customer funds to buy out Binance, the first time Ellison recalled an amount that large. It was Bankman-Fried’s decision, she said, as he was the
CEO of FTX.

FTT was one of several “Sam coins”

There was also the FTT token, which was created by Bankman-Fried and Wang.
</item 18>

<item 19>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
In the indictment, the prosecutors allege that Bankman-Fried lied to FTX investors. Some of those investors may be called on to testify, which is not the kind
of thing VC big shots generally enjoy — and which might create collateral damage for the industry.

If, for instance, Sequoia Capital did due diligence around its investment in FTX, whatever Bankman-Fried told its partners could be important. Was FTX already
sending Alameda customer funds at that point? Did Bankman-Fried know about it? And did he tell VCs at the time? (If he told them it wasn’t happening, that would
establish intent.) Binance was also an early investor in FTX, and former executives may be called on to testify as well, says Hermine Wong, the former head of
policy at Coinbase and a former SEC regulator.

Bankman-Fried’s defense can also introduce risks for people who dealt with him. Defense lawyers have several simultaneous objectives. First and foremost,
they’re trying to prove their client is not guilty.
</item 19>

<item 20>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Bankman-Fried said he worked 12 to 22 hours a day, and took one day off every couple of months. Because FTX had grown so much, he could no longer run both
companies, he said. Bankman-Fried handed the company off to Caroline Ellison and Sam Trabucco, who immediately after being named co-CEO promptly drifted away to
early retirement. (Quiet quitting king!) Bankman-Fried did remain involved in hedging and risk at Alameda, though.

About that $1 billion of revenue in 2021: Bankman-Fried definitely did not know that Singh, his employee, had backdated interest payments to get FTX “over the
line” to $1 billion. See, he’d just asked his employees to check and see if there was any source of funds that was missing to get to $1 billion. This testimony
was especially rambling.

Oh, also that MobileCoin loss? The one Wang said Alameda took to keep off FTX’s balance sheet?
</item 20>
=== END ITEM id=97bdd01b223e78cb ===

=== ITEM id=968efe42692c5abd ===
Gold sentences and facts:
Sentence 0: The company's reported net income for the three-month period that ended August 31 was $1.45 billion, or 94 cents per share, compared with $1.47 billion, or 93 cents per share, a year earlier.
  Fact 0.0: The company's reported net income for the three-month period that ended August 31 was $1.45 billion.
  Fact 0.1: The company's reported net income for the three-month period that ended August 31 was 94 cents per share.
  Fact 0.2: The company's net income for the same period a year earlier was $1.47 billion.
  Fact 0.3: The company's net income for the same period a year earlier was 93 cents per share.
Sentence 1: In its recent earnings report, the Nasdaq-listed company mentioned a 10.2% year-on-year drop in its revenue of $91.8 million, resulting in a net loss of $3.1 million, down from a net income of $56.4 million in the same quarter last year.
  Fact 1.0: The Nasdaq-listed company mentioned a 10.2% year-on-year drop in its revenue in its recent earnings report.
  Fact 1.1: The company's revenue dropped to $91.8 million in its recent earnings report.
  Fact 1.2: The company reported a net loss of $3.1 million in its recent earnings report.
  Fact 1.3: The company had a net income of $56.4 million in the same quarter last year.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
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
</item 2>

<item 3>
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
</item 3>

<item 4>
Why Gogoro picked India as its new go-to market (TechCrunch, 2023-12-19T04:10:35+00:00)
The company is not limited to two-wheelers in its home country but also offers its swapping-battery technology to players that run auto-rickshaws.

Nonetheless, the growth of Gogoro is stagnant and is even dropping in Taiwan, as Luke admitted to TechCrunch.

In its recent earnings report, the Nasdaq-listed company mentioned a 10.2% year-on-year drop in its revenue of $91.8 million, resulting in a net loss of $3.1
million, down from a net income of $56.4 million in the same quarter last year.

He underlined there were a couple of reasons for seeing a decline in its financials and dropping its business in Taiwan. First, he said, it was due to a
lobbying effort against the speed of electric vehicle adoption after the 2020 elections. Second, the country took some time to return from the COVID-19
pandemic.

“Taiwan has always been a pilot for us,” Luke stated.
</item 4>

<item 5>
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
</item 5>

<item 6>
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
</item 6>

<item 7>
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
</item 7>

<item 8>
TechCrunch’s Feb. 2023 roundup reported layoffs across nine tech companies: Twitter cut 200+ employees (headcount down over 70% since Musk’s takeover); Poshmark
affected under 2%; Green Labs may cut at least 50%; Chipper Cash cut about 100, nearly a third, after an earlier 12.5% reduction. GitHub planned a 10%
reduction; Yahoo cut 1,600 adtech jobs (20%); GitLab cut
</item 8>

<item 9>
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
</item 9>

<item 10>
TechCrunch’s 2023 layoff roundup reports cuts and closures across tech. In December, Cruise cut 900 jobs (24%); Etsy 11% of staff; Bolt 29%; and Chipper Cash
reportedly 15 employees. Superpedestrian is ending its U.S. scooter operation and exploring a European sale; SmileDirectClub shut down after bankruptcy, citing
$900 million in debt. Earlier, Amazon eliminated over 18,000 roles; Coinbase cut 950 (20%
</item 10>

<item 11>
Nike’s fiscal Q1 revenue rose 2% to $12.94 billion, narrowly missing estimates ($12.98 billion)—its first revenue miss in two years. EPS beat at 94 cents versus
75 cents expected; net income was $1.45 billion. Gross margin slipped 0.1 points to 44.2%, above forecasts, and shares climbed about 8% after hours. China sales
rose 5%, North America fell 2%, and Converse dropped 9
</item 11>

<item 12>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
That compared with the $3.51 billion analysts had expected. Sales in its Latin America and Asia Pacific unit came in 2% higher at $1.57 billion, just shy of the
$1.59 billion analysts had expected, according to StreetAccount.

The Converse brand, on the other hand, fell well short of expectations for a second quarter in a row. Sales came in at $588 million, down 9% compared to the
year-ago period. Analysts had expected sales to be about $660 million, according to StreetAccount.

Nike's direct channel, which includes its owned stores and its digital channel, led the retailer's growth during the quarter and was up 6% compared to the prior
year. In June, the company noticed that shoppers were shifting towards its stores over its digital channels, signaling consumers are getting closer to
pre-pandemic shopping habits.
</item 12>

<item 13>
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
</item 13>

<item 14>
Relative valuation compares stock multiples with growth, peers, history and rates; align equity and enterprise metrics appropriately. Nike Q1 revenue was
$12.94B (+2%), slightly below forecasts, but EPS beat; shares rose 8%. NTPC’s contracted, cost-plus model and renewable expansion support growth. Cybersecurity
demand rises; Check Point beat estimates, while Palo Alto is buying Talon and Dig. SoftBank bought 51% of connected-vehicle firm Cubic Telecom. Big-tech and
</item 14>

<item 15>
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
</item 15>

<item 16>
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
</item 16>

<item 17>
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
</item 17>

<item 18>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Jefferies conducted a survey on U.S. consumer spending and found 54% of respondents plan to spend less on apparel and accessories. Meanwhile, 46% plan to spend
less on footwear, which doesn't bode well for Nike.

It's still too early to gauge the impact of student loan payments on Nike. Its first quarter ended in late August, and payments aren't set to resume until
October.

During the quarter, footwear sales rose 4% to $8.4 billion, making up about 68% of Nike's total sales. Apparel was down 1% at $3.4 billion.

Correction: Nike's gross margin fell 0.1 percentage points. An earlier version of this story misstated that figure.
</item 18>

<item 19>
The ASX was set to open lower after Wall Street ended September with further losses; Brent crude also weakened. US student-loan repayments could curb consumer
spending, while possible delays to jobs and inflation reports may complicate the Fed’s data-led rate decisions ahead of its November 1 meeting. Nike rose 6.7%
on stronger-than-expected quarterly profit, supported by overseas sales. Blue Apron surged 134.5% after agreeing to a $US103 million cash takeover by Wonder
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=968efe42692c5abd ===

=== ITEM id=128912d4e8eb0aa4 ===
Gold sentences and facts:
Sentence 0: United have also conceded 14 goals in the Champions League group stages, a new and unwanted record for the club that could get worse when they face Bayern in the final match.
  Fact 0.0: United have conceded 14 goals in the Champions League group stages.
  Fact 0.1: Conceding 14 goals in the Champions League group stages is a new and unwanted record for United.
  Fact 0.2: The record could get worse when United face Bayern in the final match.
Sentence 1: When it comes to pressure in the Champions League of late, United do not cope well and there are few events trickier than a night in Istanbul.
  Fact 1.0: United do not cope well with pressure in the Champions League of late.
  Fact 1.1: There are few events trickier than a night in Istanbul.

Retrieved items:
<item 1>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
"The first is a transition moment, we spoke about quick release and we don't block the middle.

"The second is an unnecessary free-kick but then we have to defend the free-kick better. The third one we are very good and organised but we got run off and we
are in an overload there.

"So, our mistakes can never happen in the Champions League, you get punished for it, so we have to learn from that."

However, Aston Villa legend Gabby Agbonlahor insists Onana needs to take a significant chunk of the blame for United's collapse on Wednesday night.

"I feel sorry for Onana," Agbonlahor told talkSPORT. "There's a clip of him throwing his gloves to the ground after the game. He's angry with himself.

"But those two free-kicks... you can't score those. They're easy saves and he's cost his team.
</item 1>

<item 2>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
They're easy saves and he's cost his team.

"If Onana doesn't make those two mistakes, I think United go on to win 4-1.

"He's so laid back on the ball that he can't switch on, he's late to dive for the free-kicks."

4 United now face a huge task in their hope of reaching the last 16 Credit: AFP

United's 12 goals in the group stage is the fifth highest tally out of any club but their defensive woes have been their downfall, and former defender Rio
Ferdinand cites a lack of balance as to why.

The 2007/08 Champions League winner with Man United said: "I think they've got to look at themselves.

"You can't go into a Champions League campaign and score nine goals in three away games and have one point at the end of it. I think that shows you that there's
a lack of balance in the team at the moment.
</item 2>

<item 3>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
It is 30 years since Manchester United’s most famous trip to Istanbul with Champions League elimination on the line. Galatasaray created an unwelcome hell that
Cerberus would have been proud of and a night of sin ended with Alex Ferguson’s side being dumped out of Europe.

United, realistically, required a win to progress after drawing 3‑3 in the first leg of the second‑round tie at Old Trafford but the atmosphere in Turkey
subdued the visitors and the second leg stuttered to a goalless draw. Eric Cantona was sent off late on for his frustrations with the referee and the home
team’s addiction to timewasting. There was a post-match melee in the tunnel involving the United squad and riot police as the trip ended like it began – with
intimidation. Many of United’s team froze, unable to deal with the ferocious and vociferous atmosphere they faced.

The match on Wednesday is not a knockout game but in truth the scenario is not much different.
</item 3>

<item 4>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Which, as the German champions have not lost in 40 group-stage games in this competition and United have not beaten anyone resembling a top team this season,
always felt unlikely.

This was far from their worst performance of the season, nowhere near as bad as Bournemouth or Crystal Palace or Newcastle, or the other defeat to Newcastle.
They were not as self-destructive as they had been in Denmark and Turkey and at home to Galatasaray. But they still lost.

Harry Maguire’s injury forced him off the pitch as 36-year-old Jonny Evans replaced him (EPA)

And they still went out, with four points, in fourth place. Go back a couple of months and Raphael Varane had said United could win the Champions League. On a
night when Ten Hag seemed to revise his opinion of the quadruple Champions League winner, the defender may need a rethink. Instead, United won a lone game in it
and even that required a penalty save to deny FC Copenhagen a draw.
</item 4>

<item 5>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
They defeated Honved before needing a late intervention from Cantona to avoid a deficit heading to Istanbul, where they were greeted at the airport by a horde
of Galatasaray supporters providing a wall of noise and the infamous “Welcome to Hell” banner.

“That was our first foray in the Champions League and we were expected to go through,” says the former United defender Gary Pallister, who was injured for the
game and so had to watch proceedings from the stands. “The hostility is something [to learn from] – I never experienced anything like that in the rest of my
career. You look at that and think it can’t get any worse.”

Thirty years on United head to Turkey knowing they have rarely been convincing in the Champions League in recent years. A 3-1 away win against Paris
Saint-Germain in the 2018-19 round of 16 after losing the home leg 2-0 was the last time they won a crunch match.
</item 5>

<item 6>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
United now have to beat Bayern Munich and hope Galatasaray draw with FC Copenhagen on the final matchday to progress, and it's the third time in the Champions
League this season that they have been in a winning position and then failed to emerge victorious.

Eight points have been dropped when they've been in the lead, and no other team has suffered a worse fate this term.

Captain Fernandes appears to be fed up of their inability to hold onto results as he told TNT Sports: "Every time we concede a goal we had many chances to score
again.

"I think at the end of the game we had like four chances to score a goal but we have to get our heads up and understand that sometimes it's about finding
another pass, finding the player that is free.

"Trying to get the best one in the best position and take the chance ourselves, we have to look for the team first and after, for ourselves."
</item 6>

<item 7>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
4 Fernandes criticised their lack of ability to kill games off Credit: Getty

He added: "It's too bad to be honest, I don't want to be too negative but for what we've been doing in the Champions League is not enough, we have to control
our games every time.

"It's not the first game we've had like this, even with FC Copenhagen, I understand we had one player less but we scored to make it 3-2 and we had to secure the
result.

"We have to understand in these kind of games, in these kind of stages, you have to be smart enough and manage the game better."

United have also conceded 14 goals in the Champions League group stages, a new and unwanted record for the club that could get worse when they face Bayern in
the final match.
</item 7>

<item 8>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
Onana has been criticised for his role in Galatasaray's second goal as he allowed Ziyech's shot to spill under him and into the net, although Erik ten Hag says
collectively the defence isn't up to scratch.

"We're winning and then we're losing, we should have taken three points," the United boss told TNT Sports. "But there's also in more games, at home against
Galatasaray, away in Copenhagen, we play so good so I have to make a big compliment to the team.

"But also in the same moment I have to criticise the team and us as coaching staff, me as a manager. We aren't defending good enough, we are leading 3-1 and we
can't afford such mistakes because that makes the difference."

4 Onana had another disappointing performance in goal for United Credit: Getty

"Every goal has it's own story," he added.
</item 8>

<item 9>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
This is the current reality for United. They obviously have many more issues than the goalkeeper – as illustrated by the goal itself – but a strange season for
Ten Hag’s primary signing only continues. United’s problems meanwhile combined. There were so many errors leading to the goal, to go with all of those that have
characterised this entire European campaign.

That can now be talked about definitively, since it has been decisively ended. It is a low but just part of a decade of disappointment in the competition that
has seen this club rise to its most emotional heights.

This game never threatened to do that. United never threatened at all. They’d been involved in so many ludicrously chaotic matches that the biggest of all ended
up being a non-event.
</item 9>

<item 10>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Varane was summoned from his inexplicable exile, after a 10-game absence when both Luke Shaw and Jonny Evans were preferred at centre-back to a World Cup
winner. He performed with an assurance to make his omission all the odder, but it has scarcely been the only U-turn in selection; with Harry Maguire and Scott
McTominay, Ten Hag is compiling a group who were first out of his plans and then back in. For a manager who likes to project an image of strong, decisiveness
leadership, he has had to reverse course rather too often. But then his team are going backwards.

When Coman scored, United became the first Premier League side to concede 15 goals in a Champions League group stage. When Maguire hobbled off, holding his
groin, and Evans came on, United had a man who played in United’s 2007-08 Champions League-winning campaign, dragooned into service 16 years later.
</item 10>

<item 11>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
We should do this on a consistent basis.

"We don't take the benefit in the attacking transition moments, we should be because the ability in the team can take benefit from it. We pay attention to it,
we need to grow. Then games will become easier."

So, what do the stats say?

Sky Sports' Sam Blitz:

Ten Hag is indeed right - Manchester United do rank very highly in their pressing stats in the final two-thirds of the pitch.

United are, as he says, "top of the Premier League" in terms of possessions won in the final third and high turnovers. He is slightly wrong in terms of winning
the ball in the middle third of the pitch - with United second behind Everton in that statistical table.

However, there is still work to be done in terms of improving United's pressing. Their passing permitted per defensive actions (PPDA) tally ranks 10th - so,
average - in the league.
</item 11>

<item 12>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
I think that shows you that there's a lack of balance in the team at the moment.

"Yes they can get goals and yes they are attacking at will and creating chances, many of them coming through Bruno. But I think defensively, they just made
mistakes, I think the goalkeeper today has to hold his hands up and say, 'Yep, I was at fault for a couple of goals.

"He should do better. But, I think the manager will be scratching his head and thinking, 'The game plan first-half worked perfectly,' and then all of a sudden
they score a goal, it changes the dynamic of the game.

"They were 2-0 up, 2-1, and you're thinking, 'Wow, I set the team up perfectly well, they execute it but then a mistake cost us,' and at 3-1, the same again.
</item 12>

<item 13>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
United have done little learning in recent times, repeating the same failures in Europe’s elite competition. It would not be a disgrace to lose against a good
Galatasaray team, especially given Erik ten Hag is missing key players, but if the worst does happen, everyone will need to come out of the experience stronger.
Regardless of the result, it should be a night of education when it comes to the demands of the Champions League.

Six of United’s squad that failed in 1993 went on to win the competition six years later. “It did galvanise us,” says Mike Phelan, who started in central
midfield 30 years ago. “Winning the Cup Winners’ Cup took us to another level and we felt pretty comfortable with each other and felt we could develop into a
serious team, and I think going into the Champions League was one of those moments where we expected to do well – the experiences along the way were great and
took us to the next level further down the line.
</item 13>

<item 14>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
Manchester United's domestic form has certainly shown signs of improvement in recent weeks, but that's far from the case in Europe.

Erik ten Hag's side have once again dropped points from a winning position as they drew 3-3 with Galatasaray in the Champions League, a damaging result in their
bid to reach the last 16.

4 United were once again the victims of their own demise Credit: Getty

Goals from Alejandro Garnacho and Bruno Fernandes fired them into a two-goal lead within 18 minutes before Chelsea loanee Hakim Ziyech struck back.

Scott McTominay scored what he thought would have been a crucial third shortly after the break but United failed to hold on.

Another free-kick from Ziyech caught Andre Onana off guard once again and a strong strike from Kerem Akturkoglu levelled the scoring.
</item 14>

<item 15>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
Erik ten Hag has disagreed with Jamie Carragher's comments that Manchester United are going backwards this season - by saying the statistics show that his team
has actually improved.

United host local rivals Manchester City in a Super Sunday derby this weekend, live on Sky Sports with kick-off at 3.30pm, in the latest acid test to see how
far Ten Hag's side have improved from last season.

In his column in The Daily Telegraph, Carragher said United's summer signings have led to the club becoming "stale" - and that Ten Hag should now be questioned
about whether he can get the best out of his squad.

But in his pre-match press conference for the City game, Ten Hag hit back at those claims.

"In possession we have to do better, but there are reasons and I don't go into them, but everyone is seeing why. But there are also facts so I disagree [with
Carragher], we are much better," said Ten Hag.

"In high ball regains, we are a top of the Premier League.
</item 15>

<item 16>
Manchester United’s troubled 2023–24 campaign featured defensive errors, a 15-goal Champions League concession record, bottom-place group elimination and a 3–3
collapse at Galatasaray, intensifying scrutiny of Erik ten Hag and the Glazers. Chelsea beat nine-man Tottenham 4–1; Cole Palmer emerged as a star, while
Chelsea and City later drew 4–4. Arsenal beat Sevilla; Liverpool routed Toulouse. Newcastle exited Europe and the Carabao Cup. Everton
</item 16>

<item 17>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
"So I think there's a lot of question marks in the performances and the way they're going about things at the moment but balance for me is one of the key
aspects that they've got to really find.

"We mentioned in commentary, scars from throwing away leads, those are hard to get away, you've got to really manage games and he mentioned that himself Bruno,
you've got to go out managing games correctly.

"They've got to do that not over one or two or three games, they've got to do that over a period of games now so they can erase those scars that they've created
and they'e grown through bad results and throwing away leads, especially in Europe."
</item 17>

<item 18>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
The 1990s were a hell of a decade. They still are around here.

'We've lost decisive players': Ten Hag says injuries were key to Champions League exit – video

So much for the good news then. The bad news is that Ten Hag’s United have now compiled arguably the worst performance by any English team in a Champions League
group stage. OK, it’s no Blackburn Rovers. But there are extra marks here for United’s pedigree, for the fact the group really wasn’t much of a group, and for
United managing to finish bottom, shipping 15 goals in the process, more than any other English team ever.

Plus of course there were just so many moments of farce along the way, a six-part saga of chaos, collapse and laughter in the dark. We remember Onana diving out
of the way of the ball in Munich. We remember Onana also diving out of the way of the ball in Istanbul.
</item 18>

<item 19>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
There was not even the sense of heroic failure that accompanied their quarter-final exit to Bayern in 2010. There was just crushing failure. Because it wasn’t
Bayern who eliminated them. It was Galatasaray, who won at Old Trafford and scored six goals over 180 minutes against United. It was FC Copenhagen, who
qualified instead of them. Rasmus Hojlund’s former club will be in the last 16. His current one won’t. Copenhagen will be the anomalies in the draw, the
outsiders with the spot that had seemed reserved for United.

Manchester United’s defeat means they miss out on a spot in the Europa League (PA)

Instead, they are cast out of continental competition altogether. Europe’s sinking superpower have become just the fourth English team to prop up a Champions
League group when it concluded. There was something predictable about the manner of their demise; their defence was unlocked by Harry Kane, with a lovely flick.
</item 19>

<item 20>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
In 2020‑21, they lost their final two group games and were eliminated, while back in 2015-16, Wolfsburg won the deciding group match to knock out United.

Mauro Icardi celebrates scoring the winner for Galatasaray in their 3-2 win at Old Trafford in early October. Photograph: Darren Staples/AFP/Getty Images

When it comes to pressure in the Champions League of late, United do not cope well and there are few events trickier than a night in Istanbul. Pallister smiled
at a bell boy at the team hotel and got a finger across the throat in response, Brian McClair had a cleaner bang on his bedroom ceiling in the night and other
players received numerous phone calls to disrupt their sleep. The current squad could face the same level of malevolence and need to be prepared.

United have done little learning in recent times, repeating the same failures in Europe’s elite competition.
</item 20>
=== END ITEM id=128912d4e8eb0aa4 ===
