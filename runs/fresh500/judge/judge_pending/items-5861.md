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

This file has 5 items.

=== ITEM id=cefc07206df8066a ===
Gold sentences and facts:
Sentence 0: This whole line of argument is called “market definition.” If the court decides the relevant market is phones and app stores, not specifically Android ones, then Google’s on the road to victory.
  Fact 0.0: This whole line of argument is called "market definition."
  Fact 0.1: If the court decides the relevant market is phones and app stores, not specifically Android ones, then Google is on the road to victory.
Sentence 1: It will attempt to argue that Google restrains competition within two separate markets, including the distribution of apps to Android users and the market for payment processing solutions for content inside Android apps.
  Fact 1.0: It will attempt to argue that Google restrains competition within two separate markets.
  Fact 1.1: The two separate markets include the distribution of apps to Android users.
  Fact 1.2: The two separate markets include the market for payment processing solutions for content inside Android apps.
Sentence 2: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 2.0: The case was filed by Arkansas-based publisher Helena World Chronicle.
  Fact 2.1: The case argues that Google "siphons off" news publishers' content.
  Fact 2.2: The case argues that Google siphons off news publishers' readers and ad revenue through anticompetitive means.

Retrieved items:
<item 1>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 1>

<item 2>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
The DOJ has said that Google gets 16 times more data than Bing does everyday.

The Google outcome could also have a ripple effect on other Big Tech cases. The FTC sued Amazon in September for using anticompetitive and unfair strategies to
illegally maintain its monopoly power. The DOJ has been investigating Apple for years over the company’s policy for third-party apps on its devices and whether
it unfairly favors its own products. There’s an ongoing case between the FTC and Facebook, wherein the agency calls on Facebook to sell Instagram and WhatsApp.

Enforcers will want to show that antitrust law is still relevant and can successfully take on the biggest, most powerful companies in the world.
</item 2>

<item 3>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 4>

<item 5>
The Epic v. Google trial may come down to simple v. complicated (The Verge, 2023-11-07T15:00:40+00:00)
Google spent its 45 minutes attempting to explain that its dominance over the Android app market isn’t anything nefarious but simply the natural outcome of
Google fiercely competing with the iPhone and its iOS App Store, where Google would like the court to believe that competition truly lies.

If Google can convince the jury of that, it could be a winning argument in the case — because obviously, Google doesn’t have a monopoly on app stores or phones
in general. “You cannot separate the quality of a phone from the quality of the apps in its app store, and that means Google and Apple compete against each
other,” began Google lead attorney Glenn Pomerantz.

But Google wound up spending much of its opening statement attempting to explain away its seemingly bad behavior as normal business practices and didn’t always
succeed out of the gate.
</item 5>

<item 6>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
These are exactly the arguments that other search engine companies, like DuckDuckGo, Brave or Microsoft’s Bing, make when they accuse Google of being
anticompetitive by making deals with Apple and others. The DOJ doubled down on this, saying Google has become the monopoly it denounced years ago.

What does it all mean?

The case is expected to continue for several weeks, bringing to a head one of the biggest fights in tech antitrust since the U.S. took Microsoft to trial in the
1990s.

If the judge rules against Google, the outcome could look a lot like the Microsoft deal, in which the computer company was required to change its behavior and
share its APIs with third-party developers. Microsoft was also banned from making anticompetitive and exclusive deals with computer manufacturers.

Google might end up having to turn over all or most of the data it has collected to other search engines so they can improve their products and attract more
users. The DOJ has said that Google gets 16 times more data than Bing does everyday.
</item 6>

<item 7>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless. People have many ways to access information and news content today
– through publishers’ websites, dedicated apps, social media platforms, print papers and more. Google links people to publishers’ websites more than 24 billion
times each month – at no cost to them.”

The complaint is available below.

Helena World Chronicle, LLC v. Google LLC and Alphabet Inc by TechCrunch on Scribd

Editor’s note: This post was updated after publication with a statement provided by Google on Friday evening.
</item 7>

<item 8>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
We’ve already established that Google and Apple have a long and mutually beneficial relationship, even while competing, so it’s not surprising to see three
Apple search-related queries bringing in the big bucks — not least since September 22, 2017 was the official release date of the iPhone 8.

Meanwhile, queries like “car insurance,” “cheap flights” and “credit report” are perennial favorites and they speak to how much Google dominates vertical search
— that is, search in very specific market categories. As for LifeLock… the big Equifax data breach of 2017 was a hot topic in September 2017 and LifeLock was
making a big push to win business with people who wanted to buy identity theft protection.

Revenue-shares to pre-install Google apps on Androids

Jamie Rosenberg, a Google employee who focuses on Android and Google Play, testified in Google’s defense on November 8. He said that the competition between
Google and Apple is “as intense as it gets,” reports Bloomberg.
</item 8>

<item 9>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
He said that the competition between Google and Apple is “as intense as it gets,” reports Bloomberg.

Rosenberg explained how Google gets manufacturers to sign a mobile app distribution agreement (MADA) that requires Android smartphone makers (like Samsung or
Oppo) to pre-load a bundle of 11 Google apps on the device, including Search, Chrome and Play. They don’t have to be the default choices, he said.

Google also has revenue share agreements (RSAs) with smartphone makers and wireless carriers (like Verizon) that require them to set Google search and Chrome
web browser as defaults. Rosenberg defended the move and said it was because Google apps [like Search] are “best in class.” The RSAs also motivate other
companies to make or sell more Android devices, he said.
</item 9>

<item 10>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
To make its case, Epic plans to bring claims under Sections 1 and 2 of U.S. antitrust law, the Sherman Act, as well as California’s anticompetitive laws, the
Cartwright Act, and the Unfair Competition Law. It will attempt to argue that Google restrains competition within two separate markets, including the
distribution of apps to Android users and the market for payment processing solutions for content inside Android apps.

Google argues its commissions aren’t just tied to billing, but offers discount for third-party billing options

Today, Google requires apps to use its own first-party billing system, and charges app developers a 15% to 30% commission on the sales it processes.

However, Google will counter Epic’s arguments by pointing out that it has rolled out a new option for app developers called User Choice Billing, which Epic has
declined to use.
</item 10>
=== END ITEM id=cefc07206df8066a ===

=== ITEM id=04920c824d91a868 ===
Gold sentences and facts:
Sentence 0: It was a “very innovative, successful company.” And the business practices between the two were reasonable, he argued, claiming that Alameda acted legally as an FTX customer, payment processor, and market maker, or financial entity that acts as a trading partner for customers looking to buy and sell cryptocurrencies.
  Fact 0.0: Alameda was described as a 'very innovative, successful company.'
  Fact 0.1: He argued the business practices between Alameda and FTX were reasonable.
  Fact 0.2: He argued Alameda acted legally as an FTX customer.
  Fact 0.3: He argued Alameda acted legally as an FTX payment processor.
  Fact 0.4: He argued Alameda acted legally as an FTX market maker.
  Fact 0.5: A market maker is a financial entity that acts as a trading partner for customers looking to buy and sell cryptocurrencies.
Sentence 1: But there was a problem: The report showed Alameda’s largest asset was $3.66 billion of “unlocked FTT” and $2.16 billion of “FTT collateral.” FTT was the token behind FTX.
  Fact 1.0: The report showed Alameda's largest asset was $3.66 billion of 'unlocked FTT.'
  Fact 1.1: The report showed Alameda's largest asset was $2.16 billion of 'FTT collateral.'
  Fact 1.2: FTT was the token behind FTX.

Retrieved items:
<item 1>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Those privileges ultimately resulted in Alameda owing FTX $8 billion worth of customer deposits. "We gave special privileges on FTX that gave unlimited
withdrawals on the platform to Alameda," Wang said. Alameda was allowed to withdraw and transfer those funds and had a $65 billion line of credit. "When
customers deposited USD, it went to Alameda," he said. "It existed in the computer code. Alameda could have negative balances and unlimited withdrawals." That
"bug" in the code was written by Nishad Singh, who was FTX's director of engineering, and reviewed by Wang. Bankman-Fried was calling the shots, Wang said. Wang
also told the court about a $1 million personal loan he received and a $200 million to $300 million loan in his name from Alameda that was never deposited into
his account, but rather was used to make investments into other companies on behalf of FTX.
</item 1>

<item 2>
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
</item 2>

<item 3>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
In late 2019, Alameda had a negative balance on FTX. Because they sat in an open-plan office, Wang heard a trader ask Bankman-Fried if it was okay to keep
withdrawing money from that account. Bankman-Fried said it was okay as long as it was lower than FTX’s total trading revenue. He was the CEO of both companies
at the time.

Alameda also allegedly kept FTX from looking bad by assuming some of its losses.

The amount that Alameda was allowed to go negative began to creep up. Around 2019 or 2020, Wang checked the database and discovered that Alameda was negative by
about $200 million, which was more than the $150 million FTX made in revenue. That had to mean Alameda was taking customer money. It surprised him and he says
he discussed it with Bankman-Fried, who told him that he just needed to take into account the value of FTT. Wang said he trusted Bankman-Fried’s judgment and
didn’t pursue the issue further.
</item 3>

<item 4>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
That was all done by Bankman-Fried, he testified. In early 2020, Wang said he discovered for the first time Alameda's negative balance exceeded FTX's revenue,
an indication that Alameda was taking customer funds. Wang said he brought this to Bankman-Fried's attention several times. In late 2021, Wang discovered
Alameda had withdrawn $3 billion from its $65 billion line of credit. Wang's compensation was a base salary of $200,000 per year plus stock. He owned roughly
17% of FTX. Even though they were co-founders, "ultimately it was Sam's decision to make" when there were disagreements, he said.
</item 4>

<item 5>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
It was that Ellison’s calculations assumed Alameda could borrow $1.8 billion in normal dollars and $1.5 billion in crypto from FTX. The spreadsheet makes this
clear with a row labeled “FTX borrows,” which Ellison said were customer funds.

Meanwhile, echoing Bankman-Fried and Ellison’s romantic relationship, FTX was keeping cozy private ties with Alameda yet publicly holding it at arm’s length. On
January 14th, 2022, Bankman-Fried tweeted, “We’re launching a $2b venture fund: FTX Ventures!” Those funds came from Alameda, Ellison testified. But
Bankman-Fried didn’t want to go public with the source of the funds. He said he thought Alameda’s brand was less good, and he didn’t want his name associated
with it. Alameda also bought Robinhood shares for Bankman-Fried, who moved them to a vehicle called “Emergent Fidelity Technologies” to avoid association with
Alameda.
</item 5>

<item 6>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
regulators and government officials, many of whom he donated to.

Bankman-Fried was even compared to Warren Buffet and many called him the white horse of crypto (TechCrunch never did, for what it’s worth).

But in early November 2022, that all changed.

FTX’s collapse

Concerns surrounding FTX’s liquidity grew after CoinDesk published a copy of Alameda’s balance sheet, showing the firm held $14.6 billion in assets and $8
billion in liabilities as of June 30, 2022.

But there was a problem: The report showed Alameda’s largest asset was $3.66 billion of “unlocked FTT” and $2.16 billion of “FTT collateral.” FTT was the token
behind FTX.

The balance sheet showed that the $5.82 billion in FTT tokens that Alameda owned was 193% higher than the total FTT market cap, which was about $3 billion at
the time.
</item 6>

<item 7>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Alameda got its war chest — 60 percent to 70 percent of the initial supply — for free, while seed investors got FTT at 10 cents a coin, and FTT first listed at
$1 a coin. Bankman-Fried felt that $1 per coin was psychologically important, Ellison said, and he directed her to buy up FTT using Alameda if its price fell
below a dollar.

FTT was one of several “Sam coins,” a nickname for tokens that Bankman-Fried was heavily involved in and owned a lot of, either personally or through Alameda.
Those coins were almost certainly worth less than the value displayed on the balance sheet because trying to sell them all at once would crater the prices.
Bankman-Fried directed her to put those coins on the balance sheets Alameda showed to lenders, even though she felt it was “somewhat misleading.”

Alameda was also getting loans from outside lenders, such as Genesis, because when FTX started, there weren’t a lot of customer funds to borrow, Ellison
testified.
</item 7>

<item 8>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
We have some inkling of what the government will be arguing thanks to the filings prosecutors are making in this case. They argue that Bankman-Fried lied about
consumer protection and that Bankman-Fried’s statements that FTX was “avoiding or managing conflicts of interest” and that “as a general principle FTX
segregates customer assets from its own assets across our platforms” were lies, in a superseding indictment filed August 14th.

The indictment also says that there were special features in FTX’s code that “permitted Alameda to spend and withdraw unlimited amounts of money from FTX,”
which were created at Bankman-Fried’s direction. That effectively exempted Alameda from the kinds of risk management other customers faced. At the same time,
the government alleges, “Bankman-Fried publicly and repeatedly asserted that Alameda did not have privileged access to FTX.”
</item 8>

<item 9>
Today the FTX jury suffered through a code review (The Verge, 2023-10-06T22:21:46+00:00)
Wang said he trusted Bankman-Fried’s judgment and didn’t pursue the issue further. Later, though, Alameda’s balance was more negative than FTT and the trading
revenue, and Wang had more conversations with Bankman-Fried about it. Wang said he knew at the time that Alameda was using FTX’s customers’ funds and that he
knew it was wrong.

We heard yesterday about the line of credit Alameda had on FTX, a staggering $65 billion. Today we saw it in the database. The line of credit didn’t start that
big — Wang testified that Bankman-Fried had asked him to increase it a few times because Alameda kept running into its limits. First it was “a few hundred
million,” then a billion, then even that wasn’t enough. It wasn’t clear how Wang arrived at $65 billion specifically, but he said he’d discussed the number with
Bankman-Fried. Other customers didn’t have the same privileges.
</item 9>

<item 10>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Then a bigger one. Then an effectively limitless one.

Ellison testified to something similar, choking back tears: “When I started working at Alameda, I don’t think I would have believed you if you told me I would
be sending false balance sheets to our lenders or taking customer money, but over time, it was something I became more comfortable with.”

Ellison’s tenure as CEO of Alameda Research was an exercise in optics, she testified. Alameda Research was, by then, FTX’s sin-eater. When FTX took a loss in
the hundreds of million dollars because a trader had exploited its system, Wang moved that loss onto Alameda’s balance sheet. FTX’s “insurance fund,” meant to
keep traders from getting stuck with other traders’ losses, was totally made up — Alameda simply picked up the tab.

Even that wasn’t good enough.
</item 10>
=== END ITEM id=04920c824d91a868 ===

=== ITEM id=08b2e4cff06437a5 ===
Gold sentences and facts:
Sentence 0: Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front, Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.
  Fact 0.0: The government claimed that Bankman-Fried used Caroline Ellison as a front.
  Fact 0.1: Caroline Ellison was Bankman-Fried's on-again off-again girlfriend.
  Fact 0.2: Caroline Ellison was the CEO of Alameda.
  Fact 0.3: The government claimed that Bankman-Fried had 'secret access' to customer money, both cash and crypto, through Caroline Ellison as a front.
Sentence 1: Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry.
  Fact 1.0: Before his fall, Bankman-Fried presented himself as the Good Boy of crypto.
  Fact 1.1: Before his fall, Bankman-Fried presented himself as the trustworthy face of a sometimes-shady industry.
  Fact 1.2: The crypto industry is sometimes shady.
Sentence 2: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 2.0: The prosecution portrayed Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence.
  Fact 2.1: The defense argued that the FTX founder, Bankman-Fried, acted in good faith.
  Fact 2.2: The defense argued that the FTX founder, Bankman-Fried, never meant to commit fraud or steal.
  Fact 2.3: The defense argued that the FTX founder, Bankman-Fried, basically got in over his head.

Retrieved items:
<item 1>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Alameda’s credit line — which was taken in increments of $100,000 to $10 million at a time — was used for trading. Using the effectively unlimited funds
“allowed us to make profitable trades we couldn’t have made otherwise,” Ellison testified.

Customer funds were also used when Bankman-Fried bought back FTX shares from Binance, an early investor, in the summer of 2021. Bankman-Fried told Ellison it
was “really important,” otherwise “Binance would do things to mess with FTX.” Ellison says she told him Alameda didn’t have the money. So Bankman-Fried took $1
billion of FTX customer funds to buy out Binance, the first time Ellison recalled an amount that large. It was Bankman-Fried’s decision, she said, as he was the
CEO of FTX.

FTT was one of several “Sam coins”

There was also the FTT token, which was created by Bankman-Fried and Wang.
</item 1>

<item 2>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
It was that Ellison’s calculations assumed Alameda could borrow $1.8 billion in normal dollars and $1.5 billion in crypto from FTX. The spreadsheet makes this
clear with a row labeled “FTX borrows,” which Ellison said were customer funds.

Meanwhile, echoing Bankman-Fried and Ellison’s romantic relationship, FTX was keeping cozy private ties with Alameda yet publicly holding it at arm’s length. On
January 14th, 2022, Bankman-Fried tweeted, “We’re launching a $2b venture fund: FTX Ventures!” Those funds came from Alameda, Ellison testified. But
Bankman-Fried didn’t want to go public with the source of the funds. He said he thought Alameda’s brand was less good, and he didn’t want his name associated
with it. Alameda also bought Robinhood shares for Bankman-Fried, who moved them to a vehicle called “Emergent Fidelity Technologies” to avoid association with
Alameda.
</item 2>

<item 3>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Sam Bankman-Fried, the founder of bankrupt cryptocurrency exchange FTX, is seen during a hearing as a U.S judge revoked his bail, at a courthouse in New York,
U.S., August 11, 2023 in this courtroom sketch. Jane Rosenberg | Reuters

$65 billion line of credit

For months, Bankman-Fried has known that Wang and Ellison, who were integral members of his personal and professional inner circles, had turned on him. Both
pleaded guilty in December and have since been cooperating with the U.S. attorney's office in Manhattan. Wang's testimony, which stretched into Friday, was
given under a cooperation agreement with the government. Ellison is expected to take the stand under a similar arrangement.

U.S.
</item 3>

<item 4>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Bankman-Fried said he worked 12 to 22 hours a day, and took one day off every couple of months. Because FTX had grown so much, he could no longer run both
companies, he said. Bankman-Fried handed the company off to Caroline Ellison and Sam Trabucco, who immediately after being named co-CEO promptly drifted away to
early retirement. (Quiet quitting king!) Bankman-Fried did remain involved in hedging and risk at Alameda, though.

About that $1 billion of revenue in 2021: Bankman-Fried definitely did not know that Singh, his employee, had backdated interest payments to get FTX “over the
line” to $1 billion. See, he’d just asked his employees to check and see if there was any source of funds that was missing to get to $1 billion. This testimony
was especially rambling.

Oh, also that MobileCoin loss? The one Wang said Alameda took to keep off FTX’s balance sheet?
</item 4>

<item 5>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
In a published DM exchange with a Vox reporter, he said he regretted filing for bankruptcy and thought that “regulators make everything worse.”

SBF arrested

Bankman-Fried was arrested in December 2022 in the Bahamas, where FTX was based. He was then extradited to the U.S. to face a number of criminal charges. He was
released on a $250 million bail bond, and he remained under house arrest at his parents’ home in Palo Alto. This was revoked in August after he was accused of
intimidating Alameda’s former CEO, Caroline Ellison, by leaking her private diary.

Ray represented the company during a House Financial Services Committee hearing regarding FTX. When asked whether the firm had significant risk management
systems, Ray said at the time that “there were virtually no internal controls and no separateness whatsoever” and added that he did not “trust a single piece of
paper” in the exchange’s organization. U.S.
</item 5>

<item 6>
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
</item 6>

<item 7>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Using the effectively unlimited funds “allowed us to make profitable trades we couldn’t have made otherwise”

Bankman-Fried didn’t grant Ellison equity, even though she asked; he told her it would be too complicated. Instead, she got a $200,000 salary, even as CEO, and
bonuses twice a year, which ranged from $100,000 to $20 million.

Initially, Alameda and FTX were “very integrated,” Ellison said. They were run by the same team, from the same office. And when Alameda was scrounging for
funds, Bankman-Fried told Ellison that FTX would be a good source of capital. The $65 billion line of credit Alameda Research had meant that it did not have to
post collateral. There was no contract and no written terms, she testified. It also wasn’t visible to FTX’s auditors — she’d raised the question with
Bankman-Fried, and he told her not to worry about it.
</item 7>

<item 8>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
Then a bigger one. Then an effectively limitless one.

Ellison testified to something similar, choking back tears: “When I started working at Alameda, I don’t think I would have believed you if you told me I would
be sending false balance sheets to our lenders or taking customer money, but over time, it was something I became more comfortable with.”

Ellison’s tenure as CEO of Alameda Research was an exercise in optics, she testified. Alameda Research was, by then, FTX’s sin-eater. When FTX took a loss in
the hundreds of million dollars because a trader had exploited its system, Wang moved that loss onto Alameda’s balance sheet. FTX’s “insurance fund,” meant to
keep traders from getting stuck with other traders’ losses, was totally made up — Alameda simply picked up the tab.

Even that wasn’t good enough.
</item 8>

<item 9>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 9>

<item 10>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
Instead, Bankman-Fried directed alleged co-conspirator Caroline Ellison to repay third-party loans and went on making investments.

Bankman-Fried said that he found out about the fiat@ftx account — that’s the one that tracked how much Alameda owed FTX — in June 2022 while his senior staff
was focused on fixing the software bug. He did not, however, discover what the account was for until October. I know this sounds unbelievable, but this is his
actual testimony.

His employees told him “they were busy and I should stop asking questions because it was distracting.”

Simple questions nailed Bankman-Fried to the wall. Had he given his employees at Alameda the direction not to spend FTX customer deposits? Had he put in any
policies to prevent Alameda employees from spending FTX customer money? Did he put in place any measures at Alameda to protect the FTX customer money? No, no,
and no. Oh, but he was testifying to Congress about keeping customer funds safe.
</item 10>
=== END ITEM id=08b2e4cff06437a5 ===

=== ITEM id=701fa73d7a06ad6a ===
Gold sentences and facts:
Sentence 0: The co-CEO arrangement would free Petersen up to do what he loved – "getting beers with customers," in the words of two former Flexport employees.
  Fact 0.0: The co-CEO arrangement would free Petersen up to do what he loved
  Fact 0.1: Petersen loved 'getting beers with customers'
  Fact 0.2: The phrase 'getting beers with customers' is from the words of two former Flexport employees
Sentence 1: Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.
  Fact 1.0: Petersen has spent the past month cutting costs
  Fact 1.1: Petersen's cost cutting includes laying off about 20% of Flexport's workers
  Fact 1.2: The layoff is about 600 people
Sentence 2: Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board, calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
  Fact 2.0: Dave Clark is a former Amazon executive
  Fact 2.1: Dave Clark was ousted as CEO of Flexport just a year into the job
  Fact 2.2: Dave Clark fired back at Flexport's founder and board
  Fact 2.3: Dave Clark called recent reporting on Flexport 'deeply concerning'
  Fact 2.4: Dave Clark made the comments Monday
  Fact 2.5: Dave Clark made the comments in a lengthy post on social media site X
  Fact 2.6: The comments followed a CNBC report
  Fact 2.7: The CNBC report provided new information about Dave Clark's last days at Flexport
  Fact 2.8: Flexport is a freight forwarding and customs brokerage startup
  Fact 2.9: Flexport is valued at $8 billion

Retrieved items:
<item 1>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
He didn't hold back. "The only thing I really regret from the past year was I sort of picked the wrong founder," Clark said. "Basically, it was a place of
extending my reputational halo to a group that, in my opinion, didn't deserve it. Largely, because about half the team was let go last week on Friday, the most
brutal nonseverance packages I've ever seen in my life. It was about as disrespectful a way as humanly possible."

Amazon showdown

On top of the public relations fallout from the Clark saga and any legal wrangling that may follow, Flexport faces staffing turnover and a growing threat from
Clark's former employer. Flexport recently ousted Wagers as CFO and lost its human resources chief. More layoffs are expected soon, sources said, after the
company cut 20% of its staff in January. On Sept.
</item 1>

<item 2>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
On Sept. 12, almost a week after Clark was fired, Flexport executives convened in Seattle to launch an end-to-end supply chain service that would allow sellers
to move their products from factories to customers' doorsteps through integrations with major online marketplaces. The project was spearheaded by Parisa
Sadrzadeh, an executive vice president at Flexport who Clark had poached from Amazon's logistics unit. Earlier in the day, and just up the street from
Flexport's event, Amazon had unveiled a strikingly similar service in front of approximately 2,200 attendees at its annual Accelerate seller conference.
Flexport had planned to have a booth onsite but was told it couldn't be an exhibitor, which some staffers suspected was due to the competing supply chain
products, according to a person familiar with the matter. Flexport discussed securing exhibit space at Accelerate months earlier but didn't meet all the
requirements to participate, and its launch wasn't mentioned in those conversations, Amazon said.
</item 2>

<item 3>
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
</item 3>

<item 4>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Five hours after the letter was sent, the source close to Petersen contacted CNBC and asked to retract their statements and all details related to Clark's
firing or about the so-called whistleblower. CNBC declined to retract his statements. Petersen has since deleted several of his posts criticizing Clark.

Dave Clark, Amazon's former senior vice president of worldwide operations. Lindsey Wasson | Reuters

The letter cited two documents that had been presented to the board. Both were viewed by CNBC. The first was a pre-acquisition financial analysis of the
Deliverr deal, and the second was a review of Flexport's first-quarter numbers. The Deliverr analysis was presented by the co-CEOs to the board for their
approval and was shaped by multiple prior board meetings. Clark's camp suggested that other factors may have led to the abrupt firing. For example, politics.
</item 4>

<item 5>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Shopify had acquired Deliverr in May 2022 for $2.1 billion. But the e-commerce software company was getting hammered by Wall Street as its Covid pandemic pop
faded. By January 2023, CEO Tobias Lutke knew he needed to get rid of Deliverr. Around that time, Lutke first approached Petersen to float the possibility of a
deal, according to a person familiar with the matter. Petersen told Clark he should engage with Shopify's team, according to a person with direct knowledge of
the negotiations. Initial talks fell apart, but resumed when Flexport executives learned that Shopify was about to execute deep cost cuts and was eager to sell
Deliverr. Clark and Petersen flew to Miami to meet with Shopify's leadership.
</item 5>

<item 6>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
In this article SHOP-CA

UPS

FDX

AMZN Follow your favorite stocks CREATE FREE ACCOUNT

Dave Clark (L) and Ryan Petersen (R) Getty Images

On Sept. 13, Flexport founder Ryan Petersen took the stage at North America's premier supply chain conference in Phoenix. It was exactly a week after he'd
forced out his hand-picked successor as CEO, ex-Amazon executive Dave Clark, so Petersen could once again run the show. Sitting in the first few rows of
attendees was Clark, the man he'd ousted just a year into the job. Petersen was surprised that he showed up, according to people with knowledge of the matter.
Days earlier, Petersen had excoriated Clark, alleging he'd secretly expanded the company's headcount and taken on unnecessary leases without Petersen or the
board's knowledge. On X, formerly known as Twitter, Petersen wrote, "Strategic Plan, Day 1: Make better decisions!"
</item 6>

<item 7>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
The mixed messaging from the 43-year-old Flexport founder underscores the dysfunction surrounding the sudden firing of Clark, who previously spent 23 years at
Amazon and built its mammoth logistics network on the way to becoming one of Jeff Bezos' top deputies. It's also indicative of a bigger challenge facing
Flexport, whose software is designed to simplify the process of transporting goods. The company was valued at $8 billion by private investors in early 2022,
just as the economy was turning and the 10-year tech bull market was coming to an end. As a high-valued company backed by powerful VCs, Flexport has been trying
to simultaneously operate in Silicon Valley startup growth mode while also restraining expenses to reflect the new economic realities and to cope with supply
chain bottlenecks. This account is based on conversations with people close to Clark and Petersen. They requested anonymity to discuss confidential
interactions. Their perspectives have been corroborated by internal documents and communications reviewed by CNBC.
</item 7>

<item 8>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
By late 2022, prices of ocean freight from Asia to the U.S. West Coast were down 90% from a year earlier, due largely to weakening global demand. Because
Flexport makes money by charging fees for the transportation of goods, the company's business was getting hammered. But Wagers and Stuart Leung, a Flexport
finance executive and a close Petersen ally, were reluctant to pare back forecasts, frustrating Clark, who felt those projections were overly optimistic. Wagers
and Leung did not respond to CNBC's interview requests. Clark ultimately prevailed, but the revised forecasts distressed Petersen. Clark, Petersen and Wagers
met in Texas in mid-August to fine-tune the forecasts. A source close to Petersen told CNBC that the meeting went poorly for Clark because a so-called
whistleblower — identified as a senior finance executive — stepped forward shortly before it began and told Petersen that the numbers being presented were "not
real."
</item 8>

<item 9>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Fixing that was Clark's job. Petersen and Clark worked together as co-CEOs for the first six months. In March, Petersen transitioned to executive chairman. The
co-CEO arrangement would free Petersen up to do what he loved – "getting beers with customers," in the words of two former Flexport employees. Clark, a
self-described "builder at heart," was at the wheel. Among Clark's goals was to help Petersen prepare Flexport for an IPO, something the company had discussed
doing within a two- to three-year window, according to a person familiar with the matter and documents viewed by CNBC. "There's a perfect complement of skill
sets," Petersen told Forbes in June 2022. "Mine are much more creative, zero-to-one founder time, and Dave is the supreme executor and a legend in the supply
chain world." Buying Deliverr was meant to be the first step in turning Flexport into a more full-scale logistics service for its customers.
</item 9>

<item 10>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Joe Manchin of West Virginia. He doesn't talk much about politics on social media or in interviews. Clark has donated to candidates on both sides of the aisle.
Upon his departure, The Wall Street Journal reported that he was considering running for governor of Texas, but two people familiar with his thinking say it's
not happening anytime soon. Flexport told CNBC that an employee's politics are not relevant in personnel decisions. "Ryan Petersen does not care at all about
anyone's political or personal affiliations. That is their business," the spokesperson said. "It is inappropriate for any employee to spend an excessive amount
of time during work hours on activities unrelated to their role." A person familiar with the female executive said her noncorporate endeavors were largely
related to charitable organizations. Clark has largely remained silent since he was forced to resign on Sept. 5, though in private he's expressed frustration at
how his former team was being treated by Flexport, according to people close to him.
</item 10>

<item 11>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
The source referred to the senior finance executive as a whistleblower because of the information he disclosed to Petersen about Clark. Documents seen by CNBC
and conversations with people with direct knowledge of the board meeting make it clear that there were no substantiated whistleblower actions or allegations of
financial impropriety. Flexport's spokesperson told CNBC in a statement: "There was no whistleblower nor was there any financial misconduct. Any allegations to
the contrary are completely false." On Sept. 15, shortly after CNBC spoke with the Petersen source, legal counsel for Clark sent a cease-and-desist letter to
Flexport. The letter, viewed by CNBC, instructed the company to preserve and retain all communications involving Clark's departure. The letter disputes the
existence of a whistleblower and lists specific allegations as false and defamatory, including Petersen's claims that Clark was an unfit CEO because he
overextended the company's lease obligations.
</item 11>

<item 12>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Flexport's event was underwhelming. In a conference room, about 50 people looked on as Sadrzadeh debuted Flexport's service and then introduced Petersen, who
spoke for roughly 20 minutes, according to Burak Yolga, co-founder of a digital freight forwarding company who was in attendance. "Flexport announced pretty
much the same thing that Amazon announced," Yolga said in an interview. He said he left after about a half-hour. The company paid rapper Nelly $150,000 to
perform at the event. But in the days leading up to the launch, Petersen opted to squash the performance because the optics were bad after his post about
rescinding job offers, a person familiar with the matter said. Despite canceling the event, Flexport still paid the artist. WATCH: Flexport CEO Ryan Petersen on
reinvesting profits
</item 12>

<item 13>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
A Flexport spokesperson rejected that characterization. "Ryan Petersen returned as CEO in order to restore Flexport's culture of customer engagement, and drive
the growth and cost discipline required to return the company to profitability," the spokesperson said in a statement.

Get IPO ready

Clark arrived last year as the perfect hire for a tech startup trying to disrupt the age-old logistics industry. He'd built Amazon's logistics unit into a
juggernaut that rivaled carriers like UPS and FedEx .

Ryan Petersen, chief executive officer of Flexport, participates in a panel discussion during the Milken Institute Global Conference in Beverly Hills,
California, U.S., on Wednesday, May 4, 2022. Bloomberg | Bloomberg | Getty Images

Since 2021, Petersen had been seeking a successor for Flexport's then-operating chief, Sanne Manders, in part to address what several ex-employees described as
lingering issues with the company's troubled billing processes. Fixing that was Clark's job.
</item 13>

<item 14>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Their perspectives have been corroborated by internal documents and communications reviewed by CNBC. Petersen has publicly said Clark overspent, overhired and
overpromised, something his allies echoed to CNBC. He burned through cash and kept Petersen in the dark about key financials and an ambitious expansion into
providing end-to-end supply chain tools for small and medium-sized businesses. People close to Petersen pointed to a number of previously unreported incidents
that eroded his confidence in Clark. But documents viewed by CNBC and sources close to Clark undermine those claims. They show that Clark, who arrived when the
company was struggling to bill customers and track containers, worked closely with the board and Petersen to implement decisions that Flexport now suggests were
ill-advised. Evidence to support Flexport's claims of financial mismanagement is lacking, raising questions about whether that narrative was put forward to
justify Clark's exit. A Flexport spokesperson rejected that characterization.
</item 14>

<item 15>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
For example, politics. Days after Clark was ousted, Petersen sent him a message — seen by CNBC — blasting one of his key female executives for wasting her days
at the company on "far left-wing political activism." The executive is a registered Republican. Stephens, the Founders Fund partner, also shared his contempt
for that executive weeks before Clark's departure, a person familiar with the board told CNBC. Stephens did not respond to CNBC's request for comment. Petersen
is also a venture partner at Founders Fund, the firm started by Peter Thiel, who was a prominent supporter of President Trump's 2016 campaign and more recently
bankrolled Senate candidates in Ohio and Arizona. Many of Thiel's closest confidantes at Founders Fund and elsewhere in the venture industry are outspoken
conservatives. Petersen's sole public political contribution in 2023 was to a Democratic political action committee associated with Sen. Joe Manchin of West
Virginia.
</item 15>

<item 16>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
The board was made up largely of investors who were betting on the founder. It included Founders Fund's Trae Stephens, who had helped start defense-tech firm
Anduril Industries, and Michael Ronen, who left SoftBank in 2020. Andreessen Horowitz was represented by Bob Swan, an operating partner at the firm and former
CEO of Intel .

Bob Swan, then-interim chief executive officer and chief financial officer of Intel Corp., reacts during the inauguration of the company's research and
development facility in Bengaluru, India, on November 15, 2018. Samyukta Lakshmi | Bloomberg | Getty Images

For much of the summer, Clark had pushed then-CFO Kenny Wagers and his financial planning and analysis team to realign Flexport's year-end and 18-month
forecasts, according to a person close to the situation. The reasons were obvious. At the beginning of 2022, it cost around $14,500 to move a single container
across the Pacific.
</item 16>

<item 17>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Many of his allies at Amazon who joined him at Flexport were summarily fired by Petersen shortly after his departure. On Sept. 13, Flexport's chief legal
counsel, Chris Ferro, contacted Clark. Ferro told him that his resignation a week prior had not been accepted, according to a person familiar with the
conversation. Instead, Ferro told Clark that Flexport's board met the day after Clark resigned and voted to fire him for cause, the person familiar said. Ferro
said the board minutes didn't yet reflect why Clark had been fired, the person said. Ferro allegedly told Clark that Flexport would be willing to give him a
block of 2 million shares — worth millions of dollars — if he signed a separation agreement that included nondisclosure and nondisparagement clauses. Clark
declined, the person said. Shortly after Flexport reached out with the offer, Clark took the stage at the same supply chain conference in Phoenix that Petersen
spoke at earlier in the day.
</item 17>

<item 18>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Clark and Petersen flew to Miami to meet with Shopify's leadership. As a transaction was nearing, Clark, who had a reputation as a deft negotiator, got Shopify,
which was already an investor in Flexport, to sweeten it with $40 million in cash and the framework for a $260 million convertible note that could help Flexport
on its path to an IPO, according to an internal document analyzing the deal. The sale would be announced alongside Shopify's first-quarter earnings report on
May 4. "We did not change the terms of a deal or rush it just to have it line up with an earnings call," Shopify said in a statement. With Flexport, "we are
tightly mission-aligned to ensure the success of our merchants, which is why we chose to deepen our partnership with them earlier this year." The night before
the announcement, Petersen appeared at a "Tech Talk" at Flexport's Bellevue, Washington, office to pitch the "Flexport vision" to hundreds of people.
</item 18>

<item 19>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
With Clark sitting a few feet away, Petersen struck a different tone. "I think we're going to look back and go, 'Wow I'd probably do that all over again because
of the progress that we've made,'" Petersen said, in an interview on stage. Doing it over again would seem to suggest hiring Clark wasn't a bad decision.
Petersen went even further, personally commending Clark for orchestrating the $1.3 billion purchase of Deliverr from Shopify , picking up supply chain
technology for last-mile deliveries. That deal was announced in May. "I'm very, very lucky because I wouldn't have had the courage to go and do that
acquisition, but I give all the credit in the world to Dave Clark," Petersen said. "There's no one probably in the world who would be better at running that
last-mile e-com fulfillment network. Personally, I don't have any experience and I would've been pretty intimidated to try and go pull that off."
</item 19>

<item 20>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
An attendee asked Petersen whether Flexport would ever get into last-mile logistics. Petersen paused, glanced at his watch, and said to keep an eye on the
morning news, according to a Flexport employee who witnessed the exchange and by a person who was told independently. The comment alarmed Clark and Flexport
executives, who were concerned that Petersen had disclosed material nonpublic information about a publicly traded company, according to people familiar with the
matter. Petersen didn't respond to calls or messages from CNBC, and the company declined to make him available for an interview. A Flexport spokesperson didn't
respond to CNBC's question about whether Petersen was aware of concerns about his statement at the event.

The 'whistleblower'

Clark's first quarterly board meeting as sole CEO was June 1. His second was Aug. 31, days before he was forced out. The board was made up largely of investors
who were betting on the founder.
</item 20>
=== END ITEM id=701fa73d7a06ad6a ===

=== ITEM id=5387c0dd34928a5b ===
Gold sentences and facts:
Sentence 0: One loss, and all this could unravel, and the Terps and Buckeyes still remain on the schedule.
  Fact 0.0: One loss could cause everything to unravel.
  Fact 0.1: The Terps and Buckeyes still remain on the schedule.
Sentence 1: The loss was also particularly crushing for a team that had won back-to-back games, with a pair of wild-card contenders in the Vikings and Packers losing this weekend.
  Fact 1.0: The loss was particularly crushing for a team that had won back-to-back games.
  Fact 1.1: The Vikings and Packers are wild-card contenders.
  Fact 1.2: The Vikings and Packers lost this weekend.

Retrieved items:
<item 1>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
When it mattered most, though, Fields was poised and sealed the Bears' first win over an NFC North opponent since 2021.

While Chicago's hopes are still extraordinarily distant at 4-8, the Vikings saw their playoff chances take a hit on Monday night. Minnesota (6-6) dropped to the
No. 7 seed in the NFC with the loss, with the Packers, Rams and Saints all just a half-game behind in the wild-card race. While a win would have put the Vikings
in position to compete for the division crown down the stretch, just holding onto a playoff spot will now be a battle for Kevin O'Connell's squad.

MORE: Latest updates on Justin Jefferson's return date

The Sporting News tracked live updates from the "Monday Night Football" game between the Bears and Vikings. Check out all of the key moments you might have
missed.

Bears vs.
</item 1>

<item 2>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Will the Harbaugh-Petitti battle lead to an unsettling end for Michigan? President Santa Ono and athletic director Warde Manuel have voiced their support for
Harbaugh, but that has been more about due process than admitting to any wrongdoing.

It has thrust the Wolverines – a talented team led by J.J. McCarthy, Blake Corum and a defense that allows 7.5 points per game – into a villain role, complete
with visits from Ric Flair. That only works when you are winning. One loss, and all this could unravel, and the Terps and Buckeyes still remain on the schedule.

Will a national championship outweigh the stain on their reputation? The answer is almost always yes for the fans, but the program might feel a different
long-term result.
</item 2>

<item 3>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Penn State-Ohio State (5.3), Colorado-Oregon (5.2) and Ohio State-Notre Dame (5.1) make up that list. Michigan-Penn State should join that list on Saturday, but
the intrigue around The Game this year could double all of those games.

Last year's matchup drew an 8.05 with 17.1 million viewers. Michigan won the last two meetings and has a chance to win three in a row in the rivalry for the
first time since 1995-97. Ohio State is No. 1 in the College Football Playoff rankings. Harbaugh (2-5) and Day (1-2) both have losing records in this rivalry
matchup, and the Big Ten East, CFP and perhaps national championship are on the line.

Will this game draw a 10 Nielsen rating and 20 million viewers? It's not out of the question, and there will be enough WWE-like promos leading up to this game
to get both fan-bases frothing.
</item 3>

<item 4>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
It will continue at least into the Big Ten championship game against No. 17 Iowa. You know that off-the-field story by now. That is the one where this team
continues to overcome obstacles – self-inflicted and otherwise. The on-field story is a withering march through the Big Ten toward a third straight College
Football Playoff berth.

It could have ended with Ohio State. Jim Harbaugh's three-game suspension from the Big Ten as a result of the illegal in-person scouting and sign-stealing
operation dominated headlines more than the Wolverines dominated opponents in the second half of the season. Ohio State had not lost three in a row to Michigan
since 1995-97.

The Buckeyes were due, right?

Michigan acting coach Sherrone Moore had other plans. He beat Ohio State coach Ryan Day. Cornerback Will Johnson set the tone by intercepting Ohio State
quarterback Kyle McCord with 7:32 left in the first quarter.
</item 4>

<item 5>
Browns survive Bears Hail Mary on wild, near-catch by Darnell Mooney: 'Damn near s— myself' (Sporting News, 2023-12-17T23:06:30+00:00)
The only two Chicago turnovers came on Fields' Hail Mary tries.

The loss was also particularly crushing for a team that had won back-to-back games, with a pair of wild-card contenders in the Vikings and Packers losing this
weekend. But dropping to 5-9 is a crushing blow to Chicago's playoff hopes and solidifies it will be another season of a sub-.500 record in the Windy City.
</item 5>

<item 6>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Marvin Harrison Jr. had five catches for 118 yards and a TD, but Michigan ran seven minutes off the clock after that with a field goal. That will be the other
point of criticism for Day and defensive coordinator Jim Knowles.

MORE: Will Texas A&M pursue Ryan Day?

Ohio State had one minute to score in the end, but Michigan safety Rod Moore, a Clayton, Ohio, product, came up with the game-sealing interception in yet
another recurring theme from the 1990s.

The Wolverines aren't just winning this game now. They expect to win this game. Just like last year, McCarthy and Corum took turns repeating the famous Kobe
Bryant mantra in the post-game press conference.

"The job is not finished," McCarthy said. "We've been here before."

"We've been going through things all year, so we know how to stick together and play for each other and always have our brother's back," Corum said.
</item 6>

<item 7>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
They have, and the last two years ended with victories in the Big Ten championship game before losses to Georgia and TCU in the CFP semifinals. The NCAA
investigation will continue, but if Saturday proved anything, the Wolverines will play out the rest of the season on their terms.

This Michigan story is far from over, and Harbaugh returns Monday.

Boom, indeed.
</item 7>

<item 8>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
6 and No. 7 seed for the Vikings. The ramifications could be much bigger than that, though. A loss would mean the Packers, Rams and Saints only trail Minnesota
by a half-game in the wild card race, while a win would keep the Vikings well within striking distance in the NFC North.

6:55 p.m. — D'Onta Foreman remains out for the Bears, along with CB Tyrique Stevenson.

6:40 p.m. — There's no understating the importance of these final six games for Justin Fields, who is fighting to prove he's the Bears' franchise quarterback.
Chicago has a strong chance of landing the No. 1 overall pick in April's draft, thanks to the Panthers' ugly season.

6:20 p.m. — The Vikings are officially without Justin Jefferson tonight, as they'll hold out their star receiver until they return from their bye in Week 14.

Vikings officially downgraded WR Justin Jefferson to out for tonight’s game vs. the Bears.
</item 8>

<item 9>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Was this old-school Big Ten football or Big Ten West football in disguise?

Michigan's defense clamped on Penn State quarterback Drew Allar (10 of 22, 70 yards, TD), and the Nittany Lions had one play of more than 20 yards. Corum closed
the drama with a 30-yard TD.

The same-old questions about Nittany Lions coach James Franklin in big games resurfaced, but those are back-page headlines in the Big Ten East race. The quirky
tiebreaker involving Big Ten West opponents? That's out the door. The winner-take-all showdown between Ohio State and Michigan? There are a full two weeks of
anticipation for that now.

Harbaugh reportedly watched the game from the team hotel, and now the leading piece of drama returns. Moore's postgame emotion was a headline, but there is a
reality that set in through a brutal watch of a second half.

McCarthy is a leader.
</item 9>

<item 10>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
I did this for you, for this university, the president, our AD. We've got the best players, best university, and the best alumni in the country. I love these
guys. These f------ guys right here. These guys right here. These guys did it."

MORE: Sherrone Moore gives tearful interview after Penn State win

Whoa, let's add the FCC standards to the Wolverines' list of potential violations. If Michigan (10-0, 7-0 Big Ten) was not the college football heel heading
into the final two weeks of the regular season, then they are public enemy No. 1 now. It might be “Michigan vs. Everybody,” and everybody has the same question.

Will Harbaugh be on the field before the end of the regular season?
</item 10>
=== END ITEM id=5387c0dd34928a5b ===
