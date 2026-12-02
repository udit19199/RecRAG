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

=== ITEM id=874d07bc0c0fd31e ===
Gold sentences and facts:
Sentence 0: When you earn points with the Fifth Third 1.67% Card, you can use them toward a statement credit on your card to offset your balance.
  Fact 0.0: When the user earns points with the Fifth Third 1.67% Card, the user can use them toward a statement credit on that card to offset the card balance.
Sentence 1: If you have the American Express Cash Magnet® card, you can redeem your cash back rewards for statement credits to your account.
  Fact 1.0: A person who has the American Express Cash Magnet® card can redeem cash back rewards for statement credits to the person's account.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
After that, your APR for those transactions and any other balance transfer requests, will be 19.24%–29.99% variable Cash advance: 29.99% Cash advance fee:
Either $10 or 5% of the amount of each cash advance, whichever is greater

29.99% Penalty: 29.99% variable, this APR may be applied to new transactions on your account if you make one or more late payments; or your payment is returned
by your bank

Annual fee: $0

Foreign transaction fee: 2.7% of each transaction after conversion to US dollars

Late payment fee: up to $40

Returned payment fee: up to $40

Whether you’re looking for a basic rewards credit card or want to take advantage of a low APR for a major purchase or balance transfer, the American Express
Cash Magnet® Card could be a worthwhile option for you.
</item 2>

<item 3>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Many cards require cardmembers to reach the spending threshold within three months, so unless you spend a significant amount of money each month with your card,
you’re unlikely to reach the spending requirement.

With the American Express Cash Magnet® card, you have six months to reach the spending threshold. Even if you only use the card for routine expenses, such as
utility bills, streaming services, gas for your car or groceries, you could likely reach the spending requirement within six months and earn the $200 cash back
bonus.

How to redeem American Express Cash Magnet® Card cash back rewards

If you have the American Express Cash Magnet® card, you can redeem your cash back rewards for statement credits to your account.

There is no minimum required to redeem rewards. Rewards will be in the form of a statement credit of $1 for every reward dollar you redeem. For example, if you
have 50.50 reward dollars, you can redeem those rewards for a $50.50 statement credit.
</item 3>

<item 4>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Income multipliers and principal protection are common features of equity-linked MLDs. In the former case, the MLDs can generate a return that is a multiple of
the underlying index’s return. This increases the likelihood of a higher overall return for a more minor market movement. The latter option safeguards the
principal (up to the face value of the debenture) in the event of an adverse market movement. This feature allows even investors with a moderate risk tolerance
to easily participate in the market.

From the discussion above, it is amply evident that HNIs have various alternative avenues to grow their wealth. The distinct value proposition of AIF, PMS, and
MLDs, with unique features, distinctive risk-return profiles, and low correlation with traditional asset classes, makes them genuinely deserving of a place in
the portfolio of every HNI. Before investing, investors should conduct thorough research to understand how these investment options work. It’s important to
consider the past track record and management team before making investment decisions.
</item 4>

<item 5>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
There are a few clues in HSF’s latest public statement to this end, perhaps including its rare – not to mention conspicuous – mention of HSM being
“majority-owned by funds managed and/or advised by Blackstone“.

In addition, today’s statement is also a clear signal from the HSF board that it has understandable concerns over the now-infamous ‘discount rate’ used by
Citrin Cooperman to value HSF’s portfolio (as MBW covered in depth through here).

Citrin Cooperman continues to stick to an 8.5% discount rate in its valuations, despite interest rate rises over the past 12-18 months – and has long refused to
move this 8.5% figure upwards to, say, 9% or 9.5%.

If Citrin Cooperman ever did raise this discount rate, the independent valuation of Hipgnosis Songs Fund’s portfolio would, in turn, instantly fall.
</item 5>

<item 6>
Vermont Sportsbook Promos and Sports Betting Launch News (Sporting News, 2023-09-26T22:53:28+00:00)
Winning wagers with Bonus Bets award the winnings only and not the bet amounts.

FanDuel Sportsbook welcome offer pros and cons

Pros

Unlike other offers, you don’t have to risk much of your own money to receive the bonus — just $5 to get $200 in Bonus Bets

Also unlike other offers, it doesn’t matter if your initial wager wins or loses, you get the bonus either way

You don’t have to use your Bonus Bets all at once (unless you want to), as you can divide up how you use the Bonus Bets any way you like

Cons

You can’t just withdraw the Bonus Bets, but you have to wager them

You only have a week to use all $200 of your Bonus Bets

If you win with Bonus Bets, you only get the winnings and not the wager amounts back

What is the welcome offer at FanDuel Sportsbook VT?

Those signing up at FanDuel Sportsbook Vermont by Jan.
</item 6>

<item 7>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Is Delta SkyMiles Gold Card hard to get?

Cardholders should aim for a ‘good’ FICO credit score of 690 or better to qualify for the Delta SkyMiles Gold Card, though card issuers look at other factors
like income, too.

Please note that card details are accurate as of the publish date, but are subject to change at any time at the discretion of the issuer. Please contact the
card issuer to verify rates, fees, and benefits before applying.

Terms apply to American Express benefits and offers. Enrollment may be required for select American Express benefits and offers. Visit americanexpress.com to
learn more.

Eligibility and Benefit level varies by Card. Terms, Conditions, and Limitations Apply. Please visit americanexpress.com/benefitsguide for more details.
Underwritten by Amex Assurance Company.
</item 7>

<item 8>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
When other assets get more attractive one must assess scope for valuation change in equities as well. For example, interest rates and bond yields in many
developed markets, including the US, are at their highest levels since 2007. This means investors may have to assess current valuations not just against last 10
years’ valuations, but of prior periods as well.

Why? Near zero interest rates and low bond yields made stocks with earnings yield of mere 1-2 per cent attractive for an FPI — for example stocks such as Asian
Paints, Nestle India and ABB India which today trade at PE of 65, 83 and 85 times respectively. This implies earnings yield of 1.5 per cent for Asian Paints and
1.2 per cent for Nestle and ABB. Such earnings yields of these stocks were fine for FPIs to hold when compared to zero interest income in their domestic market.
But now, with US bond yields offering 5 per cent, these may not be so attractive even when considering the growth prospects.
</item 8>

<item 9>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Our take: If you’re a small business owner who flies with Delta regularly and wants to score a solid welcome bonus, consider the Delta SkyMiles® Gold Business
American Express Card. This card has a welcome bonus of up to 75,000 miles and perks like free checked bags and priority boarding with a $0 intro annual fee for
the first year (then $99).

Pros Free checked bag free on Delta flights

Generous welcome bonus of 75,000 miles

No foreign transaction fees Cons No lounge access

$99 annual fee ($0 intro fee for the first year)

To view rates and fees of the Delta SkyMiles® Gold Business American Express Card, see this page.
</item 9>

<item 10>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Please note that card details are accurate as of the publish date, but are subject to change at any time at the discretion of the issuer. Please contact the
card issuer to verify rates, fees, and benefits before applying.
</item 10>

<item 11>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
0% introductory APR with balance transfers for the first 12 billing cycles after account opening. (After that, your APR will be 20.74%–29.99% based on your
creditworthiness.)
</item 11>

<item 12>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Enterprise value multiples

Enterprise value refers to total value of a company/business. This total value as perceived by the market is represented by the sum of its market cap + net debt
(includes minority interest). What works in the case of EV is that it helps in doing a capital-agnostic analysis of a company. Whether a company is funded only
with equity, or a combination of equity and debt, the total value of the business is the same. Sources of funding don’t matter.

Using EV, the value of equity (share price) is derived from the value of the business. Since the capital structure of companies varies significantly, an EV
approach enables valuing them on similar terms. One can arrive at the value of the business first and then subtract net debt, to arrive at the equity value. The
advantage with EV-based metrics is that you have more options to value a company.

Bear in mind, valuation accuracy is better the lower down the P&L and cash flow statement one can get to.
</item 12>

<item 13>
Best sports betting promo codes for college basketball: Claim $5,000+ in bonuses from Caesars Sportsbook, BetMGM, Bet365, FanDuel, DraftKings, BetRivers
(Sporting News, 2023-11-29T21:00:04+00:00)
Start by clicking on our exclusive DraftKings promo code link

Register as a new user by supplying personal info including your name, email, last four of your SSN#, and mailing address

Deposit $5 to activate $50 bonus bet

Bet $5 and Get $150 in bonus bets

To max out DraftKings' deposit match at $1,000, make a minimum deposit of $5,000 and meet the 25X playthrough requirement.

Claim here: DraftKings promo code for $1,200 in bonus bets

BetRivers promo code SPORTSRIV unlocks 2nd chance bet for CBK games including Duke vs. Arkansas

The BetRivers promo code SPORTSRIV gives new users a 2nd chance bet up to $500 depending on your state.

If your first bet settles as a loss, BetRivers will refund your account in bonus bets.
</item 13>

<item 14>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Not to mention this line in various HSF company reports to date: “The [HSF] Board is ultimately and solely responsible for overseeing the valuation of the
Company’s investments in music catalogues and has appointed [Citrin Cooperman] to perform this specialist work.”

WHAT’S really going on?

It’s a fair bet that Hipgnosis Songs Fund’s board – which last week appointed activist investor Christopher Mills as a non-exec Director – is making something
of a ‘hidden’ statement to shareholders with today’s announcement.

It may be a coded attempt by HSF’s board to gnash teeth towards HSM/Mercuriadis’ ‘call option’ – which, as MBW has pointed out before, leaves the exec with the
exclusive power to sweep in and acquire HSF’s portfolio under several different circumstances.
</item 14>

<item 15>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
All you’ve got to do is use the card to pay your monthly phone bill. This is excellent for a no annual fee credit card. Contactless payments: You can use your
card touch-free with eligible credit card terminals. You can add the card to Apple Pay, Google Pay, and Samsung Pay.

You can use your card touch-free with eligible credit card terminals. You can add the card to Apple Pay, Google Pay, and Samsung Pay. Easily lock your card: The
Fifth Third mobile app allows you to effectively activate and deactivate your credit card at will, similar to flipping a switch. For example, if your card goes
missing, you can immediately lock the card until you find it.

The Fifth Third mobile app allows you to effectively activate and deactivate your credit card at will, similar to flipping a switch. For example, if your card
goes missing, you can immediately lock the card until you find it.
</item 15>

<item 16>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
"We have the right level of redundancies and business continuity plans in place around the world," Hollenbeck said. "So we're okay."
</item 16>

<item 17>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta SkyMiles Gold Business Card Highlights

Card Type: Airline

Welcome bonus: 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your first 6 months

75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your first 6 months Annual fee: $0 intro annual fee for the first year (then $99)

$0 intro annual fee for the first year (then $99) Rewards: 2x miles on purchases made directly with Delta, 2x miles on U.S. purchases for advertising in select
media, 2x miles on U.S. shipping purchases, 2x miles on dining at restaurants, 1x mile on every eligible dollar spent on other purchases

With the Delta SkyMiles® Gold Business American Express Card, cardholders who frequently fly with Delta can reduce travel costs and upgrade their travel
experience.
</item 17>

<item 18>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta has more than 20 airline partners, so cardholders can book through airlines like Air France and Virgin Atlantic—though the 15% discount only applies to
Delta and Delta Connection® flights.

This discount is a reason to hold onto the card long-term as you could save thousands of miles over the course of a year if you are a heavy Delta user. The best
bargains on award flights are found through Delta SkyMiles Award Deals. Recent deals from Seattle (SEA) have included Chicago (ORD) for 8,000 miles or Auckland,
New Zealand (AKL) for 64,000 one way in economy plus taxes and fees. Flash sales come and go so it’s a good idea to keep an eye on the site.

Other options include booking travel through Delta Vacations, using miles for upgrades or even buying champagne at the Delta Sky Club. That said, your best
value will most likely be on award tickets.
</item 18>

<item 19>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Depending on specific cases, you can use further variations to pick stocks. For example, during the 2003-2007 bull market, many textile stocks, for instance,
Bombay Dyeing, turned out to be multibaggers. Was their textile business booming? Not really. But the stocks were zooming because there was real estate boom and
many textile mills had manufacturing facilities in prime real estate locations. So the markets started to factor value of the company based on market value of
their land. In such a case you can deviate from Price/Book multiple to price/market value of net assets (assets – net debt).

Similar is the case with holding companies. If you think there is a reasonable case for underlying value of assets to be unlocked and Holdco discount to shrink,
like it has happened in bank holding companies in the last 2-3 years, then there is a case to move beyond book value to market value.

Enterprise value multiples

Enterprise value refers to total value of a company/business.
</item 19>

<item 20>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
In response, Hipgnosis Song Management issued its own statement today: “Hipgnosis Song Management has fulfilled its duties to [HSF] with respect to both the
independent valuation and preparation of the interim results in a timely and efficient manner.

“Notwithstanding the Board’s decision to delay publication of the interim financial statements, [we] will continue to work in a constructive manner to support
the interests of the Company and its shareholders.”

The oddest thing about all of this? Citrin Cooperman’s valuation of Hipgnosis Songs Fund is, according to HSF’s own company documentation, appointed and
overseen… by the HSF board.

See this line, in every annual and interim report from HSF so far (bolding MBW’s own): “Portfolio Independent Valuer… Citrin Cooperman Advisors LLC, formerly
Massarsky Consulting, Inc., [is] appointed by the Board to independently value the Company’s Catalogues within the Portfolio.”
</item 20>

<item 21>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Statement credits will be applied to your account within three days, but statement credits cannot be used toward the minimum amount due. Unless the statement
credit reduces your balance to $0, you’re still required to make the minimum payment.

Additional benefits

Compared to the benefits of other credit cards, the American Express Cash Magnet® Card is more limited. However, it does offer the following perks:

American Express Experiences: With American Express Experiences, you get access to exclusive ticket pre-sales and cardmember-only events. Events include major
Broadway shows, concerts, and sport competitions.

With American Express Experiences, you get access to exclusive ticket pre-sales and cardmember-only events. Events include major Broadway shows, concerts, and
sport competitions. Car rental loss and damage insurance: When you use the Amex Cash Magnet Card to pay for your entire car rental cost and decline the rental
company’s collision damage waiver, you automatically receive secondary coverage against damage or theft of the rental vehicle.
</item 21>

<item 22>
Best sports betting promo codes for college basketball: Claim $5,000+ in bonuses from Caesars Sportsbook, BetMGM, Bet365, FanDuel, DraftKings, BetRivers
(Sporting News, 2023-11-29T21:00:04+00:00)
Bet CBK games here: $1,550 in bonus bets with BetMGM bonus code TSN50

Bet365 bonus code TSNCO for First Bet Safety Net up to $1,000 or Bet $5, Get $150 in bonus bets for ACC-SEC Challenge games

New customers at Bet365 have their choice of promo offers when using Bet365 bonus code TSNCO. The First Bet Safety Net protects your initial wager up to $1,000!

You can also choose the Bet $5, Get $150 in bonus bets offer. Both of these promos can be used to bet on any CBK games including tonight's ACC-SEC Challenge
matchups!

Use Bet365 bonus code VATSN in Virginia or NJTSN in New Jersey.
</item 22>

<item 23>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
That price, according to HSF’s board, represented a 14.2% discount on Citrin Cooperman’s valuation of this portfolio as of September 30 (something we’ll come
back to).

As part of its announcement this morning, the HSF board took something of a swipe at its investment adviser, Merck Mercuriadis‘ Hipgnosis Song Management.

After seeing Citrin Cooperman’s latest valuation and believing it to be too high, said HSF, it then “sought advice from Hipgnosis Song Management… which is
majority owned by funds managed and/or advised by Blackstone, on their opinion on the independent valuer’s valuation.”

HSF’s board added: “Hipgnosis Song Management… eventually provided an opinion, which was heavily caveated, such that the Board has concerns as to the valuation
of the Company’s assets in its interim results.”
</item 23>

<item 24>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Welcome back to The Interchange, where we take a look at the hottest fintech news of the previous week. If you want to receive The Interchange directly in your
inbox every Sunday, head here to sign up! After a bit of a quiet period, things in the world of fintech picked up in a big way this past week. We wrote about
some notable fundraises, how PayPal was hit with an antitrust lawsuit, how Bolt is trying to move on after an SEC probe, and much more.

Rainforest takes on the bigger players

It’s not every day that we’re pitched companies that feel like they are taking on bigger players in a really meaningful way. This past week, I wrote about
Rainforest, an Atlanta-based startup that is taking on incumbents such as Fiserv and FIS, as well as trying to take market share from other fintechs such as
Stripe with its offering. Rainforest works with software companies to help them embed financial services and payments into their platforms.
</item 24>

<item 25>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Google is now making it the default sign-in method for all users.

2 sec, let me text you some cash: When questioned about Mastercard’s prospects in emerging markets such as India, Mastercard’s CFO Sachin Mehra praised UPI for
helping with digitization but voiced reservations about its commercial sustainability, saying it is an “incredibly painful experience” for ecosystem
participants.

Bravely browsing — or searching — for a new job . . . : Brave Software, the maker of Brave Browser and Search, confirmed that it has laid off 9% of its
workforce across departments.
</item 25>

<item 26>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
You’ll also earn $200 after spending $500 in the first 3 months from account opening. The card even offers six months of free Uber One membership through Nov.
14, 2024 (otherwise $9.99 per month).

Citi® Double Cash Card vs. Fifth Third 1.67% Cash/Back Card

The no annual fee earns 1% back when you make a purchase and 1% back when you pay off that purchase. That’s 2% everywhere, which is notably higher than the
Fifth Third 1.67% Card.

The card doesn’t earn a welcome bonus. And its benefits are comparatively slim. For example, it doesn’t waive foreign transaction fees and it doesn’t offer cell
phone insurance. If the extra 0.33% in earnings doesn’t offset these shortcomings, the Fifth Third 1.67% Card is likely your better option.
</item 26>

<item 27>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Why we like this card: The Fifth Third 1.67% Cash/Back Card has one of the simplest rewards structures you’ll find on a card. Not only does it earn easy-to-use
cash back (at an abnormally high rate), but its redemption options are equally straightforward.

Pros Unlimited 1.67% return rate on all purchases

Simple rewards structure

$0 annual fee Cons No welcome offer

No bonus spending categories

You must already be a Fifth Third customer to qualify

Fifth Third 1.67% Cash/Back Card: Overview

APR:

Intro: 0% introductory APR with balance transfers for the first 12 billing cycles after account opening. (After that, your APR will be 20.74%–29.99% based on
your creditworthiness.)

0% introductory APR with balance transfers for the first 12 billing cycles after account opening.
</item 27>

<item 28>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
Wells Fargo also loosened its rules without getting rid of the fees entirely, affording customers a 24-hour grace period to pay back any overdrafted accounts.
Meanwhile, Bank of America cut its overdraft fees from $35 to $10.
</item 28>

<item 29>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Those privileges ultimately resulted in Alameda owing FTX $8 billion worth of customer deposits. "We gave special privileges on FTX that gave unlimited
withdrawals on the platform to Alameda," Wang said. Alameda was allowed to withdraw and transfer those funds and had a $65 billion line of credit. "When
customers deposited USD, it went to Alameda," he said. "It existed in the computer code. Alameda could have negative balances and unlimited withdrawals." That
"bug" in the code was written by Nishad Singh, who was FTX's director of engineering, and reviewed by Wang. Bankman-Fried was calling the shots, Wang said. Wang
also told the court about a $1 million personal loan he received and a $200 million to $300 million loan in his name from Alameda that was never deposited into
his account, but rather was used to make investments into other companies on behalf of FTX.
</item 29>

<item 30>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
While Indian interest rates were always higher, investors in equities benefited from the global investors’ hunger for yields. That advantage is diminishing
today. This is not a recommendation on the stocks, but pointers on factors to consider to make your relative valuation process more foolproof.

With discipline and experience, the process will keep getting better.
</item 30>

<item 31>
Best sports betting promo codes for college basketball: Claim $5,000+ in bonuses from Caesars Sportsbook, BetMGM, Bet365, FanDuel, DraftKings, BetRivers
(Sporting News, 2023-11-29T21:00:04+00:00)
Use Bet365 bonus code VATSN in Virginia or NJTSN in New Jersey.

Claim here: Bet365 bonus code TSNCO for promo of your choice

FanDuel promo code for Bet any $5 moneyline, Get $150 in bonus bets if your team wins in CBK game

FanDuel has a new offer when using our exclusive FanDuel promo code link. Bet $5 on any moneyline, and Get $150 in bonus bets if your team wins!

It's important to note that there are no odds restrictions, so it'd be prudent to bet a big favorite over an outmatched underdog on the CBK schedule. You need
to win the wager to receive $150 in bonus bets.
</item 31>

<item 32>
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
</item 32>

<item 33>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 33>

<item 34>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Frequently asked questions

Is the Fifth Third 1.67% Cash/Back Card worth it?

The Fifth Third 1.67% Card is worth it for anyone who values simplicity above all else. It’s got a solid return rate for all purchases—and because it doesn’t
incur an annual fee, you’re guaranteed to make a profit (as long as you stay away from other fees like APR and cash advances).

How does a Fifth Third cash back card work?

The Fifth Third 1.67% Cash/Back Card offers a fixed 1.67% return for all purchases. You can redeem them as a direct deposit into your Fifth Third checking or
savings account, or you can request that a statement credit be applied to your card.

What is the APR for the Fifth Third 1.67% Card?

The Fifth Third 1.67% Card comes with a 20.74%–29.99% variable APR.
</item 34>

<item 35>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
(MRK), Bristol-Myers Squibb (BMY), Mastercard (MA), Southwest Airlines (LUV), Newmont Corporation (NEM), United Parcel Service (UPS), Comcast Corporation
(CMCSA), Honeywell International (HON), Chipotle Mexican Grill (CMG), United States Steel Corporation (X), Royal Caribbean Cruises (RCL), Northrop Grumman
Corporation (NOC), International Paper Company (IP), Boston Scientific Corporation (BSX), Capital One Financial (COF), L3Harris Technologies (LHX), Peabody
Energy (BTU), Hertz Global Holdings (HTZ), The Hershey Company (HSY), PG&E Corporation (PCG), Hasbro (HAS), FirstEnergy (FE), Harley-Davidson (HOG), W.W.
Grainger (GWW) and more.

Friday, October 27

Oil giants Chevron (CVX) and Exxon Mobil (XOM) are set to announce their Q3 earnings before the market opens on Friday.
</item 35>

<item 36>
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
</item 36>

<item 37>
Best sports betting promo codes for college basketball: Claim $5,000+ in bonuses from Caesars Sportsbook, BetMGM, Bet365, FanDuel, DraftKings, BetRivers
(Sporting News, 2023-11-29T21:00:04+00:00)
DraftKings | BetMGM vs. FanDuel | Caesars vs. BetMGM
</item 37>

<item 38>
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
</item 38>

<item 39>
Coinbase rallies more than 60% in same month that FTX and Binance founders brace for prison (Cnbc | World Business News Leader, 2023-11-30T21:08:00+00:00)
U.S. regulators are expected to soon approve the first U.S. spot bitcoin exchange-traded funds, which would allow investors to buy into digital currency
directly through the same mechanism they use to buy stock and bond ETFs. Top asset managers, including BlackRock , WisdomTree and Invesco, have filed
applications with the SEC. Regulatory approval would open up many more avenues for people to buy bitcoin. While Coinbase allows investors to buy a variety of
cryptocurrencies, bitcoin accounted for 38% of transaction volume in the third quarter and almost the same percentage of revenue. For casual investors who just
want some exposure to bitcoin, there will potentially be additional ways to buy, including through their primary online brokerage. JPMorgan Chase analysts wrote
last week that crypto ETFs would likely be good for Coinbase in the short term but more problematic as time passes. The initial boost would come from custody
revenue tied to the ETFs.
</item 39>

<item 40>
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
</item 40>

<item 41>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
A Final thought…

As mentioned in the opening sentence of this article, there is plenty of drama surrounding HSF right now – from the ‘discontinuation vote’ we saw at the company
in October, through to a recent lawsuit launched against Hipgnosis Songs Fund by a former business partner of Merck Mercuriadis.

Yet, amongst all of the noise, what will likely most interest HSF’s investors (including the likes of Investec Wealth & Investment, Aviva Investors, and
BlackRock) is the ongoing underlying commercial performance of the firm’s copyrights.

How are Hipgnosis Songs Fund’s assets performing vs. the market? How is the company’s ‘premium-only’ acquisition strategy holding up against its promise of
growth “uncorrelated” to other industries? And what does all of this suggest about the ongoing growth potential of the HSF portfolio vs. the multiples that
Merck Mercuriadis paid to acquire it?
</item 41>

<item 42>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
FTX was no Ponzi scheme. It was a “very innovative, successful company.” And the business practices between the two were reasonable, he argued, claiming that
Alameda acted legally as an FTX customer, payment processor, and market maker, or financial entity that acts as a trading partner for customers looking to buy
and sell cryptocurrencies.

In an analogy he employed throughout his opening statement, he said that “working at a startup is like building a plane as you’re flying it” and that businesses
sometimes fail. In fact, he specifically pointed the finger at Ellison, the former CEO of Alameda, who, he said, did not adequately protect her hedge fund from
the inherent risk of the crypto markets.

When the walls came closing in and the aforementioned plane approached the “eye of the storm,” Bankman-Fried did not act like someone who was guilty. Rather, he
was willing to give up his personal wealth to make customers whole, Cohen argued.
</item 42>

<item 43>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
Folks liked that you can sync all your accounts and cards, that it’s an independent app you pay for instead of being bombarded by ads and credit card deals, and
that it has a specific set of principles and systems you can just pick up and start using.

YNAB, which stands for You Need A Budget, was the overwhelming most popular recommendation I got this week. Folks liked that you can sync all your accounts and
cards, that it’s an independent app you pay for instead of being bombarded by ads and credit card deals, and that it has a specific set of principles and
systems you can just pick up and start using. Copilot is the other go-to. Copilot is much more polished than YNAB, and people love the app’s design, its dataviz
tools, and just how easy it is to interact with. It’s only for iOS and Mac, which is unfortunate, but as finance apps go, it seems to be unbeatably fun to use.
</item 43>

<item 44>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Why we like this card: It offers a flat cash back rate on all purchases, so you don’t have to worry about the hassle of keeping track of and activating bonus
spending categories. So this card is ideal for those looking for a basic rewards card without annual fees.

Pros No annual fee

Flat cash back rate

Attainable new-cardmember bonus Cons Charges foreign transaction fees

Limited redemption options

Few card benefits

American Express Cash Magnet® Card: Overview

Intro APR: 0% for the first 15 months from the date of account opening. After that, your APR will be 19.24%–29.99% variable

APR

Purchase: 19.24%–29.99% variable

19.24%–29.99% variable Balance transfer: 0%, APR for the first 15 months from the date of account opening on balance transfers requested within 60 days of
account opening.
</item 44>

<item 45>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Is the Delta SkyMiles Gold Business Card right for you?

The Delta SkyMiles® Gold Business American Express Card is best for business owners who plan to fly with Delta frequently. Many of the card’s perks can be used
specifically on Delta flights. It’s a good card to hold on to long-term for the perks and discounts even if your spending is best put on another business card.

Frequently asked questions

Is the Delta SkyMiles Gold Business American Express card worth it?

The $99 annual fee on the Delta SkyMiles Gold Business American Express card may be worth it for business owners who frequently travel with Delta. The card
offers perks like a free checked bag that could easily cover the annual fee.

How much is the Delta Gold Business Card annual fee?

The Delta Gold Business card has a $99 annual fee, but there’s a $0 intro fee for the first year.

Is Delta SkyMiles Gold Card hard to get?
</item 45>

<item 46>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio
headsets on Delta flights. Baggage insurance. Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance
coverage—which kicks in if your baggage is stolen, lost, or damaged.

Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance coverage—which kicks in if your baggage is
stolen, lost, or damaged. Car Rental Loss and Damage Insurance. A cardholder can get damage and theft insurance on their car rental. Cardholders must use their
card to book the rental and decline the collision damage waiver at the agency to receive it.
</item 46>

<item 47>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Worth remembering: The HSF board has known about Citrin Cooperman’s latest valuation (as of September 30) for at least the past eight days.

We know this because, as mentioned, on December 11, HSF announced that the $23.1 million price of an agreed HSF ‘non-core’ asset sale represented a 14.2%
discount vs. Citrin Cooperman’s latest valuation of the portfolio (i.e. the HSF board had seen this latest valuation).

Yet it took until today (December 19) for HSF to alert its investors to its dissatisfaction with this valuation.

WHAT does JP Morgan make of it all?

One of the closest watchers of Hipgnosis Songs Fund in recent years has been JP Morgan and its analyst Christopher Brown.
</item 47>

<item 48>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Mastercard ID Theft Protection: Mastercard will monitor the internet (including the dark and deep web) to find any of your sensitive information, including
compromised credentials. This is a benefit that all Mastercard credit cards customers have.

Is the Fifth Third 1.67% Cash/Back Card right for you?

It’s true: Many other credit card rewards programs have a higher potential value than the Fifth Third 1.67% Card. Earning airline miles, hotel points, or
transferable rewards that can be converted to travel loyalty programs can literally be worth exponentially more. The caveat is that these programs take a lot of
research and experimentation to maximize.

The Fifth Third 1.67% Card is for those who don’t have a master’s degree in credit card rewards—and aren’t interested in putting in the effort. With this card,
you can guarantee that you’ll get a solid return every time you swipe the card.
</item 48>

<item 49>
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
</item 49>

<item 50>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
got some love, too. The manual way can be the way… but it’s more work. Some of you love having custom-built systems that you can tend to for a few minutes a
week, and there’s certainly no beating “it’s just a file on your computer that you own.” But almost everyone who recommended this strategy also said it’s a lot
of work and can be too easy to give up on.

Some of you love having custom-built systems that you can tend to for a few minutes a week, and there’s certainly no beating “it’s just a file on your computer
that you own.” But almost everyone who recommended this strategy also said it’s a lot of work and can be too easy to give up on. Or maybe just use your bank. A
lot of banks now offer budget tools from right within your banking app, so you can manage your money right next to where it lives. (I hear good things about
SoFi’s features on this front.)
</item 50>

<item 51>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Is the American Express Cash Magnet® Card right for you?

The American Express Cash Magnet® Card is best for those who are looking for a simple and easy-to-use card they can use for all of their purchases. With no
annual fee and 1.5% cash back on every purchase, it’s a no-frills, no-hassle addition to your wallet.

But if you love to travel, you’ll likely need another credit card. Other options offer more comprehensive travel benefits, such as reimbursing you for TSA
PreCheck fees or travel interruption/cancellation insurance, and you can find other cards that don’t charge foreign transaction fees.

Credit cards similar to American Express Cash Magnet® Card

If the American Express Cash Magnet® Card isn’t the best choice for you, consider these alternatives:

Amex Blue Cash Everyday vs. ​​American Express Cash Magnet® Card

The Blue Cash Everyday® Card from American Express is similar to the American Express Cash Magnet® Card in its fees and APR offers, but it has a different
rewards structure.
</item 51>

<item 52>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Founded in 2022, the startup has seen impressive growth in a short period of time, securing client commitments representing more than $500 million in
processing, with much of the volume guaranteed.

Silver believes the company’s exclusive focus on software companies only gives it an edge.

“None of the modern processors were built specifically for software platforms. Most of them were built directly for merchants, and they’ve all had to retrofit
their platforms even to accommodate basic payment processing and reporting functions for software companies,” he told TechCrunch.

As such, the startup is capturing volume as software platforms migrate from legacy processors such as Fiserv and FIS. As that happens, it competes against
companies like Stripe (and its Connect product) to embed financial services and payments.

Nik Milanović of The Fintech Fund posted on X that he believes that one of the biggest stories of the next decade will be about Stripe, “which looks invincible
from the outside, losing market share to nimble competitors.”
</item 52>

<item 53>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
There are no catches (except perhaps the fact that you must have a Fifth Third checking or savings account to qualify).

Credit cards similar to Fifth Third 1.67% Cash/Back Card

There are plenty of other cash back credit cards that can compete with the Fifth Third 1.67% Card, many of which don’t require you to have a previous
relationship with the bank to secure an approval. Here are some of the best credit cards to consider if the Fifth Third 1.67% Card just isn’t doing it for you.

Capital One Quicksilver Cash Rewards Credit Card vs. Fifth Third 1.67% Cash/Back Card

The no annual fee offers an unlimited 1.5% cash back return. This is slightly below the Fifth Third 1.67% Card, but it makes up for the deficit in other ways.

For example, you’ll earn 5% cash back on hotels and rental cars booked through Capital One Travel.
</item 53>

<item 54>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
It’s got a fixed 1.67% earning rate on all purchases with the option to redeem for either a direct deposit or a statement credit on your card. This super-simple
approach may be a big draw for some—but it can be a deterrent for others. Its one-dimensional approach means that it’s impossible to get outsized value for your
rewards.

Many credit cards tack on up to 3% of your total overseas spending. The Fifth Third 1.67% Card waives these foreign transaction fees, so it’s a good companion
for international trips. It also doesn’t charge an annual fee, which means it can continue to benefit your credit profile even if your credit card strategy
evolves away from using the card regularly. A big factor that makes up your credit score is “length of credit history,” which is determined by the average age
of your accounts.
</item 54>

<item 55>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Retailer memberships will pay for themselves (eventually)

To get early access to Black Friday and Cyber Monday deals — or to get access at all — some retailers offer memberships. Most are familiar with Amazon Prime,
which offers a free 30-day trial and unlocks special prices on top of free shipping and other perks, but there are others. Costco is another popular example
that’s been around for a while. Its $60 membership pays for itself quickly with holiday purchases, especially if you buy food products in bulk (this is outside
of Polygon’s purview, but you cannot beat its deal on Kerrygold butter).

Walmart Plus costs $99 per year ($50 for a limited time), and serves as a ticket to get in on deals before other Walmart shoppers, plus other perks. Note: You
won’t get early access to deals with its free 30-day trial; you must be a paid member to earn access, so hit “Skip trial for Early Access” when signing up.
</item 55>

<item 56>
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
</item 56>

<item 57>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Purchase: 20.74%–29.99% variable

20.74%–29.99% variable Balance transfer: 20.74%–29.99% variable (plus a fee of $5 or 4% of the transferred amount, whichever is greater)

20.74%–29.99% variable (plus a fee of $5 or 4% of the transferred amount, whichever is greater) Cash advance: 29.99% (plus $10 or 5% of the amount of your
advance, whichever is greater)

Annual fee: $0

Foreign transaction fee: $0

Convenience check fee: Either $5 or 4% of the amount of each check, whichever is greater

Late payment fee: Up to $40

Minimum interest charged: $1.50

The Fifth Third 1.67% Cash/Back Card is a mostly vanilla cash back credit card.
</item 57>

<item 58>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Unique in its approach, this program allows users to earn points as they place bets on sports.

What makes it particularly appealing is the flexibility: accumulated points can be utilized on BetRivers' online casino

Dedicated promotions are a hallmark of BetRivers, and their engagement with NBA fans is evident. A past promotion, dubbed "NBA Wednesdays," allowed users to
wager up to $25 on any NBA game scheduled on a Wednesday.

The sweetener? A 20% profit boost if the bet was successful. New accounts typically can claim a second-chance bet that could reach up to $500, although this
amount might differ based on the state.

How to sign up with a sportsbook and bet on the NBA online

You must open an account to bet on basketball at the top NBA betting sites. The good news is it is easy, quick, and free.

You can sign up and start betting using a laptop, phone or tablet.
</item 58>

<item 59>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
The only transactions you won’t earn rewards on are the following:

Balance transfers

Cash advances

Purchases of traveler’s checks

Purchases of prepaid cards or reloading card balances

Person-to-person transfers, such as Venmo transactions

One important thing to note: American Express doesn’t allow cardholders to earn rewards during a billing period if the cardmember hasn’t paid the minimum
payment due by the due date.

Does American Express Cash Magnet® Card offer a new customer bonus?

If you are a new customer, you can qualify for a $200 statement credit if you spend $2,000 in the first 6 months of card ownership. Once you’ve reached the
spending threshold, American Express will credit the $200 to your account as a statement credit. However, it can take eight to 12 weeks after reaching the
spending requirement to receive the credit.

The bonus on the American Express Cash Magnet® card is relatively low—it’s possible to find cards without annual fees that offer higher bonus amounts—but the
bonus offer gives customers more time to reach the spending threshold.
</item 59>

<item 60>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
More here.

As reported by Manish Singh, “Indian unicorn fintech Slice is merging with North East Small Finance Bank after receiving the approval from the central bank, in
an extremely rare feat that has eluded many tech giants, top financial startups and tycoons for decades. Slice — which earlier offered credit card–like cards
and at peak issued over 400,000 cards in a month, more than any other fintech or bank — said the merger with the Guwahati-headquartered bank will allow the
combined entity to better serve their shared mission and reach more consumers who currently lack access to basic banking services.” More here.

“CRED grew its operating revenue by a staggering 255% to $168.1 million in the financial year ending March as the fintech startup, which garners an unusually
high level of attention, finds rising adoption of its lending and commerce offerings among India’s affluent individuals.
</item 60>

<item 61>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
The Fifth Third 1.67% Card doesn’t currently offer a welcome bonus to new members.

How to redeem Fifth Third 1.67% Cash/Back Card rewards

When it comes to using your rewards, the Fifth Third 1.67% Card doesn’t have many tricks up its sleeve.

Statement credit

When you earn points with the Fifth Third 1.67% Card, you can use them toward a statement credit on your card to offset your balance. You can do this
immediately after the rewards are posted to your account.

Many cash back credit cards require you to earn a specific amount before you’re eligible to redeem them ($25 is a common threshold). This card does not.

Direct deposit

Alternatively, you can request a direct deposit into your Fifth Third checking or savings account if you don’t currently have a balance on your credit card, or
if you’d like to use your funds in some way other than lowering your credit card debt.
</item 61>

<item 62>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
If you can’t pay your balance in full every month, it’s important that you understand when you payment is due and have a plan to avoid paying a lot of interest.

If you’re planning to use “ buy now, pay later services ”, it’s best to be very intentional, Alev said.

“It’s easy to get caught up. It’s easy to use it a lot and have several different payments that will come down the road,” she said.

AFFORDABLE ALTERNATIVES

There is more than one way to find the “perfect” gift for your family and it doesn’t always involve spending a lot. In her quest to find gifts that don’t cause
her financial stress, Johnson has been getting creative.

“I’ve definitely been trying to save or just make gifts because I don’t really have the disposable income to buy other people gifts or even buy myself a
Christmas gift,” Johnson said.
</item 62>

<item 63>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Here are a few pointers.

One, after comparing stocks based on relative valuation, you can do more layers of comparison by assessing how their valuation fares relative to growth
prospects. This apart, many other factors can justify different valuations. For example, TCS has always commanded a valuation premium to peer stocks like
Infosys, Wipro and HCLTech because of its superior margins and much more consistent growth. So just because the other stocks are cheaper on PE basis does not
mean they are cheap compared to TCS. So you can also do one more layer of comparison by assessing each company’s valuation against its long-term (5-10 years)
mean and median valuations and assess how they fare relative to their own history.

Two, equity valuations do not function in a silo. Investors have many options — fixed deposits, bonds, real estate, etc. When other assets get more attractive
one must assess scope for valuation change in equities as well.
</item 63>

<item 64>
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
</item 64>

<item 65>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
When you use the Amex Cash Magnet Card to pay for your entire car rental cost and decline the rental company’s collision damage waiver, you automatically
receive secondary coverage against damage or theft of the rental vehicle. Global assist hotline: If you are traveling 100 miles or more from home, you can use
the Global Assist Hotline to get emergency assistance, including medical referrals, emergency cash wires and missing luggage services. However, you are
responsible for paying for the charges of any third-party service provided.

If you are traveling 100 miles or more from home, you can use the Global Assist Hotline to get emergency assistance, including medical referrals, emergency cash
wires and missing luggage services. However, you are responsible for paying for the charges of any third-party service provided. Plan It: On purchases of $100
or more, you can take advantage of Amex’s Plan It feature. It allows you to split purchases into equal monthly payments at a fixed fee—similar to how buy now,
pay later apps work.
</item 65>

<item 66>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta SkyMiles Gold Business Card: Rewards

The Delta SkyMiles® Gold Business American Express Card provides higher rewards rates on select purchases that might be helpful to small business owners:

2x miles on purchases made directly with Delta

2x miles on U.S. purchases for advertising in select media

2x miles on U.S. shipping purchases

2x miles on dining at restaurants

1x mile on every eligible dollar spent on other purchases

New cardholders can receive a welcome bonus of 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your first 6 months of card opening.

How to redeem Delta SkyMiles Gold Business Card miles

Purchase flights

Cardholders can use their miles (and their cash) to buy flights. When cardholders book flights through the Fly Delta app or Delta SkyMiles account with their
cards, they can get a 15% discount called Takeoff15.
</item 66>

<item 67>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Hence, they tend to rise and fall lower than their peers. Investors with stock and mutual fund portfolios can diversify with hedge funds to reduce volatility.

e) Performing credit funds: Many operating companies cannot raise funds from banks and NBFCs due to their size or credit ratings. This is where performing
credit funds come into play. These funds specialise in credit risk assessment and, after thorough due diligence, offer credit to such companies at relatively
higher rates, resulting in higher overall returns than AAA/AA-rated bonds. These funds are attractive for investors seeking higher returns on their fixed-income
portfolio, which includes debt funds and AA/AAA-rated bonds.

f) Infrastructure Funds: These funds invest in long-term infrastructure assets owned by PSUs or private companies, such as roads, power transmission lines, and
solar power plants. Most infrastructure projects provide essential societal services and thus have intrinsic value. These assets generate cashflows in the form
of annuities backed by Central and State governments, lowering the risk of future cash flows significantly.
</item 67>

<item 68>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
It takes a little more work to take advantage of rotating spending categories. But if you tend to spend money in the different categories—such as restaurants,
Amazon purchases or gas—you could earn more cash back rewards with the Discover it® Cash Back card. Plus, Discover will match all of the cash back you earned
during your first year as a cardmember.

Frequently asked questions

Is the Amex Cash Magnet Card hard to get?

American Express doesn’t disclose its minimum credit score requirement for its cards. But generally, you need to have good credit—according to Equifax, that
means you need a score of 670 or higher—to qualify for the Amex Cash Magnet Card or other American Express cards.

Amex does have a card pre-qualification tool you can use to find out the likelihood of getting approved without affecting your credit score.

What is the limit on the Amex Cash Magnet Card?

Some cards list their minimum spending limit in their terms and conditions, but American Express doesn’t list the minimum for the Cash Magnet Card.
</item 68>

<item 69>
Vermont Sportsbook Promos and Sports Betting Launch News (Sporting News, 2023-09-26T22:53:28+00:00)
These have included variations on the “bet-and-get” welcome offers described above. Fanatics has featured a bet $5, get $200 in Bonus Bets offer before. They
have also structured the same offer differently by inviting new users to make five bets of at least $10 over five days and receive Bonus Bets each time they do,
again totaling $200.

Fanatics Sportsbook has also taken advantage of the company’s other major business as an official sports apparel and gear provider that partners with all the
major leagues and teams. Drawing on that connection, Fanatics has sometimes made a free jersey, or, rather, money to spend in the Fanatics Store, part of a
welcome offer to new users.

We'll stay tuned to see what happens with Fanatics Sportsbook VT.

ESPN Bet Vermont promo code

ESPN Bet Sportsbook has also applied to operate an online sportsbook in Vermont, and so it could soon be among the new online wagering options for Vermont
bettors as well.
</item 69>

<item 70>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Main Cabin 1 Priority boarding. Cardholders (and up to nine guests on the reservation) can get priority boarding if they use their SkyMiles number when booking
their Delta flights.

Cardholders (and up to nine guests on the reservation) can get priority boarding if they use their SkyMiles number when booking their Delta flights. Flight
credit. If cardholders make eligible purchases totaling $10,000 or more in a year, they will receive a $100 Delta eCredit that can be used to purchase Delta
flights.

If cardholders make eligible purchases totaling $10,000 or more in a year, they will receive a $100 Delta eCredit that can be used to purchase Delta flights.
20% back on in-flight purchases. Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases,
alcoholic beverages, and audio headsets on Delta flights.
</item 70>

<item 71>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
After that, your APR for those transactions and any other balance transfer requests, will be 19.24%–29.99% variable Balance transfer fee: Either $5 or 3% of the
amount of each transfer, whichever is greater The minimum balance transfer amount is $100. The maximum is less than your credit limit, but may not be more than
$7,500.

0%, APR for the first 15 months from the date of account opening on balance transfers requested within 60 days of account opening.
</item 71>

<item 72>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
Palo Alto (PANW) said it nonetheless sees demand for its products.

Earlier this month, Fortinet (NASDAQ:FTNT) got a slew of analyst downgrades over a disappointing fourth-quarter outlook.

The near- to medium-term is uncertain after disappointing results, Cantor Fitzgerald said. Stifel, which likes the company, said moving parts will take time to
play out and shares are expected trade sideways in coming quarters.

The future

Check Point (CHKP) has made three recent acquisitions to expand its offerings.

It has also invested in R&D and launched new products, like the Rugged Industrial Control Systems Gateway, which provides artificial intelligence security and
deployments in harsh environments. Other new offerings include Playblocks, which extends the reach of siloed security systems to stop attacks across products,
people and processes.
</item 72>

<item 73>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
However, card users reported limits as low as $1,000. Others reported significantly higher limits, with some receiving limits over $10,000.

Is Amex Cash Magnet a metal card?

Unlike the American Express Platinum Card, which is a metal card with a heavier weight than most cards, the American Express Cash Magnet® is a standard plastic
credit card.

Please note that card details are accurate as of the publish date, but are subject to change at any time at the discretion of the issuer. Please contact the
card issuer to verify rates, fees, and benefits before applying.

Fortune Recommends™ credit ranges are a variation of FICO® Score 8, one of many types of credit scores lenders may use when considering your credit card
application.

Terms apply to American Express benefits and offers. Enrollment may be required for select American Express benefits and offers. Visit americanexpress.com to
learn more.

Eligibility and Benefit level varies by Card. Terms, Conditions, and Limitations Apply.
</item 73>

<item 74>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Sounds random, but it ties in with the bank’s “Fifth Third” motif (5/3 = 1.67). This is an above average return for a no annual fee cash back credit card with a
flat earning rate. More common are offers between 1% and 1.5%.

The card technically earns “Rewards Points,” that can be redeemed at a rate of 1 cent per point. When you make a purchase, your points earnings will be rounded
(up or down) to the nearest whole number. For example, if you spend $6, you’ll earn 10.02 points. This will be rounded to 10 points.

Does Fifth Third 1.67% Cash/Back Card offer a new customer bonus?

The Fifth Third 1.67% Card doesn’t currently offer a welcome bonus to new members.
</item 74>

<item 75>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Rainforest works with software companies to help them embed financial services and payments into their platforms. In an interview with TechCrunch, CEO and
co-founder Joshua Silver respectfully disagreed with a16z general partner Angela Strange about her 2019 statement that every company would become a fintech. In
his view, most software companies don’t actually want to be fintechs and deal with all the regulatory and compliance issues that go with that. They really just
want to be able to accept payments and generate more revenue from being able to do so.

Accel led the company’s $8.5 million seed round, which included participation from Infinity Ventures, BoxGroup, The Fintech Fund, Tech Square Ventures, and
Ardent Venture Partners.

It’s always cool to see startups outside the coasts growing, and Silver’s confidence that what Rainforest is building will make it a formidable player in the
space feels like it has merit.
</item 75>

<item 76>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
For $99 a year, cardholders receive benefits like priority boarding, the first checked bag benefit (and for guests), discounts on in-flight purchases, and
baggage insurance. The card, however, doesn’t provide access to Delta Sky Club or Delta’s airport lounges.

The rewards structure on this card is decent, but it’s nothing to write home about—the card offers 2x miles on just a handful of categories like advertising,
shipping, and dining.

A big benefit of the Delta SkyMiles Gold Business Card is the welcome bonus: 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your
first 6 months of card opening. And cardholders who use their miles to purchase flights get even more benefits—customers receive a 15% discount when they use
miles to buy Delta flights on the Fly Delta app or the Delta website.
</item 76>

<item 77>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
HSF’s investments in seasonal Christmas ‘evergreens’ continue to pay off too, with cuts on Michael Buble’s Christmas album and – most famously – a share of
Mariah Carey’s perennial megahit, All I Want For Christmas Is You.

JKBX (pronounced "Jukebox") unlocks shared value from things people love by offering consumers access to music as an asset class — it calls them Royalty Shares.
In short: JKBX makes it possible for you to invest in music the same way you invest in stocks and other securities.Music Business Worldwide
</item 77>

<item 78>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Brown noted that a 0.5% rise in Citrin Cooperman’s discount rate (i.e. raising it from 8.5% to 9.0%) would “reduce the fair value of the [HSF] portfolio by
7.9%, which on a leveraged basis is [approximately a] 10% reduction in NAV [Net Asset Value]”.

Should HSF’s board go down this route, he noted, he expected “the [HSF] shares to weaken… given that this represents another ‘unforced error’”.

“This is an early blow to the credibility of the new [Hipgnosis Songs Fund] Board, and casts further doubt over the credibility of the independent valuer,
Citrin Cooperman.”
</item 78>

<item 79>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
With a $0 annual fee, it offers a flat cash back rate on all purchases, and there’s no limit on how much you can earn in rewards.

Plus, it offers new cardmembers 15 months at 0% APR on purchases and balance transfers completed within the first 60 days of opening an account, giving you more
than a year to make payments without interest.

However, the card isn’t particularly useful if you travel often. It charges foreign transaction fees, and it lacks the travel benefits that other cards offer.

American Express Cash Magnet® Card: Rewards

Using the Cash Magnet Card to earn rewards is simple: you’ll earn an unlimited 1.5% cash back on every purchase you make.
</item 79>

<item 80>
Vermont Sportsbook Promos and Sports Betting Launch News (Sporting News, 2023-09-26T22:53:28+00:00)
This won’t be available on the sportsbook website.

Special event offers

Get a bonus when you place a particular bet on special event odds like World Series odds, Super Bowl betting lines, or March Madness. Special event bonuses are
often bonus bets or site credit. That means wagering requirements are attached, and payouts don't include the stake.

Loyalty offers and programs

Earn points with every bet, and the points are redeemable for rewards like cash and bonus bets.

Important Vermont sportsbook bonus and promo conditions

Terms and conditions will be attached to every bonus and promo offer from Vermont online sports betting sites. Be ready to see these stipulations.

Banking options

Your ability to withdraw the winnings from a bonus could be limited to specific banking methods.

Wagering requirements

You might be forced to bet a bonus amount a minimum number of times before you can withdraw winnings.

Betting limitations

There may be limits on the odds or bet types available for wagering bonus funds.
</item 80>

<item 81>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
That said, your best value will most likely be on award tickets.

Rates and fees

Annual fee: $0 intro annual fee for the first year (then $99)

$0 intro annual fee for the first year (then $99) Foreign transaction fee: None

None Purchase APR: 20.99%–29.99% variable

Additional benefits

Free first checked bag. Cardholders (and up to nine of their guests) can get the first checked bag for free. The standard bag fee is $30, so if you use this
perk more than three times, you’ll save more in bag fees than the annual fee costs you.

Cardholders (and up to nine of their guests) can get the first checked bag for free. The standard bag fee is $30, so if you use this perk more than three times,
you’ll save more in bag fees than the annual fee costs you. Main Cabin 1 Priority boarding.
</item 81>

<item 82>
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
</item 82>

<item 83>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Credit cards similar to Delta SkyMiles Gold Business Card

Cardholders who aren’t loyal to Delta and want more flexible options for redeeming their rewards should consider the Chase Ink Business Preferred® Credit Card,
which has a similar annual fee but a more generous welcome bonus and rewards structure.

Ink Business Preferred credit card vs. Delta SkyMiles Gold Business Card

The Chase Ink Business Preferred® Credit Card has an annual fee of $95 and a large welcome bonus of 100,000 points after spending $8,000 in the first three
months of card opening.

With the Ink Business Preferred Card, customers receive 3x points per $1 (up to $150,000 combined) spent on shipping purchases, internet, cable, phone, and
advertising with social media sites and search engines. Ultimate Rewards points can be transferred 1:1 to Virgin Atlantic or Flying Blue to book flights on
Delta.

Is the Delta SkyMiles Gold Business Card right for you?
</item 83>

<item 84>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
EXPERIENCES VS. GIFTS

Another great way to save money is to skip material gifts and instead, grant your time. In many cases, your family would rather spend quality time with you.

Alev recommended planning low-cost activities such as a hike with your family, or attending a free event in your city. Other options can be a holiday movie
marathon with your friends, a free museum with your parents or a volunteering day with your family.

USE CREDIT RESPONSIBLY

Since Plauché is already paying her student loan debt every month, she is avoiding using her credit card this holiday season to avoid carrying more debt.

If using your credit card is your only option, it’s important that you use it wisely.

If you struggle with overspending during the holidays, Alev also recommends setting a budget for each of your credit cards.
</item 84>

<item 85>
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
</item 85>

<item 86>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
With this card, you’ll earn:

3% cash back on up to $6,000 spent on groceries per year

3% cash back on up to $6,000 spent on U.S. online retail purchases per year

3% cash back on up to $6,000 spent at gas stations per year

1% cash back on all other purchases

If you tend to spend more money in select categories, such as groceries or online retail purchases, the Blue Cash Everyday® Card from American Express may be a
better fit.

Discover it® Cash Back Credit Card vs. ​​American Express Cash Magnet® Card

Like the American Express Cash Magnet®, the Discover it® Cash Back Card doesn’t have an annual fee. But it has a very different rewards system than the Amex
card; rather than earning a flat cash back rate, you can earn 5% cash back on up to $1,500 in combined quarterly purchases in various categories throughout the
year (then 1%).
</item 86>

<item 87>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Christopher Brown, JP Morgan, on the HSF board statement today (December 19)

In addition, Brown expressed his surprise that HSF asked HSM to “opine on the valuation given [HSM’s] conflict of interest”.

His point: If HSM turned around and said, “yep, HSF’s valuation is 25% too high, better bring it down”, then it would produce a new valuation for HSF that may
allow Blackstone (or the Blackstone-controlled Hipgnosis Song Capital) to launch an acquisition bid for the HSF portfolio. (Or, at least, a part of that
portfolio.)

The likely price for this hypothetical Blackstone bid would be smaller than the failed $440 million ($418.5 million post-costs) bid that HSC (via HSM) made for
a chunk of the HSF portfolio earlier this year.
</item 87>

<item 88>
India to be one of world's fastest growing economies over next decade (Zee Business, 2023-10-14T12:17:33+00:00)
Iron & steel have also witnessed accelerated long-term loan disbursements in the past six months. Infrastructure is witnessing an increase in credit flow with
67 per cent of the respondents indicating an increase in long-term loans as against 57 per cent in the previous round.

The survey suggests that the outlook on expectation on growth of non-food industry credit over next six months is optimistic with 42 per cent of the
participating banks expecting non-food industry credit growth to be above 12 per cent (as compared to 36 per cent in the previous round).

Rajan Jain, Head, Credit Research, SBI Caps, said in a note that whether the yield curve dynamics mean the US is moving to a structurally higher-rate economy
vs. post GFC normal remains a moot question, with important implications for investment demand and system risk.

These movements have had a cascading effect on global economies, which have seen routs in their respective bond markets, besides a fresh round of currency
depreciation.
</item 88>

<item 89>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
the multiples that Merck Mercuriadis paid to acquire it?

Such questions will only be answered when Hipgnosis Songs Fund’s board elects to release the company’s six-monthly financial results to end of September 30.

The most important KPI within those results, in MBW’s view: the company’s Pro-Forma Revenue, and how it compares, like-for-like, vs. the previous year’s
equivalent period.

In the meantime, back in the ‘real world’ of the music biz, HSF is actually enjoying quite a fanciable Q4.

The company is benefitting from its cuts on hit albums including Taylor Swift’s 1989 (Taylor’s Version), via its acquired Jack Antonoff catalog, as well as
Swift’s Lover (via its acquired Joel Little catalog).
</item 89>

<item 90>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Terms, Conditions, and Limitations Apply. Please visit americanexpress.com/benefitsguide for more details. Underwritten by Amex Assurance Company.
</item 90>

<item 91>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
They said: “Visa and MasterCard once imposed similar anti-steering rules on merchants accepting their cards but, after the Justice Department sued the networks
for antitrust violations, they agreed in 2010 to eliminate their anti-steering rules as part of the settlement. With payments transitioning into the digital
realm, PayPal has simply ripped a page right from the Visa and MasterCard [sic] playbook.”

Meanwhile, Patrick McGahan, a partner at Scott+Scott who focuses on antitrust litigation, had an interesting take that actually involves both of those card
giants. He told TechCrunch that the case illustrates that “the tensions between merchants and the payment system providers are not over, and that litigation
regarding this key cost faced by merchants is likely to continue for some time.”

He added: “Platform companies that operate as gatekeepers in their market, such as PayPal, will continue to be the subject of antitrust litigation as a result
of the significant fees they charge.
</item 91>

<item 92>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
“No, Senator,” Fraser answered. “We work hard to protect our customers and make sure that they don’t fall into overdraft.”

Menendez used this line of questioning to encourage Scharff, Dimon, and Moynihan to learn from Fraser and Citigroup. “I suggest you call Mr. Fraser after this
hearing to figure out how you can still be able to eliminate the fees in their entirety and still run a profitable bank,” Menendez urged Scharff, Moynihan, and
Dimon.

The other banks have made some steps to ease overdraft fees but haven’t done away with them completely. In 2021, JPMorgan Chase eliminated fees for overdrafts
that were under $50. The new policy still led to an increase in revenue from overdraft fees, which rose 3% in 2022, a year after the policy was implemented,
according to Bloomberg.
</item 92>

<item 93>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Despite both stocks lagging behind the broader market index, Seeking Alpha's Quant Rating system has approached them cautiously, assigning a Hold rating. In
contrast, Wall Street analysts express optimism, giving both stocks a Buy rating.

Given the prevailing market conditions and the upward trend in crude oil prices, analysts anticipate Y/Y growth in earnings per share and revenue for CVX, while
expecting a decline for XOM.

Also reporting: WisdomTree (WT), AbbVie (NYSE:ABBV), Phillips 66 (PSX), Colgate-Palmolive Company (CL), Sanofi (SNY), T. Rowe Price Group (TROW), Stanley Black
& Decker (SWK), Charter Communications (CHTR), Newell Brands (NWL), Xcel Energy (XEL), Aon (AON), AutoNation (AN), CBRE Group (CBRE), and more.

Related stock stories:
</item 93>

<item 94>
Vermont Sportsbook Promos and Sports Betting Launch News (Sporting News, 2023-09-26T22:53:28+00:00)
There’s also the BetMGM Rewards program for added benefits.

Here’s how that welcome offer works at BetMGM Sportsbook:

Start by entering the bonus code SPORTSPICK when you create your BetMGM Sportsbook account.

when you create your BetMGM Sportsbook account. Deposit at least $10 .

. Make a first bet and if you lose get back the equivalent amount in Bonus Bets up to $1,500 within 24 hours of the bet being settled.

within 24 hours of the bet being settled. For losing bets up to $50, you receive the Bonus Bet as a single bet . If you bet more than $50 and lose, you’ll get
your refund (up to $1,500) in five Bonus Bets divided equally (20% each).

. If you bet more than $50 and lose, you’ll get your refund (up to $1,500) in divided equally (20% each). You’ll have seven days to use your Bonus Bet(s).

to use your Bonus Bet(s).
</item 94>

<item 95>
Coinbase rallies more than 60% in same month that FTX and Binance founders brace for prison (Cnbc | World Business News Leader, 2023-11-30T21:08:00+00:00)
The initial boost would come from custody revenue tied to the ETFs. Most of the big asset managers jumping into market, including BlackRock, Franklin Templeton
and WisdomTree, have picked Coinbase for custody services, which involves the storage and safekeeping of the assets. However, the longer-term concern, according
to JPMorgan, is that fewer people will need Coinbase accounts, leading to pricing pressure. "We see many novice investors never going beyond these flagship
tokens and thus never needing the services of a Coinbase," wrote the analysts, who have a neutral rating on the stock and an $80 price target. "We also see the
ETF markets as more transparent, efficient and lower cost to execute and we see the potential for a migration to ETFs for cheaper exposure and trading driving
Coinbase to lower fees." WATCH: Former SEC enforcement chief on 'casualness' in crypto compliance
</item 95>

<item 96>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Automatic redemptions

If you want to spend as much brain power redeeming your points as you do earning them (i.e., none), you can enroll in auto-redemption which will empty your full
rewards balance into your account each month.

Additional benefits

The Fifth Third 1.67% Card’s ongoing benefits aren’t jaw-dropping, but few no annual fee cash back credit card benefits are. Here’s what you can expect:

Cell phone protection: If your cell phone is lost or stolen, you’ll receive up to $800 per claim (maximum two claims or $1,000 per 12-month period) with a $50
deductible. All you’ve got to do is use the card to pay your monthly phone bill. This is excellent for a no annual fee credit card.

If your cell phone is lost or stolen, you’ll receive up to $800 per claim (maximum two claims or $1,000 per 12-month period) with a $50 deductible.
</item 96>

<item 97>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
PayPal’s fees are, however, driven by the costs imposed upon them by the dominant card schemes, Visa, Mastercard and American Express. So, we can expect PayPal
will respond to this suit by arguing that it is as much of a price taker as the merchants themselves, and that the terms imposed upon it by the card schemes
drive some of its anti-steering rules.”

PayPal did not respond to requests for comment. — Mary Ann

Bolt CEO gets frank about SEC probe

Bolt Financial CEO Maju Kuruvilla told me in an interview that the one-click checkout company is putting a recent U.S. Securities and Exchange Commission probe
behind it and is moving on.

“It obviously is a very, very involved process, but we’re really happy to put that behind us,” Kuruvilla told TechCrunch.
</item 97>

<item 98>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Alameda got its war chest — 60 percent to 70 percent of the initial supply — for free, while seed investors got FTT at 10 cents a coin, and FTT first listed at
$1 a coin. Bankman-Fried felt that $1 per coin was psychologically important, Ellison said, and he directed her to buy up FTT using Alameda if its price fell
below a dollar.

FTT was one of several “Sam coins,” a nickname for tokens that Bankman-Fried was heavily involved in and owned a lot of, either personally or through Alameda.
Those coins were almost certainly worth less than the value displayed on the balance sheet because trying to sell them all at once would crater the prices.
Bankman-Fried directed her to put those coins on the balance sheets Alameda showed to lenders, even though she felt it was “somewhat misleading.”

Alameda was also getting loans from outside lenders, such as Genesis, because when FTX started, there weren’t a lot of customer funds to borrow, Ellison
testified.
</item 98>

<item 99>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
Once again, you came through! I got a ton of emails, texts, and mentions with good ideas for apps and systems for making this all work. Also, a lot of people
who are very cranky with Mint, and trust me, I feel you on that.

One note before we get into it: you should, of course, be careful about where you manage your money and financial information and to whom you give access to any
of that data. Many of the apps we’re about to talk about are popular and highly regarded, but you should always be cautious with this stuff. My credit score
also once got dinged because I had signed up for too many personal finance apps — true story — so there are lots of reasons to be thoughtful here.

Cool? Cool. Let’s run through some of your ideas and findings:

YNAB is the big winner. YNAB, which stands for You Need A Budget, was the overwhelming most popular recommendation I got this week.
</item 99>

<item 100>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
By keeping the card open, your length of credit history will grow even if you don’t use it (though you should swipe it once every six months to avoid account
closure due to inactivity).

Fifth Third is a bank that operates primarily in the Midwest—but it has branches from Illinois to West Virginia to Florida. If you don’t live in an area where
it has physical locations, you may likely have never heard of it.

Here’s why that’s important: If you don’t have a Fifth Third checking or savings account, you’re ineligible to open the Fifth Third 1.67% Cash/Back Card. Only
those with a previous relationship with the bank will qualify.

Fifth Third 1.67% Cash/Back Card: Rewards

The Fifth Third 1.67% Card offers a unique fixed return rate for all purchases: 1.67% uncapped.
</item 100>
=== END ITEM id=874d07bc0c0fd31e ===
