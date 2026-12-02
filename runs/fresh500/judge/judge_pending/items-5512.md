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

=== ITEM id=9f2b5281e75a0e57 ===
Gold sentences and facts:
Sentence 0: When you earn points with the Fifth Third 1.67% Card, you can use them toward a statement credit on your card to offset your balance.
  Fact 0.0: When the user earns points with the Fifth Third 1.67% Card, the user can use them toward a statement credit on that card to offset the card balance.
Sentence 1: If you have the American Express Cash Magnet® card, you can redeem your cash back rewards for statement credits to your account.
  Fact 1.0: A person who has the American Express Cash Magnet® card can redeem cash back rewards for statement credits to the person's account.

Retrieved items:
<item 1>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta has more than 20 airline partners, so cardholders can book through airlines like Air France and Virgin Atlantic—though the 15% discount only applies to
Delta and Delta Connection® flights.

This discount is a reason to hold onto the card long-term as you could save thousands of miles over the course of a year if you are a heavy Delta user. The best
bargains on award flights are found through Delta SkyMiles Award Deals. Recent deals from Seattle (SEA) have included Chicago (ORD) for 8,000 miles or Auckland,
New Zealand (AKL) for 64,000 one way in economy plus taxes and fees. Flash sales come and go so it’s a good idea to keep an eye on the site.

Other options include booking travel through Delta Vacations, using miles for upgrades or even buying champagne at the Delta Sky Club. That said, your best
value will most likely be on award tickets.
</item 1>

<item 2>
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
</item 2>

<item 3>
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
</item 3>

<item 4>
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
</item 4>

<item 5>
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
</item 5>

<item 6>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
There are a few clues in HSF’s latest public statement to this end, perhaps including its rare – not to mention conspicuous – mention of HSM being
“majority-owned by funds managed and/or advised by Blackstone“.

In addition, today’s statement is also a clear signal from the HSF board that it has understandable concerns over the now-infamous ‘discount rate’ used by
Citrin Cooperman to value HSF’s portfolio (as MBW covered in depth through here).

Citrin Cooperman continues to stick to an 8.5% discount rate in its valuations, despite interest rate rises over the past 12-18 months – and has long refused to
move this 8.5% figure upwards to, say, 9% or 9.5%.

If Citrin Cooperman ever did raise this discount rate, the independent valuation of Hipgnosis Songs Fund’s portfolio would, in turn, instantly fall.
</item 6>

<item 7>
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
</item 7>

<item 8>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Sounds random, but it ties in with the bank’s “Fifth Third” motif (5/3 = 1.67). This is an above average return for a no annual fee cash back credit card with a
flat earning rate. More common are offers between 1% and 1.5%.

The card technically earns “Rewards Points,” that can be redeemed at a rate of 1 cent per point. When you make a purchase, your points earnings will be rounded
(up or down) to the nearest whole number. For example, if you spend $6, you’ll earn 10.02 points. This will be rounded to 10 points.

Does Fifth Third 1.67% Cash/Back Card offer a new customer bonus?

The Fifth Third 1.67% Card doesn’t currently offer a welcome bonus to new members.
</item 8>

<item 9>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
All you’ve got to do is use the card to pay your monthly phone bill. This is excellent for a no annual fee credit card. Contactless payments: You can use your
card touch-free with eligible credit card terminals. You can add the card to Apple Pay, Google Pay, and Samsung Pay.

You can use your card touch-free with eligible credit card terminals. You can add the card to Apple Pay, Google Pay, and Samsung Pay. Easily lock your card: The
Fifth Third mobile app allows you to effectively activate and deactivate your credit card at will, similar to flipping a switch. For example, if your card goes
missing, you can immediately lock the card until you find it.

The Fifth Third mobile app allows you to effectively activate and deactivate your credit card at will, similar to flipping a switch. For example, if your card
goes missing, you can immediately lock the card until you find it.
</item 9>

<item 10>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Automatic redemptions

If you want to spend as much brain power redeeming your points as you do earning them (i.e., none), you can enroll in auto-redemption which will empty your full
rewards balance into your account each month.

Additional benefits

The Fifth Third 1.67% Card’s ongoing benefits aren’t jaw-dropping, but few no annual fee cash back credit card benefits are. Here’s what you can expect:

Cell phone protection: If your cell phone is lost or stolen, you’ll receive up to $800 per claim (maximum two claims or $1,000 per 12-month period) with a $50
deductible. All you’ve got to do is use the card to pay your monthly phone bill. This is excellent for a no annual fee credit card.

If your cell phone is lost or stolen, you’ll receive up to $800 per claim (maximum two claims or $1,000 per 12-month period) with a $50 deductible.
</item 10>

<item 11>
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
</item 11>

<item 12>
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
</item 12>

<item 13>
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
</item 13>

<item 14>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Mastercard ID Theft Protection: Mastercard will monitor the internet (including the dark and deep web) to find any of your sensitive information, including
compromised credentials. This is a benefit that all Mastercard credit cards customers have.

Is the Fifth Third 1.67% Cash/Back Card right for you?

It’s true: Many other credit card rewards programs have a higher potential value than the Fifth Third 1.67% Card. Earning airline miles, hotel points, or
transferable rewards that can be converted to travel loyalty programs can literally be worth exponentially more. The caveat is that these programs take a lot of
research and experimentation to maximize.

The Fifth Third 1.67% Card is for those who don’t have a master’s degree in credit card rewards—and aren’t interested in putting in the effort. With this card,
you can guarantee that you’ll get a solid return every time you swipe the card.
</item 14>

<item 15>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
Welcome back to The Interchange, where we take a look at the hottest fintech news of the previous week. If you want to receive The Interchange directly in your
inbox every Sunday, head here to sign up! After a bit of a quiet period, things in the world of fintech picked up in a big way this past week. We wrote about
some notable fundraises, how PayPal was hit with an antitrust lawsuit, how Bolt is trying to move on after an SEC probe, and much more.

Rainforest takes on the bigger players

It’s not every day that we’re pitched companies that feel like they are taking on bigger players in a really meaningful way. This past week, I wrote about
Rainforest, an Atlanta-based startup that is taking on incumbents such as Fiserv and FIS, as well as trying to take market share from other fintechs such as
Stripe with its offering. Rainforest works with software companies to help them embed financial services and payments into their platforms.
</item 15>

<item 16>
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
</item 16>

<item 17>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
Despite both stocks lagging behind the broader market index, Seeking Alpha's Quant Rating system has approached them cautiously, assigning a Hold rating. In
contrast, Wall Street analysts express optimism, giving both stocks a Buy rating.

Given the prevailing market conditions and the upward trend in crude oil prices, analysts anticipate Y/Y growth in earnings per share and revenue for CVX, while
expecting a decline for XOM.

Also reporting: WisdomTree (WT), AbbVie (NYSE:ABBV), Phillips 66 (PSX), Colgate-Palmolive Company (CL), Sanofi (SNY), T. Rowe Price Group (TROW), Stanley Black
& Decker (SWK), Charter Communications (CHTR), Newell Brands (NWL), Xcel Energy (XEL), Aon (AON), AutoNation (AN), CBRE Group (CBRE), and more.

Related stock stories:
</item 17>

<item 18>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
They said: “Visa and MasterCard once imposed similar anti-steering rules on merchants accepting their cards but, after the Justice Department sued the networks
for antitrust violations, they agreed in 2010 to eliminate their anti-steering rules as part of the settlement. With payments transitioning into the digital
realm, PayPal has simply ripped a page right from the Visa and MasterCard [sic] playbook.”

Meanwhile, Patrick McGahan, a partner at Scott+Scott who focuses on antitrust litigation, had an interesting take that actually involves both of those card
giants. He told TechCrunch that the case illustrates that “the tensions between merchants and the payment system providers are not over, and that litigation
regarding this key cost faced by merchants is likely to continue for some time.”

He added: “Platform companies that operate as gatekeepers in their market, such as PayPal, will continue to be the subject of antitrust litigation as a result
of the significant fees they charge.
</item 18>

<item 19>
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
</item 19>

<item 20>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
0% introductory APR with balance transfers for the first 12 billing cycles after account opening. (After that, your APR will be 20.74%–29.99% based on your
creditworthiness.)
</item 20>

<item 21>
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
</item 21>

<item 22>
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
</item 22>

<item 23>
Earnings week ahead: Amazon, Microsoft, Alphabet, Meta, Ford, GM and more (Seeking Alpha, 2023-10-22T12:13:00+00:00)
(MRK), Bristol-Myers Squibb (BMY), Mastercard (MA), Southwest Airlines (LUV), Newmont Corporation (NEM), United Parcel Service (UPS), Comcast Corporation
(CMCSA), Honeywell International (HON), Chipotle Mexican Grill (CMG), United States Steel Corporation (X), Royal Caribbean Cruises (RCL), Northrop Grumman
Corporation (NOC), International Paper Company (IP), Boston Scientific Corporation (BSX), Capital One Financial (COF), L3Harris Technologies (LHX), Peabody
Energy (BTU), Hertz Global Holdings (HTZ), The Hershey Company (HSY), PG&E Corporation (PCG), Hasbro (HAS), FirstEnergy (FE), Harley-Davidson (HOG), W.W.
Grainger (GWW) and more.

Friday, October 27

Oil giants Chevron (CVX) and Exxon Mobil (XOM) are set to announce their Q3 earnings before the market opens on Friday.
</item 23>

<item 24>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
You’ll also earn $200 after spending $500 in the first 3 months from account opening. The card even offers six months of free Uber One membership through Nov.
14, 2024 (otherwise $9.99 per month).

Citi® Double Cash Card vs. Fifth Third 1.67% Cash/Back Card

The no annual fee earns 1% back when you make a purchase and 1% back when you pay off that purchase. That’s 2% everywhere, which is notably higher than the
Fifth Third 1.67% Card.

The card doesn’t earn a welcome bonus. And its benefits are comparatively slim. For example, it doesn’t waive foreign transaction fees and it doesn’t offer cell
phone insurance. If the extra 0.33% in earnings doesn’t offset these shortcomings, the Fifth Third 1.67% Card is likely your better option.
</item 24>

<item 25>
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
</item 25>

<item 26>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
For $99 a year, cardholders receive benefits like priority boarding, the first checked bag benefit (and for guests), discounts on in-flight purchases, and
baggage insurance. The card, however, doesn’t provide access to Delta Sky Club or Delta’s airport lounges.

The rewards structure on this card is decent, but it’s nothing to write home about—the card offers 2x miles on just a handful of categories like advertising,
shipping, and dining.

A big benefit of the Delta SkyMiles Gold Business Card is the welcome bonus: 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your
first 6 months of card opening. And cardholders who use their miles to purchase flights get even more benefits—customers receive a 15% discount when they use
miles to buy Delta flights on the Fly Delta app or the Delta website.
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
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
With a $0 annual fee, it offers a flat cash back rate on all purchases, and there’s no limit on how much you can earn in rewards.

Plus, it offers new cardmembers 15 months at 0% APR on purchases and balance transfers completed within the first 60 days of opening an account, giving you more
than a year to make payments without interest.

However, the card isn’t particularly useful if you travel often. It charges foreign transaction fees, and it lacks the travel benefits that other cards offer.

American Express Cash Magnet® Card: Rewards

Using the Cash Magnet Card to earn rewards is simple: you’ll earn an unlimited 1.5% cash back on every purchase you make.
</item 28>

<item 29>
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
</item 29>

<item 30>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
When you use the Amex Cash Magnet Card to pay for your entire car rental cost and decline the rental company’s collision damage waiver, you automatically
receive secondary coverage against damage or theft of the rental vehicle. Global assist hotline: If you are traveling 100 miles or more from home, you can use
the Global Assist Hotline to get emergency assistance, including medical referrals, emergency cash wires and missing luggage services. However, you are
responsible for paying for the charges of any third-party service provided.

If you are traveling 100 miles or more from home, you can use the Global Assist Hotline to get emergency assistance, including medical referrals, emergency cash
wires and missing luggage services. However, you are responsible for paying for the charges of any third-party service provided. Plan It: On purchases of $100
or more, you can take advantage of Amex’s Plan It feature. It allows you to split purchases into equal monthly payments at a fixed fee—similar to how buy now,
pay later apps work.
</item 30>

<item 31>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
PayPal’s fees are, however, driven by the costs imposed upon them by the dominant card schemes, Visa, Mastercard and American Express. So, we can expect PayPal
will respond to this suit by arguing that it is as much of a price taker as the merchants themselves, and that the terms imposed upon it by the card schemes
drive some of its anti-steering rules.”

PayPal did not respond to requests for comment. — Mary Ann

Bolt CEO gets frank about SEC probe

Bolt Financial CEO Maju Kuruvilla told me in an interview that the one-click checkout company is putting a recent U.S. Securities and Exchange Commission probe
behind it and is moving on.

“It obviously is a very, very involved process, but we’re really happy to put that behind us,” Kuruvilla told TechCrunch.
</item 31>

<item 32>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
By keeping the card open, your length of credit history will grow even if you don’t use it (though you should swipe it once every six months to avoid account
closure due to inactivity).

Fifth Third is a bank that operates primarily in the Midwest—but it has branches from Illinois to West Virginia to Florida. If you don’t live in an area where
it has physical locations, you may likely have never heard of it.

Here’s why that’s important: If you don’t have a Fifth Third checking or savings account, you’re ineligible to open the Fifth Third 1.67% Cash/Back Card. Only
those with a previous relationship with the bank will qualify.

Fifth Third 1.67% Cash/Back Card: Rewards

The Fifth Third 1.67% Card offers a unique fixed return rate for all purchases: 1.67% uncapped.
</item 32>

<item 33>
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
</item 33>

<item 34>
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
</item 34>

<item 35>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Google is now making it the default sign-in method for all users.

2 sec, let me text you some cash: When questioned about Mastercard’s prospects in emerging markets such as India, Mastercard’s CFO Sachin Mehra praised UPI for
helping with digitization but voiced reservations about its commercial sustainability, saying it is an “incredibly painful experience” for ecosystem
participants.

Bravely browsing — or searching — for a new job . . . : Brave Software, the maker of Brave Browser and Search, confirmed that it has laid off 9% of its
workforce across departments.
</item 35>

<item 36>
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
</item 36>

<item 37>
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
</item 37>

<item 38>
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
</item 38>

<item 39>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Hence, they tend to rise and fall lower than their peers. Investors with stock and mutual fund portfolios can diversify with hedge funds to reduce volatility.

e) Performing credit funds: Many operating companies cannot raise funds from banks and NBFCs due to their size or credit ratings. This is where performing
credit funds come into play. These funds specialise in credit risk assessment and, after thorough due diligence, offer credit to such companies at relatively
higher rates, resulting in higher overall returns than AAA/AA-rated bonds. These funds are attractive for investors seeking higher returns on their fixed-income
portfolio, which includes debt funds and AA/AAA-rated bonds.

f) Infrastructure Funds: These funds invest in long-term infrastructure assets owned by PSUs or private companies, such as roads, power transmission lines, and
solar power plants. Most infrastructure projects provide essential societal services and thus have intrinsic value. These assets generate cashflows in the form
of annuities backed by Central and State governments, lowering the risk of future cash flows significantly.
</item 39>

<item 40>
Sen. Robert Menendez, facing bribery charges, stumps bank CEOs by asking how much their firms paid in settlements for allegedly ripping off consumers (Fortune,
2023-12-06T21:36:17+00:00)
“No, Senator,” Fraser answered. “We work hard to protect our customers and make sure that they don’t fall into overdraft.”

Menendez used this line of questioning to encourage Scharff, Dimon, and Moynihan to learn from Fraser and Citigroup. “I suggest you call Mr. Fraser after this
hearing to figure out how you can still be able to eliminate the fees in their entirety and still run a profitable bank,” Menendez urged Scharff, Moynihan, and
Dimon.

The other banks have made some steps to ease overdraft fees but haven’t done away with them completely. In 2021, JPMorgan Chase eliminated fees for overdrafts
that were under $50. The new policy still led to an increase in revenue from overdraft fees, which rose 3% in 2022, a year after the policy was implemented,
according to Bloomberg.
</item 40>

<item 41>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
Please note that card details are accurate as of the publish date, but are subject to change at any time at the discretion of the issuer. Please contact the
card issuer to verify rates, fees, and benefits before applying.
</item 41>

<item 42>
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
</item 42>

<item 43>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
More here.

As reported by Manish Singh, “Indian unicorn fintech Slice is merging with North East Small Finance Bank after receiving the approval from the central bank, in
an extremely rare feat that has eluded many tech giants, top financial startups and tycoons for decades. Slice — which earlier offered credit card–like cards
and at peak issued over 400,000 cards in a month, more than any other fintech or bank — said the merger with the Guwahati-headquartered bank will allow the
combined entity to better serve their shared mission and reach more consumers who currently lack access to basic banking services.” More here.

“CRED grew its operating revenue by a staggering 255% to $168.1 million in the financial year ending March as the fintech startup, which garners an unusually
high level of attention, finds rising adoption of its lending and commerce offerings among India’s affluent individuals.
</item 43>

<item 44>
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
</item 44>

<item 45>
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
</item 45>

<item 46>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
After that, your APR for those transactions and any other balance transfer requests, will be 19.24%–29.99% variable Balance transfer fee: Either $5 or 3% of the
amount of each transfer, whichever is greater The minimum balance transfer amount is $100. The maximum is less than your credit limit, but may not be more than
$7,500.

0%, APR for the first 15 months from the date of account opening on balance transfers requested within 60 days of account opening.
</item 46>

<item 47>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio
headsets on Delta flights. Baggage insurance. Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance
coverage—which kicks in if your baggage is stolen, lost, or damaged.

Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance coverage—which kicks in if your baggage is
stolen, lost, or damaged. Car Rental Loss and Damage Insurance. A cardholder can get damage and theft insurance on their car rental. Cardholders must use their
card to book the rental and decline the collision damage waiver at the agency to receive it.
</item 47>

<item 48>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
There are no catches (except perhaps the fact that you must have a Fifth Third checking or savings account to qualify).

Credit cards similar to Fifth Third 1.67% Cash/Back Card

There are plenty of other cash back credit cards that can compete with the Fifth Third 1.67% Card, many of which don’t require you to have a previous
relationship with the bank to secure an approval. Here are some of the best credit cards to consider if the Fifth Third 1.67% Card just isn’t doing it for you.

Capital One Quicksilver Cash Rewards Credit Card vs. Fifth Third 1.67% Cash/Back Card

The no annual fee offers an unlimited 1.5% cash back return. This is slightly below the Fifth Third 1.67% Card, but it makes up for the deficit in other ways.

For example, you’ll earn 5% cash back on hotels and rental cars booked through Capital One Travel.
</item 48>

<item 49>
Fifth Third 1.67% Cash/Back Card: One of the simplest cash back credit cards with an above-average return (Fortune, 2023-11-13T22:03:50+00:00)
It’s got a fixed 1.67% earning rate on all purchases with the option to redeem for either a direct deposit or a statement credit on your card. This super-simple
approach may be a big draw for some—but it can be a deterrent for others. Its one-dimensional approach means that it’s impossible to get outsized value for your
rewards.

Many credit cards tack on up to 3% of your total overseas spending. The Fifth Third 1.67% Card waives these foreign transaction fees, so it’s a good companion
for international trips. It also doesn’t charge an annual fee, which means it can continue to benefit your credit profile even if your credit card strategy
evolves away from using the card regularly. A big factor that makes up your credit score is “length of credit history,” which is determined by the average age
of your accounts.
</item 49>

<item 50>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Terms, Conditions, and Limitations Apply. Please visit americanexpress.com/benefitsguide for more details. Underwritten by Amex Assurance Company.
</item 50>
=== END ITEM id=9f2b5281e75a0e57 ===
