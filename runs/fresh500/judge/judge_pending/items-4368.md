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

=== ITEM id=c3a3067b0aa91528 ===
Gold sentences and facts:
Sentence 0: Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio headsets on Delta flights.
  Fact 0.0: Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals on Delta flights
  Fact 0.1: Cardholders can get 20% back as a statement credit when they purchase eligible in-flight food on Delta flights
  Fact 0.2: Cardholders can get 20% back as a statement credit when they purchase eligible alcoholic beverages on Delta flights
  Fact 0.3: Cardholders can get 20% back as a statement credit when they purchase eligible audio headsets on Delta flights
Sentence 1: That’s only $20 off, but it marks the first discount we’ve seen for the top pick in our wireless earbuds buying guide.
  Fact 1.0: The deal is only $20 off
  Fact 1.1: The deal is the first discount the authors have seen for the top pick in their wireless earbuds buying guide

Retrieved items:
<item 1>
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
</item 1>

<item 2>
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
</item 2>

<item 3>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Best Sony deals

Sony WH-1000XM5

They aren’t a huge departure from the previous model, but the Sony WH-1000XM5 are still our favorite pair of noise-canceling headphones. The XM5s improve on all
of the features that made the XM4s so awesome by providing better active noise cancellation, improving the voice call quality, and boosting the overall sound of
the already excellent headphones. While the lack of new features is a bit disappointing, the Sony XM5s remain one of our top recommendations for anyone looking
for a premium pair of noise-canceling headphones.

Right now you can buy the headphones for around $328 ($70 off) from B&H Photo, Best Buy, and Target.

Sony WH-1000XM4 deals

The WH-1000XM5’s predecessor, Sony’s WH-1000XM4, are still a terrific pair of headphones even if they’re older. They offer excellent noise cancellation, good
sound, and the ability to pair to two devices simultaneously.
</item 3>

<item 4>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Like many Sony headphones, it also comes with a number of useful bonus features; “Speak-to-Chat,” for instance, automatically pauses your music when you start
speaking.

Sony WF-1000XM5

For an in-ear pair, the Sony WF-1000XM5 is also on sale for $248 at Amazon, B&H and others. (Yes, Sony’s headphone naming scheme is bad.) That matches the
lowest price we’ve seen and comes in $52 below Sony’s usual list price. This set tops our list of the best wireless earbuds and earned a score of 87 in our
review this past July. Like the over-ear XM5 above, it offers a host of useful features, a warm yet customizable sound, powerful ANC and a comfortably snug fit
that naturally isolates a good chunk of outside noise on its own. Battery life should sit around seven to eight hours with average use.
</item 4>

<item 5>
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
</item 5>

<item 6>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Sony Prime Day headphone deals

Sony WH-1000XM4

Sony WH-1000XM4 $248 $348 Save $100 See at Amazon

The Sony WH-1000XM4 is back down to $248, which is $20 more than its all-time low but roughly $80 below its average street price. This is Sony’s last-gen pair
of wireless noise-cancelers, but it still delivers powerful ANC, 30-ish hours of battery life and a similarly rich feature set as the newer WH-1000XM5 (which
isn't on sale as of this writing). Unlike its successor, it can also fold up for easier storage. It doesn’t have the XM5’s adaptive ANC system, however, and its
mic quality isn’t as clear. It’s slightly heavier too, plus it sounds a bit boomier out of the box. But for less than $250, it remains a great value. We gave
the XM4 a review score of 94 back in 2020.
</item 6>

<item 7>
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
</item 7>

<item 8>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
We gave the XM4 a review score of 94 back in 2020.

Sony WF-1000XM5

Sony WF-1000XM5 $278 $300 Save $22 See at Amazon

The in-ear Sony WF-1000XM5, meanwhile, are on sale for $278. That’s only $20 off, but it marks the first discount we’ve seen for the top pick in our wireless
earbuds buying guide. We gave this true wireless pair a score of 87 earlier this year: Like Sony’s over-ear models, it comes with a range of useful features,
powerful noise cancellation and a warm yet detailed default sound. The design here is also much more agreeable than previous Sony earphones.

Sony LinkBuds S

Sony LinkBuds S $128 $200 Save $72 See at Amazon

The Sony LinkBuds S are on sale for $128, which is a price we’ve seen in the past but still takes about $30 off the pair’s average street price.
</item 8>

<item 9>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Normally, these noise-canceling earphones go for $300. Like the over-ear XM5, this in-ear model delivers excellent ANC (with strong passive isolation), loads of
helpful features and a warm sound that's fun out of the box but can be customized if needed. Battery life is decent at seven or eight hours per charge and,
notably, the design is lighter, smaller and altogether more comfortable than past Sony earbuds. The WF-1000XM5 earned a score of 87 in our review this past
July.

Bose QuietComfort Ultra

The latest flagship noise-cancelling headphones from Bose, the QuietComfort Ultra is seeing a $50 discount at Amazon, Walmart and Bose direct, among others.
These headphones debuted last month and retail for $429 at full price. One of our concerns in our review was that higher MSRP, so this deal takes some of the
sting out of the purchase.
</item 9>

<item 10>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio
headsets on Delta flights. Baggage insurance. Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance
coverage—which kicks in if your baggage is stolen, lost, or damaged.

Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance coverage—which kicks in if your baggage is
stolen, lost, or damaged. Car Rental Loss and Damage Insurance. A cardholder can get damage and theft insurance on their car rental. Cardholders must use their
card to book the rental and decline the collision damage waiver at the agency to receive it.
</item 10>

<item 11>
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
</item 11>

<item 12>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds are on sale for $278 for Prime Day, which is their best price yet. These are the best wireless earbuds on the market right
now, and Sony improved upon it's already remarkable buds with a more comfortable fit, better sound quality and features likes adaptive sound and Speak-to-Chat.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is on sale for $54, which matches its all-time low and comes in $25 less than usual. The Space A40 is the top pick in our guide to
the best budget wireless earbuds, as it includes a host of features that belie its price: adaptive ANC, multi-device pairing, wireless charging, a transparency
mode and up to 10 hours of battery life. Its audio quality and ANC aren’t quite as powerful as more expensive pairs, but both are more than effective enough for
the money.
</item 12>

<item 13>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
In general, you wouldn’t buy the Air for things like high-res media editing, though its M2 chip is still plenty powerful for everyday tasks.

If you do need more storage space, the 512GB model with 8GB of RAM is on sale for a low of $1,249. Variants with double the RAM are up to $250 off as well.
Meanwhile, the 13.6-inch MacBook Air isn’t discounted on Amazon, but it’s down to $899 at Best Buy. That’s $200 off the notebook’s list price.

Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds went down to $278 for Prime Day and are still going for that price today. That's a $22 discount and their best price yet. We
think these are the best wireless earbuds on the market right now. Sony improved upon it's already remarkable buds with a more comfortable fit, better sound
quality and features likes adaptive sound and Speak-to-Chat.
</item 13>

<item 14>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The XM5 is the top recommendation in our guide to the best wireless headphones, as it offers a comfortable design, powerful ANC, crisp call quality and 30 or so
hours of battery life. It also comes with a number of useful bonus features such as "Speak to Chat," which automatically pauses your music when you start
talking to somebody else. By default, its bass-heavy sound plays well with hip-hop and EDM, though you can easily customize the EQ curve through Sony's app. We
gave the XM5 a score of 95 in our review last year.

Sony WF-1000XM5

Sony's WF-1000XM5, meanwhile, is the top choice in our guide to the best wireless earbuds, and it's now down to a new low of $248 at Amazon, B&H and other
retailers. Several other retailers have it for $2 more. Normally, these noise-canceling earphones go for $300.
</item 14>

<item 15>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta has more than 20 airline partners, so cardholders can book through airlines like Air France and Virgin Atlantic—though the 15% discount only applies to
Delta and Delta Connection® flights.

This discount is a reason to hold onto the card long-term as you could save thousands of miles over the course of a year if you are a heavy Delta user. The best
bargains on award flights are found through Delta SkyMiles Award Deals. Recent deals from Seattle (SEA) have included Chicago (ORD) for 8,000 miles or Auckland,
New Zealand (AKL) for 64,000 one way in economy plus taxes and fees. Flash sales come and go so it’s a good idea to keep an eye on the site.

Other options include booking travel through Delta Vacations, using miles for upgrades or even buying champagne at the Delta Sky Club. That said, your best
value will most likely be on award tickets.
</item 15>

<item 16>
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
</item 16>

<item 17>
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
</item 17>

<item 18>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
For $99 a year, cardholders receive benefits like priority boarding, the first checked bag benefit (and for guests), discounts on in-flight purchases, and
baggage insurance. The card, however, doesn’t provide access to Delta Sky Club or Delta’s airport lounges.

The rewards structure on this card is decent, but it’s nothing to write home about—the card offers 2x miles on just a handful of categories like advertising,
shipping, and dining.

A big benefit of the Delta SkyMiles Gold Business Card is the welcome bonus: 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your
first 6 months of card opening. And cardholders who use their miles to purchase flights get even more benefits—customers receive a 15% discount when they use
miles to buy Delta flights on the Fly Delta app or the Delta website.
</item 18>

<item 19>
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
</item 19>

<item 20>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The best headphone and earbud deals

Sony WH-1000XM4 $ 250 $ 350 29 % off $ 250 $ 250 $ 350 29 % off Sony’s over-ear XM4s can last up to 30 hours on a single charge and provide a comfortable
listening experience thanks to their plush ear pads. Read our review. $250 at Best Buy

Sony WF-1000XM5 $ 280 $ 300 7 % off $ 280 $ 280 $ 300 7 % off Sony’s flagship WF-1000XM5 earbuds improve upon the previous model with richer sound quality,
slightly more powerful ANC, and vastly improved comfort thanks to their reduced size and weight. Read our review. $280 at Best Buy

Sony’s LinkBuds normally retail for $179.99, but you can snag a pair for $129.99 at Best Buy right now.
</item 20>
=== END ITEM id=c3a3067b0aa91528 ===

=== ITEM id=f158b53d8ae678b4 ===
Gold sentences and facts:
Sentence 0: But sportsbooks are also gathering this information, and they begin to tighten the NBA Rookie of the Year lines in response.
  Fact 0.0: Sportsbooks are also gathering this information.
  Fact 0.1: Sportsbooks begin to tighten the NBA Rookie of the Year lines in response.
Sentence 1: From there, you can claim your welcome bonus, which can come in many forms (be sure to read the requirements of any welcome bonus before using it).
  Fact 1.0: From there, a person can claim a welcome bonus.
  Fact 1.1: Welcome bonuses can come in many forms.
  Fact 1.2: Read the requirements of any welcome bonus before using it.

Retrieved items:
<item 1>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Once the season has started and you get to see how the various rookies are performing, you can gather the relevant data. But sportsbooks are also gathering this
information, and they begin to tighten the NBA Rookie of the Year lines in response.

So, while you can better guess which player will hoist the Wilt Chamberlain Trophy, the odds will be tighter, and your potential return on your wager will be
reduced.

Pros and cons of betting early on the NBA Rookie of the Year:

Pros:

You have an opportunity to find better value.

The betting odds are fresh and haven't been adjusted.

Cons:

There is a much higher risk as a player's performance, health, and team dynamic can change throughout the season.

You’ll find limited information to make an informed bet.

Pros and cons of waiting to bet on the NBA Rookie of the Year:

Pros:

There is a lot more information available to make an informed bet.

You don’t risk betting on a player not remotely in contention.

Cons:

There is a reduced opportunity to find value.
</item 1>

<item 2>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Bettors across the country can wager on which player they believe will win the coveted NBA Rookie of the Year award as part of NBA futures betting.

Like other NBA futures odds, this can be bet on before the start of the NBA regular season and throughout the year. The best NBA betting apps make it simple and
convenient.

Below, you can check the latest NBA Rookie of the Year odds as posted at online sportsbooks and how to bet on them.

Current NBA ROTY odds

Check the current NBA ROTY odds below. Click on any odds to claim your bonus and get started.

Who are the NBA RoY odds favorites?

Victor Wembanyama: Coach Gregg Popovich's Spurs have a gem in Victor Wembanyama, a generational talent and a strong Rookie of the Year contender. Even with a
young roster and potential load management, Wembanyama's undeniable impact is evident.

His elite defense, highlighted by his 7-foot-4 height and 8-foot wingspan, allows him to dominate where others can't.
</item 2>

<item 3>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Player props could focus on how many points a player scores or how many rebounds he pulls down. These are typically provided in an over/under format.

Then, team props can range from which team will score the first bucket to the total points scored in a quarter to which team will lead at halftime. The
selection is often robust, especially when high-profile teams play.

Futures bets are exactly what their name implies: bets on events that will happen in the future. Common futures markets include:

and much more. You can usually bet on NBA futures odds throughout the year, including well before the season starts and throughout the regular season. The
further away from the event, the more likely you will find heavier odds in your favor.

Is NBA betting legal in the U.S.?

In the US, the landscape of sports betting, specifically NBA betting, has evolved considerably. While NBA betting is permitted, its legality varies across the
nation. The significant turning point came in 2018 when the US Supreme Court made a pivotal decision.
</item 3>

<item 4>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Season Player Position Team 2023 Paolo Banchero Forward Orlando Magic 2022 Scottie Barnes Forward Toronto Raptors 2021 LaMelo Ball Guard Charlotte Hornets 2020
Ja Morant Guard Memphis Grizzlies 2019 Luka Dončić Guard/Forward Dallas Mavericks 2018 Ben Simmons Forward/Guard Philadelphia 76ers 2017 Malcolm Brogdon Guard
Milwaukee Bucks 2016 Karl-Anthony Towns Center Minnesota Timberwolves 2015 Andrew Wiggins Forward/Guard Minnesota Timberwolves 2014 Michael Carter-Williams
Guard Philadelphia 76ers 2013 Damian Lillard Guard Portland Trail Blazers 2012 Kyrie Irving Guard Cleveland Cavaliers 2011 Blake Griffin Forward Los Angeles
Clippers 2010 Tyreke Evans Guard/Forward Sacramento Kings

What other NBA futures can I bet on?

Rookie of the Year is not the only form of NBA futures betting.
</item 4>

<item 5>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Look for a quality welcome bonus for new players and attractive promotions for existing customers.

Also known for being in the DFS market, FanDuel has one of the largest followings in the country. It offers competitive odds for NBA ROTY and has one of the
best sports betting apps. Look for a quality welcome bonus for new players and attractive promotions for existing customers. BetMGM Sportsbook: As one of the
most recognizable names in the gambling industry, BetMGM knows how to attract and keep customers with competitive odds for all bet types, including futures bets
and the NBA Rookie of the Year. BetMGM offers many deposit and withdrawal options and 24/7 customer service, and generous sports betting bonuses and promotions.

As one of the most recognizable names in the gambling industry, BetMGM knows how to attract and keep customers with competitive odds for all bet types,
including futures bets and the NBA Rookie of the Year. BetMGM offers many deposit and withdrawal options and 24/7 customer service, and generous sports betting
bonuses and promotions.
</item 5>

<item 6>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
His wingspan and defensive prowess will challenge opponents. Offensively, he capitalizes on mismatches and has diverse scoring abilities, from the paint to the
3-point line. His underrated passing syncs well with OKC's pace and style.

How to bet on NBA Rookie of the Year

The first thing you need when preparing to bet on the NBA Rookie of the Year Award, or any other bet, is an account at an online sportsbook.

Signing up for a new betting account doesn’t take much time. Once you visit the online sportsbook you’re interested in, click a “sign up” or “register” button.
This will take you to a form for your details. Fill that out and accept the sportsbook’s terms and conditions.

At that point, you’ll be able to claim your welcome bonus, which you’ll qualify for by following the link on this page from our site to the online sportsbook.
If you need to enter a code to get the bonus, you’ll also find that code on our site.
</item 6>

<item 7>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
What makes NBA betting special or unique?

Basketball odds are known to fluctuate more than those of other sports. The factors that play into those lines shifting can range from having only a few impact
players per team to the sheer frequency of games.

By following a single team, you can track its momentum swings, which players tend to get on hot or cold streaks, or how well they play at home vs. on the road.
You can use that information to your advantage for both pre-game and live wagers.

Similar categories of moneylines, spreads, totals, and NBA prop bets should appear across both formats.

The NBA is also special because of the number of bets available for every game, ranging from pre-game to live betting and parlays.

When you add up the standard bets, game props, player props, in-game betting, and more, there’s a staggering volume of bets for every NBA game at online
sportsbooks.
</item 7>

<item 8>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
The significant turning point came in 2018 when the US Supreme Court made a pivotal decision. It overturned a longstanding federal law and allowed individual
states the autonomy to determine their own sports betting regulations.

This groundbreaking decision sparked a wave of change. Since that landmark ruling, over 30 states have embraced sports betting, including wagers on the NBA. For
those residing or visiting betting-friendly states, the experience promises fairness and security.

State-regulated online betting platforms are in place, ensuring that bettors receive fair odds. Furthermore, these platforms adhere to strict standards,
ensuring a safe and transparent betting environment for everyone involved.

Related Pages:
</item 8>

<item 9>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Ensure the site has a responsible gaming section.

The overall user experience should be smooth and hassle-free.

Safety and Security:

Top NBA betting sites prioritize users' safety.

Ensure your personal information is secure.

Some sportsbooks excel in ensuring cybersecurity; always go for those with solid reputations.

How to find the best NBA lines

Not all sportsbook betting odds are created equal. If you're willing to put in some legwork, you can shop for the best NBA lines to maximize your potential
return.

Movement in the odds depends on multiple factors, including team news, injuries, public betting, recent play, and even the number of games a team plays in a
row.

Oddsmakers use all the available information to craft their lines, and you can find value in shopping around for the most favorable lines and odds.

You can use our NBA odds page (see link above) to find the best lines for your prospective bet, or you can open accounts at multiple sportsbooks and do the
shopping yourself.
</item 9>

<item 10>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Rookie of the Year is not the only form of NBA futures betting. Legal online sportsbooks have a wide selection of NBA futures you can bet on, including:

In addition to futures bets, you can wager on many NBA bets during the regular season and postseason. NBA game lines (moneylines, point spreads, and totals) are
the most popular, but you’ll also be able to bet on NBA team and player props, parlays, and more.

The NBA is the second-most popular odds market to bet on in the US, behind NFL betting odds. That means every online betting site always has a great selection
of NBA odds.
</item 10>

<item 11>
The October 2023 article named Victor Wembanyama the early NBA Rookie of the Year favorite, citing his elite size, defense and offensive potential. Scoot
Henderson and Chet Holmgren were other leading contenders. ROTY futures are available before and during the season; betting early may offer better value but
carries greater uncertainty, while waiting provides more performance data but typically worse odds. The article outlines sportsbook sign-up and wagering steps,
urges legal betting, and lists DraftKings,
</item 11>

<item 12>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
DraftKings Sportsbook: DraftKings, known as a daily fantasy sports operator before becoming a renowned sportsbook, offers up a nice variety of futures bets,
including the NBA Rookie of the Year award. The online sportsbook and betting app are intuitive and offer an easy-to-understand betting experience.
Additionally, DraftKings fields a competitive welcome bonus for new players.

DraftKings, known as a daily fantasy sports operator before becoming a renowned sportsbook, offers up a nice variety of futures bets, including the NBA Rookie
of the Year award. The online sportsbook and betting app are intuitive and offer an easy-to-understand betting experience. Additionally, DraftKings fields a
competitive welcome bonus for new players. FanDuel Sportsbook: Also known for being in the DFS market, FanDuel has one of the largest followings in the country.
It offers competitive odds for NBA ROTY and has one of the best sports betting apps. Look for a quality welcome bonus for new players and attractive promotions
for existing customers.
</item 12>

<item 13>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Cons:

There is a reduced opportunity to find value.

The odds may not be as favorable.

Keep in mind that it’s always important to take into consideration your risk tolerance while you weigh the potential rewards. No matter when you decide to make
your wager, always gather as much information as possible before risking your hard-earned money.

Who are the past NBA ROTY winners?

For context, here is a list of the National Basketball Association Rookie of the Year winners since 2010.
</item 13>

<item 14>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
We urge you to read the requirements for any available promotions and offers before accepting them so you’re aware of any restrictions before betting.

You can now place your initial deposit, which is easy at online betting sites thanks to various deposit and withdrawal options.

To bet on the NBA Rookie of the Year, navigate to the basketball section of the sportsbook website, select the NBA, and go to the futures tab.

You’ll find Rookie of the Year odds, NBA MVP odds, and more there. Select the bet you want to make, enter the amount you want to bet, and finalize your bet
slip.

Ensure you’re using only legal online sportsbooks for any type of betting. Offshore sportsbooks advertise widely on the internet, but they are illegal and offer
no protection against fraud and other criminal activities.

Best sportsbooks for NBA Rookie of the Year odds

Here are some of the best sports betting sites where you can bet on the next NBA Rookie of the Year.
</item 14>

<item 15>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
See more: Best NCAA basketball betting sites

2023-24 NBA Season

October 24 Regular season begins November 3 - December 9 In-season tournament February 16-18 All-Star Weekend 2024 April 14 Regular season ends April 16-19
Play-in tournament April 20 Playoffs begin June 6 NBA Finals Game 1

NBA spreads, money lines, and over/unders

For anyone new to NBA betting, the staple wager types are:

NBA point spreads: Bet on games via margins of victory or loss. Say the New York Knicks are -7.5 favorites over the Miami Heat. That means the Knicks need to
win the game by 8 points to win a spread bet. On the other hand, the Heat can lose by up to 7 points (or win outright).

NBA moneylines: The simplest form of betting. You pick the winner of the game, and if you’re right, you’ll get paid out based on the odds when you finalize your
bet slip.
</item 15>

<item 16>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
With legal sports betting now at your fingertips in over 30 states, it’s easier than ever to bet on basketball at one of the best NBA betting sites.

The NBA gives you plenty of games, teams and players to bet on across hundreds of odds markets. As a bettor, you'll want to find the best NBA betting lines
night after night plus NBA futures markets from NBA Finals odds to Rookie of the Year odds.

See below for where to look and more on betting on the NBA at the best sports betting sites.

Best NBA betting sites for 2023

When it comes to betting on the NBA, you can choose any online betting site and have plenty of odds to choose from.

You can bet everything from moneylines, totals, and point spreads to player props for scoring, rebounding, and assists, or futures bets like odd to win the
Eastern Conference or individual award winners like NBA MVP odds.

Here are our favorite sportsbooks for NBA betting.
</item 16>

<item 17>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Either way, the line shopping strategy is designed to help you maximize your potential return.

NBA live betting

Thanks to the increased popularity of online sports betting apps, in-game betting has exploded nationwide. Also known as live betting, in-game betting allows
you to bet on a game while it’s unfolding.

The action is fast, and the odds are constantly shifting, making for a new way to enjoy the flow of a game while still staying engaged as a bettor.

Depending on the sportsbook, there is usually a strong variety of live betting opportunities. You’ll find game and player prop bets like whether the next bucket
will be worth one, two, or three points.

You can bet on the team leading at the end of the current quarter or on whether there will be a comeback victory. You can even boil live betting down to the
results of the next possession.

The most popular sportsbook apps, such as DraftKings, FanDuel, and BetMGM, offer NBA in-game betting, though each has its lines and betting opportunities.
</item 17>

<item 18>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
If you need to use a bonus or promo code, enter it at this stage. Once you’ve signed up, make your initial deposit, and you’re ready to start NBA betting.

See more: Best NBA betting promos

What to look for in an NBA betting site

Here are some key factors to consider:

Deposits and Payouts:

Check if funds are available instantly after depositing.

Understand the variety of deposit methods the sportsbook offers.

For payouts, know the withdrawal methods and wait times.

Be aware of any limits or restrictions on withdrawals.

NBA Odds:

Always select betting sites offering the best NBA odds for long-term benefits.

Odds can differ among sportsbooks; getting the best deal can increase your winnings.

For instance, consider using both if one book offers the Boston Celtics at +800 and another at +1500.

User Experience:

Assess how easy it is to navigate the site.

Gauge the efficiency of customer support.

Ensure the site has a responsible gaming section.

The overall user experience should be smooth and hassle-free.
</item 18>

<item 19>
NBA Rookie of the Year Odds - Wembanyama the early favorite (Sporting News, 2023-10-04T22:54:23+00:00)
Caesars Sportsbook: Caesars knows its way around sports betting when you use its app and online sportsbook. It offers favorable odds for almost every bet type,
including NBA ROTY betting, and offers a nice variety of deposit and withdrawal options. Additionally, Caesars has a competitive welcome bonus for new players
and runs NBA betting promos for existing players.

When is the best time for NBA ROTY odds?

The earlier you bet on NBA ROTY, the better the odds. But you’ll be doing so without much information that could be key in making an educated decision.

Conversely, if you wait for the data you need for an informed bet, the odds will tighten up, and you will see less of a return on your wager.

When the lines are first released for NBA ROTY honors, the season hasn’t even started yet, so there are no statistics, trends, or player news. The pre-season
odds are so favorable because even the oddsmakers don’t have the data to craft more specific lines.
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=f158b53d8ae678b4 ===

=== ITEM id=6f6d5deb6b8fd2bc ===
Gold sentences and facts:
Sentence 0: So they could be used to build solar panels that soak up sunlight well in different conditions.
  Fact 0.0: The materials could be used to build solar panels.
  Fact 0.1: Those solar panels would soak up sunlight well in different conditions.
Sentence 1: Bawendi said he was not thinking about the possible applications of his work when he started researching quantum dots.
  Fact 1.0: Bawendi said he was not thinking about the possible applications of his work when he started researching quantum dots.

Retrieved items:
<item 1>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
“I certainly was not expecting this,” Brus said.

Brus said he was glad to see recognition for the area of chemistry he practices. The practical applications of quantum dots, like creating the colors in
flatscreen TVs, are something he was hoping for when he started the work decades ago, he said.

“Basic research is extremely hard to predict exactly how it’s going to work out,” Brus said. “It’s more for the knowledge base than it is for the actual
materials. But in this case, it’s both.”

Ekimov is the former chief scientist at Nanocrystals Technology, a company based in New York where he started working in 1999. The Swedish academy credited him
with demonstrating in the early 1980s that the size of copper chloride nanoparticles affected the colors in glass.

“It was really nice that we got it after 40 years of work,” Ekimov told the AP.
</item 1>

<item 2>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
One useful quality that changes with a quantum dot’s size is its color. Usually, “if you want to make different colors with molecules, you would choose a new
molecule,” Linke said. That is, a new set of atoms arranged in a different structure.

But changing a quantum dot’s size can change its color without changing its molecules. Quantum dots give off fluorescent light of different colors when they are
bathed in laser light. Smaller dots give off bluer light. Bigger dots give off redder light.

Dots of the same size made from different materials may give off slightly different colors. Quantum dots are usually made from semiconductors. Such materials
include graphene, selenite or metal sulfides. By adjusting the sizes and materials of quantum dots, chemists can alter their properties for a huge range of
uses.

Possible after all

Scientists suspected that nanoparticles’ sizes could alter their properties nearly a century ago. But at the time, it seemed impossible to actually make such
particles.
</item 2>

<item 3>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
But at the time, it seemed impossible to actually make such particles. To do that, researchers would need a material with a perfect crystal structure. They’d
also have to be able to control the size of that tiny speck extremely precisely. So precisely, in fact, that they’d have to sculpt the particle one layer of
atoms at a time.

Then, in the early 1980s, Ekimov and Brus each showed this could be done. The two did not work together. Ekimov created quantum dots with glass. Adding copper
chloride to the glass produced tiny crystals. Ekimov then showed that the size of those crystals was linked to the color of the glass.

Brus made a similar discovery. He showed that there was a link between size and color for nanosize particles floating in a solution or in a gas.

Those discoveries stirred up intense interest in how such dots could be used. But making quantum dots for specific uses would require precisely controlling the
dots’ size.
</item 3>

<item 4>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
But making quantum dots for specific uses would require precisely controlling the dots’ size.

Educators and Parents, Sign Up for The Cheat Sheet Weekly updates to help you use Science News Explores in the learning environment Client key* E-mail Address*
Go Thank you for signing up! There was a problem signing you up.

A decade later, Bawendi devised a method to do just that. His technique allowed him to stop the growth of tiny crystals in a solution when they reached a
desired size. Here’s how it worked. He first injected chemicals into a solution that instantly formed tiny crystals. Then, he tweaked the temperature of the
solution to halt the crystals’ growth.

“I’m deeply honored and surprised and shocked by the announcement this morning,” Bawendi said October 4. He spoke at an MIT news conference. “I’m especially
honored to share this with Lou Brus,” Bawendi said of his mentor. “I tried to emulate his scholarship and his mentoring style as a professor myself when I came
to MIT.”
</item 4>

<item 5>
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
</item 5>

<item 6>
10 scorching-hot discoveries made about the sun in 2023 (Live Science: The Most Interesting Articles, 2023-12-24T14:00:00+00:00)
Back when the current solar cycle began in 2019, forecasts from space weather scientists suggested that the solar maximum would arrive sometime from 2025 onward
and be relatively weak compared to past solar cycles. However, numerous warning signs early in the year, including rising sunspot numbers , powerful X-class
solar flares and changes in Earth's upper atmosphere , hinted that the solar cycle was not progressing as expected.

In June, Live Science published an exclusive, in-depth feature on the upcoming solar maximum, which revealed that the explosive peak would likely arrive by 2024
and be more active than the initial forecast suggested. And in October, space weather scientists released an updated forecast for the current solar cycle, which
is more in line with what experts told Live Science.

When solar maximum does arrive, we can expect to be bombarded with more solar storms, which will result in frequent auroral displays , radio blackouts,
potential satellite problems and disruptions to the migration patterns of some animals .
</item 6>

<item 7>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
But it wasn’t until several decades later that scientists could manufacture quantum dots in a lab.

In the 1980s, Ekimov, 78, and Brus, 80, honed the theory and developed early laboratory techniques for creating particles that emit varying colors by adjusting
sizes. In 1993, Bawendi, 62, developed new chemical methods for producing the particles quickly and uniformly — which soon enabled a variety of scalable
commercial applications, including in electronics displays.

Judy Giordan, president of the American Chemical Society, said she was thrilled at this year’s winners.

“What we care about a lot in chemistry is being able to make and tailor novel structures and architectures to solve problems that help people and the planet,”
Giordan said.
</item 7>

<item 8>
2023’s solar discoveries included: an earlier, stronger-than-expected solar maximum; a corona slightly smaller than estimated; aurora-like radio emissions above
sunspots; evidence in tree rings of a potentially record-breaking storm 14,000 years ago; experiments suggesting ancient superflares could have helped form
life’s chemical building blocks; a speculative dark-matter-neutrino link; evidence of eight-year solar cycles during the Maunder Minimum; an explanation for
flare “heartbeat” signals; dense
</item 8>

<item 9>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Asked about the leak, he said he didn’t know he’d been made a Nobel laureate until he was called by the academy.

Bawendi said he was not thinking about the possible applications of his work when he started researching quantum dots.

“The motivation really is the basic science. A basic understanding, the curiosity of how does the world work? And that’s what drives scientists and academic
scientists to do what they do,” he said.

Brus, a professor emeritus at Columbia, said he didn’t pick up the phone when the early morning call came from the Swedish academy to notify him.

“It was ringing during the night, but I didn’t answer it because I’m trying to get some sleep, basically,” he told The Associated Press. He finally saw the news
online when he got up around 6 a.m.

“I certainly was not expecting this,” Brus said.
</item 9>

<item 10>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
This opened up a world of possible uses for the dots.

For one thing, quantum dots can be used to subtly change the color of LED lights. This can dramatically improve the lights’ energy efficiency.

Quantum dots are also useful in medicine. They can be injected into the body and attached to cells from the body’s immune system. Such cells swarm cancerous
tissues. By tagging the cells with fluorescent quantum dots, surgeons can spot even hard-to-see tumors inside the body.

Quantum dots can also be tuned to absorb different colors of light. So they could be used to build solar panels that soak up sunlight well in different
conditions. The dots may even be used to build quantum computers. Such computers promise to run much faster than any normal computer ever could.

This year’s chemistry Nobel is well-deserved, says Warren Chan. He’s a biomedical engineer and chemist at the University of Toronto in Canada. “They’re the ones
who built the foundation,” Chan says of the winners.
</item 10>

<item 11>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
The trio will split a prize of 11 million Swedish kronor, or about $1 million. The Royal Swedish Academy of Sciences announced the honor October 4.

Chemist Moungi Bawendi (left), chemist Louis Brus (middle) and physicist Alexei Ekimov (right) have split the 2023 Nobel prize in chemistry. MIT, Columbia
University, Nexdot

A new kind of material

“Quantum dots are a new class of materials, different from molecules,” said Heiner Linke. A member of the Nobel committee, he spoke at the award announcement.

Quantum dots are each a few billionths of a meter across. At such a tiny scale, their qualities are governed by the weird laws of quantum mechanics. Those
quantum laws rule that changing the dots’ size alters their properties. That includes how the dots interact with light and electricity. It also includes their
magnetic properties and at what temperature they melt.

One useful quality that changes with a quantum dot’s size is its color.
</item 11>

<item 12>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Three scientists won the Nobel Prize in chemistry Wednesday for their work on quantum dots — tiny particles just a few nanometers in diameter that can release
very bright colored light and whose applications in everyday life include electronics and medical imaging.

Moungi Bawendi of MIT, Louis Brus of Columbia University, and Alexei Ekimov of Nanocrystals Technology Inc., were honored for their work with the tiny particles
that “have unique properties and now spread their light from television screens and LED lamps,” according to the Royal Swedish Academy of Sciences, which
announced the award in Stockholm.

The suspense surrounding the academy’s decision took an unusual turn when Swedish media reported the winners several hours before the prize was announced. The
advance notice apparently came from a news release sent out early by mistake.WHAT DISCOVERY WON THE NOBEL PRIZE IN CHEMISTRY?
</item 12>

<item 13>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
“I tried to emulate his scholarship and his mentoring style as a professor myself when I came to MIT.”

Bawendi started working on quantum dots after meeting Brus. The two worked at Nokia Bell Labs, headquartered in Murray Hill, N.J. There, researchers needed
high-quality quantum dots to study the physics of nanoparticles.

“It wasn’t because I wanted to make the best quantum dots possible for application,” Bawendi said. “It was because we needed to make the best possible quantum
dots to study them.” It took years of trial and error to work out the method.

In this microscope image, quantum dots light up mouse intestines. Red and green represent proteins illuminated by fluorescing quantum dots. Provided by Thermo
Fisher Scientific. Image by Thomas Deerinck and Mark Ellisman/National Center for Microscopy and Imaging Research

Applications abound

Bawendi’s work made it possible to manufacture quantum dots with specific sizes — and therefore specific properties. This opened up a world of possible uses for
the dots.
</item 13>

<item 14>
The 2023 Chemistry Nobel honored Bawendi, Brus and Ekimov for quantum dots, whose size controls color; precise scalable production enabled applications in
displays and LEDs. New hydrogels may harvest 2–5 liters of water daily using sunlight and improve zinc–iodine batteries. Climate scientist Peter Kalmus, facing
climate grief, found resilience and preparedness at an off-grid Maine community. MXene sheets could capture and convert CO₂, but cost, production and reuse
remain
</item 14>

<item 15>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Quantum dots are tiny inorganic particles that glow a range of colors from red to blue when exposed to light. The color they emit depends upon the size of the
particle.

Scientists can engineer the dots from materials that include gold to graphene to cadmium, and create their color by controlling their size. The tiniest
particles, in which electrons are most tightly confined, emit blue light. Slightly larger particles, in which electrons bounce around a longer wavelength, emit
red light.

Chemists sometimes compare the size of the particle itself to a confining box.

The underlying “particle in a box” theory of quantum mechanics was first described nearly a century ago. But it wasn’t until several decades later that
scientists could manufacture quantum dots in a lab.
</item 15>

<item 16>
Nobel Prize winner shocked by early morning phone call from Sweden: 'It was ringing during the night, but I didn’t answer it because I’m trying to get some
sleep, basically' (Fortune, 2023-10-04T21:15:43+00:00)
Rigoberto Advincula, a materials chemist at Oak Ridge National Laboratory in Tennessee, said the work helped bridge the fields of physics and chemistry, adding:
“This technology is very easy to reproduce — that’s why it became so popular and so widespread.”

Today quantum dots are commonly used in electronics displays and biomedical imaging. The florescent quality of the particles allows researchers to track how
drugs are delivered within the human body, as well as to study the precise location and growth of a tumor, for example.WERE THE WINNERS ANNOUNCED PREMATURELY?

Swedish media reported hours before Wednesday’s announcement that the Royal Swedish Academy of Sciences had sent out a news release that identified Bawendi,
Brus and Ekimov as the latest Nobel laureates.

Public broadcaster SVT said the release said they were receiving the prize for the “discovery and synthesis of quantum dots.”
</item 16>

<item 17>
The 2023 Nobel Prize in Chemistry went to Moungi Bawendi (MIT), Louis Brus (Columbia) and Alexei Ekimov (Nanocrystals Technology) for discovering and creating
quantum dots—nanoparticles whose size determines their light-emitting color and other properties. Ekimov and Brus demonstrated size-dependent effects in the
1980s; Bawendi developed precise, scalable synthesis in 1993. Dots now enhance displays and LEDs and support
</item 17>

<item 18>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
Listen to this story: Have feedback on the audio version of this story? Let us know!

Typically, matter made of the same kinds of atoms arranged in the same way has the same properties. But tiny specks called quantum dots are special. They can
contain the same molecules yet have different colors and other qualities depending on their size. The ability to make a whole rainbow of quantum dots simply by
tweaking their size makes the dots highly useful. They light up TV screens and help doctors see inside the body. Now, the 2023 Nobel Prize in chemistry honors
three scientists who discovered and created quantum dots.

One of those scientists is Moungi Bawendi. He’s a chemist at the Massachusetts Institute of Technology (MIT) in Cambridge. The second winner is chemist Louis
Brus. He’s based at Columbia University in New York City. The final winner is Alexei Ekimov. This physicist now works at Nanocrystals Technology, Inc., in
Briarcliff Manor, N.Y.
</item 18>

<item 19>
Creation of quantum dots wins 2023 chemistry Nobel (Science News For Students, 2023-10-04T21:11:57+00:00)
“They’re the ones who built the foundation,” Chan says of the winners. “I’m really happy that the field is getting credit for really changing the world.”

Chan and his colleagues found one of the first uses for quantum dots in the 1990s. Their group used quantum dots to tag cells in lab experiments. But the Nobel
committee doesn’t just look at past impacts of a discovery, Chan notes. They also consider the effects a discovery may have in the future. And quantum dots
could have a whole medley of uses not yet explored. Chan’s team, for instance, is now using quantum dots to detect infections such as flu and HIV.

“I was absolutely thrilled to see this,” says Judith Giordan. She’s the president of the American Chemical Society. “We have three people recognized who brought
this technology from a dream, a hope, a theoretical construct … all the way through synthesis and manufacture.”
</item 19>

<item 20>
New ultrathin materials can pull climate-warming CO2 from the air (Science News For Students, 2023-12-15T11:30:00+00:00)
Otherwise, that would defeat their use in carbon capture.

Educators and Parents, Sign Up for The Cheat Sheet Weekly updates to help you use Science News Explores in the learning environment Client key* E-mail Address*
Go Thank you for signing up! There was a problem signing you up.

MXenes also cost a lot to make. The high cost of making these materials would be less important if they could withstand thousands of CO 2 capture-and-release
cycles. That way, scientists wouldn’t have to keep making new MXenes.

So far, no one has tested MXenes’ durability for stored CO 2 removal and reuse. Still, it helps that MXenes are mechanically rugged. Research has shown that
certain types can be as strong as steel.

The Riverside group’s new paper also points to a related family of nanosheets that may prove good CO 2 sponges. Made from MXenes, they’re known as MBenes,
because the “X” layer is made up of boron atoms.
</item 20>
=== END ITEM id=6f6d5deb6b8fd2bc ===
