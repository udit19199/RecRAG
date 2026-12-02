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

=== ITEM id=627d9c3f0ddad410 ===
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
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Sony WH-1000XM5

Photo by Billy Steele / Engadget Sony WH-1000XM5 $328 $400 Save $72 Black Friday has brought the top pick in our guide to the best wireless headphones back down
to its all-time lowest price. $328 at Amazon

The Sony WH-1000XM5 is down to $328 at Amazon, B&H and other retailers, which is a $72 drop and ties the lowest price we’ve seen. This is the top pick in our
guide to the best wireless headphones, and we gave it a review score of 95 last year. Its active noise cancellation (ANC) is among the better options we’ve
tested, its design is comfortable to wear over extended periods and its battery lasts a solid 30 or so hours per charge. The sound goes heavy on the bass by
default, which should please fans of hip-hop and pop music, but you can customize the EQ curve through Sony’s app.
</item 1>

<item 2>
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
</item 2>

<item 3>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The wireless earbuds work great for making calls and offer a unique “open-style” donut-shaped design that keeps you aware of your environment. Read our review.

normally retail for $179.99, but you can snag a pair for $129.99 at Best Buy right now. The wireless earbuds work great for making calls and offer a unique
“open-style” donut-shaped design that keeps you aware of your environment. Read our review. The Sony LinkBuds S are also on sale for $129.99 ($70 off) at Best
Buy. Unlike the aforementioned LinkBuds, these offer active noise cancellation, support for the LDAC lossless audio codec, and a slightly more conventional
design. Read our review.

Sony’s WH-CH720N are down to $99.99 ($50 off) at Best Buy.
</item 3>

<item 4>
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
</item 4>

<item 5>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We gave this pair a score of 87 in our review last year.

Beyerdynamic DT 900 Pro X

Beyerdynamic's DT 900 Pro X headphones are down to $249 at Amazon and Target from a trusted third-party seller. That’s only $20 off their usual going rate, but
we haven’t seen many larger discounts over the past few months. The DT 900 Pro X is a wired pair of open-back headphones designed for critical listening at
home. It’s currently the top pick in our guide to the best headphones for gaming, as its wonderfully spacious sound does well to envelop you in the fine details
of any given game. Like most open-back cans, it can’t produce truly deep sub-bass, but it delivers enough low-end to give in-game explosions a powerful sense of
impact. A set of soft velour earpads keep the whole thing comfortable, though it can’t fold up, and the open design means it won’t block much external noise
when you’re outside of the house.
</item 5>

<item 6>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
The budget-friendly headphones come with adjustable noise cancellation and are exceptionally light, which allows for a more comfortable fit. They also feature
Bluetooth support and offer up to 35 hours of continuous playback on a single charge, though they lack support for Sony’s higher-quality LDAC codec.

The headphones typically retail for $149, but right now, you can buy them in various colors for around $98 from Amazon, B&H Photo, and Best Buy.

Sony WH-CH720N $ 98 $ 150 35 % off $ 98 $ 98 $ 150 35 % off Sony’s wireless headphones offer noise cancellation and up to 35 hours of battery life on a single
charge. They also come in blue, white, and black. $98 at Amazon$100 at Best Buy

Sony WF-C700N deals

The WF-C700N are another pair of noise-canceling earbuds from Sony and are currently available for $89.99 from Amazon and Best Buy.
</item 6>

<item 7>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds are on sale for $278 for Prime Day, which is their best price yet. These are the best wireless earbuds on the market right
now, and Sony improved upon it's already remarkable buds with a more comfortable fit, better sound quality and features likes adaptive sound and Speak-to-Chat.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is on sale for $54, which matches its all-time low and comes in $25 less than usual. The Space A40 is the top pick in our guide to
the best budget wireless earbuds, as it includes a host of features that belie its price: adaptive ANC, multi-device pairing, wireless charging, a transparency
mode and up to 10 hours of battery life. Its audio quality and ANC aren’t quite as powerful as more expensive pairs, but both are more than effective enough for
the money.
</item 7>

<item 8>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
With a $0 annual fee, it offers a flat cash back rate on all purchases, and there’s no limit on how much you can earn in rewards.

Plus, it offers new cardmembers 15 months at 0% APR on purchases and balance transfers completed within the first 60 days of opening an account, giving you more
than a year to make payments without interest.

However, the card isn’t particularly useful if you travel often. It charges foreign transaction fees, and it lacks the travel benefits that other cards offer.

American Express Cash Magnet® Card: Rewards

Using the Cash Magnet Card to earn rewards is simple: you’ll earn an unlimited 1.5% cash back on every purchase you make.
</item 8>

<item 9>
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
</item 9>

<item 10>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Samsung's Galaxy Buds2 Pro (9/10, WIRED Recommends) are some of our favorite wireless earbuds, particularly for Android users. They work best with Samsung
phones, but they pair easily with any Android phone. They have solid noise canceling, up to 7.5 hours of battery life, and a wireless charging case to keep them
topped off.

Bose's QuietComfort Ultra improve on the brand's top earbuds with a minor boost in noise canceling and new spatial audio skills, designed to expand the sound
for everything you play. These buds were just released late this year and this is the first solid discount we've seen.

Photograph: JBL

JBL's Endurance Peak 3 are that rare pair of earbuds you can feel comfortable wearing at the gym, on the trail, or even in the hot tub thanks to their hearty
water resistance and sport-ready fit. They're light on extras like noise canceling but at this price, they're a great investment as your go-to workout
companions.
</item 10>

<item 11>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The XM5 is the top recommendation in our guide to the best wireless headphones, as it offers a comfortable design, powerful ANC, crisp call quality and 30 or so
hours of battery life. It also comes with a number of useful bonus features such as "Speak to Chat," which automatically pauses your music when you start
talking to somebody else. By default, its bass-heavy sound plays well with hip-hop and EDM, though you can easily customize the EQ curve through Sony's app. We
gave the XM5 a score of 95 in our review last year.

Sony WF-1000XM5

Sony's WF-1000XM5, meanwhile, is the top choice in our guide to the best wireless earbuds, and it's now down to a new low of $248 at Amazon, B&H and other
retailers. Several other retailers have it for $2 more. Normally, these noise-canceling earphones go for $300.
</item 11>

<item 12>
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
</item 12>

<item 13>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Anker's Liberty 4 NC earbuds (8/10, WIRED Recommends) are another feature-packed pair of buds with great noise canceling, and are on sale for $80 ($20 off).

The Beats Studio Pro (7/10, WIRED Review) were released just a couple of months ago. We wish the battery life was longer and that the controls and EQ options
were more robust. But this price makes them more worthwhile, and they do have excellent noise canceling.

Photograph: Bose

These noise-cancelling headphones are our favorite for the office. With advanced signal processing and four microphones built in, these will limit any sound
around you, making them great for focusing on work in a busy environment and for Zoom calls. These often fluctuate in price, but we think it's a great deal.

We like Sony's standard LinkBuds (8/10, WIRED Recommends) for the open-ear design that allows you to hear what's going on around you.
</item 13>

<item 14>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We saw this pair fall to $55 during Amazon’s Prime Day sale in July, but this is about as low as it’s been outside of that. The M20 is the budget pick in our
wireless headphones guide thanks to its comfortable fit, 60-hour battery life, multi-device connectivity and relatively detailed audio quality. It lacks ANC and
doesn’t have the sturdiest design, but it should do the job if you just need a no-frills wireless headphone for cheap.

EarFun Free 2S

The EarFun Free 2S is down to $24.59 at Amazon with a Prime-only discount and the checkout code FREE2SPD1. That’s an all-time low. The Free 2S is the “best
under $50” pick in our budget wireless earbuds guide. It has a hugely bass-forward sound out of the box, but some may enjoy that with hip-hop or EDM and the
profile is customizable through the EarFun app.
</item 14>

<item 15>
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
</item 15>

<item 16>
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
</item 16>

<item 17>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They offer excellent noise cancellation, good sound, and the ability to pair to two devices simultaneously. You can wear them for long periods as well, as their
plush ear pads make them comfortable to wear for as long as you need. Frequent travelers will appreciate their ability to fold up much more compactly than
Sony’s newer model. They even last up to 30 hours on a single charge and charge via USB-C.

Sony LinkBuds deals

The Sony LinkBuds are a clear departure from conventional earbuds, one that uses an “open-style” donut-shaped design instead of the more typical silicone ear
tips. This allows for better spatial awareness and, for some, a more comfortable fit. The LinkBuds also provide crisp sound quality and excellent voice call
performance. (Though, as a result of their design, they aren’t very practical in louder environments.) Possibly the coolest feature, though, are the controls,
which allow you to tap the side of your head to control them instead of the earbud itself.
</item 17>

<item 18>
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
</item 18>

<item 19>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Engadget Editor Jon Turi found this pair to deliver more low-end depth than most of its peers, however. It can also last up to 10 hours per charge.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 19>

<item 20>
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
</item 20>

<item 21>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio
headsets on Delta flights. Baggage insurance. Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance
coverage—which kicks in if your baggage is stolen, lost, or damaged.

Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance coverage—which kicks in if your baggage is
stolen, lost, or damaged. Car Rental Loss and Damage Insurance. A cardholder can get damage and theft insurance on their car rental. Cardholders must use their
card to book the rental and decline the collision damage waiver at the agency to receive it.
</item 21>

<item 22>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
In other Sennheiser deals, the Drop X Sennheiser HD 6XX is on sale for $169 at Drop, a $50 discount that’s only $10 more than the lowest price we’ve tracked. We
haven’t formally reviewed this pair, but Engadget’s audio expert Billy Steele gave some positive impressions in a hands-on way back in 2016, and the pair upon
which it’s based (the Sennheiser HD 650) has long been a favorite among audiophiles. If you’d prefer an open-back pair with a little more bass warmth, it might
be worth a look.

Astro A40 TR

Our favorite dedicated gaming headset for most people, the Astro A40 TR, is down to $100 at Amazon. That’s a $30 discount. This deal bundles the headset with
Astro’s MixAmp M80, an optional amp that connects to Xbox controllers and provides various audio controls.
</item 22>

<item 23>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Normally, these noise-canceling earphones go for $300. Like the over-ear XM5, this in-ear model delivers excellent ANC (with strong passive isolation), loads of
helpful features and a warm sound that's fun out of the box but can be customized if needed. Battery life is decent at seven or eight hours per charge and,
notably, the design is lighter, smaller and altogether more comfortable than past Sony earbuds. The WF-1000XM5 earned a score of 87 in our review this past
July.

Bose QuietComfort Ultra

The latest flagship noise-cancelling headphones from Bose, the QuietComfort Ultra is seeing a $50 discount at Amazon, Walmart and Bose direct, among others.
These headphones debuted last month and retail for $429 at full price. One of our concerns in our review was that higher MSRP, so this deal takes some of the
sting out of the purchase.
</item 23>

<item 24>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Sony's WF-1000XM5 (7/10, WIRED Review) source multiple generations of great sound, top features, and excellent noise canceling, all wrapped into their most
compact presentation yet. They're not cheap, so this discount is key if you're looking to be an earlier adopter of Sony's latest flagship buds.

The only issues we had with Sennheiser's HD 660S2 (7/10, WIRED Review) bass-enriched audiophile beauties were their high price and stiff clamping force. At this
price, we can live with a tighter fit, especially since the payoff is gloriously clear and richly detailed sound.

Sony's working-class noise cancelers offer solid performance. clear sound, and impressive battery life at a much more reasonable price than the brand's top
offerings. With this sale, they offer some of the best value in their class from one of the top names in the business.
</item 24>

<item 25>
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
</item 25>

<item 26>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
There’s no auto-pausing when you remove the headphones, either, and the design is mostly made of plastic. But if you like the Beats style, those flaws should be
a little easier to accept at this price.

Amazon Echo Buds (2023)

We recommend the Amazon Echo Buds in our budget wireless earbuds guide to those who hate the feeling of traditional in-ear headphones. They’re now down to $35
for Black Friday, a $15 drop that matches an all-time low. The Echo Buds have a semi-open design, so they let in a good amount of outside noise and can’t
produce deep bass, but some will find the shape preferable to a pair that sticks in their ear canals. They can sound perfectly decent with a bit of EQ tweaking,
while features like multi-device pairing, wear detection and hands-free Alexa are all nice to have.
</item 26>

<item 27>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Sony Prime Day headphone deals

Sony WH-1000XM4

Sony WH-1000XM4 $248 $348 Save $100 See at Amazon

The Sony WH-1000XM4 is back down to $248, which is $20 more than its all-time low but roughly $80 below its average street price. This is Sony’s last-gen pair
of wireless noise-cancelers, but it still delivers powerful ANC, 30-ish hours of battery life and a similarly rich feature set as the newer WH-1000XM5 (which
isn't on sale as of this writing). Unlike its successor, it can also fold up for easier storage. It doesn’t have the XM5’s adaptive ANC system, however, and its
mic quality isn’t as clear. It’s slightly heavier too, plus it sounds a bit boomier out of the box. But for less than $250, it remains a great value. We gave
the XM4 a review score of 94 back in 2020.
</item 27>

<item 28>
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
</item 28>

<item 29>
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
</item 29>

<item 30>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
That's another $50 discount and an all-time low. We gave these in-ears a review score of 88 in September and recently named them the “best for noise
cancellation” pick in our wireless earbuds buying guide. As that title suggests, the main reason to consider this pair over the Sony WF-1000XM5 is its ANC
performance, which is the strongest we’ve tested from a true wireless model. We also enjoy Bose’s spatial audio tech. But the earpieces are on the larger side,
the call quality and battery life (at six-ish hours) are just OK and there’s no support for multi-device pairing.

Beats Fit Pro

The Beats Fit Pro is back down to $159, which isn’t an all-time low but is still roughly $20 below its average street price. This is the “best for workouts”
pick in our wireless earbuds buying guide, as it packs many of the iOS-friendly conveniences of Apple’s AirPods in a sportier and more stable design.
</item 30>

<item 31>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
These headphones are capable of lasting up to 60 hours on a single charge. They also sound terrific, offer multipoint Bluetooth connectivity, and match the Sony
WH-1000XM5 — our favorite noise-canceling headphones — in terms of comfort. They may not boast physical controls or the stylish, retro-inspired design their
predecessor had, but they do offer improved noise cancellation (even if it isn’t quite on par with that of Sony or Bose’s offerings).

The Momentum Wireless 4 typically sell for $379.95, but right now you can buy them for $269.89 at Amazon and for $30 more at Best Buy.

Best UE deals

UE Fits deals

After testing a pair for ourselves, we remarked in our review that the UE Fits were the most comfortable consumer earbuds on the market.
</item 31>

<item 32>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

We're into day two of Amazon's latest storewide sale for Amazon Prime members, Prime Big Deal Days, and there are still plenty of hefty discounts on headphones,
earbuds and gaming headsets we recommend. We’ve sorted through the best headphone deals of the October Prime Day event below, which include new lows on the
AirPods Pro, Sony WF-1000XM5, Beats Studio Pro, Amazon Echo Buds and more. Just note that some, but not all, of the offers are only accessible if you subscribe
to Prime.
</item 32>

<item 33>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
However, there’s no wireless charging, the battery life (five or so hours per charge) is mediocre and the IPX2 sweat-resistance rating is too weak for the gym.
Amazon’s companion app is rather bloated too. But those shouldn’t be deal-breakers for $35. We gave the Echo Buds a review score of 77 in July.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is one of the best values in wireless earphones at its normal price of $79, but now it’s down to $54 for Black Friday. That ties
the lowest price we’ve tracked. The Space A40 tops our guide to the best budget wireless earbuds because it delivers most of the features we expect from
headphones that cost twice as much. It’s comfortable, its ANC is genuinely capable, its battery lasts up to 10 hours per charge, its tiny case supports wireless
charging and it can pair with two devices at once.
</item 33>

<item 34>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The best headphone and earbud deals

Sony WH-1000XM4 $ 250 $ 350 29 % off $ 250 $ 250 $ 350 29 % off Sony’s over-ear XM4s can last up to 30 hours on a single charge and provide a comfortable
listening experience thanks to their plush ear pads. Read our review. $250 at Best Buy

Sony WF-1000XM5 $ 280 $ 300 7 % off $ 280 $ 280 $ 300 7 % off Sony’s flagship WF-1000XM5 earbuds improve upon the previous model with richer sound quality,
slightly more powerful ANC, and vastly improved comfort thanks to their reduced size and weight. Read our review. $280 at Best Buy

Sony’s LinkBuds normally retail for $179.99, but you can snag a pair for $129.99 at Best Buy right now.
</item 34>

<item 35>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta has more than 20 airline partners, so cardholders can book through airlines like Air France and Virgin Atlantic—though the 15% discount only applies to
Delta and Delta Connection® flights.

This discount is a reason to hold onto the card long-term as you could save thousands of miles over the course of a year if you are a heavy Delta user. The best
bargains on award flights are found through Delta SkyMiles Award Deals. Recent deals from Seattle (SEA) have included Chicago (ORD) for 8,000 miles or Auckland,
New Zealand (AKL) for 64,000 one way in economy plus taxes and fees. Flash sales come and go so it’s a good idea to keep an eye on the site.

Other options include booking travel through Delta Vacations, using miles for upgrades or even buying champagne at the Delta Sky Club. That said, your best
value will most likely be on award tickets.
</item 35>

<item 36>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
As Sony’s priciest wireless headphones, the WH-1000XM5 had a lot to live up to following the remarkably popular WH-1000XM4. Luckily they deliver the goods with
upgraded noise canceling, a posh new design, and a more refined sound signature that adds up to a great package – especially on sale.

Bose’s aptly named QuietComfort Ultra (9/10, WIRED Recommends) arrived in October with only one notable problem: they’re very pricey. Luckily they’ve already
gotten a discount, which makes it easier to land their class-leading noise canceling, great sound, and luxuriously comfy design that’s loaded with modern
features.

Photograph: Sony

Sony's WH-1000XM4 headphones (9/10, WIRED Recommends) have been a stalwart pair of wireless headphones for years now, and there's no secret to their success.
Offering excellent noise canceling, warm and detailed sound, and a ton of modern features in a comfy design, they're among the best travel headphones you can
buy.
</item 36>

<item 37>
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
</item 37>

<item 38>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We have seen this dip a little lower, but this is still a solid deal.

The unusual design of Satechi's fold-up wireless charging stand allows it to charge both phones and a wireless earbuds case (if it supports Qi wireless
charging), plus a USB-C port to plug in a third device—not bad for a device that fits in your bag. It has a 10,000-mAh capacity with LEDs to show how much juice
is left. The downside is that it is slow, offering up to 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10
watts from the USB-C port.

Best Prime Day Headphone Deals

Photograph: Sony

While its predecessor was one of the best pairs of wireless earbuds around, the WF-1000XM5 (7/10, WIRED Recommends) is still no slouch. They produce balanced
sound, are comfortable to wear, and have active noise cancellation.
</item 38>

<item 39>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
We highlight the LinkBuds S as an honorable mention in our wireless earbuds guide, as we like its compact design, decent noise cancellation, handy bonus
features and warm sound. It can’t match the ANC strength or battery life of the WF-1000XM5, but it also costs a fair bit less, which helps.

Apple Prime Day headphone deals

AirPods Pro

Apple AirPods Pro (USB-C) $189 $239 Save $50 See at Amazon

The USB-C version of Apple’s AirPods Pro is down to $189, which is $60 off Apple’s list price and a new low. The Lightning version is available for the same
price. This is the “best for iOS” pick in our buying guide. Both models still deliver strong ANC, a superb transparency mode and a pleasingly warm sound. They
also come with a variety of Apple-specific features, including hands-free Siri access, Find My tracking and fast pairing with other Apple devices.
</item 39>

<item 40>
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
</item 40>

<item 41>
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
</item 41>

<item 42>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
For $99 a year, cardholders receive benefits like priority boarding, the first checked bag benefit (and for guests), discounts on in-flight purchases, and
baggage insurance. The card, however, doesn’t provide access to Delta Sky Club or Delta’s airport lounges.

The rewards structure on this card is decent, but it’s nothing to write home about—the card offers 2x miles on just a handful of categories like advertising,
shipping, and dining.

A big benefit of the Delta SkyMiles Gold Business Card is the welcome bonus: 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your
first 6 months of card opening. And cardholders who use their miles to purchase flights get even more benefits—customers receive a 15% discount when they use
miles to buy Delta flights on the Fly Delta app or the Delta website.
</item 42>

<item 43>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
In general, you wouldn’t buy the Air for things like high-res media editing, though its M2 chip is still plenty powerful for everyday tasks.

If you do need more storage space, the 512GB model with 8GB of RAM is on sale for a low of $1,249. Variants with double the RAM are up to $250 off as well.
Meanwhile, the 13.6-inch MacBook Air isn’t discounted on Amazon, but it’s down to $899 at Best Buy. That’s $200 off the notebook’s list price.

Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds went down to $278 for Prime Day and are still going for that price today. That's a $22 discount and their best price yet. We
think these are the best wireless earbuds on the market right now. Sony improved upon it's already remarkable buds with a more comfortable fit, better sound
quality and features likes adaptive sound and Speak-to-Chat.
</item 43>

<item 44>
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
</item 44>

<item 45>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We still recommend the Sony XM5 to most, as that pair offers a wider feature set and the ability to be used passively (i.e., without being turned on), but the
QuietComfort Ultra may still be worth a look if you must have especially powerful noise cancellation.

We’ll also note that the new, non-Ultra QuietComfort Headphones are $100 off, bringing them down to a new low of $249. We haven’t reviewed this model yet, but
it’s the follow-up to 2021’s QuietComfort 45, which we generally liked. Other reviews suggest it has a more bass-heavy sound, though, and we’d expect it to be a
slight step down from the Ultra across the board.

Bose QuietComfort Ultra Earbuds

The new Bose QuietComfort Ultra Earbuds, meanwhile, are down to $249 at several stores. That's another $50 discount and an all-time low.
</item 45>

<item 46>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Bose Quiet Comfort

The Bose QuietComfort Earbuds II have dropped to $199 for October Prime Day, which is the best price we've ever seen, though you'll need to be a Prime member to
get the deal. They're currently the best wireless earbuds you can get if you want as much noise cancelation as possible. On top of that, these buds have a
smaller, more comfortable fit and good audio quality.

Sony SRS-XB13 Extra Bass

The four-inch tall SRS-XB13 is back to $35 for October Prime, which matches its sale price for July’s Prime sale. You'll need a Prime membership to get the
deal, however. This is an older model of the tiny portable. Sony replaced it with the SRS-XB100 earlier this year, which is currently seeing a 20 percent
discount. They're both rated for water and dust resistance and you can pair two for stereo sound.
</item 46>

<item 47>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Battery life should sit around seven to eight hours with average use.

Sony WH-1000XM4

If you don’t want to pay up for Sony’s highest-end noise-canceling headphones, Amazon, Adorama and B&H have the older Sony WH-1000XM4 down to $248 as well.
While that isn’t an all-time low, it’s $100 off Sony’s list price and a little lower than the usual sale price we’ve seen over the course of the year. The XM4
delivers similar ANC and battery performance as its successor and has nearly the same feature set. Unlike the XM5, it can also fold up for easier storage.
However, its mics aren’t as clear for calls, it’s a little bulkier (though it’s still comfy) and it sounds a bit boomier out of the box. But at this price, it’s
still a strong value. We gave it a 94 in our review back in 2020.
</item 47>

<item 48>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Like many Sony headphones, it also comes with a number of useful bonus features; “Speak-to-Chat,” for instance, automatically pauses your music when you start
speaking.

Sony WF-1000XM5

For an in-ear pair, the Sony WF-1000XM5 is also on sale for $248 at Amazon, B&H and others. (Yes, Sony’s headphone naming scheme is bad.) That matches the
lowest price we’ve seen and comes in $52 below Sony’s usual list price. This set tops our list of the best wireless earbuds and earned a score of 87 in our
review this past July. Like the over-ear XM5 above, it offers a host of useful features, a warm yet customizable sound, powerful ANC and a comfortably snug fit
that naturally isolates a good chunk of outside noise on its own. Battery life should sit around seven to eight hours with average use.
</item 48>

<item 49>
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
</item 49>

<item 50>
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
</item 50>
=== END ITEM id=627d9c3f0ddad410 ===
