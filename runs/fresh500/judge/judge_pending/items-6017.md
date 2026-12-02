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

=== ITEM id=18bd717beca95b8e ===
Gold sentences and facts:
Sentence 0: “Even with those tools, some of the businesses selling on Amazon might still choose to set prices that aren’t competitive,” Zapolsky said.
  Fact 0.0: Zapolsky said that even with those tools, some businesses selling on Amazon might still choose to set prices that aren't competitive.
Sentence 1: The second-gen AirPods are down to $80 at Amazon and Target, which isn’t an all-time low but comes in roughly $20 below the pair’s usual street price in recent months.
  Fact 1.0: The second-gen AirPods are down to $80 at Amazon.
  Fact 1.1: The second-gen AirPods are down to $80 at Target.
  Fact 1.2: The $80 price isn't an all-time low.
  Fact 1.3: The $80 price is roughly $20 below the second-gen AirPods' usual street price in recent months.

Retrieved items:
<item 1>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It's our recommended Apple Watch for adventurers.

Check out our guide to the best Apple Watches for 2023

Apple Watch Series 9

The new Apple Watch Series 9 is seeing a $70 discount that brings it to $330 at Amazon, Target and Walmart. That's a new low for the wearable. It debuted
alongside the iPhone 15 back in September and the big change this time around is a new SiP (system in package) chip that allows for a Double Tap feature that
lets you tap your thumb and forefinger together to answer calls and more. It also allows for the onboard processing of Siri requests, making simple demands
(like starting a timer or a workout) happen faster.

The Series 9 has an always-on display and when paired with the Sport Loop is a carbon neutral product. As has been the case for many years now, the Apple Watch
is an excellent fitness companion, offering comprehensive health and activity data. It also happens to be our favorite smartwatch for most people.
</item 1>

<item 2>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We saw this pair fall to $55 during Amazon’s Prime Day sale in July, but this is about as low as it’s been outside of that. The M20 is the budget pick in our
wireless headphones guide thanks to its comfortable fit, 60-hour battery life, multi-device connectivity and relatively detailed audio quality. It lacks ANC and
doesn’t have the sturdiest design, but it should do the job if you just need a no-frills wireless headphone for cheap.

EarFun Free 2S

The EarFun Free 2S is down to $24.59 at Amazon with a Prime-only discount and the checkout code FREE2SPD1. That’s an all-time low. The Free 2S is the “best
under $50” pick in our budget wireless earbuds guide. It has a hugely bass-forward sound out of the box, but some may enjoy that with hip-hop or EDM and the
profile is customizable through the EarFun app.
</item 2>

<item 3>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Mac Mini M2

The base model of Apple diminutive desktop computer, the Mac mini, is currently on sale for $100 off for Black Friday at Amazon, B&H Photo, Best Buy. It earned
an 86 in our review because it packs a lot of processing power, using the same M2 chip as the two current-model MacBook Airs — but it’s much cheaper than either
laptop. If you need a little more storage, you can get it with 512GB of SSD for $699 at B&H Photo.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 3>

<item 4>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Their sound quality isn’t quite up to par with newer models, however, they remain the cheapest Apple earbuds on the market and continue to pair seamlessly with
a range of Apple products thanks to their built-in H1 chip. The entry-level AirPods normally retail for $129, but you can currently get them for $99 at Amazon
and Walmart.

The second-gen AirPods are a lot harder to get ahold of with a MagSafe charging case, however, unless you’re shopping for a used or refurbished pair of earbuds.
Luckily, though, you can still buy them in new condition at Adorama for $119.99 ($30 off).

AirPods (third-gen) deals

Last on Apple’s wireless earbuds block are the third-gen AirPods, which represent the latest iteration of the base model.
</item 4>

<item 5>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
iPad Air

The base model of the latest generation of the iPad Air has an MSRP of $599 and is now down to $499, a price its hit quite a few times in 2023. This is the iPad
we recommend for most people because it’s speedy, has a great screen and works with current-generation accessories. It can act as a rather powerful
entertainment option for games and streaming, but is powerful enough to serve as a productivity device when paired up with a stylus or mouse and a keyboard. Now
that the M3 chip has been loosed upon the world, the iPad Air, which houses the M1 chip, is primed for an update, which will likely come next year (along with a
potential price increase).

iPad mini

For a more portable iPad experience, the iPad mini offers a bigger screen than your phone, but is barely as easy to carry around with you. It’s listed at $499,
but has dropped as low as $400 many times this year.
</item 5>

<item 6>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
“But I’m not sure if this would actually change that.” Scott Moller, an Amazon seller and co-founder of an agency that helps merchants run their storefronts,
said the e-commerce giant has removed some of the challenges that used to be part of running an online business. With FBA, he said, he can ship an item into one
of Amazon’s warehouses for $7.49 per package, while shipping it himself through a traditional carrier would cost him about $12. “I don’t have to have my own
warehouse,” said Moller, who sells grilling accessories on Amazon under the brand Grill Sergeant. “I can use their staff, their storage, and I can instantly
also take the data of advertising, so I can target ads.” He also disputed the FTC’s claim that Amazon has become littered with ads in search results, causing
shoppers to wade through potentially less-relevant products of lesser quality. “We can tailor our ads to hit exactly the consumers we want,” Moller said.
</item 6>

<item 7>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
As has been the case for many years now, the Apple Watch is an excellent fitness companion, offering comprehensive health and activity data. It also happens to
be our favorite smartwatch for most people.

Read our full review of the Apple Watch Series 9

Apple iPad Cyber Monday deals

iPad (10th generation)

The tenth generation iPad is on sale for $349 at Amazon, Best Buy and Target, which is $100 off the list price. It has often sold for $399 lately so this is
still $50 off the typical street price. We don’t think it’s a wild improvement over the previous generation, though it does orient the camera to the landscape
edge, which is much better for video calling. The USB-C charging is more modern than the Lightning connector on the 9th gen iPad, but for some reason this model
still works with the first generation Apple Pencil (even though the slate came out after the second-gen stylus).
</item 7>

<item 8>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Not everyone will find the wider earpieces comfortable either.

Apple AirPods (2nd Gen)

The second-gen AirPods are down to $80 at Amazon and Target, which isn’t an all-time low but comes in roughly $20 below the pair’s usual street price in recent
months. These are Apple’s entry-level wireless earbuds, having launched way back in 2019. They’re a bit tougher to recommend these days, as their
one-size-fits-all design won’t fit everyone and you can get better sound quality even at this discounted rate. But if you prefer an open design that doesn’t
completely seal off your ear canal or just want the typical AirPods conveniences for as cheap as possible, this is at least a more acceptable price.

Apple AirPods Max

Apple’s top-of-the-line headphones, the AirPods Max, are discounted to $450 at Amazon and Best Buy. That’s $20 more than the lowest price we’ve seen but about
$30 below the pair’s usual street price.
</item 8>

<item 9>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
Fred Ruckel

Nearly three years later, Ruckel’s experience hits at the core of a sweeping antitrust lawsuit filed last week by the Federal Trade Commission against Amazon.
The agency accused Amazon of wielding its monopoly power to squeeze merchants and thwart rivals. For consumers, that’s led to artificially inflated prices and a
degraded shopping experience, the agency alleges. In the 172-page suit, the FTC said Amazon relies on an “anti-discounting strategy” and a “massive web-crawling
apparatus that constantly tracks online prices” to stifle competition. The agency said Amazon punishes third-party sellers who offer cheaper products elsewhere
by threatening to disqualify them from appearing in the buy box if it detects a lower price. Losing the buy box is an “existential threat” to sellers’
businesses, the complaint alleges. The end result of these tactics, the FTC argues, is elevated prices across the web.
</item 9>

<item 10>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
“Below is a list of product(s) in your catalog that are not currently eligible to be the Featured Offer because they are not priced competitively compared to
prices for those products from retailers outside Amazon,” according to the email, which was viewed by CNBC. Unbeknownst to him, Chewy was running a discount
promotion, and dropped the price of his product by a few dollars to $39.99 – less than the $43 offer on Amazon. The algorithm had flagged it as a lower offer,
even though the item on Chewy cost $48.54 after shipping and taxes. Ruckel had to make a choice: Lower the price on Amazon or ask Chewy to raise the price of
his product. He opted for the latter.

Fred Ruckel's company Snuggly Cat makes Ripple Rug, an interactive play mat for cats.
</item 10>

<item 11>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It's $200 off at B&H Photo. We gave it a 96 in our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.

MacBook Air (13-inch, 2022, M2)

The M2-powered, 13-inch MacBook Air is on sale for $929 at B&H Photo. It’s our top recommendation for a MacBook and beat out all brands in our laptop guide. The
M2 chip is impressively fast and capable, the design is solid and the display is lovely. It’s more than capable for both work and play and should give you years
of dependable use.
</item 11>

<item 12>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
In general, you wouldn’t buy the Air for things like high-res media editing, though its M2 chip is still plenty powerful for everyday tasks.

If you do need more storage space, the 512GB model with 8GB of RAM is on sale for a low of $1,249. Variants with double the RAM are up to $250 off as well.
Meanwhile, the 13.6-inch MacBook Air isn’t discounted on Amazon, but it’s down to $899 at Best Buy. That’s $200 off the notebook’s list price.

Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds went down to $278 for Prime Day and are still going for that price today. That's a $22 discount and their best price yet. We
think these are the best wireless earbuds on the market right now. Sony improved upon it's already remarkable buds with a more comfortable fit, better sound
quality and features likes adaptive sound and Speak-to-Chat.
</item 12>

<item 13>
The best deals on MacBooks right now (The Verge, 2023-10-26T18:17:19+00:00)
The redesigned M2 version of the MacBook Air has been with us for a bit — there’s now even a 15-inch M2 Air — but the 2020 version with an M1 processor and
fanless design remains in the lineup as the budget option. For many people, the M1 Air still ticks the right boxes when it comes to performance and price, even
if it’s long enough in the tooth to have been fully dethroned in our guide to the best laptops.

The base MacBook Air with the M1 chip comes with 8GB of RAM and 256GB of storage. It typically sells for $999, but Amazon and Best Buy are currently discounting
it to $749.99 ($250 off), matching its lowest price. The M1 Air may be a few years old now but it’s still hard to beat in terms of value — especially when it
comes to everyday performance and battery life.
</item 13>

<item 14>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
iRobot, which faces intense competition from other vacuum cleaner suppliers, offers practical and inventive products. We believe Amazon can offer a company like
iRobot the resources to accelerate innovation and invest in critical features while lowering prices for consumers.

Late last year the EU settled with Amazon over two earlier competition probes — one delving into antitrust concerns about Amazon’s use of merchant data to
bolster its own retail business; and a second one looking at how it operated the “Buy Box” and its Prime loyalty program.

In those cases Amazon agreed a series of commitments to end the probes — including saying it would stop using non-public data from its marketplace sellers and
boost transparency for merchants; and pledging to treat all sellers equally, regardless of whether they pay for its logistics services.
</item 14>

<item 15>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

Apple Watch Cyber Monday deals

Apple Watch Ultra 2

The Apple Watch Ultra 2 is now $739, which is $60 off. It sold for $9 less during Black Friday and is one of the few Apple products to not maintain its pricing
for Cyber Monday. Both Amazon and Best Buy are selling it for $739.
</item 15>

<item 16>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
(For its part, Amazon has never put them on sale for less than $189.) These wireless earbuds from fall 2022 "sound wonderful and have almost uncanny active
noise cancelation," said Mashable senior editor Stan Schroeder, and they last for up to six hours on a single charge.

Read Mashable's review of the Apple AirPods Pro (2nd Generation).

More headphone/earbud deals

Tablet deals

Why we like it

Best tablets under $100? Try best tablets under $30. Sure, this onn. tablet may not have all the functionality of an iPad, but if you're looking for a super
basic tablet to watch videos or read on, you'll be hard-pressed to find anything in the $20 range. Even Fire tablets have only dropped down to $40 this Cyber
Monday.

More tablet deals

Smartwatch deals

Why we like it

Apple's latest entry-level wearable also has a new record-low price at Walmart for Black Friday (which works out to a 28% savings).
</item 16>

<item 17>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
An upcoming firmware update promises improved call quality — one of our review’s chief complaints — and the ability to automatically pause music when you’re
speaking, similar to what pairs from Sony and Apple offer. Those with smaller ear canals may find the fit to be tricky, though we had few issues with comfort in
testing.

JLab Go Air Pop

JLab Go Air Pop $16 $25 Save $8 See at Amazon

The JLab Go Air Pop is down to $16.44 for Prime Big Deal Days, which is about $6 less than usual. We highlight this set in our budget wireless earbuds guide, as
it gets you a compact shape, IPX4-rated water resistance, eight or so hours of battery life and a full set of functional touch controls for dirt cheap. Its
boomy sound isn’t exactly great, but it’s serviceable, which is a victory when we’re talking about $16 wireless earbuds. Plus, while it lacks a companion app,
JLab bakes three EQ presets into the earbuds themselves.
</item 17>

<item 18>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
The Lightning version is on sale for $169 at Walmart.

Read our full review of the Apple AirPods Pro (2nd Generation)

AirPods Max

The over-ear AirPods Max are normally far too expensive for us to recommend. But now they're down to $450, which is a new low price and $30 cheaper than Prime
Day in October. You can get the deal at Amazon or Best Buy. They're $519 at B&H Photo. They are well-designed, comfortable, and implement all of the helpful
Siri integrations. We also like the great noise cancellation and Spatial Audio. While they’re a little heavy, the fit is still comfortable and the on-device
controls, while unique, are simple and “a joy to use.”

Here's our full review of the AirPods Max.

AirPods (3rd gen)

The third generation AirPods with the Lightning charging case are down to $140 at Amazon and Target.
</item 18>

<item 19>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We found this pair to offer exceptional ANC, a comfortable fit and sound quality that has more bass plus "increased clarity and enhanced warmth" compared to
previous generations of the QC cans.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is down to $54 for Black Friday, matching the lowest price we’ve seen. This is the top pick in our guide to the best budget
wireless earbuds: It’s comfortable, it supports wireless charging and multi-device pairing, it can last up to 10 hours a charge and its ANC is remarkably
effective for a sub-$100 pair. Its bassy sound should please most by default, but it can also be customized through a clean companion app. The only big
negatives are its middling call quality and lack of wear detection.

Dyson Black Friday deals

Dyson Black Friday deals include a $200 discount on the Dyson V15 Detect Absolute, bringing the cordless vacuum down to $550.
</item 19>

<item 20>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Apple does say that if it reduces its price on an Apple-branded product within 14 days from when you received your item, you can visit an Apple Store or contact
the Apple Contact Center at 1-800-676-2775 to request a refund or get credit for the price difference. However, that doesn’t apply to special sales like Black
Friday or Cyber Monday.

B&H says that it might be able to honor a current lower price or match the price of a competitor, but it does so on a case-by-case basis. You have to contact
its Customer Service team using the on-site chat, email, or by calling 800-606-6969 / 212-444-6615.

Costco does not price-match with competitors. However, according to the website, it will issue a credit for the difference between the price a member has paid
and a promotional price if you bought the item online at Costco and requested the credit up to 30 days before the change in price.
</item 20>

<item 21>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
You can customize the level of ambient noise you let in via the Sound+ app, and they're IP57-rated to withstand sweat. You'll get 8 hours of battery life and up
to 30 hours in the case.

Photograph: Apple

If you have an iPhone, these are the best earbuds. The newer USB-C model (8/10, WIRED Recommends), has redesigned audio infrastructure, and remains to have some
of the best noise canceling and microphones we've heard on a pair of earbuds.

Anker's Space A40 earbuds (8/10, WIRED Recommends) are packed with features for the price, with noise canceling, wireless charging, and 10 hours of battery
life. Plus, they sound good, are lightweight, and comfortable to wear, which is why our reviewers say they nearly give Apple's AirPods a run for their money.
</item 21>

<item 22>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It's pretty minimalist and only comes in black, but at this sale price that's all we need.

Earbud and Headphone Deals

Read our Best Wireless Earbuds guide for more.

AirPods Pro Photograph: Apple

The latest version of the AirPods Pro (9/10, WIRED Recommends) was just announced last month at Apple's hardware event and they're already on sale. These buds
are identical to the old pair on the outside, but they pack some changes internally. In addition to slightly improved sound, there are also new Adaptive Audio
features and a new Conversation Awareness mode (that turns audio down and lowers the sound of the background so you can hear someone talking to you). The
version with the Lightning port is currently out of stock, but who wants those anyway?

The Beats Studio Pro Wireless Headphones (7/10, WIRED Review) pack excellent calling and noise canceling, good sound quality, and fantastic wireless range. They
also offer a stable fit and compact design.
</item 22>

<item 23>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Here are the best Prime Day deals we could find gathered in one place.

Amazon's second Prime Day-like sale event for 2023 kicked off in the wee hours this morning, and it's turning out to be a great opportunity to get holiday
shopping done early. Or, if you missed out on any of the deals from Prime Day in July, this year's "Prime Big Deal Days" will let you make up for that. The sale
has brought back many of the same steep discounts we saw during the summer as well as new sales. We've also put together category roundups for deals on
headphones, tablets, TVs, video games and other gadgets.
</item 23>

<item 24>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
“We can tailor our ads to hit exactly the consumers we want,” Moller said. “It’s a perfect marriage of a transaction, and that’s one of the beauties of what
their marketplace offers.” Needham said he feels he would have been more supportive of the case if it were filed a few years ago, pre-pandemic. At that time, he
said, "I would have felt, yes Amazon is a monopoly… But actually after Covid, into 2023, ecommerce has had a lot of big changes.” He added, "The competition is
just not what it was in 2019." Competitors like Shopify and Walmart are increasingly viable alternatives for many categories of sellers, Needham said, not to
mention rapidly growing Chinese e=commerce companies like Temu. As a result, Needham said he’s seen some significant changes from Amazon. Among those is a
greater ability for Amazon sellers to communicate with buyers, offering select customers certain promotions.
</item 24>

<item 25>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
There's also a built-in fan that helps keep the temperature down when it's hot out.

Courant Catch:2 Photograph: Courant

This is a great wireless charger if you're looking for a stylish option to match your interior decor. The Belgian linen-wrapped surface comes in a variety of
muted tones including camel, charcoal, forest, and natural. It can charge two devices simultaneously, but you do have to be precise when placing your phone on
it. There are LED lights that show when it's charging and the rubber feet prevent the charging pad from shifting around.

If you need a charger for just your iPhone and AirPods, this is our favorite 2-in-1 stand. It has a MagSafe spot to charge your iPhone at top speed (up to 15
watts) and a spot below for your AirPods. It holds your iPhone in portrait or landscape orientation too, which is great for StandBy mode. It's not a huge
discount, but this is the lowest price we've seen.
</item 25>

<item 26>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
AirPod Black Friday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon, Target, Best Buy. They’ve gone or as low as $189 recently, so this is within a dollar of that price.
Other than the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to
pairing well with Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the
previous generation Pros. The Lightning version is on sale for $169 at Walmart and $185 at Verizon.
</item 26>

<item 27>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It also happens to be our favorite smartwatch for most people.

Read our full review of the Apple Watch Series 9

Apple Watch SE

The most affordable smartwatch in the lineup is the Apple Watch SE, which is now down to $179. It has a list price of $249 but has regularly sold for $220
lately. We called it the best smartwatch money can buy in our review when it came out in 2022. It lacks an always-on display and a few of the more specialized
health sensors, like the blood oxygen app, but the fitness features and tracking data are well-rounded, plus the notifications and integrations are particularly
convenient for iPhone users.

Apple iPad Black Friday deals

iPad (9th generation)

Apple’s ninth generation standard iPad dropped to a new all-time low of $249 during Amazon’s October Prime Day sale and then hovered at the price for the next
few weeks. Now it’s down to $230 at Amazon and Target.
</item 27>

<item 28>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
These are the best Cyber Monday Apple deals for 2023.

AirPod Cyber Monday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon and Target. They’ve gone or as low as $189 recently, so this is within a dollar of that price. Other than
the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to pairing well with
Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the previous generation
Pros. The Lightning version is on sale for $169 at Walmart.
</item 28>

<item 29>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Its 10.2-inch display remains a step up from cheaper slates, its A13 Bionic chip is plenty fast for casual media consumption and its battery still lasts around
10 hours per charge. Most importantly, it's the cheapest route into Apple's huge app library, customer support and years of software updates. If you need more
storage space, the 256GB model is also down to a low of $380.

Apple AirTags

A four-pack of Apple’s AirTags have dropped to $80, which is just about $5 more than the pack’s record-low price. If you’re unfamiliar, AirTags are small
Bluetooth trackers that you can keep in your bag or luggage or attach to items like your keys so you can keep track of their location. The only catch is that
these only work with Apple devices as their host device, so Android users will have to pick a tracker from another brand to get similar benefits.
</item 29>

<item 30>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
Hart said Amazon sales comprise about 90% of his business, meaning any hit those sales take on Amazon has a considerable impact. He recalled “24 anxious hours”
in September 2022 when a third-party seller of his popular construction toy Brain Flakes listed the toy for a lower price on Target than it was offered on
Amazon.

Molson Hart, CEO of Viahart, an educational toy company that sells on Amazon. Courtesy: Molson Hart
</item 30>

<item 31>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It lacks an always-on display and a few of the more specialized health sensors, like the blood oxygen app, but the fitness features and tracking data are
well-rounded, plus the notifications and integrations are particularly convenient for iPhone users.

Apple Watch Series 9

The new Apple Watch Series 9 is seeing a $70 discount that brings it to $330 at Amazon, Target and Walmart. That's a new low for the wearable that debuted
alongside the iPhone 15 back in September. The big change this time around is a new SiP (system in package) chip that allows for a Double Tap feature that lets
you tap your thumb and forefinger together to answer calls and more. It also allows for the onboard processing of Siri requests, making simple demands (like
starting a timer or a workout) happen faster.

The Series 9 has an always-on display and when paired with the Sport Loop is a carbon neutral product.
</item 31>

<item 32>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
The Lightning version is on sale for $169 at Walmart and $185 at Verizon.

Read our full review of the Apple AirPods Pro (2nd Generation)

AirPods Max

The over-ear AirPods Max are normally far too expensive for us to recommend. But now they're down to $450, which is a new low price and $30 cheaper than Prime
Day in October. Get the deal at Amazon or Best Buy. They're $519 at B&H Photo. They are well-designed, comfortable, and implement all of the helpful Siri
integrations. We also like the great noise cancellation and Spatial Audio. While they’re a little heavy, the fit is still comfortable and the on-device
controls, while unique, are simple and “a joy to use.”

AirPods (3rd gen)

The third generation AirPods with the Lightning charging case are down to $140 at Amazon, Target and Best Buy.
</item 32>

<item 33>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still tons of Apple Black Friday deals you can shop for online; these are our favorites.

Most of Apple’s current-generation devices went on sale for Black Friday — and most of those deals look like they’ll carry over through the weekend and into
Cyber Monday. That means if you were otherwise occupied on Friday, you can still save on iPads, Apple Watches, MacBooks, AirPods and more. Some of the prices
are new lows and many others match the record prices we’ve seen previously. We’ve tested and reviewed nearly every device below, so check out the links to our
full reviews and guides if you need help deciding which deals to snag. These are the best Apple Black Friday deals you can still get today from retailers like
Amazon, Target, Best Buy and B&H Photo.
</item 33>

<item 34>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Now it’s back down to that low at Amazon, Target and Best Buy. The smaller iPad got a refresh last year, adding a new Liquid Retina screen, a Touch-ID top
button instead of a Home button, and a USB-C charging. The performance is snappy and the integration with the second-generation Apple Pencil makes it excel as a
digital notebook. As we said in our review, with the mini, Apple “quashes notion that ‘smaller’ means ‘lesser.’”

Apple accessories Black Friday deals

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 34>

<item 35>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
It’s a relatively basic set, though, as it lacks ANC, multi-device pairing, wireless charging and wear detection. But those omissions are easier to accept for
$40. We gave the Elite 3 a score of 88 in our review from September 2021.

JLab Go Air Pop

The JLab Go Air Pop is available for $17 at Amazon, which isn't an all-time low — the pair was briefly down to just $10 at Walmart earlier this week — but still
takes about $6 off their usual going rate. We highlight the Go Air Pop as an honorable mention in our budget wireless earbuds guide. Its IPX4-rated design is
light and generally comfortable, its battery lasts around eight or nine hours per charge and, unlike many cheap earphones, its touch controls actually work. Its
boomy sound profile won’t win any awards, predictably, but it’s well beyond serviceable for less than $20. JLab even bakes three different EQ presets directly
into the earphones.
</item 35>

<item 36>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Walmart doesn’t price-match the prices of its competitors, though Walmart’s online store offers price-matching on items purchased from Walmart stores if the
item is in stock at Walmart.com.

However, the policy doesn’t apply to those who live in Alaska, Hawaii, or Puerto Rico. Additionally, it doesn’t apply to special event prices, like those seen
during Black Friday. Walmart also does not retroactively price-match items bought from Walmart.com that have dropped in price after the time of purchase. The
retailer additionally doesn’t price-match items purchased from Walmart Marketplace retailers or third-party sellers.

Apple doesn’t offer a price-matching policy, though you can price-match on devices like the 15-inch MacBook Air — assuming it’s on sale — elsewhere. Photo by
Amelia Holowaty Krales / The Verge

While we’ve seen some claims that Apple will price-match up to 10 percent for products bought at certain major retailers, there is no official policy on the
company’s website.
</item 36>

<item 37>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

MacBook Black Friday Day deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is already$150 off for Black Friday. After testing the new chip, we think
the base model with 8GB of RAM may quickly get bogged down.
</item 37>

<item 38>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Despite what the name might suggest, Amazon’s fall Prime Day event isn’t just a day filled with deals for Prime members. Thanks to competing sales from
retailers like Best Buy and Walmart, everybody can take advantage of steep discounts without needing to pay a monthly premium to join in on the fun.

In some cases, retailers are matching Amazon’s pricing, meaning you can score the same discounts available to Prime members on items like the Kindle Paperwhite
and Echo Pop. There are also terrific deals available on other gadgets, including noise-canceling headphones, tablets, and smartwatches. To make the deal
hunting easier for you, we’ve rounded up all the discounted all of the worthwhile anti-Prime Day deals below.
</item 38>

<item 39>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Other SKUs with more RAM and storage are also on sale. $1,049 at Amazon

The 15.3-inch version of Apple’s MacBook Air is still down to $1,049 for an entry-level model with 8GB of RAM and a 256GB SSD. That matches the best price we’ve
seen and takes $250 off Apple’s list price. The MacBook Air is the top pick in our guide to the best laptops, and we gave the 15-inch model a review score of 96
earlier this year, as it covers just about all of the things we look for in a quality mainstream notebook. Compared to the 13.6-inch version, it also includes a
more powerful speaker system and a slightly upgraded GPU. The SSD in this base configuration is technically slower than the one in higher-capacity SKUs, but
that shouldn’t be a major problem unless you’re looking to do more complex work.
</item 39>

<item 40>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The wireless earbuds work great for making calls and offer a unique “open-style” donut-shaped design that keeps you aware of your environment. Read our review.

normally retail for $179.99, but you can snag a pair for $129.99 at Best Buy right now. The wireless earbuds work great for making calls and offer a unique
“open-style” donut-shaped design that keeps you aware of your environment. Read our review. The Sony LinkBuds S are also on sale for $129.99 ($70 off) at Best
Buy. Unlike the aforementioned LinkBuds, these offer active noise cancellation, support for the LDAC lossless audio codec, and a slightly more conventional
design. Read our review.

Sony’s WH-CH720N are down to $99.99 ($50 off) at Best Buy.
</item 40>

<item 41>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
There’s no auto-pausing when you remove the headphones, either, and the design is mostly made of plastic. But if you like the Beats style, those flaws should be
a little easier to accept at this price.

Amazon Echo Buds (2023)

We recommend the Amazon Echo Buds in our budget wireless earbuds guide to those who hate the feeling of traditional in-ear headphones. They’re now down to $35
for Black Friday, a $15 drop that matches an all-time low. The Echo Buds have a semi-open design, so they let in a good amount of outside noise and can’t
produce deep bass, but some will find the shape preferable to a pair that sticks in their ear canals. They can sound perfectly decent with a bit of EQ tweaking,
while features like multi-device pairing, wear detection and hands-free Alexa are all nice to have.
</item 41>

<item 42>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still a handful more hours of Cyber Monday, so if you're searching for deals on Apple devices, you're in luck. Many of these deals started well before
Black Friday, and all but a few are still live. Whether you need an iPad for couchside entertainment, or even productivity, or a new pair of AirPods Pro for a
gift, this is a great time to shop. Surprisingly, Apple's latest products like the M3 MacBook Pro and the Apple Watch Series 9 are included in the discounts. If
something catches your eye, you may want to click "add to cart," as we expect many of these deals to expire before tomorrow hits. These are the best Cyber
Monday Apple deals for 2023.
</item 42>

<item 43>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We gave it a 94 in our review back in 2020.

Apple AirPods Pro

Apple’s AirPods Pro are on sale for $190 at Amazon, Walmart, Target and Best Buy. That's $60 less than buying from Apple directly and ties an all-time low. This
is the “best for iOS” pick in our wireless earbuds guide thanks to its suite of helpful Apple-specific features, including hands-free access to Siri, quick
pairing with iPhones and device tracking through Apple’s Find My network. Effective (if not class-leading) ANC, a superb transparency mode and a pleasantly warm
sound also stand out. That said, the Pro’s six-hour battery life is just average and, as with any set of AirPods, you pretty much have to be a dedicated Apple
fan to get the most out of it.

This deal applies to the latest iteration of the earphones, which come with a USB-C charging case.
</item 43>

<item 44>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
The seller went on to describe the experience as a “race to the bottom.” “It's long overdue," another commenter wrote. "When they close me down, I'm applying
for a job with the FTC.” Still, others commented that the FTC’s complaint is misguided. “Selling on Amazon is a life-changing opportunity and the amount of
sellers that throw stones at the platform is astounding,” one user wrote.

Seller skepticism

Even sellers who may be sympathetic to the idea of regulating Amazon have concerns, specifically that the FTC's highlighted issues aren't necessarily ones that
would make the seller and consumer experience better. Scott Needham, who sells on Amazon and runs a product-finder tool for other Amazon sellers, said he was
“surprised by some of the points that the FTC selected.”

watch now

“I have over the years been very critical of Amazon,” Needham told CNBC. “I’ve lost a lot of sleep because of some of the things that they have done.
</item 44>

<item 45>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

We're into day two of Amazon's latest storewide sale for Amazon Prime members, Prime Big Deal Days, and there are still plenty of hefty discounts on headphones,
earbuds and gaming headsets we recommend. We’ve sorted through the best headphone deals of the October Prime Day event below, which include new lows on the
AirPods Pro, Sony WF-1000XM5, Beats Studio Pro, Amazon Echo Buds and more. Just note that some, but not all, of the offers are only accessible if you subscribe
to Prime.
</item 45>

<item 46>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
These have dipped as low as $159 in the past, but this is still a good discount.

AirPods Pro Photograph: Apple

Apple just launched these AirPods (9/10, WIRED Recommends) back in September, and they're already on sale. They're identical to the old pair on the outside but
pack some internal upgrades. In addition to slightly improved sound, there's also a new Conversation Awareness mode (that turns the music down and boosts
Transparency mode so you can hear someone talking to you).

Jump to a Topic: iPads, MacBooks, Apple Watches, Beats and AirPods, Chargers, Cases and Accessories.

Apple Charger Deals

For more options, check out our Best Apple 3-in-1 Wireless Chargers and Best MagSafe Power Banks guides.

Anker MagGo 637 Photograph: Anker

Simply stick your iPhone to this cute little orb and it'll start charging.
</item 46>

<item 47>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
A worker sorts out parcels in the outbound dock at the Amazon fulfillment center in Eastvale, California, on Aug. 31, 2021. Watchara Phomicinda | MediaNews
Group | The Riverside Press-Enterprise via Getty Images

It was late in the day on Oct. 27, 2021, when Fred Ruckel received the dreaded automated email from Amazon . Amazon’s software had detected that Ruckel’s
popular cat toy, called the Ripple Rug, was being sold somewhere else for a cheaper price. His product would no longer be shown in Amazon’s all-important buy
box, an area of the listing where shoppers click “Add to Cart.” Ruckel is the sole seller of the Ripple Rug on Amazon, so the move all but ensured his product
would disappear from the website, costing him thousands of dollars per day.
</item 47>

<item 48>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
The end result of these tactics, the FTC argues, is elevated prices across the web. The company steadily hikes the fees it charges sellers and prevents them
from discounting on other sites, so sellers often inflate their prices off of Amazon, creating an “artificial price floor everywhere,” according to the
complaint. The FTC is seeking to hold Amazon liable for allegedly violating anti-monopoly law, though it has not yet outlined the specific remedies it believes
would best resolve its concerns. In antitrust cases, remedies are often determined only after a court finds the defendant liable. In a blog post, Amazon general
counsel David Zapolsky said third-party sellers set their own prices on the marketplace. The company also invests in tools to help sellers offer “competitive
prices,” he said. “Even with those tools, some of the businesses selling on Amazon might still choose to set prices that aren’t competitive,” Zapolsky said.
</item 48>

<item 49>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
It’s now down to $56, which is $24 less than usual. This pair isn’t built as well as the Space Q45, nor does it sound as nice out of the box, as it massively
inflates the bass and degrades when ANC is active. Call quality is worse too. That said, it’s comfortable, its battery can last more than 40 hours and the ANC
itself is excellent for less than $60. You still get multi-device pairing and a customizable EQ as well.

Bose Prime Day headphone deals

Bose QuietComfort Earbuds II

Bose QuietComfort Earbuds II $199 $279 Save $80 See at Amazon

The Bose QuietComfort Earbuds II are available for $199, which is an all-time low and roughly $75 off their average street price. This pair has technically been
replaced by Bose’s new QuietComfort Ultra Earbuds, which add a new spatial audio mode. That model isn’t discounted as of this writing, however, and the two
pairs are largely similar otherwise.
</item 49>

<item 50>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
If you want just a single AirTag, you can grab one for $24 (a $5 discount) at Walmart and Target.

Apple Pencil

Apple now makes three different Apple Pencils. The original recharges via Lightning. The second generation recharges wirelessly and the new USB-C looks a lot
like the first generation, but charges via USB-C instead of lighting. Each one has different iPad compatibility with iPads. While that part is confusing, the
pencil itself is rather elegant and one of the best accessories for your iPad. The 2nd generation stylus is down to $80 right now, while the USB-C model is down
to $71 at Amazon.

Apple TV 4K

The Apple TV 4K is our favorite premium streaming device and is currently $125 at B&H Photo. That's not a huge discount, but the streaming box rarely goes on
sale.
</item 50>

<item 51>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Nothing is more frustrating than buying a new pair of headphones, an OLED TV, or a backpack just to find out that you could have gotten it for a lot cheaper
somewhere else. In order to keep customers happy — and prevent them from going elsewhere — many retailers offer price-matching policies where they promise to
match a lower price you’ve found elsewhere. That’s information that could come in handy now that Black Friday and Cyber Monday are just around the corner.

What follows are the price-matching policies for a variety of major retailers. There are a few things to make note of here. First, all price-matching policies
have a number of rules attached to them. We’ve summarized some of the rules here, but you’d be advised to go to the links that we’ve provided and read the
policy carefully. Second, and logically enough, retailers that serve as marketplaces for other sellers, such as Costco, don’t have price-matching policies.

Lastly, there are always exceptions to the rules.
</item 51>

<item 52>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And if you upgrade to a model with the M3 Pro chip for an
even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new M3 MacBook Pros an appreciative review and named them
the best option for creatives in our buyer’s guide.

Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Black Friday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. It's $200 off at B&H Photo.
</item 52>

<item 53>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
A recent update added an “Adaptive Audio” mode that dynamically blends its ANC and transparency modes based on your surroundings, while the new USB-C model
comes with improved dust resistance alongside the new charging port. That said, you really need to be committed to the Apple ecosystem to get the most out of
this, and the six-hour battery life is just OK. We gave the AirPods Pro a score of 88 last year.

Apple AirPods (2nd Gen)

Apple AirPods (2nd Gen) $89 $129 Save $40 See at Amazon

Apple’s second-gen AirPods, meanwhile, are back down to $89. That’s $10 off their usual street price. We can’t broadly recommend the base AirPods to most people
these days, as their one-size-fits-all design won’t work for everyone and there are better-sounding options for the money.
</item 53>

<item 54>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Just don’t expect much in the way of deep sub-bass response.

Other Prime Day wireless headphone deals

Amazon Echo Buds (2023)

Amazon Echo Buds (2023) $35 $50 Save $15 See at Amazon

Prime members can get the latest Amazon Echo Buds for $35, which is $15 off and an all-time low. This is another pick in our guide to the best budget wireless
earbuds. Specifically, the Echo Buds should appeal to those who prefer a more open design, one that lets in outside noise but doesn’t insert directly into your
ear canal. They can sound solid for the price with a bit of EQ tweaking, and they support features we don’t often see for less than $50, such as wear detection
and multipoint connectivity. They also have Alexa baked in, natch.
</item 54>

<item 55>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
If you've got your gift list handy, now's a good time to start checking it off so you won't be pressed for time or funds when Black Friday and Cyber Monday come
around next month. A few deals are just for Prime members, but many are open to anyone looking to save. If you want to take advantage of some great tech deals,
here are all of the best deals we found for October Prime Day.

Apple AirPods Pro

The second-generation AirPods Pro have dropped to $189 for Prime Day. Apple made a ton of small but noticeable improvements to these models, so now they have
better sound quality, noise cancelation and Transparency Mode. There remains no competition if you have an iPhone and live within the Apple ecosystem — these
are the best earbuds to get if you fall into that category.

Apple Watch SE

The Apple Watch SE is on sale for $199 right now.
</item 55>

<item 56>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
iPad Air

The base model of the latest generation of the iPad Air has an MSRP of $599 and is now down to $499, a price its hit quite a few times in 2023. This is the iPad
we recommend for most people because it’s speedy, has a great screen and works with current-generation accessories. It can act as a rather powerful
entertainment option for games and streaming, but is powerful enough to serve as a productivity device when paired up with a stylus or mouse and a keyboard. Now
that the M3 chip has been loosed upon the world, the iPad Air, which houses the M1 chip, is primed for an update, which will likely come next year (along with a
potential price increase).

iPad mini

For a more portable iPad experience, the iPad mini offers a bigger screen than your phone, but is barely as easy to carry around with you. It’s listed at $499,
but has dropped as low as $400 many times this year.
</item 56>

<item 57>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Apple Watch Black Friday deals

Apple Watch Ultra 2

Photo by Cherlynn Low / Engadget Apple Watch Ultra 2 $730 $799 Save $69 with coupon The Apple Watch Ultra 2 has hit a new low price of $730, which is $69 off
and cheaper than it was for October's Prime Day. Clip the on-page coupon to get the full deal. Save $69 with coupon $730 at Amazon

The Apple Watch Ultra 2 is now $730 with an attached coupon, which is $69 off and a new low price. Get the deal at Amazon or without the coupon at Best Buy for
$739. The Ultra 2 has the same new chip as the Apple Watch Series 9 so it can perform the new Double Tap trick, but also sports a more robust build and
outdoor-specific features that make it suited to adventurers. There’s a siren to alert people to your presence as well as a dive meter, waypoint setting
capabilities and night mode to preserve your low-light vision.
</item 57>

<item 58>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You can use it to charge your iPhone (at the fastest 15-watt charging speed Apple allows), fast-charge the Apple Watch Series 7/8/9/Ultra, and use the base to
power up your AirPods Pro (or AirPods with a wireless charging case) simultaneously all from a single outlet. It dipped as low as $100 back in August, but this
is still a great deal.

We like Anker's chargers and its Prime range employs GaN technology to shrink the size down. This 67-watt charger has fold-out prongs and offers two USB-C ports
and one USB-A. It supports fast charging for iPhones (in addition to Pixel phones and Samsung Galaxy phones) but can also charge a MacBook.

Photograph: Satechi

This handy charger has enough power to juice up two MacBook Pro models simultaneously. But it's also great if you have a lot of devices around your desk that
constantly need to be charged.
</item 58>

<item 59>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
If you don’t mind using a Lightning charging case, Walmart has the previous version on sale for a new low of $169. Either way, we gave the AirPods Pro a review
score of 88 last year.

Apple AirPods (3rd-gen)

The third-gen AirPods are available for $140 at Amazon, Target, Best Buy and others. Typically, these wireless earbuds have retailed between $10 and $20 higher
in recent months, but steeper discounts have been uncommon. We gave this pair a review score of 88 back in 2021: There are certainly better-sounding options for
the money, but the third-gen AirPods sound noticeably richer than their predecessor, and their haptic touch controls are altogether more convenient. This is
another open design, though, so there still isn’t much in the way of deep bass or noise cancellation. Not everyone will find the wider earpieces comfortable
either.
</item 59>

<item 60>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
MacBook Air (13-inch, 2022, M2)

The M2-powered, 13-inch MacBook Air is on sale for $929 at B&H Photo. It’s our top recommendation for a MacBook and beat out all brands in our laptop guide. The
M2 chip is impressively fast and capable, the design is solid and the display is lovely. It’s more than capable for both work and play and should give you years
of dependable use. But, again, the M3-enabled Airs are likely on their way in 2024. So if you know you’re drawn to the newest thing, you might want to wait.

MacBook Air (13-inch, 2020, M1)

The MacBook Air with the M1 chip is a couple years old at this point, but still officially part of Apple’s laptop lineup.
</item 60>

<item 61>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Cyber Monday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. In addition, it's $200 off at B&H Photo. We gave it a 96 in
our review and liked how the bigger screen let you get the most out of the M2 processor.

Now that the M3 MacBook Pros have arrived, we’re guessing Apple will come out with M3-enabled Air models in 2024. Still the M2 has plenty of processing power
and will serve you well as both a casual machine for playing games and watching shows, but can also hold its own with productivity tasks.
</item 61>

<item 62>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It dropped to an all-time low of $750 for October’s Prime Day at Amazon and now Amazon and Best Buy are selling it for the same price. It’s the budget pick in
our guide to MacBooks and the top pick in our guide to budget laptops. Check out our review from when it first came out in which we praised its quick speeds,
excellent screen and good battery life.

Cyber Monday deals on Apple accessories

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 62>

<item 63>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
JLab even bakes three different EQ presets directly into the earphones. If you’re looking for a cheap backup to your main wireless earphones, this is a great
value.

Google Pixel Buds Pro

The Google Pixel Buds Pro are available for a new low of $115 at Wellbots, which is about $50 off their average street price. Other retailers like Amazon and
Best Buy have them for $5 more. We call the Pixel Buds Pro the best option for Android users in our wireless earbuds buying guide due to their tight integration
with the OS (and Google’s Pixel phones in particular). Their ANC and V-shaped sound are solid (if not superlative) as well, and they can last between up to 11
hours depending on how often you use the former. The fit may be tricky for those with smaller ear canals, though. We gave this pair a score of 87 in our review
last year.
</item 63>

<item 64>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
That's not a huge discount, but the streaming box rarely goes on sale. We gave it a 94 in our review because it’s fast, has an excellent Siri remote and
integrates seamlessly with Apple’s overall ecosystem. Navigation is clean and easy to use, plus the device can stream in 4K, HDR and Dolby Vision.

Mac Mini M2

The base model of Apple diminutive desktop computer, the Mac mini, is currently on sale for $100 off for Cyber Monday at Amazon, B&H Photo, Best Buy. It earned
an 86 in our review because it packs a lot of processing power, using the same M2 chip as the two current-model MacBook Airs — but it’s much cheaper than either
laptop. If you need a little more storage, you can get it with 512GB of SSD for $699 at B&H Photo.

Your Cyber Monday Shopping Guide: See all of Yahoo’s Cyber Monday coverage, here.
</item 64>

<item 65>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Just use the code APPLET5USA at checkout to see the offer. The deal applies to the digital version of the card; as of this writing, you can get the credit with
a physical Apple gift card as well by using the code APPLET5USAP, though you may not want to clip the coupon on those cards' product page, as Amazon's listing
says that will only give you a $10 credit. As a reminder, you can use an Apple gift card for App Store credit, subscription services like Apple Music or iCloud,
and/or purchases made at a physical Apple store.

Apple AirTags

A four-pack of Apple AirTags is $80 right now at Amazon, thanks to a 19 percent discount. They go for $29 each at full price, so the deal will save you $9 a
pop. AirTags are our top picks for Bluetooth trackers for iPhone users as they tap into Apple’s disturbingly vast FindMy network, using other Apple mobiles to
find your lost stuff.
</item 65>

<item 66>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They lack noise cancellation but feature a lightweight, open-ear design that should feel more comfortable.

The second-gen Amazon Echo Buds are on sale at Amazon and Best Buy with the wired charging case for $64.99 ($54 off). The same Echo Buds with a wireless
charging case is $85.99 (also $55 off) at Amazon. Meanwhile, you can purchase the third-generation Echo Buds for $34.99 ($15 off) from Amazon, which matches
their all-time low price.

Amazon Echo Buds (third-generation, 2023) $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off Amazon’s newest Echo Buds lack ANC but feature a semi-open design that
should make it easier to remain aware of your surroundings. They also integrate with Alexa and support multipoint pairing. $35 at Amazon
</item 66>

<item 67>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
That's another $50 discount and an all-time low. We gave these in-ears a review score of 88 in September and recently named them the “best for noise
cancellation” pick in our wireless earbuds buying guide. As that title suggests, the main reason to consider this pair over the Sony WF-1000XM5 is its ANC
performance, which is the strongest we’ve tested from a true wireless model. We also enjoy Bose’s spatial audio tech. But the earpieces are on the larger side,
the call quality and battery life (at six-ish hours) are just OK and there’s no support for multi-device pairing.

Beats Fit Pro

The Beats Fit Pro is back down to $159, which isn’t an all-time low but is still roughly $20 below its average street price. This is the “best for workouts”
pick in our wireless earbuds buying guide, as it packs many of the iOS-friendly conveniences of Apple’s AirPods in a sportier and more stable design.
</item 67>

<item 68>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
On the outside, the Go 3 is definitely giving MacBook Air — the main difference being that the Go 3's screen is a touchscreen.

More laptop deals

Traditional laptops

2-in-1 laptops

Chromebooks

Gaming laptops

Headphone and earbud deals

Why we like it

Narrowing down a headphones upgrade from so many on-sale options is less overwhelming when you've confirmed that you want to stick with a super premium, super
reputable brand like Bose — but also that you want to stick to a budget. There's only one pair of Bose over-ear headphones you can grab for just under $200, and
that's the QuietComfort 45s at a record-low price of $199. This classic pair secures top-of-the-line ANC, 20 hours of battery life, and all-day comfort for less
than half of the AirPods Max's sale price.
</item 68>

<item 69>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
They dipped to $125 back in August, but this is still a good deal.

WIRED associate editor Parker Hall says the Studio Buds fit better than most buds he's ever tried. He also likes that they have extremely useful physical
buttons on the outside to play and pause audio as well as control noise cancelation. They'll also stay put in your ears even when breaking a sweat and sound as
good as Apple's AirPods Pro. This is the same price we saw on Prime Day in July, but it's also the lowest the price has dipped.

Beats Powerbeats Pro Photograph: Beats

The Powerbeats Pro (8/10, WIRED Recommends) came out in 2019, but these are still our top recommendation for earbuds with the most secure fit—making them an
excellent option for the most intensive workouts. With an IPX4 water-resistance rating, they'll also stay protected from sweat.
</item 69>

<item 70>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Plus, when paired with Apple’s Vision Pro headset, they support lossless audio.

During Black Friday, we saw steep discounts on both versions of the latest AirPods Pro, with retailers taking up to $60 off. However, these deals have since
disappeared, and you can only buy the AirPods Pro without USB-C for $189.99 in-store from the Micro Center. The second best discount is available at B&H Photo,
where anybody can order the 2022 buds without USB-C for $229 ($20 off). The buds with USB-C support, meanwhile, are only $3 off at $237 from Amazon, Walmart,
and B&H Photo— though Best Buy’s Plus and Total members can save $12.50.

AirPods (second-gen) deals

Alternatively, you can buy a pair of the second-gen AirPods with a wired charging case.
</item 70>

<item 71>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Anker's Liberty 4 NC earbuds (8/10, WIRED Recommends) are another feature-packed pair of buds with great noise canceling, and are on sale for $80 ($20 off).

The Beats Studio Pro (7/10, WIRED Review) were released just a couple of months ago. We wish the battery life was longer and that the controls and EQ options
were more robust. But this price makes them more worthwhile, and they do have excellent noise canceling.

Photograph: Bose

These noise-cancelling headphones are our favorite for the office. With advanced signal processing and four microphones built in, these will limit any sound
around you, making them great for focusing on work in a busy environment and for Zoom calls. These often fluctuate in price, but we think it's a great deal.

We like Sony's standard LinkBuds (8/10, WIRED Recommends) for the open-ear design that allows you to hear what's going on around you.
</item 71>

<item 72>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
We highlight the LinkBuds S as an honorable mention in our wireless earbuds guide, as we like its compact design, decent noise cancellation, handy bonus
features and warm sound. It can’t match the ANC strength or battery life of the WF-1000XM5, but it also costs a fair bit less, which helps.

Apple Prime Day headphone deals

AirPods Pro

Apple AirPods Pro (USB-C) $189 $239 Save $50 See at Amazon

The USB-C version of Apple’s AirPods Pro is down to $189, which is $60 off Apple’s list price and a new low. The Lightning version is available for the same
price. This is the “best for iOS” pick in our buying guide. Both models still deliver strong ANC, a superb transparency mode and a pleasingly warm sound. They
also come with a variety of Apple-specific features, including hands-free Siri access, Find My tracking and fast pairing with other Apple devices.
</item 72>

<item 73>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's not a huge discount, but this is the lowest price we've seen.

This charger packs two USB-C ports, one of which can output 65 watts when used alone. If you plug two devices in, the top will deliver 45 watts and the bottom
can do 20 watts. It also folds up and looks super sleek.

Satechi Duo Wireless Charger Stand and Power Bank Photograph: Satechi

Click the coupon button to see the full discount at checkout. The Satechi Duo combines the convenience of wireless charging with the portability of a power
bank. It has a 10,000-mAh capacity (complete with LEDs to show you how much juice you have left) and can wirelessly charge both your phone and a wireless
earbuds case (as long as it's Qi-certified). There's also a USB-C port to power up a third device.
</item 73>

<item 74>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Each one has different iPad compatibility with iPads. While that part is confusing, the pencil itself is rather elegant and one of the best accessories for your
iPad. The 1st gen pencil is on sale for $73 at Amazon, while the 2nd generation stylus is down to $89. The USB-C model has an MSRP of $79 but is down to $71 at
Amazon.

Apple TV 4K

The Apple TV 4K is our favorite premium streaming device and is currently $125 at B&H Photo. That's not a huge discount, but the streaming box rarely goes on
sale. We gave it a 94 in our review because it’s fast, has an excellent Siri remote and integrates seamlessly with Apple’s overall ecosystem. Navigation is
clean and easy to use, plus the device can stream in 4K, HDR and Dolby Vision.
</item 74>

<item 75>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
It’s more than capable for both work and play and should give you years of dependable use. But, again, the M3-enabled Airs are likely on their way in 2024. So
if you know you’re drawn to the newest thing, you might want to wait.

MacBook Air (13-inch, 2020, M1)

The MacBook Air with the M1 chip is a couple years old at this point, but still officially part of Apple’s laptop lineup. It dropped to an all-time low of $750
for October’s Prime Day at Amazon and now Amazon and Best Buy are selling it for the same price. It’s the budget pick in our guide to MacBooks and the top pick
in our guide to budget laptops. Check out our review from when it first came out in which we praised its quick speeds, excellent screen and good battery life.
</item 75>

<item 76>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Effective active noise cancellation (ANC), a superb transparency mode and a pleasingly warm sound profile help as well, as does a new "adaptive audio" mode that
can adjust the earphones' noise control settings based on your surroundings. That said, their battery life is just average at six-ish hours per charge, and you
really have to use an iPhone to get anything out of them.

We gave the Lightning-based version of the second-generation AirPods Pro a review score of 88 last year; this new iteration is almost identical, only it comes
with a USB-C charging case and has a higher IP54 dust-resistance rating. If you don't care about the updated charging port, note that the older Lightning
version will be on sale for $169 at Walmart on November 22.

Apple AirPods (3rd Gen)

The third-gen Apple AirPods are back down to $140 at Amazon and Best Buy, matching the lowest price we've seen.
</item 76>

<item 77>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Best Apple deals

AirPods Pro (second-gen) deals

If you own an iPhone or multiple Apple products, the second-gen AirPods Pro are probably your best bet when it comes to wireless earbuds. In comparison to the
base AirPods, the Pros offer better sound quality and feature active noise cancellation, not to mention seamless integration with iOS and a MagSafe-compatible
charging case.

In 2022, Apple launched a new pair of AirPods Pro with improved sound quality and better noise cancellation. They also include onboard volume controls and a new
MagSafe charging case, one that can beep if you ever misplace it thanks to its deeper Find My integration. The earbuds even come with an extra swappable tip for
smaller ears.

One year later, Apple released the updated AirPods Pro with a USB-C charging case. Along with USB-C support, the buds also offer an even more robust IP54 rating
for water and sweat resistance.
</item 77>

<item 78>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
We found it comfortable for typing and like that it acts as a cover when closed.

Check out our guide to the best iPad accessories for 2023

Apple AirTags

A four-pack of Apple AirTags is $80 right now at Amazon, thanks to a 19 percent discount. They go for $29 each at full price, so the deal will save you $9 a
pop. AirTags are our top picks for Bluetooth trackers for iPhone users as they tap into Apple’s disturbingly vast FindMy network, using other Apple mobiles to
find your lost stuff. If you want just a single AirTag, you can grab one for $24 (a $5 discount) at Walmart and Target.

Apple Pencil

Apple now makes three different Apple Pencils. The original recharges via Lightning. The second generation recharges wirelessly and the new USB-C looks a lot
like the first generation, but charges via USB-C instead of lighting. Each one has different iPad compatibility with iPads.
</item 78>

<item 79>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Now it’s back down to that low at Amazon, Target and Best Buy. The smaller iPad got a refresh last year, adding a new Liquid Retina screen, a Touch-ID top
button instead of a Home button, and a USB-C charging. The performance is snappy and the integration with the second-generation Apple Pencil makes it excel as a
digital notebook. As we said in our review, with the mini, Apple “quashes notion that ‘smaller’ means ‘lesser.’”

Apple iPad (9th generation)

For a few hours during the Black Friday sales, the 9th generation iPad went as low as $229 at Amazon. That deal appears to have sold out, but if you still want
the prior generation standard Apple slate, it's now $80 off the MSRP from Walmart. That's about the same as it's sold for these past few months. But we still
think it's a good buy and recommend it as the best budget iPad you can buy.
</item 79>

<item 80>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The offers include the Echo Dot back at an all-time low of $23, the Echo Dot with Clock for $35 (a $25 discount), the standard Echo within $5 of its all-time
low at $55, the larger Echo Studio for $155 and the entry-level Echo Pop back at its Prime Day price of $18.

Of those, the Echo Dot and base Echo are likely your best bets — the former is the "best under $50" recommendation in our smart speaker buying guide, while the
latter is our "best under $100" pick. The Echo Studio is still decent if you want better audio quality, though it's harder to recommend when the Sonos Era 100
is also on sale, while the Echo Pop is essentially a weaker-sounding Echo Dot for only a few bucks less. But if you're building a smart home around Alexa, each
device offers similar functionality.

Amazon Echo Show Black Friday sale

Along those lines, most of Amazon's Echo Show smart displays are also discounted.
</item 80>

<item 81>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Those get you the option of transition lenses, too, though the third-gen Echo Frames are at least on a similar playing field when it comes to style. Likewise,
the Bose Frames Tempo and Soprano have a retail price of $249 — and can be found on sale for around $200. Those have similar battery life and better sound
quality.

Audio definitely leaks on these in quieter spaces.

These make some small moves in the right direction. Again, improving the range of available styles was a much-needed change. It’s good to beef up the audio, but
it wasn’t enough of a change to make these stand above the competition or a compelling alternative to wireless earbuds. But perhaps most crucially, I wasn’t
convinced to use Alexa more than I otherwise would have. As it stands, I think Amazon’s getting there with form. It’s just not quite there with function.
</item 81>

<item 82>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
However, there’s no wireless charging, the battery life (five or so hours per charge) is mediocre and the IPX2 sweat-resistance rating is too weak for the gym.
Amazon’s companion app is rather bloated too. But those shouldn’t be deal-breakers for $35. We gave the Echo Buds a review score of 77 in July.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is one of the best values in wireless earphones at its normal price of $79, but now it’s down to $54 for Black Friday. That ties
the lowest price we’ve tracked. The Space A40 tops our guide to the best budget wireless earbuds because it delivers most of the features we expect from
headphones that cost twice as much. It’s comfortable, its ANC is genuinely capable, its battery lasts up to 10 hours per charge, its tiny case supports wireless
charging and it can pair with two devices at once.
</item 82>

<item 83>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
At the time the EU’s then competition chief, Margrethe Vestager, trumpeted the outcome as setting what she dubbed “new rules for how Amazon operates its
business in Europe” — arguing the settlement meant the ecommerce giant could “no longer abuse its dual role” as marketplace operator and own brand retailer; and
further claiming the outcome would ensure “competing independent retailers and carriers as well as consumers will benefit from these changes opening up new
opportunities and choice.”

Given the commitments the EU already extracted from Amazon after those earlier investigations it’s interesting to see the bloc remains concerned over levers the
ecommerce behemoth still has its disposal to potentially influence competitive outcomes on its marketplace vis-à-vis iRobot vs rival robot vacs.

Since then Amazon has also been named a gatekeeper under the EU’s shiny new ex ante competition regulation, the Digital Markets Act — which lists its
marketplace as a core platform service. This designation means Amazon must comply with a series of up-front obligations, which include restrictions on self
preferencing.
</item 83>

<item 84>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It has a little stand to prop it up, a short cord that goes out to an outlet, and four USB-C ports that output 100 watts each. This is the lowest price we've
tracked.

Click the coupon button to see the discount at checkout. We recommend this Baseus charger if you're looking for a high-capacity option. With a 10,000-mAh
capacity, WIRED contributor Simon Hill says it charged his iPhone 14 Pro once and then delivered an additional 64 percent the second time before tapping out. It
comes with a USB-C cable too. The 6,000-mAh version is also on sale for $30 ($20 off). These deals are only applicable to Amazon Prime members.

Apple 35-Watt Dual USB-C Port Power Adapter Photograph: Apple

If you tend to forget to pack chargers for your devices, Apple's dual USB-C port power adapter is an essential accessory.
</item 84>

<item 85>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Its warm sound will be pleasing enough for most by default, but it can also be customized through a clean companion app. The only major downsides are middling
mic quality and a lack of auto-pausing when you remove an earbud.

Anker Soundcore Liberty 4 NC

The Anker Soundcore Liberty 4 NC is the runner up in our budget wireless earbuds guide, as it offers a highly similar feature set as the Space A40 but comes in
a larger “stem” design reminiscent of Apple’s AirPods. It has a more bass-forward sound by default, which some may find fatiguing, but it also has slightly more
extensive touch controls and technically supports wear detection. Right now the Liberty 4 NC is down to $70 at Amazon, B&H and Best Buy, which beats its
previous low by $10 and falls $30 below Anker’s list price. If you prefer this kind of bulkier but easier-to-remove shape, this is an excellent value.
</item 85>

<item 86>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
All color options are discounted. The Air is still the best iPad for most people at the moment, although we expect to see a fresh lineup with the latest
M-series processor debut early next year. However, if you want a new iPad immediately, the Air offers speedy performance, good battery life, a slim design and
Apple Pencil 2 support.

Apple iPad (10th gen)

The 10th-generation iPad is down to its lowest price ever at Amazon, Target and Best Buy. The 64GB model is just $349 for Black Friday in all four colors.
That's $100 off and $30 less than the previous low. We gave the revamped standard iPad an 85 in our review. Compared to the 9th-gen model, the new version
ditches the Home button and comes with a larger, 10.9-inch display.
</item 86>

<item 87>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds are on sale for $278 for Prime Day, which is their best price yet. These are the best wireless earbuds on the market right
now, and Sony improved upon it's already remarkable buds with a more comfortable fit, better sound quality and features likes adaptive sound and Speak-to-Chat.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is on sale for $54, which matches its all-time low and comes in $25 less than usual. The Space A40 is the top pick in our guide to
the best budget wireless earbuds, as it includes a host of features that belie its price: adaptive ANC, multi-device pairing, wireless charging, a transparency
mode and up to 10 hours of battery life. Its audio quality and ANC aren’t quite as powerful as more expensive pairs, but both are more than effective enough for
the money.
</item 87>

<item 88>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
Shopify, for example, gives sellers much more control over how they communicate with customers, Needham said, adding that although Amazon still controls the
communication process, at least there is one. "I wish it was a clear-cut case,” Needham said. “I have a vested interest in the marketplace doing really well, as
a seller and as a service provider. And... this case, it doesn’t make the marketplace better for sellers."

Concerns over Amazon pricing policies, fees

Many sellers have zeroed in on Amazon’s pricing policies and rising fees as rightful areas of concern in the FTC's lawsuit. Molson Hart, whose company Viahart
sells toys on Amazon, has been a longtime critic of Amazon’s pricing policies. Hart complained of how Amazon’s seller fees impact pricing in a 2019 Medium post
and later that year testified about his experience before a House committee.
</item 88>

<item 89>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Looking for a new Apple device? There's no time better than now. Whether you're on the hunt for a new iPad, MacBook, Apple Watch, or just a new iPhone case,
there are more Apple products on sale for Cyber Monday than you'll typically find at any other time of year. Here are some of our favorites. For more gadgets on
sale, be sure to check out our Best Cyber Monday Deals roundup.

We test products year-round and handpicked these deals. The discounts we show are based on actual street prices at retailers in the past few months. Products
that are sold out or no longer discounted as of publishing will be crossed out. We'll update this guide periodically.

Updated November 27: We've added a new deal on a 14-inch MacBook Pro (M3 Pro, 2023) and updated pricing and live deals as Cyber Monday comes to an end.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.
</item 89>

<item 90>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They blend a bit of the AirPods Pro look with the hard plastic build of the second-gen model; they also offer IPX4 water resistance and improved sound quality
over the latter, even if they are still lacking in the low end.

Right now, you can buy the third-gen AirPods with either a MagSafe charging case or a Lightning-only charging case. The option with the wired charging case is
on sale at Amazon for $164 ($5 off). You can also pick up the wireless earbuds with a MagSafe charging case from Staples and Costco (if you’re a member) for
$169.95, which is just $6 more and a better deal overall.

AirPods Max deals

If you’re looking for some of the best sound quality you can get in a pair of noise-canceling headphones, we recommend the AirPods Max. The headphones pair
seamlessly with other Apple devices and sound superb, especially combined with Apple’s spatial audio feature, which allows for a more immersive experience when
listening to or watching compatible content.
</item 90>

<item 91>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Typically, the wireless earbuds have retailed between $10 and $20 higher over the past few months. We gave these AirPods a review score of 88 back in 2021: You
can get better-sounding and more featured earbuds for much less, but if you're an iPhone owner who hates the feeling of traditional in-ear headphones, it might
suit you well. It has a mostly balanced sound despite its unsealed design, and it gets the usual AirPods conveniences like hands-free Siri, Find My device
tracking and quick pairing with other Apple gadgets. Just don't expect much in the way of deep bass or noise cancellation, as is the case with all earbuds with
an "open" design.

Apple iPad Air

The iPad Air M1 is back down to a record low of $500 right now ahead of Black Friday. All color options are discounted.
</item 91>

<item 92>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Unlike many budget wireless headphones, its default sound doesn’t completely blow out the bass. Just note that its call quality is mediocre, and it lacks wear
detection, so it won’t auto-pause when you remove an earbud.

Bose QuietComfort 45

The Bose QuietComfort 45 headphones have dropped to $230 for October Prime Day, which is about $80 cheaper than their usual selling price. These cans earned a
spot in our best wireless headphone guide thanks to their comfortable, if a little dated, design, excellent ANC and balanced audio.

Google Pixel Buds Pro

The Google Pixel Buds Pro have dropped to $120 for Prime Day. The company got a lot of things right after years of making pretty standard earbuds; the Pixel
Buds Pro are Google's best wireless earbuds yet. These will be great for Android users who want buds with punchy bass, good ANC, reliable touch controls and
wireless charging.

Amazon Echo Dot

Amazon has knocked the price of the latest Echo Dot down to $23 right now.
</item 92>

<item 93>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Apple itself sells the headphones for $550. The AirPods Max are still overpriced for most even with this discount, but they remain undeniably premium, with
top-tier ANC, a superbly balanced sound profile, a high-quality aluminum design, reliable controls and all the usual AirPods features. They’re hefty, though,
and their included “case” is bafflingly flimsy. We gave the AirPods Max a review score of 84 in late 2020.

Bose QuietComfort Ultra Headphones

Bose’s new QuietComfort Ultra Headphones are $50 off at multiple retailers, bringing the over-ear cans down to $379. Outside of a very brief drop a few weeks
back that may have been a pricing error, this is the first significant discount we’ve seen. Bose only released the QuietComfort Ultra last month. We gave it a
score of 86 in our review, praising its predictably comfy design, outstanding ANC, above-average call quality and bassy default sound.
</item 93>

<item 94>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
However, if you’re all-in on Apple devices and just want the usual AirPods perks in an unsealed design, this deal makes the pair a little more palatable.

Beats Prime Day headphone deals

Beats Studio Pro

Beats Studio Pro $180 $350 Save $170 See at Amazon

The Beats Studio Pro is on sale for $180, which is a new low and a sizable $170 discount. We gave these wireless over-ears a review score of 81 in July: We
can’t recommend them over the top picks in our guide, but they offer a pleasant, even-handed sound, helpful ANC and the ability to stream higher-quality audio
over a USB-C connection. Like most Beats headphones, they also play nice with Android. That said, multi-device pairing doesn’t work with iOS, there’s no wear
detection and the mostly plastic design isn’t super premium. But at this price, the Studio Pro could make sense if you really dig the Beats aesthetic.
</item 94>

<item 95>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
There's a possibility we'll see slightly lower prices on Black Friday proper — but with each passing day, that likelihood becomes less and less as even more
early Black Friday deals pop up across the web. We'll be updating our list regularly in the lead-up to Black Friday, so check back to catch all of the latest
Black Friday deals.

Apple iPad (9th Gen)

Apple's 9th-gen iPad is down to a new low of $230 at Amazon and Target. This is the budget pick in our iPad buying guide, and it earned a review score of 86 in
2021. It's the last iPad to use Apple's old design language, so it has thick bezels, a Lightning port, a Home button and a non-laminated display. This variant
also comes with a paltry 64GB of storage. At this price, though, it's hard to do better if all you want is a large screen for streaming video, playing games and
browsing the web.
</item 95>

<item 96>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
More TV deals

43 to 55 inches

65 inches

70 to 86 inches

Laptop deals

Why we like it

The total discount on this HP laptop isn't the biggest rollback we've seen so far, but it's a deceptively good deal on an underpriced laptop. With an Intel Core
i5 processor, this business 2-in-1 will be more than capable of handling your day-to-day work (and after-work streaming and surfing). While supplies last, you
can get this device for under $500.

More laptop deals

Traditional laptops

2-in-1 laptops

Gaming laptops

Headphone/earbud deals

Why we like it

If you're not ready to make the switch over to USB-C just yet, the second-gen AirPods Pro with a Lightning port are a stellar buy at only $169 — it's their
lowest price to date. (For its part, Amazon has never put them on sale for less than $189.)
</item 96>

<item 97>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's dipped lower to $899 in the past, and it hits this price often, but we still think this is a solid deal. However, if you want the latest version, it's
worth noting Apple is rumored to be launching an M3-powered version of the 13-inch and 15-inch MacBook Air next year. Keep in mind that this model drops to this
sale price relatively often.

If you want a bigger screen, the 15-inch MacBook Air (8/10, WIRED Recommends) is the first large-screen option within the Air lineup. It packs all the same
features as the 13-inch version including a redesigned chassis and 1080p webcam. The M2 also delivers excellent performance and solid battery life (with about
10 hours of use). For the smoothest experience, we recommend opting for 16 gigabytes of RAM if it's in your budget. It's also on sale for $1,449 ($250 off).
</item 97>

<item 98>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Now it’s down to $230 at Amazon and Target. It’s not the newest slate, but it’s the recommended budget pick in our guide to the best Apple Tablets because it’s
powerful enough for couch surfing, playing Apple Arcade games and watching Netflix — plus it's the most affordable way to get an iPad.

iPad (10th generation)

The tenth generation iPad is on sale for $349 at Amazon and Target, which is $100 off the list price. It has often sold for $399 lately so this is still $50 off
the typical street price. We don’t think it’s a wild improvement over the previous generation, though it does orient the camera to the landscape edge, which is
much better for video calling. The USB-C charging is more modern than the Lightning connector on the 9th gen iPad, but for some reason this model still works
with the first generation Apple Pencil (even though the slate came out after the second-gen stylus).
</item 98>

<item 99>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Nothing Ear Stick $ 59 $ 99 40 % off $ 59 $ 59 $ 99 40 % off Nothing’s delightful pair of earbuds are both balanced and fun, with an open-style design that
helps ensure you can always hear the world around you. $59 at Nothing

Best Amazon Echo deals

Amazon Echo Buds (second-gen and third-gen) deals

The 2021 edition of the Amazon Echo Buds are a great value. Amazon’s second-generation true wireless earbuds offer improved comfort and better noise
cancellation than their predecessor, along with a terrific passthrough mode that ensures you can always hear what’s going on around you. The $119.99 earbuds
also feature hands-free Alexa support and sound that’s remarkably satisfying, with more bass than the AirPods Pro and an appropriate amount of restraint when it
comes to the high end.

Earlier this year, Amazon also introduced the third-generation Echo Buds which are significantly cheaper at just $44.99.
</item 99>

<item 100>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The over-ear headphones may not offer all the bells and whistles you’d get with a pair of Sony’s premium noise-canceling headphones, but they offer decent ANC
and up to 35 hours of battery life.

The best tablet and laptop deals

2021 iPad (64GB, Wi-Fi) $ 249 $ 329 24 % off $ 249 $ 249 $ 329 24 % off Apple’s entry-level iPad from 2021 has a 10.2-inch screen, an A13 Bionic chip, and a
12MP front camera that supports Apple’s Center Stage feature. It’s also compatible with the first-gen Apple Pencil and the Smart Keyboard and is the only iPad
that still has a 3.5mm headphone jack. $249 at Amazon$249 at Walmart

The newer 10th-gen iPad is also on sale right now for $399.99 ($50 off) with 64GB of storage and Wi-Fi at Best Buy and Walmart.
</item 100>
=== END ITEM id=18bd717beca95b8e ===
