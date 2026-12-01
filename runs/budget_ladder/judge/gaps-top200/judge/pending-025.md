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

=== ITEM id=a475afaa282fa863 ===
Gold sentences and facts:
Sentence 0: Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio headsets on Delta flights.
  Fact 0.0: Cardholders can get 20% back as a statement credit.
  Fact 0.1: Cardholders can get 20% back when they purchase eligible pre-purchased meals on Delta flights.
  Fact 0.2: Cardholders can get 20% back when they purchase eligible in-flight food purchases on Delta flights.
  Fact 0.3: Cardholders can get 20% back when they purchase eligible alcoholic beverages on Delta flights.
  Fact 0.4: Cardholders can get 20% back when they purchase eligible audio headsets on Delta flights.
Sentence 1: And for Black Friday, it's on sale for over $400 off, knocking the price down to a super impressive $297.
  Fact 1.0: The product is on sale for Black Friday.
  Fact 1.1: The product is on sale for over $400 off.
  Fact 1.2: The product's sale price is $297.
  Fact 1.3: The $297 price is described as super impressive.

Retrieved items:
<item 1>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
Table of Contents Table of Contents Echo, Fire TV, and Kindle deals Apple deals TV deals Laptop deals Headphone and earbud deals Tablet deals Gaming deals
Speaker deals Vacuum deals Kitchen deals Smart home deals Fitness deals Beauty tech deals Drone deals Camera deals Lego deals Gift card deals

UPDATE: Nov. 27, 2023, 5:00 a.m. EST This post has been updated with all of the latest Cyber Monday deals available at Amazon.

Amazon is dragging out the year's biggest shopping holiday(s) into 11 days of deals.

The retail giant began its Black Friday sale in the early morning of Friday, Nov. 17 (a week ahead of schedule) and was on top of making the switch to Cyber
Monday language in the wee hours of Saturday, Nov. 25. Official Cyber Monday mode, which is currently on through Monday, Nov. 27, includes both a ton of deals
carried over from Black Friday plus some new ones.
</item 1>

<item 2>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
That way, you can easily mount it on almost any tripod. Your phone (with the case protecting it) will slot easily into the SlimLink mount and stay secure.

What About iPhone Deals?

You typically won't see many iPhone deals. Those sales usually come from carriers like AT&T, Verizon, and T-Mobile, and have several requirements, like being on
an unlimited plan or opening a new cell line. If you're in the market for a new iPhone, we've laid out a few deals on older unlocked models here, along with
some carrier promotions.

Published November 26, 2023: We've updated prices throughout for Cyber Monday sales, and added a few more deals including the Otterbox sale, HyperDrive 6-in-1
Dongle, and Macbook Pro 16-inch laptop.
</item 2>

<item 3>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
Speaking of which, the app gives you access to 40+ daily live and 15,000+ on-demand connected fitness classes. The $297 Black Friday cost even includes a 30-day
free trial of Echelon Premier membership to get you started.

More fitness deals

Toys and gift deals

Why we like it

In days gone by, Walmart's Black Friday sale was full of 40% or higher discounts, but the era of the doorbuster deal is ending. And that's why it's so
refreshing to see a full 50% discount on a popular item like this. The LEGO Star Wars line includes tons of great gift ideas for fans of all ages, from Jedis to
Padawans. This building kit of The Child, aka Baby Yoda, is just begging to live on your office desk.

More deals on toys and gifts
</item 3>

<item 4>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We're testing Gravity's competing eye massager right now. It's not app-controlled, but it's much cheaper and we don't hate it so far.

The TheraFace Pro is a very expensive self-care tool. We liked it, finding it exfoliated away blackheads, cleared up stuffy sinuses from allergies, and even
minimized fine lines. But there are also buzzwordy functions that may or may not work, like microcurrent. It hasn't gone on sale often in its yearish shelf life
so if you can afford to spend this much on a skincare device, it's a good time to grab it. Unfortunately, the hot and cold heads are an additional $99.

Willow Go Wearable Breast Pump Photograph: Willow

Our favorite wearable breast pump is easy to use, easy to clean, and easy to bring anywhere. What's not easy is the price tag you usually find on the Willow Go
(8/10, WIRED Recommends).
</item 4>

<item 5>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Apple MacBook Pro M3

Apple released its its new M3-powered MacBook Pros just before Halloween, but the new notebooks are already on sale at Amazon, B&H and Best Buy. The entry-level
14-inch variant with the base M3 chip, 8GB of memory and 512GB of storage is $1,449, or $150 off Apple's list price. We note in our review that the M3 chip may
quickly begin to push the limits of what 8GB of RAM can handle, though. If you can afford to step up to a model with more memory, note that a version with
Apple's M3 Pro chip and 18GB of RAM is also $200 off at $1,799. An M3 Pro version of the larger 16-inch Pro, meanwhile, is $200 off at $2,299.

Hulu Black Friday deal

Hulu’s Black Friday deal is a great one for anyone who has not subscribed to the ad-supported tier yet.
</item 5>

<item 6>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

MacBook Black Friday Day deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is already$150 off for Black Friday. After testing the new chip, we think
the base model with 8GB of RAM may quickly get bogged down.
</item 6>

<item 7>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Just use the code APPLET5USA at checkout to see the offer. The deal applies to the digital version of the card; as of this writing, you can get the credit with
a physical Apple gift card as well by using the code APPLET5USAP, though you may not want to clip the coupon on those cards' product page, as Amazon's listing
says that will only give you a $10 credit. As a reminder, you can use an Apple gift card for App Store credit, subscription services like Apple Music or iCloud,
and/or purchases made at a physical Apple store.

Magic Keyboard

Apple's Magic Keyboard is our pick for one of the best iPad accessories you can buy. It's a pretty pricey add-on but now that it's down to $215 at Amazon, it's
a little easier to justify. It magnetically attaches to the latest iPad Pros and keeps them “floating” above the keyboard (which also has a trackpad).
</item 7>

<item 8>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
The nearly identical EKG+ (8/10, WIRED Recommends) has a smooth pour and can hold its temperature for up to an hour before it auto shuts off, although the
2.5-foot cable could stand to be longer.

We go nuts for coffee here on WIRED's Gear Team, and the ingenious AeroPress is one of our favorite portable coffee makers. It makes a damn fine cup of brew. It
also happens to be incredibly easy to use and clean up. This one will make 10 fluid ounces of coffee up to a time, which is about a diner mug's worth.

Best Prime Day Mattress Deals

Helix Midnight Luxe Hybrid Mattress Photograph: Helix

Enter code DEALDAY25 at checkout to get this deal, which includes two pillows. This matches the best price we've seen our favorite mattress reach. The Midnight
Luxe has six layers of foam and individually wrapped inner springs. It's medium-firm and comfortable for almost all sleeping positions.
</item 8>

<item 9>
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
</item 9>

<item 10>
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
</item 10>

<item 11>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Universal travel adapter

Victoria Song, senior reviewer

Epicka universal travel adapter $ 20 $ 25 20 % off $ 20 $ 20 $ 25 20 % off Epicka’s universal travel adapter is an all-in-one adapter that includes four
different plugs that cover over 150 countries. $20 at Amazon

In my youth, I forgot to pack plug adapters for international trips one too many times. Buying them once you’ve landed in another country isn’t always easy,
either. And if you’re like me, your relatives in rural Korea don’t always have more than one plug for your American devices — in which case, you’ll have to
share with your six other cousins. Nope. Absolutely not. Which is why I never leave this country without a universal travel adapter.

Basically, it’s six plug adaptors in one. Depending on which one you get, it might come with USB ports so you can charge multiple devices in one outlet.
</item 11>

<item 12>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Other capacities are also on sale.

Canon SELPHY QX10 Portable Square Photo Printer Photograph: Amazon

Several WIRED staffers love this little printer that outputs perfectly-sized, small-but-not too-small, Polaroid-like images. Though technically it costs $150,
this printer has been hovering at $129 lately, but $78 is still a solid deal. This price is for the black but the other colors are discounted to $99. The larger
Canon SELPHY CP1500 printer we tried is also on sale for $99. That's also a solid price, but not uncommon.

Travel and Outdoor Deals

Photograph: Amazon

I (Matt Jancer) have wheeled, lifted, and slung around a lot of budget bags over dozens of trips across the globe, and the Maxlite is the one I recommend as the
best budget suitcase. It's lightweight at 5.4 pounds, reasonably well made compared to the competition, and stands up to the cargo bellies of aircraft without
anything more than scuff marks.
</item 12>

<item 13>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
That’s where my vacuum sealer comes in.

While I can’t speak to the quality of other vacuum sealers, the FoodSaver I have is awesome. Not only does the thing help keep raw meat and other food fresher
for longer in the fridge, but it also helps save space in the freezer (each package of meat becomes much flatter when all the air is sucked out of it). With
this little machine, I can load up whatever I want in one of the FoodSaver bags, insert the open end into the machine, which vacuums up all the air and then
closes the bag using its heat sealing feature in one fell swoop. It’s pretty neat!

For the traveler

Carry-on backpack

Kaitlin Hatton, audience manager

Earlier this year, I committed to traveling more, and so I took a look at the gear I had that could be replaced after years of trekking the globe. My ratty old
secondhand carry-on bag was the first thing to be replaced.
</item 13>

<item 14>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It’s another Prime Day — or Prime Big Deal Days, in Amazon parlance — which means another day to save a dollar or two on some great new gear for your smart
home. Whether you’re looking for a robot helper to clean your floors, an extra set of eyes to watch over your property, or another smart speaker to bark
commands at Amazon’s Alexa voice assistant, there are some good bargains to be had during Amazon’s fall Prime Day event.

As usual, robot vacuums are seeing some decent sales, including on the top-of-the-line models that don’t see discounts as often as the rest of the bunch. (My
advice is to never buy a bot that’s not on sale because they’re always on sale.) Ecovacs’ newest flagship robot vacuum, the X2 Omni, launched last week and is
already $200 off. I’ve started testing it, and it’s an impressive machine; its square shape gives it the advantage of getting into corners better than most
rounder bots.
</item 14>

<item 15>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Thanksgiving Thursday, when stores in the U.S. are closed and many are spending time off work, has become the de facto start of the holiday shopping season both
for those looking to get bargains online and for online retailers to kick off holiday sales deals to meet that demand. But if there is a message from this
year’s Thanksgiving sales, it is that consumers are holding steady, but don’t hold your breath for a growth boom.

Adobe Analytics said that people in the U.S. on Thursday spent $5.6 billion online, which it calculates at an increase of just 5.5% on last year.

Salesforce, which also calculates sales based on data collected by its Commerce Cloud division, noted that globally, online sales reached $31.7 billion with its
U.S. tally at $7.5 billion — both up only 1%. Salesforce’s calculations of average order value were equally modest.
</item 15>

<item 16>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Tile Slim (2022 version) $ 20 $ 35 43 % off $ 20 $ 20 $ 35 43 % off The Tile Slim is as thin as two credit cards, allowing you to stash the simple Bluetooth
tracker in your wallet, passport holder, or luggage. It also features a 250-foot range and, more importantly, compatibility with both Android and iOS devices.
$20 at Amazon$25 at Best Buy

Smart home tech

Meross Smart Wi-Fi Plug Mini (MSS110) $ 18 $ 23 22 % off $ 18 $ 18 $ 23 22 % off With solid performance and support for all of the major smart home platforms,
this affordable Wi-Fi smart plug gives you the basics you need to control non-smart devices for less. It doesn’t have Matter or energy monitoring, but that’s
alright at this price.
</item 16>

<item 17>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
The earpieces are comfortable and fully waterproof, the battery lasts around seven hours, and the suite of touch controls work reliably, which isn’t a given in
this price range. There’s no ANC, multi-device connectivity or wear detection, however, and the built-in mic will pick up wind noise if you’re on a call
outside.

Samsung Galaxy Buds 2 Pro + $10 Amazon gift card

The Samsung Galaxy Buds 2 Pro are on sale for $160 for Black Friday, and you can get them with a $10 Amazon gift card for no extra cost. That’s a good way from
their all-time low — they very briefly fell to $105 last year — but it’s still $30 or so less than their average selling price in recent months.
</item 17>

<item 18>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Plugs like these are a simple way to add some smart capabilities to any home, letting you turn on lights with just your voice, set automated schedules and
routines that are triggered by other activities. These would make a great stocking stuffer for anyone you know who's curious about smart home connectivity but
hasn't yet taken the plunge.

Xbox gift card

You can pick up a $50 Xbox gift card for $45 right now at Amazon and Target, a digital item that would make a good gift for a gamer who’s otherwise hard to shop
for. This card can be used on a number of things, including game downloads, in-game purchases, membership costs like Xbox Game Pass and more. If you or a loved
one is loyal to a different console, there are other digital gift cards on sale, too. A $70 PlayStation Plus gift card is going for $63 right now, while a
12-month Nintendo Switch Family plan is slightly discounted from $35 to $32.
</item 18>

<item 19>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
This helps support our journalism. Learn more.

Apple's Cyber Monday Promotion

Apple notoriously doesn't run sales on its own storefront. However, it does usually throw in a gift card for Apple Store credit if you purchase select items.
This year, now through November 27, you can get up to $200 in Apple Store credit to use later if you purchase certain items. For example, if you buy an iPhone
14 or iPhone SE, you can get up to $75 in store credit. Buy a MacBook Air and you'll get up to $200. You can find the full list here.

Separately, there's also a sale on Apple gift cards on Amazon. Each one has a unique corresponding coupon code that you can see on this page. For example, you
can get a $100 Apple Gift Card and a free $15 Amazon credit with code APPLET5USAP. There are tons of cards to choose from. You can browse them all here.
</item 19>

<item 20>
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
</item 20>

<item 21>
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
</item 21>

<item 22>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
The Ultrahuman Ring Air (7/10, WIRED Recommends) is a fitness and sleep-tracking ring that doesn't require a subscription. Made from titanium, it comes in a few
different colors and tracks your movements through the day and night to give you a huge data dump in the companion app. The fitness tracking is flaky and the
black version scuffs easily, but the four-day battery life is good.

The Whoop 4 is our pick for the most unobtrusive wearable. There's no screen, but it offloads data to the companion app, which tries to guide you toward a
healthier lifestyle and boost your fitness levels. The subscription is pricey at $30 per month, but you get a year included with this deal.

We make no bones about it. The Versa 4 is the best Fitbit smartwatch available. In our testing it lived up to its claim of six-day battery life (provided you
don't leave the display on the entire time).
</item 22>

<item 23>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still a handful more hours of Cyber Monday, so if you're searching for deals on Apple devices, you're in luck. Many of these deals started well before
Black Friday, and all but a few are still live. Whether you need an iPad for couchside entertainment, or even productivity, or a new pair of AirPods Pro for a
gift, this is a great time to shop. Surprisingly, Apple's latest products like the M3 MacBook Pro and the Apple Watch Series 9 are included in the discounts. If
something catches your eye, you may want to click "add to cart," as we expect many of these deals to expire before tomorrow hits. These are the best Cyber
Monday Apple deals for 2023.
</item 23>

<item 24>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Now it’s back down to that low at Amazon, Target and Best Buy. The smaller iPad got a refresh last year, adding a new Liquid Retina screen, a Touch-ID top
button instead of a Home button, and a USB-C charging. The performance is snappy and the integration with the second-generation Apple Pencil makes it excel as a
digital notebook. As we said in our review, with the mini, Apple “quashes notion that ‘smaller’ means ‘lesser.’”

Apple accessories Black Friday deals

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 24>

<item 25>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
The smart screen responds to Alexa commands that are particularly handy when your hands are full, like asking for measurement conversions mid-cooking, checking
the weather mid-rushing out the door, or turning off your smart lights with a sleeping kid in hand. Plus, it's got a 5.5-inch screen and better sound than its
predecessor, making it perfect for watching videos or video calling friends and family.

More Amazon device and service deals

Amazon services

Audible Premium Plus — $5.95/month $14.95/month for four months (save $9/month; new customers only; get an additional $20 Audible credit)

Echo Buds

Echo smart displays

Echo smart speakers

Fire tablets

Fire TVs

Note: All Fire TVs come with a free 6-month subscription to MGM+ (a $35.94 value).
</item 25>

<item 26>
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
</item 26>

<item 27>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 27>

<item 28>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$59 at Amazon

Storage for consoles and PCs

A massive 1TB SanDisk Extreme microSD card is now $89.99 $79.99 ($13 off) at Amazon. That can store a whole lot of games on a Steam Deck or Nintendo Switch.

Samsung Evo Select microSD card (512GB) $ 30 $ 40 25 % off $ 30 $ 30 $ 40 25 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $30 at Amazon

Western Digital WD_Black SN850X SSD $ 70 $ 180 61 % off $ 70 $ 70 $ 180 61 % off The WD_Black SN850X is one of the fastest M.2 drives around, with a sequential
read speed of up to 7,300 MB/s and a write speed of up to 6,600 MB/s.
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
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
This Breville machine is much more than an air fryer, though — it has 13 cooking functions and a capacity that can handle a full turkey, so it’s more like a
mini convection oven that sits on your countertop. It’s best for people who love to cook and have big families, or those who maybe don’t have a traditional oven
and want a versatile (and relatively small) appliance for their kitchen.

Fitbit Charge 6

Fitbit’s newest fitness tracker, the Charge 6, is $60 off right now and down to a record low of $100. It’s the follow-up to one of our favorite fitness
trackers, the Fitbit Charge 5, and it brings back the physical side button that previous generations had and integrates even more with Google services. It has
an AMOLED touchscreen that displays all of your activity stats and smart notifications, a built-in GPS for mapping outdoor workouts, a week-long battery life
and the ability to display turn-by-turn directions on its screen from Google Maps.
</item 30>

<item 31>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Every Black Friday and Cyber Monday, there’s always a ton of hype about the discounts on big-ticket items — you know, the deals on the OLED TVs, game consoles,
and tablets of the world. But it never fails that many of the ultra-cheap items make for some of the most clutch deals, namely because spending very little on a
small accessory you end up using all the time can be the most gratifying.

This year, throughout the annual shopping weekend, we’re once again keeping an eye out for the best tech deals on those little gadgets and gizmos under $25.
We’ve also got roundups for those working with $50 or $100 budgets, but the items below are pretty much as cheap as you can get in the tech world without simply
buying absolute crap that’s destined to end up as e-waste.

Some of these helpful budget deals include gems like fully compatible MagSafe chargers for the latest iPhones, a colorful smart speaker, Apple’s handy AirTag
trackers, and some staff favorites.
</item 31>

<item 32>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 32>

<item 33>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$400 at Amazon (refurbished)

Jsaux Mod Case for Steam Deck $ 24 $ 30 20 % off $ 24 $ 24 $ 30 20 % off A protective modular case system for Valve’s Steam Deck. It consists of a base case
with grippy texture, a built-in kickstand, a removable lid, and a rear mounting system that can attach a power bank using an adjustable strap or Jsaux’s add-on
cooling fan. $24 at Amazon

Jsaux’s 45W USB-C charger with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a
Nintendo Switch or just about any USB-C phone or tablet. It’s just $15.19 ($3 off) right now at Amazon.

with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a Nintendo Switch or just about
any USB-C phone or tablet.
</item 33>

<item 34>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
Read Mashable's review of the Xbox Series X.

More gaming deals

Nintendo Switch

PlayStation

Xbox

PC gaming

VR gaming

Meta Quest 2 (128GB) — $249 $299.99 (save $50.99) + free $50 Meta Quest Store credit

Other gaming deals

Speaker and soundbar deals

Why we like it

The older version of our favorite portable Bluetooth speaker is decently loud for its compact size, IPX7-rated for waterproofing, and capable of charging other
devices via USB (hence its name) — it's ideal for traveling. It usually retails for $179.95 on the JBL website, meaning Walmart's $89 Black Friday price is an
even better deal than advertised.
</item 34>

<item 35>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Samsung microSD card sale

If you need a new microSD card for your Nintendo Switch, Steam Deck or GoPro, a trio of Samsung microSD cards we recommend are also down their lowest prices to
date. The 128GB version of the Samsung Pro Plus is down to $11 at Amazon, B&H, Best Buy and others, while the 256GB and 512GB models are down to $18 and $32,
respectively. Beyond that, the 256GB Samsung Evo Select is on sale for a new low of $15 and the 256GB Samsung Pro Ultimate is available for $25.

The Pro Plus is the top overall pick in our microSD card buying guide, as it consistently ranked among the fastest cards we tested despite its relatively
affordable price tag. The Pro Ultimate offers faster read speeds, so it could be worth the step up if you often move files between your card and a computer.
</item 35>

<item 36>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It dropped to an all-time low of $750 for October’s Prime Day at Amazon and now Amazon and Best Buy are selling it for the same price. It’s the budget pick in
our guide to MacBooks and the top pick in our guide to budget laptops. Check out our review from when it first came out in which we praised its quick speeds,
excellent screen and good battery life.

Cyber Monday deals on Apple accessories

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 36>

<item 37>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
AirTags connect to Apple’s Find My network, so you can see where your stuff is in that app and even force the gadgets to ring so you can more easily find your
belongings (if you’re within close proximity).

Apple Watch Series 9

The new Apple Watch Series 9 has dropped to $329 at Amazon, Walmart and Target in a Black Friday deal. That’s $70 off its usual price and the lowest we’ve seen
since it debuted in September. That’s the price you’ll pay for the 41mm model, but the 45mm models are now down to $359 with the same $70 discount. The Series 9
took the crown of the best smartwatch you can get right now in our guide thanks to its new S9 SiP that brings slightly speedier performance and on-device Siri
processing, the new Double Tap feature and other improvements.

Apple Watch SE

The Apple Watch SE has dropped to a record low of $179 for Black Friday, which is $70 off its usual price.
</item 37>

<item 38>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
So when fellow video extraordinaire Vjeran Pavic (The Verge’s supervising producer) recently surprised me with a very cute birthday note and this magical little
gadget, I was elated.

And if that wasn’t enough, it has a carabiner hook. It is everything I have ever wanted in a rubber case and more. To have both my SD card reader and all my
cards in one place is priceless (well, actually $39.95). Thank you, Vjeran. <3

A mobile tripod for holiday snaps

Jess Weatherbed, news writer

When you go on holiday with your partner or family, you generally get stuck with three options when it comes to taking group photographs: a cramped selfie,
leaving someone out to take the picture, or asking a total stranger to take it for you. Not to be dramatic or anything, but I’d rather not ruin my vacation by
trying to figure out which individuals nearby are the least likely to dip the minute I hand over my phone.
</item 38>

<item 39>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
OtterBox Fast Charge Power Bank

OtterBox Fast Charge Power Bank 15,000 mAh $36 $45 Save $9 See at Amazon

The OtterBox Fast Charge Power Bank is currently just $36 for the 15,000mAh capacity model, which is the version we tested and recommend in our portable battery
guide. This pack looks sharp and delivers a fast and reliable charge via USB-C or USB-A.

SanDisk 128GB microSDXC Card for Nintendo Switch

SanDisk 128GB microSDXC-Card Licensed for Nintendo-Switch $18 $31 Save $13 See at Amazon

If you need more room on your Switch, SanDisk's officially licensed microSDXC card is a good pick, particularly when it’s on sale. Right now a 128GB model is
within a dollar of its all-time low at just $18.
</item 39>

<item 40>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
This deal applies to the base model with 128GB of storage, but the 256GB version is also $100 off at $499.

iRobot Roomba Combo j5+

You can save $300 on the Roomba Combo j5+ robot vacuum and mop at Amazon, spending $500 for the machine and its self-emptying base. The more affordable Roomba
694 is $115 off as well. The Combo machine lets you vacuum and mop with one machine and it comes with a base into which the vacuum dustbin will empty its
contents after every job. The cheaper Roomba 694 is one of the best robovacs for people on a budget thanks to its slim design, strong suction power and
easy-to-use mobile app.

Breville Smart Oven Air Fryer Pro

Breville’s Smart Oven Air Fryer Pro is 29 percent off and down to $320 for Black Friday. That’s the best price we’ve seen since the start of this year on one of
our favorite air fryers.
</item 40>

<item 41>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Our upgrade pick, Eero's Pro 6E (7/10, WIRED Recommends) makes this process as simple and hands-off as it can be, and each should one covers 2,000 square feet.
The brand's subscription is pricey at $10 a month (the cheaper option was eliminated)—you don't have to subscribe for it to work but there are nice features
like parental controls. This older Eero router is on sale for $45 if you just need something cheap right now.

SimpliSafe (9/10, WIRED Recommends) makes home security easy to set up and expand on as needed with multiple motion, door, and window sensors, plus panic
buttons and key fob controllers. The brand has frequent sales—and you've probably heard podcast ads with discount codes—but we don't typically see it reach 50
percent off. We didn't like the indoor SimpliCam, but it has since been updated and we have yet to test the new one.
</item 41>

<item 42>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 42>

<item 43>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Blink Video Doorbell (with Blink Outdoor 4) $ 90 $ 180 50 % off $ 90 $ 90 $ 180 50 % off Blink’s Video Doorbell is the best if you’re looking for a
budget-friendly buzzer that offers motion-activated recording and alerts, night vision, two-way audio, and up to two years of battery life. $90 at Amazon

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Some more deals to kickstart your weekend
</item 43>

<item 44>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
Upright vacuums

Carpet cleaners

Robot vacuum deals

Why we like it

This model of Shark's 2023 Matrix vacuum might just be the most packed standalone robot vacuum you'll find for less than $200 this Black Friday. It maps your
home and vacuums and mops the rooms you want it to, offering a more thorough cleaning with Matrix mode. During dry vacuuming, it cleans in a crosshatch pattern
to grab any debris missed from the first pass, and during mopping, it scrubs the floor from multiple angles to eat away at stubborn stains.

More robot vacuum deals

Home and kitchen deals

Why we like it

Vitamix's professional-quality blenders are great to buy refurbished: You'll save a ton of money while preventing an otherwise serviceable device from going to
a landfill. This powerful, 64-ounce Explorian model has three program settings (for Smoothies, Hot Soup, and Frozen Desserts) and a low-profile container that
lets it fit under most kitchen countertops.
</item 44>

<item 45>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Peloton subscription (monthly subscription) $ 13 Peloton’s $12.99 monthly subscription offers thousands of streamable fitness classes revolving around a variety
of different workouts, ranging from strength training to stretching. It’s a service that’s available to everybody, so you don’t need to own a Peloton device to
use it. $13 at Peloton

A gift card for Headspace , a popular mindfulness app, offers members access to hundreds of expert-taught meditations, each designed to help them relax, sleep
better, and improve their mental health. A subscription will run you $12.99 monthly or $69.99 annually.

, a popular mindfulness app, offers members access to hundreds of expert-taught meditations, each designed to help them relax, sleep better, and improve their
mental health. A subscription will run you $12.99 monthly or $69.99 annually.
</item 45>

<item 46>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
If it's within your budget, we recommend the model with 16GB of RAM, which is $150 off at B&H photo. And if you upgrade to a model with the M3 Pro chip for an
even speedier experience — you'll get a $200 discount as it's down to $2,199 at B&H Photo. We gave the new M3 MacBook Pros an appreciative review and named them
the best option for creatives in our buyer’s guide.

Read our review of the new MacBook Pros with the M3 chip

MacBook Air (15-inch, 2023, M2)

The 15-inch MacBook Air arrived in June and added a little more screen real estate to an already great machine. It’s down to $1,049 for Black Friday at Amazon
and Best Buy. That’s the same as the all-time low it’s hit a few times these past couple of months. It's $200 off at B&H Photo.
</item 46>

<item 47>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Smash Bros. Ultimate was released way back in 2018, so it's hard to call this an amazing deal, but the game remains one of the console's best and still
typically retails between $50 and $60 on its own. The Switch Online sub, meanwhile, goes for $8. If you're late to the Switch bandwagon, you could do much worse
for a free pack-in game — but keep in mind that Nintendo is expected to unveil its next console at some point in 2024.

Backbone One

Photo by Mat Smith / Engadget Backbone One $70 $100 Save $30 Both the USB-C and Lightning versions of this recommended mobile game controller are 30 percent off
for Black Friday. For the former, that's an all-time low. $70 at Amazon

The Backbone One mobile game controller is down to $70 at Amazon, Target, Backbone's online store and other retailers. That's a $30 discount.
</item 47>

<item 48>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
The inside has some dividers but nothing too complicated.

But what I probably like most about this fanny pack (and this brand in general) is how colorful their bags are. I got one in lavender, stuck some enamel pins on
it, and now there’s absolutely no mistaking this is mine. I can see it easily from a distance, which also makes it harder to lose. The mix between colorful
whimsy and practical functionality is something I wish I saw more often. All I’m saying is that two of my friends went out and bought the same bag in different
colors as soon as they saw me wearing it. And we’re all immensely happy with our purchases.

Products for your pet

Hair remover

Mitchell Clark, former news writer

ChomChom pet hair remover $ 25 $ 32 22 % off $ 25 $ 25 $ 32 22 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 48>

<item 49>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
It's light, comfortable for a wide variety of hand sizes and shapes, and features a couple of extra buttons without becoming cluttered. It is designed with
esports professionals in mind, meaning it has nice, clicky buttons, hyper-fast response time, and solid wireless connectivity even around 10 feet away from the
receiver.

This gaming mouse has a comfortable chassis; extra thumb buttons; and, perhaps most importantly, a modest price. Even when it's not on sale, it's one of our
more affordable picks, and this deal just makes it even more accessible.

Other Tech Deals

Anker Prime Photograph: Anker

Anker is kicking off its Black Friday sale early with discounts and a buy-one-get-another-50-percent-off promotion. Make sure you use the listed code to snag
the discounted price for each product. We generally like most Anker gear, but standouts include the Anker Prime power bank and the Anker Nano Power Bank.
Anker's tiny 511 30-watt charger is also excellent.
</item 49>

<item 50>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Nevertheless, if you’re comfortable with these omissions, the first-gen model is still a good wearable to buy at this price.

Google Pixel Watch $ 200 $ 350 43 % off $ 200 $ 200 $ 350 43 % off Google’s first in-house smartwatch has a beautiful domed display and native Fitbit
integration for health tracking. The 41mm wearable comes with six months of Fitbit Premium and three months of YouTube Music. Verge readers can buy the wearable
at Wellbots for $199.99 when they use coupon code VERGEPIX80 at checkout. $200 at Wellbots

In case you missed it, you can still buy a couple of Blink security cameras and video doorbells for about half the price, which translates to some pretty good
deals on Blink Mini cameras and other gadgets.
</item 50>

<item 51>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It’s not the prettiest accessory one can attach to their desk, but it is highly functional.

Charging station

Jess Weatherbed, news writer

I got this as a birthday present from my partner after several months of arguing over our sleeping arrangements. Something about me trailing the charging cables
for my devices in the bed being “dangerous” and “extremely uncomfortable.” Anyway, after begrudgingly acknowledging my poor charging habits, I have to admit
that having this on my desk has had benefits outside of not garroting myself mid-slumber.

My iPhone, Apple Watch, and wireless earbuds rarely run out of juice, as I no longer fall asleep before plugging them in. I’ve also taken to using the charger’s
upright positioning for phones to my advantage — serving as a desk clock, a tiny display for Slack or Discord, and as a hub to remotely control the various
smart devices around my home. It helps me separate the device from being my phone and instead helps me build the habit of it being another tool to boost my
productivity.
</item 51>

<item 52>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Despite what the name might suggest, Amazon’s fall Prime Day event isn’t just a day filled with deals for Prime members. Thanks to competing sales from
retailers like Best Buy and Walmart, everybody can take advantage of steep discounts without needing to pay a monthly premium to join in on the fun.

In some cases, retailers are matching Amazon’s pricing, meaning you can score the same discounts available to Prime members on items like the Kindle Paperwhite
and Echo Pop. There are also terrific deals available on other gadgets, including noise-canceling headphones, tablets, and smartwatches. To make the deal
hunting easier for you, we’ve rounded up all the discounted all of the worthwhile anti-Prime Day deals below.
</item 52>

<item 53>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
For a carry-on, the two-wheel rollaboard is my preference, since it offers more interior space than a four-wheel spinner.

Hydro Flask routinely make some of our favorite insulated water bottles. Most insulated travel mugs these days can keep ice water cold and hot coffee warm. What
makes Hydro Flask stand out is the durability of their powder coating. I've (Matt Jancer) knocked several around for years in gyms, at the base of rock climbing
walls outdoors, and rolling around the floorboards of my old car and have never managed to scratch or dent one yet.

This electric bike has good looks, strong acceleration, and a better price point than the competition, especially right now with the major sale Wing is having.
It's got a built-in headlight and taillight, comfortable hand grips, and a nicer seat than you'd expect. It checks a lot of boxes at its higher price point, so
this is a great time to jump on this deal.

When Is Amazon Prime Big Deal Days?
</item 53>

<item 54>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It’s a good option if you’re looking to extend network coverage in your home or add ethernet connectivity to another room.

Streaming device and service deals

Amazon Fire TV Stick 4K (2023) $ 25 $ 50 50 % off $ 25 $ 25 $ 50 50 % off The new Fire TV Stick 4K streams in 4K resolution, as its name suggests, and features
mostly standard specs these days like Wi-Fi 6, Dolby Atmos / Vision, HDR10 Plus, and a 1.7GHz processor. $25 at Amazon

Max (six-month subscription, with ads) $ 18 $ 60 70 % off $ 18 $ 18 $ 60 70 % off Max is offering new and returning customers a six-month subscription to its
ad-supported plan for $2.99 a month instead of $9.99 a month until November 27th.
</item 54>

<item 55>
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
</item 55>

<item 56>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
If you prefer this kind of bulkier but easier-to-remove shape, this is an excellent value.

Anker Soundcore Space Q45

If you’re after a wallet-friendly pair of noise-canceling over-ear headphones, Anker’s Soundcore Space Q45 is worth a look at its Black Friday price of $100.
For that amount, this pair’s better-than-average ANC, softly padded design and multi-device pairing make for a strong value. Its V-shaped sound profile isn’t
especially detailed, but it can work well enough for pop music and it’s customizable through Anker’s app. Call quality is mediocre, however. This $50 discount
matches the lowest price we’ve tracked, and it's available at both Amazon and Anker's online store; just use the on-page coupon for the latter.

Audio-Technica ATH-M20xBT

The Audio-Technica ATH-M20xBT is a modest $10 off for Black Friday, bringing the wireless headphones down to $69.
</item 56>

<item 57>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
“Consumers are embracing mobile wallets to break down friction between discovering on social and purchasing on mobile.”

— Retailers are really pushing out discounts to get people more willing to spend money this year. Both Adobe and Salesforce said in the U.S. discounts were up
by about 28%. Categories that saw dramatic markdowns included toys, electronics and computers, per Adobe’s figures; respectively these saw sales up by 182% and
113% over last month.

— Buy Now Pay Later (BNPL) remains a popular option for paying upfront. BNPL drove $390 million in online spend, Adobe said, up 7.5% on last year.

We’ll update with more data later, and with Black Friday figures as they start to emerge.
</item 57>

<item 58>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
(Or, “That’s pretty cheap, but maybe I’ll wait until the price goes down some more...”)

So here are some of our staff’s most-liked gear and gadgets, much of which is still discounted from Cyber Monday.

Tech tools

Electronics repair kit

Alex Cranz, managing editor

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there. $22 at Amazon

I own at least two of these little Tekton Everybit Tech Rescue Kits, and I frequently buy them for friends and family, too. For an average price of $35, you get
a screwdriver with nearly every bit you’d need for most gadgets (including the weird ones for Apple products), a plastic and a metal spudger, tweezers, and a
suction cup. I’ve replaced batteries in iPhones with this kit.
</item 58>

<item 59>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Read our review.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

The best video doorbell deals

Blink’s Video Doorbell is half off at Best Buy right now, where you can grab it for just $29.99. The budget-friendly doorbell only features 1080p video, but it
offers all the basics, including motion-activated recording and alerts, night vision, and two-way audio.

The best smart security camera deals

Ring Floodlight Cam Wired Pro $ 200 $ 250 20 % off $ 200 $ 200 $ 250 20 % off The Ring Floodlight Cam Wired Pro delivers high-quality video with adjustable,
accurate motion detection, 2,000 lumens of light, and a good digital zoom. It offers smart alerts for people or motion and works with Ring or Alexa apps but not
any other smart home platform.
</item 59>

<item 60>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 60>

<item 61>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It dipped lower to $40 back in July, but this is still a solid deal.

Satechi's four-port hub is a little too large, considering the number of ports you get, but there's a good reason for that. Pop off the aluminum cover and
you'll find a slot for an M.2 SATA solid-state storage drive slot. That means access to an external SSD, along with two USB-A jacks, one 100-watt USB-C
pass-through charging port, and a 4K HDMI at the same time. I did not have an M.2 SATA drive to test, but this 1-terabyte card should work. Just know that
Satechi's hub does not support NVME M.2 cards.

Photograph: Otterbox

This is our Runner-Up pick in our guide to the Best Apple 3-in-1 Wireless Chargers.
</item 61>

<item 62>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$20 at Amazon

Epicka universal travel adapter $ 20 $ 25 20 % off $ 20 $ 20 $ 25 20 % off Epicka’s universal travel adapter is an all-in-one adapter that includes four
different plugs that cover over 150 countries. $20 at Amazon

Nothing beats a family Nerf war, and the best way to do it is with a six-pack of single-shot Nerf MicroShot blasters , which is going for just $19.99 ($13 off)
at Amazon. Each derringer-style blaster loads and fires one dart, requiring you to pick your shots carefully before having to reload.

, which is going for just $19.99 ($13 off) at Amazon. Each derringer-style blaster loads and fires one dart, requiring you to pick your shots carefully before
having to reload. Love Letter is on sale at Amazon for $6.29 (around $9 off).
</item 62>

<item 63>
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
</item 63>

<item 64>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon has a bunch of private-label clearance on sale for up to 55 percent off. Want D-cell batteries for $5? Here you go. How about compostable plates for $8?
Giant crayons for $9? A truly hideous fanny pack for $12? The point is, there are 10 pages full of random items to choose from, and all of them are cheap. Go
wild.

Photograph: Amazon

Other Echo Show devices are also on sale, but the Echo Show 8 is our favorite. This product comes with a free trial of Alexa Together, an Amazon service that
aims to replicate the tasks of a caregiver. It usually costs $20 per month. Set a reminder to cancel it if you aren't interested in subsequent charges.

The Echo Studio is the best-sounding Alexa speaker, but it's also pretty expensive. This price matches a low we've seen just once before. It has more powerful
sound in general, but the changes are especially noticeable on the low end.
</item 64>

<item 65>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$1000 at Best Buy

Roku Streambar $ 100 $ 130 23 % off $ 100 $ 100 $ 130 23 % off The Roku Streambar is a 14-inch soundbar that has a 4K / HDR streaming device inside of it, so
you don’t need to purchase a separate set-top box. This provides audio as well as the content that you might want to watch via HDMI to your TV. $100 at
Amazon$100 at Best Buy$100 at Target

The best smartwatch and fitness tracker deals

Samsung’s Galaxy Watch 4 is on sale at Best Buy starting at $149.99 ($50 off) in the Bluetooth-enabled, 40mm configuration. The older smartwatch includes health
features like EKG, built-in GPS, and body composition measurements. Just note that its battery life isn’t great, and it lacks features Samsung’s newer Galaxy
watches offer, like a body temperature sensor. Read our review.
</item 65>

<item 66>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was small and efficient, but it didn’t mesh well with the rest of my audio setup, especially on those sweltering summer days when I barely made it beyond the
confines of my own backyard.

A couple of years ago, however, I splurged on the Sonos Roam. The rugged, pint-sized device is on the pricier side when compared to other Bluetooth speakers,
but it produces solid sound for the size, offers wireless charging, and can automatically jump between my home Wi-Fi network and Bluetooth, a convenience I’ve
come to appreciate when strapping the speaker to my bike and heading out the door.

And while I might not be able to fire off my usual quips at Alexa when I take it into the backcountry — the Roam only supports voice commands when connected to
Wi-Fi — I certainly can still do it poolside with a drink in hand.
</item 66>

<item 67>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Its 10.2-inch display remains a step up from cheaper slates, its A13 Bionic chip is plenty fast for casual media consumption and its battery still lasts around
10 hours per charge. Most importantly, it's the cheapest route into Apple's huge app library, customer support and years of software updates. If you need more
storage space, the 256GB model is also down to a low of $380.

Apple AirTags

A four-pack of Apple’s AirTags have dropped to $80, which is just about $5 more than the pack’s record-low price. If you’re unfamiliar, AirTags are small
Bluetooth trackers that you can keep in your bag or luggage or attach to items like your keys so you can keep track of their location. The only catch is that
these only work with Apple devices as their host device, so Android users will have to pick a tracker from another brand to get similar benefits.
</item 67>

<item 68>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Looking for a new Apple device? There's no time better than now. Whether you're on the hunt for a new iPad, MacBook, Apple Watch, or just a new iPhone case,
there are more Apple products on sale for Cyber Monday than you'll typically find at any other time of year. Here are some of our favorites. For more gadgets on
sale, be sure to check out our Best Cyber Monday Deals roundup.

We test products year-round and handpicked these deals. The discounts we show are based on actual street prices at retailers in the past few months. Products
that are sold out or no longer discounted as of publishing will be crossed out. We'll update this guide periodically.

Updated November 27: We've added a new deal on a 14-inch MacBook Pro (M3 Pro, 2023) and updated pricing and live deals as Cyber Monday comes to an end.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.
</item 68>

<item 69>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Adobe Analytics’ figures are based, it says, on 1 trillion visits to U.S. retail sites, 100 million SKUs and 18 product categories. Salesforce says it taps data
from 1.5 billion consumers in its research. (Both companies work with a number of giant and smaller retailers, so they have the infrastructure to provide this
kind of intel to these customers on an ongoing basis.)

Breaking out some of the trends in how people are shopping:

— Overall, desktop sales are still exceeding other kinds of screens when it comes to conversions and number of items purchased, but mobile is the standout
device in the evening hours, when it accounted for a whopping 59% of all online sales (likely because people were using that time to socialize and buy on the
sly).
</item 69>

<item 70>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Then you have Best Buy’s My Best Buy Plus and Total memberships, costing $49.99 and $179.99, respectively. As for what each offers, check out Best Buy’s page
that spells it all out. This page details all of the exclusive deals, which can help you quickly recoup the cost of the membership.

Amazon Prime members get free games and DLC all year

Amazon offers freebies for Prime members ’round the calendar year, not just during the holiday months. Those offerings expire over time and new ones are added,
and Amazon’s suite of giveaways has improved over time.

We collect all of the latest free games and DLC that Amazon is giving away right here. To give you a taste, Rage 2, Star Wars: Knights of the Old Republic, and
Doom 3 are some of what’s up for grabs right now.

You’ll get price matching if you shop at the right time

Some major retailers are ensuring price protection on purchases right now.
</item 70>

<item 71>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Today’s 5.5% rate is definitely an improvement on last year’s 2.9%. But it’s nothing compared to the years preceding COVID-19, such as 2017, where we were
seeing growth of 18% or more.

Inflation is making an impact but not as much as the worry around consumer spending, said Adobe, which said that spending is being led actually by more
discounts to encourage buying, rather than less buying of more expensive products. That leads one to wonder what kind of impact that’s having on retailers’
margins.

“Cyber Week is off to a strong start with Thanksgiving driving a record $5.6 billion in online spend as consumers took advantage of strong discounts and
continued their shopping plans, virtually,” said Vivek Pandya, lead analyst, Adobe Digital Insights, in a statement. “Mobile shopping hit an all-time high, as
shoppers took to their smartphones to get the best deals during holiday gatherings, further solidifying mobile’s growing importance in e-commerce.”
</item 71>

<item 72>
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
</item 72>

<item 73>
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
</item 73>

<item 74>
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
</item 74>

<item 75>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
However, there’s no wireless charging, the battery life (five or so hours per charge) is mediocre and the IPX2 sweat-resistance rating is too weak for the gym.
Amazon’s companion app is rather bloated too. But those shouldn’t be deal-breakers for $35. We gave the Echo Buds a review score of 77 in July.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is one of the best values in wireless earphones at its normal price of $79, but now it’s down to $54 for Black Friday. That ties
the lowest price we’ve tracked. The Space A40 tops our guide to the best budget wireless earbuds because it delivers most of the features we expect from
headphones that cost twice as much. It’s comfortable, its ANC is genuinely capable, its battery lasts up to 10 hours per charge, its tiny case supports wireless
charging and it can pair with two devices at once.
</item 75>

<item 76>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
They’re fairly comfy and get up to 10 hours of battery life beyond that.

Logitech G535

If you’re looking for a wireless headset, the Logitech G535 is back down to $80, which is about $25 below its average street price. This is an honorable mention
in our gaming headsets guide, as we like its lightweight design, Bluetooth support and agreeable, relatively well-balanced sound. It forces you to crank the
volume to reach a listenable level though, and its mic makes voices sound a little too thin. It also doesn't work with Xbox consoles. But if you really want a
wireless gaming headset for less than $100, it’s well worth a look.

Samsung Smart Monitor M8

The Samsung Smart Monitor M8 is down to just $500, which is $200 off its starting price (though it regularly sells for $600) and the lowest price we've seen
thus far.
</item 76>

<item 77>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
A standout is the Ranger Backyard Bundle 2, which is $145 off and down to $320. It includes the company’s most compact fire pit along with its accompanying
shield, stand, lid and shelter. Everything you’d need for an easy setup right out of the box is included in this bundle, and the 2.0-version of the Ranger
includes a removable base plate and ash pan, both of which make the fire pit much easier to clean.

ProtonVPN Black Friday deal

Our favorite VPN service, ProtonVPN, is having a rare sale for Black Friday that brings a monthly subscription down to only $4 for a total of 30 months. That
means you’ll pay $120 for two and a half years of access, which is a pretty good deal. ProtonVPN passed our tests with high marks, but what made it stand out
among other VPN security services was its independently audited no-logs policy, and the fact that the company has proven they don't comply with law enforcement
requests to reveal data.
</item 77>

<item 78>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
They also have a smaller, more comfortable fit than the previous generation and offer good audio quality.

Samsung The Frame QLED TV

The 55-inch Samsung The Frame smart TV is 35 percent off and down to a new record low of $978 at Amazon. Samsung itself has it for a couple bucks more. Other
size options are also discounted. The Frame has been super popular thanks to its design, which mimics framed artwork when not in use. It has a matte,
anti-reflective display and an included slim wall mount so you can get the true “artwork” effect when you hang it on the wall. As an actual TV, it supports 4K
content and Quantum Dot technology, plus it runs on Samsung’s Tizen TV operating system.

Solo Stove Black Friday deal

Solo Stove’s Black Friday deals have knocked up to $245 off fire pit bundles, up to $100 off fire pits by themselves and even more.
</item 78>

<item 79>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
For $99 a year, cardholders receive benefits like priority boarding, the first checked bag benefit (and for guests), discounts on in-flight purchases, and
baggage insurance. The card, however, doesn’t provide access to Delta Sky Club or Delta’s airport lounges.

The rewards structure on this card is decent, but it’s nothing to write home about—the card offers 2x miles on just a handful of categories like advertising,
shipping, and dining.

A big benefit of the Delta SkyMiles Gold Business Card is the welcome bonus: 75,000 Bonus Miles after you spend $6,000 in purchases on your new Card in your
first 6 months of card opening. And cardholders who use their miles to purchase flights get even more benefits—customers receive a 15% discount when they use
miles to buy Delta flights on the Fly Delta app or the Delta website.
</item 79>

<item 80>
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
</item 80>

<item 81>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
If you want to jump in head-first with Proton services, the company has discounted Proton Unlimited, which includes access to VPN, Mail, Calendar, Drive and
Pass, to just under $9 per month for the first year.

LG A2 OLED TV

We expect to see many more TV deals as we get closer to Black Friday, but for now one standout is LG's 48-inch A2 OLED TV on sale for a new low of $550 at Best
Buy. This is an entry-level model from 2022, so it's limited to a 60Hz refresh rate, lacks HDMI 2.1 ports and doesn't support other gaming-friendly features
like VRR. That said, it's still an OLED TV, so it delivers deep contrast, bold colors, wide viewing angles and low input lag. At this price, it should be a nice
step-up option for smaller or secondary rooms. Just note that it can't get as bright as higher-end OLED sets, so it's best situated away from direct sunlight.
</item 81>

<item 82>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
This is key because the loose sockets of older buildings reject the beautiful convenience of folding prongs. There are more than enough sockets for one person,
and with some finagling (and maybe an extra charging brick), it can accommodate two people’s devices.

If you’re traveling overseas, don’t forget to purchase a different plug type for the region you’re going to or pack an adapter.

A portable smart speaker

Brandon Widder, senior commerce editor

Sonos Roam $ 134 $ 180 26 % off $ 134 $ 134 $ 180 26 % off The Sonos Roam is a truly portable Sonos speaker with a rugged design that’s built to withstand the
elements. It also features wireless charging and supports AirPlay 2, Alexa, and Google Assistant. $134 at Best Buy$134 at Sonos

For the longest time, my go-to portable speaker for camping and backpacking was the Ultimate Ears Roll 2.
</item 82>

<item 83>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$21 at The Verge Store

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 83>

<item 84>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It performs best in a PC with a PCIe 4.0 motherboard or in a PS5 (with a requisite heatsink). $70 at Amazon (1TB, with heatsink)

The Western Digital WD_Black C50 Storage Expansion Card for Xbox Series X / S consoles is selling for a new low price of $124.99 ($25 off) at Amazon.

Tabletop games

Catan $ 27 $ 49 45 % off $ 27 $ 27 $ 49 45 % off The iconic board game classic that has players strategically competing and trading for resources. $27 at
Amazon$29 at Target

Happy Salmon is selling for just $8.63 ($4 off) at Amazon. The kid-friendly party card game by the Exploding Kittens creators is something you can play to
completion in just a few minutes. It’s a great ice breaker for adults and children alike, getting everyone out of their seats and quickly causing a raucous.
</item 84>

<item 85>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
And while I’ve long been a proponent of MPOWERD’s solar-powered Luci lanterns, I recently picked up the company’s like-minded string lights for car camping and
overnight jaunts in the backcountry when I don’t mind toting a little extra weight with me.

The 18-foot string is certainly not the brightest you can buy — it packs a series of 100-lumen LEDs, whereas your average headlamp might offer 400 — but it can
swap between six different colors and features a 2,000mAh battery for when your phone needs some emergency juice. Best of all, you can charge the lights via USB
or solar, meaning you can spend less time worrying about how to keep them going and more time taking in the vibes.

Memory card holder and reader

Becca Farsace, senior producer

As a video person who is constantly on the move, there is nothing better than the consolidation of gear — especially when it pertains to dongles.
</item 85>

<item 86>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
DJI Osmo Action 3 Creator Combo

As part of a larger sale on DJI cameras and accessories, the DJI Osmo Action 3 is seeing a discount as part of a bundle that includes two batteries, a 32GB
microSD card and a case. Separately and not on sale, the set would run you $379, but is now down to $319. This isn't the newest version of DJI's GoPro
Alternative camera, that one, the Osmo Action 4 isn't on sale. The newer version has a larger sensor and improved dynamic range, but at a higher price. But if
you don't plan on shooting a lot of low-light footage, you may be happy with the performance of the Action 3. We put it through its paces in our review and
liked the excellent video quality, and found it to be on par with GoPro's Hero 10. The the magnetic clip mount and long-lasting, fast-charging battery are also
reasons to buy.
</item 86>

<item 87>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
That's another $50 discount and an all-time low. We gave these in-ears a review score of 88 in September and recently named them the “best for noise
cancellation” pick in our wireless earbuds buying guide. As that title suggests, the main reason to consider this pair over the Sony WF-1000XM5 is its ANC
performance, which is the strongest we’ve tested from a true wireless model. We also enjoy Bose’s spatial audio tech. But the earpieces are on the larger side,
the call quality and battery life (at six-ish hours) are just OK and there’s no support for multi-device pairing.

Beats Fit Pro

The Beats Fit Pro is back down to $159, which isn’t an all-time low but is still roughly $20 below its average street price. This is the “best for workouts”
pick in our wireless earbuds buying guide, as it packs many of the iOS-friendly conveniences of Apple’s AirPods in a sportier and more stable design.
</item 87>

<item 88>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Apple Watch Black Friday deals

Apple Watch Ultra 2

Photo by Cherlynn Low / Engadget Apple Watch Ultra 2 $730 $799 Save $69 with coupon The Apple Watch Ultra 2 has hit a new low price of $730, which is $69 off
and cheaper than it was for October's Prime Day. Clip the on-page coupon to get the full deal. Save $69 with coupon $730 at Amazon

The Apple Watch Ultra 2 is now $730 with an attached coupon, which is $69 off and a new low price. Get the deal at Amazon or without the coupon at Best Buy for
$739. The Ultra 2 has the same new chip as the Apple Watch Series 9 so it can perform the new Double Tap trick, but also sports a more robust build and
outdoor-specific features that make it suited to adventurers. There’s a siren to alert people to your presence as well as a dive meter, waypoint setting
capabilities and night mode to preserve your low-light vision.
</item 88>

<item 89>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Come on in and peruse these affordable wares.

Phone accessories and smart trackers

Apple AirTag $ 24 $ 29 17 % off $ 24 $ 24 $ 29 17 % off Apple’s AirTag can help you find your lost items with its ultra wideband technology. You’ll get the best
compatibility with an iPhone, though Apple released an Android app that can detect an AirTag’s location and notify you if one seems to be following you. Read
our review. $24 at Amazon$80 at Amazon (four-pack)

Anker 511 Charger (30W) $ 16 $ 23 30 % off $ 16 $ 16 $ 23 30 % off Anker’s 30W 511 Charger juices phones quickly and is small enough to carry around in a purse.
</item 89>

<item 90>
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
</item 90>

<item 91>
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
</item 91>

<item 92>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
Fire TV streaming devices

eero

Kindles

Miscellaneous Amazon devices

Apple deals

Why we like it

Now that the 64GB 9th generation iPad has been going in and out of stock (you might be able to find it on sale for $229.99), our new favorite iPad deal at
Amazon is the 10th generation 64GB model for $349. Compared to the 9th gen, the 10th gen classic iPad has a slightly bigger screen that's now also a Liquid
Retina display (10.9 inches versus 10.2 inches), a faster A14 Bionic chip for smoother multitasking, and USB-C charging.

More Apple deals

AirPods

MacBook

Mac

iPad

Apple Watch

TV deals

Why we like it

This 65-inch Fire TV from Amazon hit its lowest ever price this month, and we're not mad about it.
</item 92>

<item 93>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
One of the company's 67W USB-C chargers is 37 percent off, bringing it to $38 and matching its all-time low. Our top 65W fast wall charger, Anker's 735
GaNPrime, is down to a new low price after a 38 percent discount. And the Anker Nano Power Bank is seeing one of its first discounts since coming on the market
a couple months ago.

Meta Quest 2 VR headset

The Meta Quest 2 VR headset is $50 off and down to $249 at several retailers. That matches the best price we’ve seen. At GameStop and Target, you can get the
device with a $50 gift card. Despite the launch of the impressive Quest 3, we still consider the Quest 2 to be one of the best VR headsets available right now —
precisely because of its more affordable price.
</item 93>

<item 94>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
If you do a lot of city walking, or use your earbuds somewhere that it's important to be aware of your surroundings, like while feeding lions at the zoo, then
these are a great option.

These are our favorite workout headphones for running and biking—any sport where you have to be aware of traffic but still want to listen to podcasts. They also
fit under a helmet and have a decent 10-hour battery life.

Best Prime Day Kitchen Deals

Photograph: Vitamix

The Vitamix 5200 is a staple on wedding registries, but, turns out, you can just buy them too. Like WIRED contributor Joe Ray, I was never really a blender
person, but the Vitamix changed that. Whether you’re blending smoothies, soups, or sauces, this mixer is powerful and durable. It's not cheap (even on sale),
but it's worth it.
</item 94>

<item 95>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
There are frankly too many deals for us to list them all here, but some highlights for PlayStation and Xbox owners include Assassin's Creed Mirage and the
dramatic action-RPG Final Fantasy XVI for $40 each, God of War Ragnarök for $35, Gran Turismo 7 for $30, the rhythm action game Hi-Fi Rush for $22, Marvel's
Spider-Man: Miles Morales and Horizon Forbidden West for $20 each and Halo: The Master Chief Collection for $10. Many of those make our lists of the best PS5
games and best Xbox games.

On the Switch side, the turn-based strategy game Mario + Rabbids Sparks of Hope is on sale for $15, Xenoblade Chronicles 3 and Luigi's Mansion 3 are each down
to $40 and the excellent 2D platformer Donkey Kong Country: Tropical Freeze is down to a new low of $30. There are plenty more games on sale beyond those, and
we expect to see more PC game deals over the course of the week.
</item 95>

<item 96>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
While you don’t need an account to see pricing information available through the app, making a profile will allow you to set up watchlists and get email price
alerts for your favorite products. You’re welcome to manually populate your own watchlist, but the app also allows you to import any existing Amazon wishlist
into your CamelCamelCamel profile. Make sure to grab its Camelizer browser extension, too.

Honey and its accompanying extension allow you to track pricing history changes on specific products, but across a number of retailers, not just Amazon. Also,
as an added bonus, Honey will also automatically search for promo codes when you check out at a supported retailer.
</item 96>

<item 97>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Amazon does not price match, which is annoying, but it’s tolerable since it often has the lowest prices of all retailers anyway. Amazon only protects the price
on pre-orders that have its “Pre-order Price Guarantee,” which ensures that you’ll pay the lowest amount a product sells for before it’s launched.

Not only does Best Buy match prices from “qualified competitors,” but its site says that most products bought between now and Dec. 30 can be price-matched
through Jan. 13, 2024.

Walmart’s policy says it won’t price match with competitors, nor does it price match for products purchased online that later decrease in price.

Target says that purchases made between Oct. 22 and Dec. 24 can be price-adjusted if the cost lowers in the span of time, and if you show proof of purchase. You
may be eligible for a price match on a purchase, but the rules for submitting documentation vary depending on whether you’re shopping online or in store. It’s
all explained here.
</item 97>

<item 98>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Don’t get me wrong. I love staring at my dog, but she doesn’t get the enrichment she deserves when her activity levels are tied directly to my ability to give
her undivided attention. That is, until I bought the Pet Fit For Life Plush Wand. It has a toy attached to a long chewable rope that is suspended from a metal
pole. Now, I not only toss the toy about the room from the comfort of my couch but also Trudee is so distracted by chasing it that she doesn’t notice if I am
not making direct eye contact. It’s a win-win.

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 98>

<item 99>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

Apple Watch Cyber Monday deals

Apple Watch Ultra 2

The Apple Watch Ultra 2 is now $739, which is $60 off. It sold for $9 less during Black Friday and is one of the few Apple products to not maintain its pricing
for Cyber Monday. Both Amazon and Best Buy are selling it for $739.
</item 99>

<item 100>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
When you use the Amex Cash Magnet Card to pay for your entire car rental cost and decline the rental company’s collision damage waiver, you automatically
receive secondary coverage against damage or theft of the rental vehicle. Global assist hotline: If you are traveling 100 miles or more from home, you can use
the Global Assist Hotline to get emergency assistance, including medical referrals, emergency cash wires and missing luggage services. However, you are
responsible for paying for the charges of any third-party service provided.

If you are traveling 100 miles or more from home, you can use the Global Assist Hotline to get emergency assistance, including medical referrals, emergency cash
wires and missing luggage services. However, you are responsible for paying for the charges of any third-party service provided. Plan It: On purchases of $100
or more, you can take advantage of Amex’s Plan It feature. It allows you to split purchases into equal monthly payments at a fixed fee—similar to how buy now,
pay later apps work.
</item 100>

<item 101>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Here are the best deals from Prime Big Deal Days that you can still get right now.

Samsung Galaxy Watch 6

The new Samsung Galaxy Watch 6 went down to $269 for October Prime Day and it's still on sale. That's lowest price we've seen since it came out a few months
ago. You can't get a better smartwatch than this one if you have an Android phone (bonus points if you have a Samsung phone), and it's smaller and lighter than
previous versions. Samsung brought back the spinning bezel on the Classic version, which is which makes the software's UI easier to navigate, plus it has
improved performance and updated health and fitness tracking tools.

Apple MacBook Air M2 (15-inch)

Photo by Nathan Ingraham / Engadget Apple MacBook Air (15-inch, M2) $1,049 $1,260 Save $211 The MacBook Air is the top pick in our guide to the best laptops,
and this deal brings the entry-level 15-inch model back down to the best price we've seen.
</item 101>

<item 102>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Granted, it’s bulkier than buying one or two specialized adapter plugs, but if you’ve got a multi-continent itinerary, it’s a game-changer. What I like about
this one from Epicka is that it comes with a spare fuse in case things go sideways with voltage.

The only caveat is that, although it says “universal,” it’s technically only the four most common types of plugs. That’ll get you by in most countries, but it’s
not a guarantee in places like Brazil, South Africa, or India. Even so, I’ll take this over price gouging at airport electronics shops or having to take time
out of my schedule to visit a local hardware store.

Lovely lights

Brandon Widder, senior commerce editor

I’m a big fan of ambient lighting, even when I’m 50 miles from the nearest outlet.
</item 102>

<item 103>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Amazon Fire TV Stick Lite

Amazon’s most affordable Fire TV Stick is down to $16 for Black Friday, which is only $1 more than its record-low price. You’ll find decent discounts across
most of the Fire TV lineup right now — including a $20 discount on the new Fire TV Stick 4K Max — and this model is the cheapest of the bunch. It supports HD
video as well as most major streaming services, plus it comes with a pared-down version of the Alexa voice remote. If you want the most powerful dongle that
Amazon makes with support for 4K HDR content and Wi-Fi 6, you’ll have to spend $40 for the new Fire TV 4K Max.

Sony WH-1000XM5

The Sony WH-1000XM5 is down to $328 at Amazon, B&H and others. Though this isn't an all-time low, it's about $70 off Sony's list price and $20 lower than the
headphones' usual recurring sale price.
</item 103>

<item 104>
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
</item 104>

<item 105>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
More speaker and soundbar deals

Vacuum deals

Why we like it

Dyson's V15 Detect is a cordless stick vacuum with a fancy LCD screen and a bright built-in laser that illuminates tiny crumbs, pet hairs, and dust particles on
your floors (so you can be sure you're actually cleaning them thoroughly); the premium Absolute variant has a shiny gold finish, HEPA filtration, and an extra
dusting/crevice tool. Walmart's Black Friday deal saves you 27% and makes it $100 cheaper than the Dyson V12 Detect Slim, which has a smaller dust bin and less
suction power.

Read Mashable's review of the Dyson V15 Detect (non-Absolute).

More vacuum deals

Cordless vacuums

Mashable Deals Want more hand-picked deals in your inbox? Sign up for Mashable's daily Deals newsletter. Loading... Sign Me Up By signing up you agree to our
Terms of Use and Privacy Policy Thanks for signing up!
</item 105>

<item 106>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
With a 66 percent five-star review rating, it's got much to love: Including stunning 4K QLED resolution, adaptive brightness that adjusts to the lighting of
your room, the ability to project famous art or personal pics on it when not streaming anything, and, of course, that quintessential Alexa voice control.

More TV deals

43 to 55 inches

65 inches

75 to 85 inches

Laptop deals

Why we like it

MacBooks aside (which are all listed above in the Apple section), another stellar Cyber Monday laptop deal at Amazon is the lightweight Microsoft Surface Laptop
Go 3 for $599.99. This 25% discount drops the 2023 version to the regular asking price of our favorite budget laptop, the older Surface Go 2. Compared to the Go
2, the Go 3's Intel Core i5 processor is 12th gen versus the Go 2's 11th gen, harnessing better speeds and solid power for most everyday work or school tasks.
</item 106>

<item 107>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Cardholders can get 20% back as a statement credit when they purchase eligible pre-purchased meals, in-flight food purchases, alcoholic beverages, and audio
headsets on Delta flights. Baggage insurance. Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance
coverage—which kicks in if your baggage is stolen, lost, or damaged.

Cardholders who purchase plane, train, ship or bus ride tickets with their card are eligible for baggage insurance coverage—which kicks in if your baggage is
stolen, lost, or damaged. Car Rental Loss and Damage Insurance. A cardholder can get damage and theft insurance on their car rental. Cardholders must use their
card to book the rental and decline the collision damage waiver at the agency to receive it.
</item 107>

<item 108>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The the magnetic clip mount and long-lasting, fast-charging battery are also reasons to buy.

Masterclass Black Friday deal

Masterclass’ Black Friday deal gives you two memberships for the price of one, starting at $120 per year. That provides two individual memberships, while you
can pay a total of $180 for access for two devices simultaneously, content downloads and a Family membership that covers six devices. Masterclass could be a
good gift option for people who love to learn or collect hobbies as it provides access to hundreds of hours of video of masters of their craft explaining how
they do their work. Some classes have exercises you can complete as well, making it feel more like a real class. This deal will be available until the end of
the day on Black Friday proper.

Headspace Black Friday deal

Headspace Headspace $35 $70 Save $35 Headspace has knocked 50 percent off its memberships for Black Friday, so you can pay only $35 to get one year of access.
</item 108>

<item 109>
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
</item 109>

<item 110>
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
</item 110>

<item 111>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Photograph: Technics

The Technics EAH-AZ80 (9/10, WIRED Recommends) are some of our favorite top-shelf earbuds thanks to their fantastic sound alongside great features and noise
canceling, and their ability to connect to up to three devices at once. This is one of the few sales we've seen all year, which makes their very high asking
price a lot more palatable.

Soundcore's Life Q30 are already impressive at full price thanks to noise canceling that punches well above its class, so this deal makes them something of a
steal. They add to the package with accessible and adjustable sound quality, good features, and great battery life.

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

Smart Home Deals

Want to smarten up your home? See our guides to setting up your smart home, the best smart lighting, and the best mesh routers to get started.
</item 111>

<item 112>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
It's lighter and 20 percent faster than the original Apple Watch SE from 2020, and it features most of the same health tools as the new flagship Apple Watch
Series 9 — that includes heart rate notifications, Emergency SOS, Cycle Tracking, and Fall and Crash Detection. It also offers a comparable 18-hour battery life
and water resistance.

More smartwatch deals

Gaming deals

Why we like it

With $439 as the new all-time low price for this Xbox bundle, you're basically getting a free copy of Diablo IV on top of a $60 discount on the Series X (which
typically sells for $499.99 on its own). The only other retailer that was matching it at the time of writing was the Microsoft Store itself, and its markdown
seems to have popped up recently in response to Walmart's doorbuster: A post on the Xbox Wire had previously pegged its Black Friday price there at $509.99.
</item 112>

<item 113>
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
</item 113>

<item 114>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon Prime Day Part II is here, and that means a fresh batch of Prime Day deals. Technically Amazon calls this Prime Big Deal Days, but like most people, we
think of it as Prime Day Deux. As usual, most of these Prime Day deals require a Prime membership, but you can snag a 30-day free trial to make the most of the
event. We've been combing Amazon's website to bring you the best discounts on laptops, tablets, kitchen and home gear, headphones, and plenty more.

We test products year-round and handpicked these deals. Products that are sold out or no longer discounted as of publishing will be crossed out. We'll update
this guide regularly throughout Prime Day by adding fresh deals and removing dead deals.

WIRED Featured Deals

Table of Contents

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

Best Prime Day Amazon Device Deals

The discount will apply automatically during checkout once you meet the $40 order threshold on select products.
</item 114>

<item 115>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
There's also a USB-C port to power up a third device. The only gripe we have is that it's slow—delivering 10 watts of wireless charging power for phones (7.5
watts for iPhones), 5 watts for earbuds, and 10 watts via the USB-C port.

This travel kit from ESR works well if you want something that can prop your iPhone in portrait or landscape orientation. It can also display your Apple Watch
in Nightstand mode, so you can peek and see how long before you must get out of bed. The main body folds open with a MagSafe charging pad for your iPhone and a
slot behind for your AirPods. Unfortunately, it doesn't support fast charging and it's capped at 7.5 watts and 5 watts for the iPhone and Apple Watch,
respectively. But it's a good, affordable charger. It dipped lower to $40 back in July, but this is still a solid deal.
</item 115>

<item 116>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The Evo Select is our "best value" pick: It's slower than the other two, but it's cheaper, and its losses won't be hugely noticeable in devices that can't take
advantage of the extra performance such as the Switch. Each card comes with a 10-year warranty.

PlayStation DualSense Wireless Controller

Amazon, Walmart, PlayStation Direct and several other retailers have discounted a bunch of PlayStation DualSense controllers ahead of Black Friday, including
many of the colorways that typically go for $75. You can pick up Cosmic Red, Starlight Blue, Nova Pink and other models for $50 each, which is just about a
record-low price. These controllers work with the PS5 as well as PC, and they sport adaptive L2 and R2 triggers, haptic feedback and a built-in mic array.

Xbox Wireless Controller

If you need a spare gamepad for your Xbox, meanwhile, official Xbox Series X/S Wireless Controllers are as low as $40 at Microsoft and Best Buy.
</item 116>

<item 117>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
Just use the code APPLET5USA at checkout to see the offer. The deal applies to the digital version of the card; as of this writing, you can get the credit with
a physical Apple gift card as well by using the code APPLET5USAP, though you may not want to clip the coupon on those cards' product page, as Amazon's listing
says that will only give you a $10 credit. As a reminder, you can use an Apple gift card for App Store credit, subscription services like Apple Music or iCloud,
and/or purchases made at a physical Apple store.

Apple AirTags

A four-pack of Apple AirTags is $80 right now at Amazon, thanks to a 19 percent discount. They go for $29 each at full price, so the deal will save you $9 a
pop. AirTags are our top picks for Bluetooth trackers for iPhone users as they tap into Apple’s disturbingly vast FindMy network, using other Apple mobiles to
find your lost stuff.
</item 117>

<item 118>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
It also allows you to set up a virtual fence and notifies you when your pet steps out of (or enters) the safe area. It's not perfect — the battery is just so-so
and the live tracking can be a bit glitchy — but for the price, it's hard to beat. Save $20 for Black Friday at Walmart and snag it for only $29.99.

More pet deals

Fitness deals

Why we like it

The Walmart-exclusive Echelon Connect Sport is a solid Peloton alternative for a retail price that won't make you cringe. And for Black Friday, it's on sale for
over $400 off, knocking the price down to a super impressive $297. But just because it's wallet-friendly doesn't mean its specs don't impress. The Connect Sport
features 32 levels of silent magnetic resistance, aero handlebars and adjustable pedals, and Bluetooth technology that lets you connect any smart device to the
Echelon Fit app.
</item 118>

<item 119>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
“Below is a list of product(s) in your catalog that are not currently eligible to be the Featured Offer because they are not priced competitively compared to
prices for those products from retailers outside Amazon,” according to the email, which was viewed by CNBC. Unbeknownst to him, Chewy was running a discount
promotion, and dropped the price of his product by a few dollars to $39.99 – less than the $43 offer on Amazon. The algorithm had flagged it as a lower offer,
even though the item on Chewy cost $48.54 after shipping and taxes. Ruckel had to make a choice: Lower the price on Amazon or ask Chewy to raise the price of
his product. He opted for the latter.

Fred Ruckel's company Snuggly Cat makes Ripple Rug, an interactive play mat for cats.
</item 119>

<item 120>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
It’s hard to tell if this is a record-low price, but considering the standard V15 Detect is going for between $650 and $750 across the internet, we consider
this to be a good deal. In addition to its strong cleaning power, the V15 Detect has a laser-powered optic cleaner head that illuminates the floor before you as
you’re cleaning so you can see dust and grime more clearly. It also has a piezo sensor, which sizes and counts dust particles as you clean and shows you that
information on its LCD display.

Amazon Echo Black Friday sale

Almost the entirety of Amazon's Echo speaker lineup is on sale for Black Friday, with most bundled alongside a TP-Link Kasa smart bulb for no extra cost.
</item 120>

<item 121>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
My ratty old secondhand carry-on bag was the first thing to be replaced. After several days of weighing the pros and cons of various travel bags, I stumbled
upon this Lumesner carry-on backpack on Amazon, and it fit all of my needs. It can carry a laptop, several days’ worth of clothes, my 40oz Hydro Flask bottle,
and more. The bag even includes some packing cubes. It’s very comfortable, and the weight is well distributed when it’s completely full. It’s an inexpensive
alternative to many name-brand carry-on bags, too. So far, I’ve used it on a handful of trips, and the quality has held up. It also holds onto pet fur, though,
so I had to add a small lint roller to my travel necessities. But that’s just life while traveling with a dog anyway.
</item 121>

<item 122>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

There are still tons of Apple Black Friday deals you can shop for online; these are our favorites.

Most of Apple’s current-generation devices went on sale for Black Friday — and most of those deals look like they’ll carry over through the weekend and into
Cyber Monday. That means if you were otherwise occupied on Friday, you can still save on iPads, Apple Watches, MacBooks, AirPods and more. Some of the prices
are new lows and many others match the record prices we’ve seen previously. We’ve tested and reviewed nearly every device below, so check out the links to our
full reviews and guides if you need help deciding which deals to snag. These are the best Apple Black Friday deals you can still get today from retailers like
Amazon, Target, Best Buy and B&H Photo.
</item 122>

<item 123>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
More headphone and earbud deals

Headphones

Earbuds

Tablet deals

Gaming deals

Gaming headsets

Mashable Deals Want more hand-picked deals in your inbox? Sign up for Mashable's daily Deals newsletter. Loading... Sign Me Up By signing up you agree to our
Terms of Use and Privacy Policy Thanks for signing up!

Gaming mice

Gaming keyboards

VR headsets

Meta Quest 2 — $249 $299.99 (save $50.99) + free $50 Amazon credit with code META50 🔥

Speaker deals

Vacuum deals

Cordless vacuums

Robot vacuums and vacuum/mop hybrids

Kitchen deals

Pizza ovens

Sparkling water makers

Toaster ovens

Smart home deals

Note: Echo devices are listed above under "Amazon device and service deals."

Blink

Chromecast

Google Nest

Fitness deals

Smartwatches and fitness trackers

Note: Apple Watches are listed above under "Apple deals."
</item 123>

<item 124>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Samsung Pro Plus microSD card

Samsung Pro Plus microSD Memory Card + Reader $23 $38 Save $15 See at Amazon

Our favorite microSD card for most people is the Samsung Pro Plus. It had the fastest sequential write speeds and random performance of any card we tested, and
the USB reader that comes with included with this listing helps it reach higher speeds on compatible devices. It’s listed at $38 for the set (though it often
goes for $25), and now Prime Day in October brings it to $23.

Follow @EngadgetDeals on Twitter and subscribe to the Engadget Deals newsletter for the latest tech deals and buying advice.
</item 124>

<item 125>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
The Cyber Monday sale promises deals on top gifts with savings of up to 80% on apparel, beauty, tech, toys, and more. Stay tuned for the best deals from the
sale in the coming days.

Note: All newly added deals are marked with a ✨. Deals with a strikeout were either sold out or expired at the time of writing.

TV deals

Why we like it

The best Walmart Black Friday deals typically include giant rollbacks on TVs, and that tradition continues in 2023. Unfortunately, many popular 4K TVs sold out
way before Black Friday officially began, but there are still solid cheap 4K TVs lingering. This 55-inch QLED TV was already affordable at full price and is now
seeing an extra $50 discount, pushing it below $350. Thanks to its extra layer of quantum dots, you'll be able to appreciate rich colors and deep blacks even
during the day.
</item 125>

<item 126>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can also use it to power up
smartphones, tablets, and other gadgets.

for $7.99 ($12 off) at Amazon. The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can
also use it to power up smartphones, tablets, and other gadgets. PopSockets is taking 25 percent off various grips, mounts, cases, and other accessories,
including this PopGrip for MagSafe phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer.

phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer. The worst thing about AirTags is you need something to stick them
in. Here’s a pack of four AirTag keychain holders for $8.91.
</item 126>

<item 127>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
— More on mobile: Salesforce said that for the day, mobile accounted for 79% of all online traffic globally and 82% in the U.S., and that mobile wallets were
really making a mark for reducing some of the buying friction on the smaller devices. Apple Pay saw transactions up by 47% compared to 44% up for all mobile
wallets overall. Social on mobile — think Instagram links, TikTok and Snapchat — has become an influencer in itself. These collectively accounted for 13% of all
traffic referrals to sites. Notably, they are not where the purchases are being made for the most part, though.

“Mobile traffic and sales are soaring as people are on the go once again this holiday weekend,” said Salesforce VP and GM, Retail, Rob Garf, in a statement.
“Consumers are embracing mobile wallets to break down friction between discovering on social and purchasing on mobile.”
</item 127>

<item 128>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
But that’s just life while traveling with a dog anyway.

An extension cord for awkward situations

Sarah Jeong, deputy features editor

Anker 321 Power Strip $ 15 $ 26 42 % off $ 15 $ 15 $ 26 42 % off This all-in-one 20W USB-C power cube boasts three AC outlets, two USB-A ports, and one USB-C
port. $15 at Amazon

Nobody wants to carry a power strip or an extension cord with them on their vacation. It’s probably unnecessary if you’re staying in relatively modern buildings
and definitely unnecessary if you’re camping. But sometimes you want to stay in a charming historical hotel or a lovely cabin in the woods, and it’s only when
you go to charge your devices at night that you realize that the only electrical socket in the bedroom is in the corner farthest away from the bed and there’s
already two lamps plugged into it.
</item 128>

<item 129>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
Photograph: Amazon

Apple's AirTags are a handy way to keep track of your stuff (as long as you're careful to make sure you're not being tracked without your permission). These
often go on sale, but if you're itching to pick up a pack of them, now's as good a time as any.

Apple's official MagSafe case has accurate cutouts for ports, clicky buttons, and it protects the entire bottom edge of the phone. It comes in a variety of
colors too. Select colors are also on sale for the iPhone 15 Pro Max for the same price.

This collab between the two brands brings the rugged design from Nomad's cases and the SlimLink MagSafe mount system from Peak Design. It's a great combo that
gives you more security when mounting your iPhone 14 Pro or iPhone 14 Pro Max.

Tired of people glancing at your display in public? The Glass Elite Privacy 360 will block anyone from seeing content on your screen from the sides.
</item 129>

<item 130>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We believe the mid-tier plan, Surfshark One, will be the best for most people and a two-year plan is down to $2.69 per month, with an additional four months of
services thrown in for free.

Samsung M80C Smart Monitor

Samsung’s Smart Monitor M80C is $300 off and down to $400 right now. The selling point for this display, and really any Samsung Smart Monitor, is that it pulls
triple duty as an external display, a smart TV and an IoT hub. In addition to connecting it to your computer, you can use it standalone as a TV thanks to the
built-in TV operating system and included remote, and the embedded SmartThings hub lets you directly connect things like smart lights and other gear to the
display.

Motorola razr+

The Moto razr+ is 30 percent off and down to a record low of $700.
</item 130>

<item 131>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
As a bellwether for the rest of the holiday period — traditionally the biggest period for retail sales in the year — the flat sales speak to another tough year
for online retailers.

Adobe Analytics is predicting $37.2 billion in online spend for the full five days, up just 5.4% year on year and accounting for 16.8% of all holiday spend. And
Black Friday will see $9.6 billion in sales, up roughly the same, 5.7%, versus figures last year. (The published figures in 2022 were $9.13 billion.) Salesforce
has not provided forecasts.

For some context on today’s Thanksgiving figures, last year’s published figures from Adobe were $5.29 billion, which actually represents an increase of just
under 4%. (It’s likely Adobe Analytics readjusted its final figures for last year, which is why we see a higher percentage of growth.)
</item 131>

<item 132>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Security researchers found that the feature, introduced in iOS 14, was not working as intended.

$400 million security acquisition: At a time when the tech industry in Israel is disrupted due to political events, Palo Alto Networks is acquiring Israeli tech
company Dig Security for an estimated $400 million. This acquisition will bolster Palo Alto’s cloud security-focused Prisma business.

I guess we gotta pay up: Paying off hackers in the event of a ransomware attack is pretty common practice, but it comes with a ton of pitfalls: You are trusting
anonymous criminals to do what they promised, and you may potentially be violating U.S. sanctions laws along the way.

What’s brewing on the silicon farm?

Apple’s “Scary Fast” October event saw the announcement of their new M3 chip lineup that includes M3, M3 Pro, and M3 Max. These chips, which were the highlight
of the event, will be integrated into the new 24-inch iMac and the new MacBook Pros.
</item 132>

<item 133>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 133>

<item 134>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
With a $0 annual fee, it offers a flat cash back rate on all purchases, and there’s no limit on how much you can earn in rewards.

Plus, it offers new cardmembers 15 months at 0% APR on purchases and balance transfers completed within the first 60 days of opening an account, giving you more
than a year to make payments without interest.

However, the card isn’t particularly useful if you travel often. It charges foreign transaction fees, and it lacks the travel benefits that other cards offer.

American Express Cash Magnet® Card: Rewards

Using the Cash Magnet Card to earn rewards is simple: you’ll earn an unlimited 1.5% cash back on every purchase you make.
</item 134>

<item 135>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It lacks an always-on display and a few of the more specialized health sensors, like the blood oxygen app, but the fitness features and tracking data are
well-rounded, plus the notifications and integrations are particularly convenient for iPhone users.

Apple Watch Series 9

The new Apple Watch Series 9 is seeing a $70 discount that brings it to $330 at Amazon, Target and Walmart. That's a new low for the wearable that debuted
alongside the iPhone 15 back in September. The big change this time around is a new SiP (system in package) chip that allows for a Double Tap feature that lets
you tap your thumb and forefinger together to answer calls and more. It also allows for the onboard processing of Siri requests, making simple demands (like
starting a timer or a workout) happen faster.

The Series 9 has an always-on display and when paired with the Sport Loop is a carbon neutral product.
</item 135>

<item 136>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The recently updated Echo Show 8, for one, is on sale for a new low of $105, while the smaller 5.5-inch Echo Show 5 is back down to an all-time low of $40.
Those two typically retail for $150 and $70, respectively. Again, both devices come bundled with a free LED smart bulb. You can also get an Echo Show 5 with a
Ring Video Doorbell for $65.

The Echo Show 8 is the top Alexa pick in our guide to the best smart displays; compared to the Echo Show 5, it packs a better screen, richer speakers and a much
sharper camera for video calls. But if you want something closer to a smart alarm clock for your nightstand, the smaller display still delivers most of the same
Alexa smarts. If you want a larger panel, the rotating 10.1-inch Echo Show 10 is $90 off at $160 as well.
</item 136>

<item 137>
Fly with Delta frequently? Small business owners can score a solid welcome bonus and other perks with the Delta SkyMiles Gold Business Card (Fortune,
2023-12-12T21:01:43+00:00)
Delta has more than 20 airline partners, so cardholders can book through airlines like Air France and Virgin Atlantic—though the 15% discount only applies to
Delta and Delta Connection® flights.

This discount is a reason to hold onto the card long-term as you could save thousands of miles over the course of a year if you are a heavy Delta user. The best
bargains on award flights are found through Delta SkyMiles Award Deals. Recent deals from Seattle (SEA) have included Chicago (ORD) for 8,000 miles or Auckland,
New Zealand (AKL) for 64,000 one way in economy plus taxes and fees. Flash sales come and go so it’s a good idea to keep an eye on the site.

Other options include booking travel through Delta Vacations, using miles for upgrades or even buying champagne at the Delta Sky Club. That said, your best
value will most likely be on award tickets.
</item 137>

<item 138>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
The base plan provides access to all the same programming as the pricier tiers, including shows like The Last of Us and films like Barbie. $18 at HBO Max

Hulu (ad-supported, annual subscription) $ 12 $ 80 85 % off $ 12 $ 12 $ 80 85 % off Until November 28th at 11:59PM PT, you can get a year of ad-supported Hulu
for $11.88, which works out to 99 cents a month and a savings of $68 compared to buying the $79.99 annual plan. New and returning subscribers (who canceled
their Hulu subscription at least a month ago) as well as existing Disney Plus and ESPN Plus standalone subscribers are eligible for the deal. $12 at Hulu

The Roku Express 4K Plus streaming stick is available for $24.97, down from its regular price of $39.99. It streams in 4K, supports HDR color, and is compatible
with Alexa.
</item 138>

<item 139>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
(Amazon and Target) covers almost everything your giftee will need while on vacation. They can use it on a Southwest Airlines flight, buy gas from Chevron or
Texaco if they’re on a road trip, and even book an Airbnb or place a Grubhub order. For aspiring polyglots, a Rosetta Stone membership will make it easy to
learn everything from French to Arabic to Japanese from the comfort of their home. Along with lessons, memberships come with helpful extras, including speech
recognition tech to get the accent just right. At the moment, Rosetta Stone is offering up to 50 percent off of its plans, with the 12-month tier for learning
just one language starting at $126 ($42 off).

will make it easy to learn everything from French to Arabic to Japanese from the comfort of their home. Along with lessons, memberships come with helpful
extras, including speech recognition tech to get the accent just right.
</item 139>

<item 140>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It doesn’t have Matter or energy monitoring, but that’s alright at this price. $18 at Amazon (two-pack, with on-page coupon)

Amazon Smart Plug $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Amazon’s apt-titled Smart Plug doesn’t require a hub and lets you add Alexa functionality to any
outlet, allowing you to control a range of devices with just your voice. $15 at Amazon$15 at Best Buy

Amazon Echo Glow $ 17 $ 30 43 % off $ 17 $ 17 $ 30 43 % off The Amazon Echo Glow is a multicolored smart lamp for children, one that can cycle through colors
and function as an Alexa-enabled sleep timer if needed. $17 at Amazon

TP-Link’s RE315 Wi-Fi extender is on sale for just $24.99 ($25 off), matching its best price to date.
</item 140>

<item 141>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Walmart will match its online Black Friday deals in stores starting November 10.

Will Amazon have a Black Friday sale in 2023?

Amazon will likely have a Black Friday sale in 2023. While the online retailer hasn’t made its deals known yet like Walmart has, Amazon will almost certainly
have deals across all of the types of products it sells, including electronics. We anticipate seeing record-low prices on Amazon devices in particular, like
Echo speakers, Fire TVs, Kindles and more. In years past, Amazon Black Friday deals have brought some of the best prices of the year on our favorite gadgets and
gear, including headphones, tablets, smartwatches, robot vacuums and more.

What other retailers have Black Friday sales in 2023?

Most retailers have Black Friday sales, so you can expect to see Target, Best Buy, and others join Walmart and Amazon in discounting inventory to capitalize on
holiday shopping interest.
</item 141>

<item 142>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$22 at Amazon

Logitech C270 HD $ 19 $ 40 53 % off $ 19 $ 19 $ 40 53 % off The C270 HD shoots in 720p resolution at 30 frames per second. It features a 55-degree field of
view, and it has a mono microphone. It’s nothing fancy, but it gets the job done. $19 at Amazon$22 at Target

LifeStraw personal water filter $ 10 $ 20 50 % off $ 10 $ 10 $ 20 50 % off LifeStraw’s basic filter removes unwanted viruses, bacteria, and microplastics as you
drink, giving you a safe way to hydrate no matter where you are. $10 at Amazon

The COSRX Snail Mucin Essence is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well
known.
</item 142>

<item 143>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 143>

<item 144>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Typically, the wireless earbuds have retailed between $10 and $20 higher over the past few months. We gave these AirPods a review score of 88 back in 2021: You
can get better-sounding and more featured earbuds for much less, but if you're an iPhone owner who hates the feeling of traditional in-ear headphones, it might
suit you well. It has a mostly balanced sound despite its unsealed design, and it gets the usual AirPods conveniences like hands-free Siri, Find My device
tracking and quick pairing with other Apple gadgets. Just don't expect much in the way of deep bass or noise cancellation, as is the case with all earbuds with
an "open" design.

Apple iPad Air

The iPad Air M1 is back down to a record low of $500 right now ahead of Black Friday. All color options are discounted.
</item 144>

<item 145>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
A subscription will run you $12.99 monthly or $69.99 annually. Fitbit Premium subscriptions start at $9.99 a month and are available to all, even if your giftee
doesn’t own a Fitbit (though, they’ll be able to enjoy more in-depth metrics if they do). A membership comes with thousands of guided and customizable workouts,
which cover everything from martial arts and dance to meditation. Fitbit also offers guided programs covering topics like nutrition, along with the option to
one-on-one with a professional health coach for an extra $54.99 per month.

subscriptions start at $9.99 a month and are available to all, even if your giftee doesn’t own a Fitbit (though, they’ll be able to enjoy more in-depth metrics
if they do). A membership comes with thousands of guided and customizable workouts, which cover everything from martial arts and dance to meditation.
</item 145>

<item 146>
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
</item 146>

<item 147>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
TP-Link Deco EX75 Wi-Fi 6E mesh router

TP-Link’s Deco EX75 mesh router system with two beacons is $100 off and down to a record low of $200. This is our top pick for a Wi-Fi 6 mesh router system, and
the two-pack should cover up to 5,500 square feet with stable connectivity. When we tested the three-pack, we were impressed by how well the system balances
power with user friendliness. Its network is reliable and fast, and its companion app is easy to use and clearly shows you things like all of the devices
connected to your network, current speeds and more.

Xbox Series X

The Xbox Series X bundled with Diablo IV is down to $439 from Walmart. The console itself has a list price of $500 and the game is typically listed between $40
and $70, so this is like getting a $60 discount on the console plus a free copy of the huge action-RPG.
</item 147>

<item 148>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a standard 2.5-inch design that should make it easy to swap in
for your desktop's or laptop's used-up drive.

Other great deals for after Prime Day

Anker 511 Charger

Anker 511 Charger (Nano 3) $20 $23 Save $3 See at Amazon

New Apple Watches don’t come with power adapters, so if you’re looking for one that can deliver a quick charge, we recommend Anker's 511 (Nano 3) charging
brick. It’s down to $20 which is a mild, $4 discount, but still a welcome price for a worthwhile smartwatch accessory.
</item 148>

<item 149>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Amazon Fire TV Stick 4K

The previous generation of Fire TV Stick 4K dropped to $23 for the sale and is one of the few Amazon devices still on sale. It has the same processor, RAM and
storage as the standard Fire TV Stick, but it can stream 4K HDR content in all its glory. It also supports Dolby Vision HDR and Dolby Atmos, while a
picture-in-picture live view feature can show you feeds from compatible security cameras right on your TV screen.

Do note, though, that this is the previous model of the streaming stick. The newly refreshed Fire TV Stick 4K isn't sale but has a faster processor and supports
Wi-Fi 6.

Anker Soundcore Motion +

One of the top Bluetooth options in our speaker guide is Anker’s Soundcore Motion +, which gives out good sound for its price point. The $100 MSRP is discounted
to $70 if you clip the on-page copuon. That's a 30 percent discount and an all-time low.
</item 149>

<item 150>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
I’ve had my Slice Micro for a few months, so I’m not worried about it dulling yet, but it is unclear if the blade is replaceable.

Headphone hanger

Kaitlin Hatton, audience manager

Anchor Pro under-desk headphone hanger $ 12 $ 15 20 % off $ 12 $ 12 $ 15 20 % off An under-desk dual headphone hanger that uses 3M adhesive for mounting and an
included Velcro strap to anchor a headphone cable. $12 at Amazon

I gave this a try for one of our TikTok videos, and it has not disappointed me yet. I use it to hold my Razer Kraken headset and some extra cords. It’s small
enough to remain out of the way but large enough to hold more than the headset itself. It has a pretty strong hold and doesn’t give, even as I raise my standing
desk up and down several times a day.
</item 150>

<item 151>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Salesforce’s calculations of average order value were equally modest. Globally, average orders were up just 2% to $103 per “basket” while in the U.S. they were
up a paltry 1% to $119.

Mobile devices had a standout year: Adobe said that some $3.3 billion was spent over mobile devices on Thanksgiving, up 14% and an all-time record for the day.

Salesforce added that online traffic in general to e-commerce sites, which includes browsing, was up too, but again only in single digits of 4% globally and 6%
in the U.S.

The two are actively tracking sales for today, Black Friday, and for the whole of the “Cyber Weekend” — which not only kicks off holiday shopping but has a
particularly strong showing in online sales due to people traveling to be with family.
</item 151>

<item 152>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
There’s no auto-pausing when you remove the headphones, either, and the design is mostly made of plastic. But if you like the Beats style, those flaws should be
a little easier to accept at this price.

Amazon Echo Buds (2023)

We recommend the Amazon Echo Buds in our budget wireless earbuds guide to those who hate the feeling of traditional in-ear headphones. They’re now down to $35
for Black Friday, a $15 drop that matches an all-time low. The Echo Buds have a semi-open design, so they let in a good amount of outside noise and can’t
produce deep bass, but some will find the shape preferable to a pair that sticks in their ear canals. They can sound perfectly decent with a bit of EQ tweaking,
while features like multi-device pairing, wear detection and hands-free Alexa are all nice to have.
</item 152>

<item 153>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Ember Smart Mugs

Ember Smart Mugs are down to record-low prices for Black Friday — you can pick up a 10-ounce mug for as low as $90, or a 14-ounce cup for as low as $110. These
make great gifts for anyone on your list who may be otherwise hard to shop for, provided they enjoy a hot beverage every now and then. When used with their
companion app, these mugs can keep drinks at an optimal temperature for up to 80 minutes, or even longer if the cup is kept on its charging coaster.

TP-Link Kasa Smart Plug Mini

The smart plug we recommend for most homes is TP-Link's Kasa Smart Plug mini. A four-pack is on sale for $35 which is about $3 more than it sold for during
Amazon's October Prime day sale, :but still a decent $15 savings.
</item 153>

<item 154>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Retailer memberships will pay for themselves (eventually)

To get early access to Black Friday and Cyber Monday deals — or to get access at all — some retailers offer memberships. Most are familiar with Amazon Prime,
which offers a free 30-day trial and unlocks special prices on top of free shipping and other perks, but there are others. Costco is another popular example
that’s been around for a while. Its $60 membership pays for itself quickly with holiday purchases, especially if you buy food products in bulk (this is outside
of Polygon’s purview, but you cannot beat its deal on Kerrygold butter).

Walmart Plus costs $99 per year ($50 for a limited time), and serves as a ticket to get in on deals before other Walmart shoppers, plus other perks. Note: You
won’t get early access to deals with its free 30-day trial; you must be a paid member to earn access, so hit “Skip trial for Early Access” when signing up.
</item 154>

<item 155>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was still worth it, though.)

Fuzzy cat bed

Elizabeth Lopatto, senior reporter

Jeeves loves to be in the office with me while I work. (I assume she’s supervising.) Anyway, to make her cozier, I got her this fuzzy cat bed. At first, she was
afraid of it — she’s extremely shy around new people and objects — but now, a year later, it’s her favorite place to sit that isn’t my lap. Usually, she spends
the afternoon snuggled up in it.

Distracting dog toy

Kaitlin Hatton, audience manager

Trudee, otherwise known as My Boss, is notoriously insistent on being the focus of my attention. At any given moment, she has 20 toys strewn about my apartment,
but she will not play with them unless I’m watching her — like literally, no distractions, sitting within feet of her, just staring at her chew on her toys for
hours on end.

Don’t get me wrong.
</item 155>

<item 156>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It took me a hot second to figure out that you’re supposed to place them on the stand vertically so that the lenses are pointed straight up at the ceiling. The
way the stand is designed, I’d expected you’d plop them in horizontally. I missed the charging case of Meta’s smart glasses, which killed two birds with one
stone and was a much more elegant charging solution overall.

Pay more for less

If you’re a heavy Alexa user, I can see paying the $270 for the base model and maybe using FSA or HSA funds if you need prescription lenses. But while I like
the look of the Carrera Cruiser model, this is not nearly $400 worth of tech and style, especially not when the Ray-Ban Meta Smart Glasses start at $299 — a
mere $30 more than the cheapest Echo Frames. Those get you better build quality, a surprisingly good hands-free camera for photos and video, the ability to
livestream to Instagram, better audio quality, and a much better mic.
</item 156>

<item 157>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Here’s a pack of four AirTag keychain holders for $8.91. They’re silicone, but it’s way more affordable than Apple’s official AirTag accessories. Just one of
those will set you back $35.

Tile Pro $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off The Tile Pro is the company’s loudest Bluetooth tracker and has the widest range at 400 feet. It also has a
user-replaceable battery, unlike other Tiles. $25 at Amazon$25 at Best Buy

Chipolo’s Card Spot is down to $20.94 ($14 off) at Best Buy, one of its best prices to date. The Card Spot is another slim Bluetooth tracker you can fit into
your wallet, with an IPX5 water resistance that can tap into Apple’s extensive Find My network.
</item 157>

<item 158>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
Terms, Conditions, and Limitations Apply. Please visit americanexpress.com/benefitsguide for more details. Underwritten by Amex Assurance Company.
</item 158>

<item 159>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
If you're a frequent Target shopper, note that the retailer is selling this same bundle with a $75 store gift card for $450.

Xbox Series S

A starter bundle that includes a 512GB capacity Xbox Series S and a three-month subscription to Game Pass Ultimate is currently $240 at Microsoft. The console
by itself has a list price of $300 and three months of access to Xbox's service will set you back $51 after this year's price hike (though the first month is
often just $1 for new members).

Anker accessories sale

A slew of Anker chargers, cables, power adapters and other accessories are on sale for Black Friday at Amazon, with discounts ranging up to 37 percent. The
deals extend to our favorite premium power bank, Anker's Prime 20,000 mAH battery with charging base, which is $130 for the set and its lowest price ever.
</item 159>

<item 160>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Ultimately, whether it's worth getting a Nest Hub or Echo Show depends on what services you use: If you own a bunch of Nest devices and depend on apps like
Gmail, Google Calendar and Google Photos, Google's display will make sense. If you want a larger model with a webcam and stronger speakers, the 10-inch Nest Hub
Max is also on sale for $129.

Samsung T9 SSD

The latest Samsung T9 portable SSD is on sale for $110 right now for a 1TB drive, which is the best price it’s been since it came out last month. You can snag
this Black Friday deal from Amazon or Samsung directly. The T9 is the newest iteration of Samsung’s popular portable drive that we’ve long been fans of, and it
supports read and write speeds of up to 2,000 MB/s. It also has dynamic thermal guard to prevent overheating, plus it comes with a USB-C to C and USB-C to A
cords so you can use it with a variety of devices.
</item 160>

<item 161>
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
</item 161>

<item 162>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
If you bought the product from a Costco warehouse location, visit the membership counter at the store where you made the purchase. Costco doesn’t price-match
items bought from Costco warehouses with Costco.com purchases.

Dell will price-match identical products from Dell, Amazon, Best Buy, Walmart, Target, HP, Apple, Lenovo, and a number of other retailers. You can call
1-877-275-3355 or chat online to run a price check, but you’ll need to provide a link to the competitor’s product.

You can also contact the company about a price difference within 30 days of purchase. However, there is a long list of restrictions, and none of this is
available between Thanksgiving Day and the Monday following Thanksgiving (or on Green Monday).

As a general rule, eBay doesn’t match the prices of purchases made during the weeks of Thanksgiving and Cyber Monday. It does, however, offer a generous
price-matching policy for items bought before or after that time period.
</item 162>

<item 163>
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
</item 163>

<item 164>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
$35 at Headspace

Headspace’s Black Friday deal is back for 2023, knocking half off subscriptions for new and returning subscribers. You’ll spend $35 if you pay for one year
upfront, or $6.50 per month if you choose the more frequent payment method. Headspace is a solid meditation and mindfulness app that packs a lot of value,
including dozens of guided meditation sessions to choose from at various durations, “sleepcasts” and soothing audio to help you get better shut eye and curated
yoga and fitness videos that can help you stick to your physical health goals.

Surfshark VPN

Surfshark’s Black Friday deal knocks up to 86 percent off two-year plans, and you’ll get a few extra months of service for free depending on the plan you
select. We consider Surfshark to be one of the best VPN services available right now, particularly if you want a solid VPN at an affordable price.
</item 164>

<item 165>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$16 at Amazon

Dbrand leather phone skins $ 24 $ 35 31 % off $ 24 $ 24 $ 35 31 % off Dbrand’s leather skins add a little grip to the back of a slick phone, but they’re mostly
a style choice. They’re high quality and non-damaging. $24 at Dbrand

EWA’s MagOne magnetic phone grip is on sale for $15.99 ($4 off) at Amazon. It’s a grip and kickstand in one, making bigger phones a little more wieldy without
getting in the way of MagSafe charging.

is on sale for $15.99 ($4 off) at Amazon. It’s a grip and kickstand in one, making bigger phones a little more wieldy without getting in the way of MagSafe
charging. You can buy Uni’s 10-foot USB-C to USB-C cable for $7.99 ($12 off) at Amazon.
</item 165>

<item 166>
Sources: Palo Alto in advanced talks to buy Talon and Dig in a $1B security sweep (TechCrunch, 2023-09-26T22:43:47+00:00)
Talon has raised around $143 million, and Dig has raised only around $45 million. Respectively, their investors include Entrée Capital, Evolution Equity and
LightSpeed; and Signal Fire, Okta, CrowdStrike, Samsung and Felicis. The two share common investors, too: the cybersecurity specialist investors Team8 and
Cyverse Capital.

From what I understand, Palo Alto approached both startups proactively: neither was in the market to be acquired.

Palo Alto Networks and Dig declined to comment for this story; Talon has yet to respond to us. But multiple sources close to the deal contacted by TechCrunch
have confirmed the prices and said that the negotiations are in an advanced phase — although not closed.

For another steer on the deals in progress, Israeli publication Calcalist has in the past week reported on both of the deals with the same figures we’ve been
hearing (here and here).

The deals underscore some key trends playing out in the cybersecurity industry right now.
</item 166>

<item 167>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Sonos Black Friday sale

Photo by Devindra Hardawar / Engadget Sonos Beam (Gen 2) $399 $499 Save $100 While not an all-time low, this is a rare discount on the top midrange pick in our
soundbar buying guide. Several other Sonos speakers and home theater devices are also on sale. $399 at Sonos

Sonos has kicked off its Black Friday sale for the year, bringing a range of discounts on smart speakers and home theater gear. The deals include the flagship
Sonos Arc soundbar down to $719, which is a $180 discount. The mid-range Sonos Beam (Gen 2) and the more basic Sonos Ray are also on sale for $399 and $223,
respectively; that's a $100 drop for the former and a $56 drop for the latter. All three devices are recommendations in our guide to the best soundbars.
</item 167>

<item 168>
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
</item 168>

<item 169>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
I was pleasantly surprised that it didn’t trip up any of my Echo speakers. There is a feature where you can ask any Echo speaker you have to locate your Frames.
That’s nice, but at the same time, I doubt it’s something most people will frequently use. As a lifelong glasses wearer, mine are always either in a case or on
my nightstand because. I have a specific drawer for sunglasses. Plus, this feature relies on your glasses having a decent charge.

Speaking of charge, these held up well over the past week. My commute is around 60–80 minutes, depending how much the MTA wants to test me. I’ve gotten about
five hours of media playback and calls thus far and have about 30 percent battery left. Meanwhile, a roughly 50-minute call drained the battery about 20
percent. Charging from zero to 100 percent takes about 2.5 hours, though I’m not a big fan of the charging stand’s design.
</item 169>

<item 170>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
27, includes both a ton of deals carried over from Black Friday plus some new ones.

We're curating a running list of Amazon's best Cyber Weekend deals, spotlighting some of our favorites and noting when good deals inevitably sell out. Read on
for the full rundown, and check back often: We're going to be updating this story incessantly as the sale continues, as well as our even bigger (if you can
imagine) list of Cyber Monday deals across more retailers.

Note: All newly added deals are marked with a ✨, while deals with a 🔥 have dropped to an all-time low price. Amazon's invite-only deals for Prime members are
marked with a 📨. Deals with a strikeout were either sold out or expired at the time of writing.

Echo, Fire TV, and Kindle deals

Why we like it

An Echo Show is a subtle yet game-changing addition to any room — and for less than $40 with this rollover Black Friday to Cyber Monday deal, there's little
reason to not make your life easier.
</item 170>

<item 171>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 171>

<item 172>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Michael Lewis

Friendships and lucrative marketing deals followed, with sports icons like Tom Brady (who was paid $55 million) and Steph Curry ($35 million) to “lend FTX
legitimacy and edge.” Even Anna Wintour, the icy fashion doyenne, was in contact: She reached out, over what must have been a hell of a Zoom meeting, to ask SBF
— whose preferred get-up is/was wildly curly hair, t-shirts and cargo shorts — to sponsor her very fancy Met Costume Ball. Desperate times!

As trades on FTX climbed up to $15 billion/day, SBF, of course, also got tied up in the corridors of political power.

Lewis said that he met with the young crypto king ahead of him seeing Mitch McConnell to discuss how he could fund political candidates who were looking to
offset Trump’s influence in the Republican Party.
</item 172>

<item 173>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Black Friday is almost here, but we wouldn't blame you if you've felt like it's been here for a while. What was once a one-day event filled with limited-time
deals has grown into a month-long event with a plethora of sales to sift through each day. This year, Amazon, Target, Best Buy and Walmart and several other
retailers kicked off their Black Friday deals early, with some starting as soon as late October. If you're overwhelmed by the amount of discounts showing up in
your feeds, you're not alone.



To help, we at Engadget have collected all of the best Black Friday deals you can shop right now, primarily on tech we've tested and reviewed. These are the
best tech deals you can get this year, on the gadgets we know to be worth your money.
</item 173>

<item 174>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$200 at Amazon$200 at Best Buy

If you’re looking for an inexpensive indoor home security camera, the Blink Mini is on sale for $19.99 ($15 off) at Best Buy. The camera easily mounts to a
wall, though note you’ll have to pay extra for cloud storage if you don’t have a Blink subscription. Read our review.

is on sale for $19.99 ($15 off) at Best Buy. The camera easily mounts to a wall, though note you’ll have to pay extra for cloud storage if you don’t have a
Blink subscription. Read our review. The new Blink Outdoor 4 security camera is on sale for $71.99 ($48 off) at Best Buy. The battery-powered 1080p camera
offers new features like person detection, as well as a wider field of view.

is on sale for $71.99 ($48 off) at Best Buy. The battery-powered 1080p camera offers new features like person detection, as well as a wider field of view.
</item 174>

<item 175>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
Beauty tech deals

Drone deals

Camera deals

GoPro

Lego deals

Gift card deals
</item 175>

<item 176>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
$25 at Amazon

The ChomChom pet hair remover is an extraordinarily simple device — it’s basically a couple of pieces of plastic, fabric, and rubber. But through some dark
magic, it’s better at getting cat hair off my couch, cat tree, and other upholstery than even the adhesive-laden lint rollers (though those are still superior
if the thing you’re trying to de-pet is yourself). I’d explain more, but honestly, I think the ChomChom can best be explained with this GIF:

ChomChom pet hair remover. GIF by Mitchell Clark / The Verge

I know I’m stretching the definition of “tech” here, but I just had to share the ChomChom because the first time I saw someone use it, my jaw dropped. I hope it
can change your life like it did mine. (Note: as far as I can tell, the limited-edition cat ChomChom that I paid extra for is 0 percent more functional than the
regular one.
</item 176>

<item 177>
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
</item 177>

<item 178>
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
</item 178>

<item 179>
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
</item 179>

<item 180>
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
</item 180>

<item 181>
American Express Cash Magnet® Card review: a simple, no-nonsense cash back card (Fortune, 2023-11-03T20:07:05+00:00)
After that, your APR for those transactions and any other balance transfer requests, will be 19.24%–29.99% variable Balance transfer fee: Either $5 or 3% of the
amount of each transfer, whichever is greater The minimum balance transfer amount is $100. The maximum is less than your credit limit, but may not be more than
$7,500.

0%, APR for the first 15 months from the date of account opening on balance transfers requested within 60 days of account opening.
</item 181>

<item 182>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
A car-friendly charger

Sean Hollister, senior editor

Maybe someday Apple will realize that it wasn’t the brightest idea to artificially limit the reach of its MagSafe charging ecosystem and you’ll be able to plop
your phone on a magical minimalist disc that charges it at high speeds. In the meanwhile, a standard Qi charger is about the best you’ll get — and the bulky but
practical iOttie Easy One Touch Qi does it with the satisfying snap of springs. When you push your phone into its waiting jaws, it depresses a button that
causes those jaws to firmly snap closed on either side of your device. When you want to remove it, you pinch a pair of levers with your finger and thumb to
release as you grab your slab. It’s wide enough to fit practically anything on the market, save an opened Samsung Z Fold. I’ve used one for years with Android
and Apple phones alike, including newer MagSafe handsets.
</item 182>

<item 183>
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
</item 183>

<item 184>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Love Letter is on sale at Amazon for $6.29 (around $9 off). The fairly simple card game for two to six players is easy to get into and acts as a great intro to
more elaborate tabletop games.

Govee 100ft Smart LED Strip Lights $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Govee’s basic 100ft LED smart light strip comes with 64 preset scenes so you can
create different vibes based on your emotions, holidays, nature, and more. It also offers various music modes and connects to your phone via Bluetooth or the
Govee Home app. $15 at Amazon

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there.
</item 184>

<item 185>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Discounts on Apple products are few and far between. Luckily, with Amazon's second big sale event of the year (officially called Prime Big Deal Days), we've
found a variety of Prime Day Apple deals. That includes iPads, Apple Watches, iPhone cases, and MagSafe accessories. These deals aren't just at Amazon
either—we've linked to other retailers like Best Buy when available.

WIRED Featured Deals

Updated October 11: We added new deals on the Apple Magic Keyboard, Apple Studio Display, ESR HaloLock 3-in-1 Travel Wireless Charging Set, Monoprice Extra Wide
Microfiber Desk Mat, and Apple AirTags.

Table of Contents

We test products year-round and independently recommend the best. If you buy something using links in our stories, we may earn a commission. This helps support
our journalism. Learn more.

iPad Deals

If you'd like more info, check out our Best iPads guide for an overview of every iPad model.
</item 185>

<item 186>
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
</item 186>

<item 187>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
It earned a spot in our best foldable phones guides thanks to handy exterior display that’s actually easier to use than that on the Samsung Galaxy Z Flip 5 and
its ability to fold in half and get super compact and pocket-friendly. It’s cameras are not on par with those on Samsung’s foldables, but it’s a generally solid
flip phone with a ton of personality

Bose QuietComfort Earbuds II

The Bose QuietComfort Earbuds II are down to $199, which is the same as they went for for October Prime Day. During that sale you needed to be a Prime member to
save, but now anyone can take advantage of the discount. They retail for $299, but have sold for $279 for the past few months, so this is still an $80 discount.
We think they're best wireless earbuds you can buy for noise cancelation, as they do a great job of blocking out the world.
</item 187>

<item 188>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$245 at Amazon$250 at Best Buy

Seagate Storage Expansion Card (1TB) $ 130 $ 220 41 % off $ 130 $ 130 $ 220 41 % off Proprietary SSD expansion for the Xbox Series X / S consoles. The
plug-and-play drives are designed to be as fast as the Xbox internal SSD and are sold in 512GB, 1TB, and 2TB configurations. $130 at Best Buy

The best TV and streaming device deals

2022 Samsung The Frame TV (55-inch) $ 1000 $ 1500 33 % off $ 1000 $ 1000 $ 1500 33 % off Samsung’s art-inspired 4K TV features a QLED display and an anti-glare
matte display, which provides artwork and photos with qualities that resemble an actual canvas.
</item 188>

<item 189>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
Read Mashable's review of the Solo Stove Bonfire 2.0.

More outdoor deals

Apple deals

Why we like it

The Apple Watch Series 9 is "a robust and elite wearable device – the best Apple has ever made," according to Mashable Senior Editor Stan Schroeder. While it
looks almost identical to its predecessor, it's equipped with a new s9 chip, which makes it about 30 percent snappier than before. It also boasts double the
storage and has double the peak brightness and a fun new Double Tap feature. It's not an essential upgrade if you already have a Series 7 or 8, but it's
certainly a step in the right direction for those with older watches. At $359 for the 45mm GPS version, it's currently sitting at an all-time low cost at
Walmart.

More Apple deals

Pet deals

Why we like it

A solid dog tracking device for pet parents on a budget, Tractive gives you the ability to track your dog's live location within the companion app.
</item 189>

<item 190>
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
</item 190>

<item 191>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 191>

<item 192>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
In other Sennheiser deals, the Drop X Sennheiser HD 6XX is on sale for $169 at Drop, a $50 discount that’s only $10 more than the lowest price we’ve tracked. We
haven’t formally reviewed this pair, but Engadget’s audio expert Billy Steele gave some positive impressions in a hands-on way back in 2016, and the pair upon
which it’s based (the Sennheiser HD 650) has long been a favorite among audiophiles. If you’d prefer an open-back pair with a little more bass warmth, it might
be worth a look.

Astro A40 TR

Our favorite dedicated gaming headset for most people, the Astro A40 TR, is down to $100 at Amazon. That’s a $30 discount. This deal bundles the headset with
Astro’s MixAmp M80, an optional amp that connects to Xbox controllers and provides various audio controls.
</item 192>

<item 193>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
It’s all explained here.

Most Black Friday return policies extend through January 2024

According to Best Buy, certain products bought now (dating back to Oct. 27) until Dec. 30 may be returned before Jan. 13.

Target will accept most unopened items in new condition within 90 days of purchase.

Walmart has an extended holiday return policy in effect that allows items purchased between Oct. 1 and Dec. 31 to be returned on or before Jan. 31, 2024.

Amazon’s extended return policy is in effect for most items that are purchased between Nov. 1 and Dec. 31. Those items can be returned before Jan. 31, 2024.
However, Apple-brand products purchased in that time frame can only be returned on or before Jan. 15, 2024.

Black Friday likely won’t be your last opportunity to save

There will be amazing deals during Black Friday and Cyber Monday on everything, from tabletop and board games to toys, video games, and more.
</item 193>

<item 194>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Yes, but its hydrating powers are well known. If you’ve got a skincare aficionado in your life, trust me, they’ll thank you.

is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well known. If you’ve got a skincare
aficionado in your life, trust me, they’ll thank you. Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon. The unique twist on the
classic block building game has you trying to scale the tower as Mario, Luigi, Peach, and Toad to defeat Bowser.

Verge merch Black Friday sale $ 21 $ 30 30 % off $ 21 $ 21 $ 30 30 % off Our merch store is running a Black Friday / Cyber Monday sale with 30 percent discounts
on all shirt designs, 40 percent off on mugs, and more.
</item 194>

<item 195>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
For six months of stored footage, you'll need a Nest Aware membership.

Google Nest Thermostat

Google Google Nest Thermostat $90 $130 Save $40 The Google Nest Thermostat lets you control your heating and cooling from anywhere and suggests tweaks to help
you save money. This Black Friday deal takes $40 off the list price. $90 at Amazon

In other Google deals, the Nest Thermostat is on sale for just $90, which is only about $10 more than the lowest price we've tracked and $40 off Google's MSRP.
This is Google's entry-level smart thermostat, but it still lets you control your heating and cooling from anywhere, suggests tweaks to help you save money, and
in some cases, can entitle you to rebates from your utility provider. It's all relatively easy to program, and it works with Google's Nest Hub and other smart
displays like the Echo Show.

Beats Studio Pro

The Beats Studio Pro headphones are on sale for $180 right now.
</item 195>

<item 196>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
In the consumer electronics space, we expect most companies to have some sort of Black Friday promotion, so that means you will likely be able to get big-ticket
items from brands like Apple, Samsung, Google, Sony, LG, Sonos and others for much cheaper prices.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 196>

<item 197>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The offers include the Echo Dot back at an all-time low of $23, the Echo Dot with Clock for $35 (a $25 discount), the standard Echo within $5 of its all-time
low at $55, the larger Echo Studio for $155 and the entry-level Echo Pop back at its Prime Day price of $18.

Of those, the Echo Dot and base Echo are likely your best bets — the former is the "best under $50" recommendation in our smart speaker buying guide, while the
latter is our "best under $100" pick. The Echo Studio is still decent if you want better audio quality, though it's harder to recommend when the Sonos Era 100
is also on sale, while the Echo Pop is essentially a weaker-sounding Echo Dot for only a few bucks less. But if you're building a smart home around Alexa, each
device offers similar functionality.

Amazon Echo Show Black Friday sale

Along those lines, most of Amazon's Echo Show smart displays are also discounted.
</item 197>

<item 198>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Mac Mini M2

The base model of Apple diminutive desktop computer, the Mac mini, is currently on sale for $100 off for Black Friday at Amazon, B&H Photo, Best Buy. It earned
an 86 in our review because it packs a lot of processing power, using the same M2 chip as the two current-model MacBook Airs — but it’s much cheaper than either
laptop. If you need a little more storage, you can get it with 512GB of SSD for $699 at B&H Photo.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 198>

<item 199>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon-branded products range from home essentials like paper towels and batteries to snacks, office supplies, over-the-counter medicines, and more. This deal
is an easy way to stock up on frequently-used items for cheap.

Gift card deals are only worthwhile if you'd be spending the money anyway. With brands like Doordash, Instacart, Fandango, and more featured in this sale,
chances are you can find a worthy discount. Each card has a unique coupon code listed on the product page. Enter it during checkout to save.

Photograph: Amazon

Amazon devices are almost always going on sale, but this is an especially nice deal since it comes with a free smart plug that typically sells for about $20. It
isn't the same exact model, but a similar Kasa plug is the top pick in our Best Smart Plugs guide. The Echo Dot (5th Gen) is one of our favorite Alexa speakers.
You can use the included smart plug to do things like ask Alexa to turn off your box fan or turn on a lamp.
</item 199>

<item 200>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Amazon's October Prime Day sale officially ended on Wednesday, but a few of the deals are still live as we head into the weekend. If you were hoping to check
off a few more names from your holiday gift list or buy something for yourself at a discount, see what remains on sale below. We combed through our coverage
over the past few days to find the best of what's left. While Amazon has returned most of their own devices, like Echos and Kindles, back to their full prices,
a handful of products from other brands like Google, Samsung and Anker, have maintained the lows they hit on Prime Day. Here are the best deals from Prime Big
Deal Days that you can still get right now.
</item 200>
=== END ITEM id=a475afaa282fa863 ===
