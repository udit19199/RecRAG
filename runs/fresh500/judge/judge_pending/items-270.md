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

=== ITEM id=f2795d2e710fc0d7 ===
Gold sentences and facts:
Sentence 0: With this sale, they offer some of the best value in their class from one of the top names in the business.
  Fact 0.0: With this sale, they offer some of the best value in their class.
  Fact 0.1: They are from one of the top names in the business.
Sentence 1: “Each actor will have to be responsible to ensure that the market remains reasonable amid rates that are relatively low,” CMA CGM Chief Financial Officer Ramon Fernandez told reporters Friday.
  Fact 1.0: Each actor will have to be responsible to ensure that the market remains reasonable amid rates that are relatively low.
  Fact 1.1: Ramon Fernandez is the Chief Financial Officer of CMA CGM.
  Fact 1.2: Ramon Fernandez told reporters on Friday that each actor will have to be responsible to ensure the market remains reasonable amid relatively low rates.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Sony WH-1000XM5

Photo by Billy Steele / Engadget Sony WH-1000XM5 $328 $400 Save $72 Black Friday has brought the top pick in our guide to the best wireless headphones back down
to its all-time lowest price. $328 at Amazon

The Sony WH-1000XM5 is down to $328 at Amazon, B&H and other retailers, which is a $72 drop and ties the lowest price we’ve seen. This is the top pick in our
guide to the best wireless headphones, and we gave it a review score of 95 last year. Its active noise cancellation (ANC) is among the better options we’ve
tested, its design is comfortable to wear over extended periods and its battery lasts a solid 30 or so hours per charge. The sound goes heavy on the bass by
default, which should please fans of hip-hop and pop music, but you can customize the EQ curve through Sony’s app.
</item 2>

<item 3>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Remember when people would break down the doors to get inside Walmart to score the best deals? Isn't civilization nice? Fill up your digital shopping cart
instead with these Walmart Cyber Monday deals on some of the best devices we've tested this year—no door-breaking necessary.

We test products year-round and handpicked these deals. The discounts we show are based on actual street prices at retailers in the past few months. Products
that are sold out or no longer discounted as of publishing will be crossed out. We'll update this guide periodically.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

Top Deals

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

PC and Gaming Deals

Need a new laptop? We test dozens throughout the year.
</item 3>

<item 4>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
That's another $50 discount and an all-time low. We gave these in-ears a review score of 88 in September and recently named them the “best for noise
cancellation” pick in our wireless earbuds buying guide. As that title suggests, the main reason to consider this pair over the Sony WF-1000XM5 is its ANC
performance, which is the strongest we’ve tested from a true wireless model. We also enjoy Bose’s spatial audio tech. But the earpieces are on the larger side,
the call quality and battery life (at six-ish hours) are just OK and there’s no support for multi-device pairing.

Beats Fit Pro

The Beats Fit Pro is back down to $159, which isn’t an all-time low but is still roughly $20 below its average street price. This is the “best for workouts”
pick in our wireless earbuds buying guide, as it packs many of the iOS-friendly conveniences of Apple’s AirPods in a sportier and more stable design.
</item 4>

<item 5>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
There’s no auto-pausing when you remove the headphones, either, and the design is mostly made of plastic. But if you like the Beats style, those flaws should be
a little easier to accept at this price.

Amazon Echo Buds (2023)

We recommend the Amazon Echo Buds in our budget wireless earbuds guide to those who hate the feeling of traditional in-ear headphones. They’re now down to $35
for Black Friday, a $15 drop that matches an all-time low. The Echo Buds have a semi-open design, so they let in a good amount of outside noise and can’t
produce deep bass, but some will find the shape preferable to a pair that sticks in their ear canals. They can sound perfectly decent with a bit of EQ tweaking,
while features like multi-device pairing, wear detection and hands-free Alexa are all nice to have.
</item 5>

<item 6>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Normally sitting well above $300, this is the best time to grab this powerful portable.

JBL's Flip speakers offer excellent bang for your buck, including great sound that's more detailed, powerful, and poised than you'd expect in a portable (and
waterproof) design. The newest model also offers a separate tweeter for better detail. While this is a modest sale, given that you'll almost always pay around
$100 or more, this is a great time to grab it.

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals
</item 6>

<item 7>
WIRED’s Walmart Cyber Monday picks span TVs, audio, wearables, smart-home gear, and speakers. Highlights include Samsung’s 8K QN900C and Q800C Dolby Atmos
soundbar; Apple Watch Series 9, subscription-free Ultrahuman Ring Air, Whoop 4 (with a year included), and Fitbit Versa 4; workout-ready Powerbeats Pro, premium
Technics AZ80 earbuds, and affordable Soundcore Life Q30 headphones.
</item 7>

<item 8>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
The budget-friendly headphones come with adjustable noise cancellation and are exceptionally light, which allows for a more comfortable fit. They also feature
Bluetooth support and offer up to 35 hours of continuous playback on a single charge, though they lack support for Sony’s higher-quality LDAC codec.

The headphones typically retail for $149, but right now, you can buy them in various colors for around $98 from Amazon, B&H Photo, and Best Buy.

Sony WH-CH720N $ 98 $ 150 35 % off $ 98 $ 98 $ 150 35 % off Sony’s wireless headphones offer noise cancellation and up to 35 hours of battery life on a single
charge. They also come in blue, white, and black. $98 at Amazon$100 at Best Buy

Sony WF-C700N deals

The WF-C700N are another pair of noise-canceling earbuds from Sony and are currently available for $89.99 from Amazon and Best Buy.
</item 8>

<item 9>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We gave this pair a score of 87 in our review last year.

Beyerdynamic DT 900 Pro X

Beyerdynamic's DT 900 Pro X headphones are down to $249 at Amazon and Target from a trusted third-party seller. That’s only $20 off their usual going rate, but
we haven’t seen many larger discounts over the past few months. The DT 900 Pro X is a wired pair of open-back headphones designed for critical listening at
home. It’s currently the top pick in our guide to the best headphones for gaming, as its wonderfully spacious sound does well to envelop you in the fine details
of any given game. Like most open-back cans, it can’t produce truly deep sub-bass, but it delivers enough low-end to give in-game explosions a powerful sense of
impact. A set of soft velour earpads keep the whole thing comfortable, though it can’t fold up, and the open design means it won’t block much external noise
when you’re outside of the house.
</item 9>

<item 10>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We gave it a 94 in our review back in 2020.

Apple AirPods Pro

Apple’s AirPods Pro are on sale for $190 at Amazon, Walmart, Target and Best Buy. That's $60 less than buying from Apple directly and ties an all-time low. This
is the “best for iOS” pick in our wireless earbuds guide thanks to its suite of helpful Apple-specific features, including hands-free access to Siri, quick
pairing with iPhones and device tracking through Apple’s Find My network. Effective (if not class-leading) ANC, a superb transparency mode and a pleasantly warm
sound also stand out. That said, the Pro’s six-hour battery life is just average and, as with any set of AirPods, you pretty much have to be a dedicated Apple
fan to get the most out of it.

This deal applies to the latest iteration of the earphones, which come with a USB-C charging case.
</item 10>

<item 11>
Engadget’s 2023 Black Friday roundup highlights discounts on headphones and earbuds from Sony, Apple, Bose, Beats and others, including picks from its wireless,
budget-earbud and gaming-headset guides. One featured pair offers especially deep bass and up to 10 hours per charge. Engadget notes that purchases through
affiliate links may earn it a commission.
</item 11>

<item 12>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Its warm sound will be pleasing enough for most by default, but it can also be customized through a clean companion app. The only major downsides are middling
mic quality and a lack of auto-pausing when you remove an earbud.

Anker Soundcore Liberty 4 NC

The Anker Soundcore Liberty 4 NC is the runner up in our budget wireless earbuds guide, as it offers a highly similar feature set as the Space A40 but comes in
a larger “stem” design reminiscent of Apple’s AirPods. It has a more bass-forward sound by default, which some may find fatiguing, but it also has slightly more
extensive touch controls and technically supports wear detection. Right now the Liberty 4 NC is down to $70 at Amazon, B&H and Best Buy, which beats its
previous low by $10 and falls $30 below Anker’s list price. If you prefer this kind of bulkier but easier-to-remove shape, this is an excellent value.
</item 12>

<item 13>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
It also uses physical control buttons instead of touch panels, and its punchy sound plays well with most popular music. But it can’t connect to multiple devices
at once, it doesn’t support wireless charging and its ANC, while fine, isn’t as capable as the AirPods Pro’s. The Fit Pro earned a score of 87 in our review
from 2021.

Beats Studio Pro

The Beats Studio Pro is down to $170 for Black Friday at Amazon, Target and Best Buy. That tops the pair’s previous low by $10 and falls about $130 below its
average street price in recent months. The Studio Pro isn’t a top pick in any of our guides, but we gave it a solid review score of 81 in July. Its sound is
largely pleasant and even-handed, its ANC is strong enough to be useful and it can stream higher-quality audio if you connect over a USB-C cable. It works well
with both iOS and Android, too, though it doesn’t support multi-device pairing on the former.
</item 13>

<item 14>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Engadget Editor Jon Turi found this pair to deliver more low-end depth than most of its peers, however. It can also last up to 10 hours per charge.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 14>

<item 15>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We still recommend the Sony XM5 to most, as that pair offers a wider feature set and the ability to be used passively (i.e., without being turned on), but the
QuietComfort Ultra may still be worth a look if you must have especially powerful noise cancellation.

We’ll also note that the new, non-Ultra QuietComfort Headphones are $100 off, bringing them down to a new low of $249. We haven’t reviewed this model yet, but
it’s the follow-up to 2021’s QuietComfort 45, which we generally liked. Other reviews suggest it has a more bass-heavy sound, though, and we’d expect it to be a
slight step down from the Ultra across the board.

Bose QuietComfort Ultra Earbuds

The new Bose QuietComfort Ultra Earbuds, meanwhile, are down to $249 at several stores. That's another $50 discount and an all-time low.
</item 15>

<item 16>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Unlike a lot of soundbars at this price, Bose’s model includes real up-firing drivers for immersive overhead effects, alongside good musicality, relatively
punchy bass, and great network streaming features in a sleek and compact design.

Sony is best known these days for its OLED screens, but its LED TVs like the X90L still pack a punch with a mix of excellent picture processing, good
brightness, and great local dimming for rich contrast. Like a lot of TVs this time of year, this 65-inch set is at the lowest price we've seen it all year.

Photograph: JBL

This versatile multi-piece soundbar system from JBL (8/10 Wired Recommends) not only offers some of the best Dolby Atmos immersion you can buy but it’s also got
a cool trick: fully wireless surround sound speakers. You can set them up behind you or even use them as Bluetooth speakers, then connect back to the main bar
for charging and playback.
</item 16>

<item 17>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Sony's WF-1000XM5 (7/10, WIRED Review) source multiple generations of great sound, top features, and excellent noise canceling, all wrapped into their most
compact presentation yet. They're not cheap, so this discount is key if you're looking to be an earlier adopter of Sony's latest flagship buds.

The only issues we had with Sennheiser's HD 660S2 (7/10, WIRED Review) bass-enriched audiophile beauties were their high price and stiff clamping force. At this
price, we can live with a tighter fit, especially since the payoff is gloriously clear and richly detailed sound.

Sony's working-class noise cancelers offer solid performance. clear sound, and impressive battery life at a much more reasonable price than the brand's top
offerings. With this sale, they offer some of the best value in their class from one of the top names in the business.
</item 17>

<item 18>
Engadget’s October 10, 2023 Prime Day headphone roundup highlighted two Sony earbuds deals: WF-1000XM5 for $278 (about $22 off, its first discount), praised for
strong noise cancellation, useful features, detailed sound and an improved fit; and LinkBuds S for $128, $72 below list price and about $30 under their average
street price.
</item 18>

<item 19>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Even without the accessory, we like the open-back A40 for providing a wider soundstage than most gaming headsets. It’s not as open or detailed as the
Beyerdynamic DT 900 Pro X or Sennheiser HD 560S, and it misses more detail in the treble range, but it’s immersive, with a slight bass boost gives in-game
effects a little extra boom. The headset as a whole looks “gamer-y,” but it’s comfortable. And while its built-in mic isn’t the clearest we’ve tested, it’s at
least serviceable for basic chat.

HyperX Cloud Stinger 2

If all you want is a decent gaming headset for as little as possible, the HyperX Cloud Stinger 2 is worth considering at $35. That’s only $5 below its usual
going rate, but it matches the lowest price we’ve seen.
</item 19>

<item 20>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Apple itself sells the headphones for $550. The AirPods Max are still overpriced for most even with this discount, but they remain undeniably premium, with
top-tier ANC, a superbly balanced sound profile, a high-quality aluminum design, reliable controls and all the usual AirPods features. They’re hefty, though,
and their included “case” is bafflingly flimsy. We gave the AirPods Max a review score of 84 in late 2020.

Bose QuietComfort Ultra Headphones

Bose’s new QuietComfort Ultra Headphones are $50 off at multiple retailers, bringing the over-ear cans down to $379. Outside of a very brief drop a few weeks
back that may have been a pricing error, this is the first significant discount we’ve seen. Bose only released the QuietComfort Ultra last month. We gave it a
score of 86 in our review, praising its predictably comfy design, outstanding ANC, above-average call quality and bassy default sound.
</item 20>

<item 21>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Anker's Liberty 4 NC earbuds (8/10, WIRED Recommends) are another feature-packed pair of buds with great noise canceling, and are on sale for $80 ($20 off).

The Beats Studio Pro (7/10, WIRED Review) were released just a couple of months ago. We wish the battery life was longer and that the controls and EQ options
were more robust. But this price makes them more worthwhile, and they do have excellent noise canceling.

Photograph: Bose

These noise-cancelling headphones are our favorite for the office. With advanced signal processing and four microphones built in, these will limit any sound
around you, making them great for focusing on work in a busy environment and for Zoom calls. These often fluctuate in price, but we think it's a great deal.

We like Sony's standard LinkBuds (8/10, WIRED Recommends) for the open-ear design that allows you to hear what's going on around you.
</item 21>

<item 22>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They’re certainly very Sony.

Normally $179.99, you can currently get a pair of the LinkBuds for around $138 from Amazon, Walmart, Best Buy, and direct from Sony.

Sony LinkBuds S deals

One more intriguing pair of earbuds from Sony are the LinkBuds S, which don’t look as peculiar as the regular LinkBuds but are some of the comfiest earbuds
around. A big part of this is due to their lightweight build, which amounts to just 4.8 grams per bud. They also offer active noise cancellation and support for
Sony’s LDAC Bluetooth codec, which allows for higher-quality audio streaming. Normally $199.99, the LinkBuds S are on sale for around $148 at Amazon and Target.

Sony WH-CH720N deals

If you’re looking for noise-canceling headphones for under $150, Sony’s WH-CH720N might be worth a look.
</item 22>

<item 23>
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
</item 23>

<item 24>
Holiday sales featured top noise-canceling headphones. Sony WF-1000XM5 earbuds, normally $300, offer excellent ANC, customizable warm sound, a comfortable
compact fit, and 7–8 hours of battery life; Engadget rated them 87/100. Bose QuietComfort Ultra headphones were $50 off their $429 price, easing their main
drawback while retaining class-leading ANC, great sound, and comfort. WIRED also recommends discounted Sony WH-1000XM5 and WH
</item 24>

<item 25>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
The best headphone and earbud deals

Sony WH-1000XM4 $ 250 $ 350 29 % off $ 250 $ 250 $ 350 29 % off Sony’s over-ear XM4s can last up to 30 hours on a single charge and provide a comfortable
listening experience thanks to their plush ear pads. Read our review. $250 at Best Buy

Sony WF-1000XM5 $ 280 $ 300 7 % off $ 280 $ 280 $ 300 7 % off Sony’s flagship WF-1000XM5 earbuds improve upon the previous model with richer sound quality,
slightly more powerful ANC, and vastly improved comfort thanks to their reduced size and weight. Read our review. $280 at Best Buy

Sony’s LinkBuds normally retail for $179.99, but you can snag a pair for $129.99 at Best Buy right now.
</item 25>

<item 26>
2023 WIRED, Engadget, Polygon and Verge guides tracked Prime Day, Black Friday and Cyber Monday deals across tech, gaming, home and gifts, with price checks,
shipping deadlines and price matching. Sony headphones stood out: XM5 at record-low $328, XM4 at $248; AirPods Pro cost $169–189. Other picks included OLED TVs,
Sonos, Switch OLED, Quest 2, Apple and Samsung devices, and gaming controllers. Walmart promoted 180
</item 26>

<item 27>
Engadget’s 2023 Prime Day and Black Friday roundups covered headphones, earbuds, speakers and gaming headsets. Sony led: WH-1000XM5 over-ears hit a record-low
$328, praised for ANC, comfort and 30-hour battery; XM4s were $248, while WF-1000XM5 earbuds reached $278. Other picks included AirPods Pro ($169–189), Bose
QuietComfort earbuds ($199), Beats Studio
</item 27>

<item 28>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Like many Sony headphones, it also comes with a number of useful bonus features; “Speak-to-Chat,” for instance, automatically pauses your music when you start
speaking.

Sony WF-1000XM5

For an in-ear pair, the Sony WF-1000XM5 is also on sale for $248 at Amazon, B&H and others. (Yes, Sony’s headphone naming scheme is bad.) That matches the
lowest price we’ve seen and comes in $52 below Sony’s usual list price. This set tops our list of the best wireless earbuds and earned a score of 87 in our
review this past July. Like the over-ear XM5 above, it offers a host of useful features, a warm yet customizable sound, powerful ANC and a comfortably snug fit
that naturally isolates a good chunk of outside noise on its own. Battery life should sit around seven to eight hours with average use.
</item 28>

<item 29>
Engadget’s 2023 Prime Day and Black Friday roundups featured discounted headphones, earbuds, speakers and gaming headsets. Highlights included Sony WF-1000XM5
earbuds ($278), AirPods Pro USB-C ($189), Bose QuietComfort Earbuds II ($199), Anker Space A40 ($54), and HyperX Cloud Stinger 2 ($35–$36). Reviews praised
noise cancellation, comfort, sound and value, while noting drawbacks such as weak
</item 29>

<item 30>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We saw this pair fall to $55 during Amazon’s Prime Day sale in July, but this is about as low as it’s been outside of that. The M20 is the budget pick in our
wireless headphones guide thanks to its comfortable fit, 60-hour battery life, multi-device connectivity and relatively detailed audio quality. It lacks ANC and
doesn’t have the sturdiest design, but it should do the job if you just need a no-frills wireless headphone for cheap.

EarFun Free 2S

The EarFun Free 2S is down to $24.59 at Amazon with a Prime-only discount and the checkout code FREE2SPD1. That’s an all-time low. The Free 2S is the “best
under $50” pick in our budget wireless earbuds guide. It has a hugely bass-forward sound out of the box, but some may enjoy that with hip-hop or EDM and the
profile is customizable through the EarFun app.
</item 30>

<item 31>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Black Friday is often a boon for deals on headphones and earbuds, and this year is no different. The shopping holiday has brought a plethora of deals on all
kinds of headphones, include several top picks from our guides to the best wireless headphones, wireless earbuds, budget wireless earbuds and gaming headsets.
Other popular models from the likes of Sony, Beats, Bose and Apple are discounted as well. All of this means it's an ideal time to pick up a new set, whether
it's to give as a gift to someone on your holiday shopping list or just to replace your own aging cans. To help you get a good bargain, we've rounded up the
best Black Friday deals on headphones and earbuds we could find for 2023.
</item 31>

<item 32>
WIRED highlights Walmart Cyber Monday discounts on Sony’s compact WF-1000XM5 earbuds, praised for sound, features, and noise canceling; Sennheiser HD 660S2
headphones, offering richly detailed, bass-enhanced audio despite a tight fit; and Sony’s more affordable noise-canceling headphones, valued for clear sound,
solid performance, and long battery life. Discounts help offset premium prices.
</item 32>

<item 33>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
If you prefer this kind of bulkier but easier-to-remove shape, this is an excellent value.

Anker Soundcore Space Q45

If you’re after a wallet-friendly pair of noise-canceling over-ear headphones, Anker’s Soundcore Space Q45 is worth a look at its Black Friday price of $100.
For that amount, this pair’s better-than-average ANC, softly padded design and multi-device pairing make for a strong value. Its V-shaped sound profile isn’t
especially detailed, but it can work well enough for pop music and it’s customizable through Anker’s app. Call quality is mediocre, however. This $50 discount
matches the lowest price we’ve tracked, and it's available at both Amazon and Anker's online store; just use the on-page coupon for the latter.

Audio-Technica ATH-M20xBT

The Audio-Technica ATH-M20xBT is a modest $10 off for Black Friday, bringing the wireless headphones down to $69.
</item 33>

<item 34>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
In other Sennheiser deals, the Drop X Sennheiser HD 6XX is on sale for $169 at Drop, a $50 discount that’s only $10 more than the lowest price we’ve tracked. We
haven’t formally reviewed this pair, but Engadget’s audio expert Billy Steele gave some positive impressions in a hands-on way back in 2016, and the pair upon
which it’s based (the Sennheiser HD 650) has long been a favorite among audiophiles. If you’d prefer an open-back pair with a little more bass warmth, it might
be worth a look.

Astro A40 TR

Our favorite dedicated gaming headset for most people, the Astro A40 TR, is down to $100 at Amazon. That’s a $30 discount. This deal bundles the headset with
Astro’s MixAmp M80, an optional amp that connects to Xbox controllers and provides various audio controls.
</item 34>

<item 35>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

We're into day two of Amazon's latest storewide sale for Amazon Prime members, Prime Big Deal Days, and there are still plenty of hefty discounts on headphones,
earbuds and gaming headsets we recommend. We’ve sorted through the best headphone deals of the October Prime Day event below, which include new lows on the
AirPods Pro, Sony WF-1000XM5, Beats Studio Pro, Amazon Echo Buds and more. Just note that some, but not all, of the offers are only accessible if you subscribe
to Prime.
</item 35>

<item 36>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Sony Prime Day headphone deals

Sony WH-1000XM4

Sony WH-1000XM4 $248 $348 Save $100 See at Amazon

The Sony WH-1000XM4 is back down to $248, which is $20 more than its all-time low but roughly $80 below its average street price. This is Sony’s last-gen pair
of wireless noise-cancelers, but it still delivers powerful ANC, 30-ish hours of battery life and a similarly rich feature set as the newer WH-1000XM5 (which
isn't on sale as of this writing). Unlike its successor, it can also fold up for easier storage. It doesn’t have the XM5’s adaptive ANC system, however, and its
mic quality isn’t as clear. It’s slightly heavier too, plus it sounds a bit boomier out of the box. But for less than $250, it remains a great value. We gave
the XM4 a review score of 94 back in 2020.
</item 36>

<item 37>
Engadget’s October 10, 2023 Prime Day headphones guide links readers to its broader deal coverage and shopping recommendations from Yahoo Life, In The Know,
Autoblog, and AOL. The excerpt provides no specific headphone deals or prices.
</item 37>

<item 38>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
However, there’s no wireless charging, the battery life (five or so hours per charge) is mediocre and the IPX2 sweat-resistance rating is too weak for the gym.
Amazon’s companion app is rather bloated too. But those shouldn’t be deal-breakers for $35. We gave the Echo Buds a review score of 77 in July.

Anker Soundcore Space A40

The Anker Soundcore Space A40 is one of the best values in wireless earphones at its normal price of $79, but now it’s down to $54 for Black Friday. That ties
the lowest price we’ve tracked. The Space A40 tops our guide to the best budget wireless earbuds because it delivers most of the features we expect from
headphones that cost twice as much. It’s comfortable, its ANC is genuinely capable, its battery lasts up to 10 hours per charge, its tiny case supports wireless
charging and it can pair with two devices at once.
</item 38>

<item 39>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Sennheiser HD 560S

The Sennheiser HD 560S is another open-back pair of wired headphones we highlight in our gaming headset guide. It’s down to $150 at Amazon, B&H, Sennheiser’s
online store and other retailers — that’s not an incredible deal, as the pair often sold for the same rate earlier in the year, but it’s about $30 less than the
street price we’ve seen since the summer. Regardless, the HD 560S offers a pleasingly balanced, spacious and detailed sound profile and a frame that’s
comfortable to wear for extended periods. It can sometimes sound a little piercing in the treble, it’s not as sturdily built as the DT 900 Pro X and, again,
it’ll leak and let in lots of noise. But if you want audio-centric headphones for less than $200, this is one of the better options in the price range.
</item 39>

<item 40>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The XM5 is the top recommendation in our guide to the best wireless headphones, as it offers a comfortable design, powerful ANC, crisp call quality and 30 or so
hours of battery life. It also comes with a number of useful bonus features such as "Speak to Chat," which automatically pauses your music when you start
talking to somebody else. By default, its bass-heavy sound plays well with hip-hop and EDM, though you can easily customize the EQ curve through Sony's app. We
gave the XM5 a score of 95 in our review last year.

Sony WF-1000XM5

Sony's WF-1000XM5, meanwhile, is the top choice in our guide to the best wireless earbuds, and it's now down to a new low of $248 at Amazon, B&H and other
retailers. Several other retailers have it for $2 more. Normally, these noise-canceling earphones go for $300.
</item 40>

<item 41>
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
</item 41>

<item 42>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Its battery life clocks in at 30 to 35 hours per charge, which is decent but not great.

Shokz OpenRun Pro

Photo by Jon Turi / Engadget Shokz OpenRun Pro $125 $180 Save $55 If you want a pair of headphones that don't totally shut you out from the outside world, the
bone-conducting Shokz OpenRun Pro are worth a look. $125 at Amazon

The Shokz OpenRun Pro is back down to $125 for Black Friday, which is $25 more than its all-time low but $55 less than its usual street price. These are bone
conduction headphones, which means they go around the side of your head and deliver sound via vibrations to your skull. If you want to listen to music and
podcasts without totally blocking the outside world, they might make sense. The flipsides are that they’re harder to use in noisier areas and, generally
speaking, not as full-sounding as traditional in-ear headphones.
</item 42>

<item 43>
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
</item 43>

<item 44>
Black Friday deals feature two wired, open-back gaming/listening headphones. Beyerdynamic DT 900 Pro X costs $249 at Amazon and Target via a trusted third-party
seller—just $20 off its usual price, but a relatively rare discount. It offers spacious, detailed sound, impactful bass and comfortable velour pads; it doesn’t
fold or block outside noise. Sennheiser HD 560S is $150 at Amazon, B&H, Sennheiser and others, about
</item 44>

<item 45>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Battery life should sit around seven to eight hours with average use.

Sony WH-1000XM4

If you don’t want to pay up for Sony’s highest-end noise-canceling headphones, Amazon, Adorama and B&H have the older Sony WH-1000XM4 down to $248 as well.
While that isn’t an all-time low, it’s $100 off Sony’s list price and a little lower than the usual sale price we’ve seen over the course of the year. The XM4
delivers similar ANC and battery performance as its successor and has nearly the same feature set. Unlike the XM5, it can also fold up for easier storage.
However, its mics aren’t as clear for calls, it’s a little bulkier (though it’s still comfy) and it sounds a bit boomier out of the box. But at this price, it’s
still a strong value. We gave it a 94 in our review back in 2020.
</item 45>

<item 46>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
It’s a relatively basic set, though, as it lacks ANC, multi-device pairing, wireless charging and wear detection. But those omissions are easier to accept for
$40. We gave the Elite 3 a score of 88 in our review from September 2021.

JLab Go Air Pop

The JLab Go Air Pop is available for $17 at Amazon, which isn't an all-time low — the pair was briefly down to just $10 at Walmart earlier this week — but still
takes about $6 off their usual going rate. We highlight the Go Air Pop as an honorable mention in our budget wireless earbuds guide. Its IPX4-rated design is
light and generally comfortable, its battery lasts around eight or nine hours per charge and, unlike many cheap earphones, its touch controls actually work. Its
boomy sound profile won’t win any awards, predictably, but it’s well beyond serviceable for less than $20. JLab even bakes three different EQ presets directly
into the earphones.
</item 46>

<item 47>
WIRED’s 2023 Walmart Cyber Monday guide highlights handpicked, year-round-tested products, with discounts judged against recent retailer prices. Picks include a
Nintendo Switch OLED bundle with *Super Smash Bros. Ultimate* and three months of online membership; capable everyday laptops; Sony’s immersive-feedback
DualSense controller; LG’s portrait-oriented DualUp monitor; and a 4.5-quart stand mixer suited to baking. The guide also covers home and kitchen, TVs, fitness
trackers, headphones, smart-home
</item 47>

<item 48>
Engadget’s Nov. 24, 2023 Black Friday roundup highlights three headphone deals: Apple AirPods (2nd Gen) for $80 at Amazon and Target—about $20 below their
recent typical price, though their fit and sound lag newer options; AirPods Max for $450 at Amazon and Best Buy, $30 below usual but still premium-priced,
heavy, and supplied with a flimsy case; and Bose QuietComfort Ultra Headphones for $379 at multiple retailers
</item 48>

<item 49>
Black Friday brought Sony’s WH-1000XM5 wireless headphones to $328 at Amazon, B&H and other retailers—$72 off and matching their lowest-ever price. Engadget’s
top wireless-headphone pick scored 95, with strong active noise cancellation, comfortable design and about 30 hours of battery life. Its bass-forward sound can
be adjusted using Sony’s app.
</item 49>

<item 50>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
JLab even bakes three different EQ presets directly into the earphones. If you’re looking for a cheap backup to your main wireless earphones, this is a great
value.

Google Pixel Buds Pro

The Google Pixel Buds Pro are available for a new low of $115 at Wellbots, which is about $50 off their average street price. Other retailers like Amazon and
Best Buy have them for $5 more. We call the Pixel Buds Pro the best option for Android users in our wireless earbuds buying guide due to their tight integration
with the OS (and Google’s Pixel phones in particular). Their ANC and V-shaped sound are solid (if not superlative) as well, and they can last between up to 11
hours depending on how often you use the former. The fit may be tricky for those with smaller ear canals, though. We gave this pair a score of 87 in our review
last year.
</item 50>
=== END ITEM id=f2795d2e710fc0d7 ===
