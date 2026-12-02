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

=== ITEM id=5bec4f77f8a2c60d ===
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
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

MacBook Black Friday Day deals

MacBook Pro (14-inch, 2023, M3)

The base model, 14-inch MacBook Pro with the new M3 chip just came out in October but is already$150 off for Black Friday. After testing the new chip, we think
the base model with 8GB of RAM may quickly get bogged down.
</item 1>

<item 2>
Engadget’s 2023 Prime Day and Black Friday roundups featured discounted headphones, earbuds, speakers and gaming headsets. Highlights included Sony WF-1000XM5
earbuds ($278), AirPods Pro USB-C ($189), Bose QuietComfort Earbuds II ($199), Anker Space A40 ($54), and HyperX Cloud Stinger 2 ($35–$36). Reviews praised
noise cancellation, comfort, sound and value, while noting drawbacks such as weak
</item 2>

<item 3>
Engadget’s 2023 Black Friday and Cyber Monday roundups highlighted Apple audio deals: AirPods Pro (2nd gen, Lightning) for $169 at Walmart (also $185 at
Verizon); AirPods Max for $450 at Amazon or Best Buy—a record low—or $519 at B&H; and 3rd-gen AirPods with Lightning case for $140 at Amazon, Target and Best
Buy. Reviewers praised the Max’s comfort, noise cancellation, Spatial Audio,
</item 3>

<item 4>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
If you don’t mind using a Lightning charging case, Walmart has the previous version on sale for a new low of $169. Either way, we gave the AirPods Pro a review
score of 88 last year.

Apple AirPods (3rd-gen)

The third-gen AirPods are available for $140 at Amazon, Target, Best Buy and others. Typically, these wireless earbuds have retailed between $10 and $20 higher
in recent months, but steeper discounts have been uncommon. We gave this pair a review score of 88 back in 2021: There are certainly better-sounding options for
the money, but the third-gen AirPods sound noticeably richer than their predecessor, and their haptic touch controls are altogether more convenient. This is
another open design, though, so there still isn’t much in the way of deep bass or noise cancellation. Not everyone will find the wider earpieces comfortable
either.
</item 4>

<item 5>
2023 deals included AirPods (2nd gen) for $80–$99, the cheapest Apple option with easy H1 pairing but dated fit and sound; 3rd-gen models for $140–$170; and
AirPods Pro (2nd gen) for $190 with USB-C or $169 with Lightning. Reviewers praised the Pro’s sound, ANC, transparency, iOS integration and, on USB-C models,
IP54 resistance, though battery life is average. Air
</item 5>

<item 6>
Engadget’s 2023 Black Friday roundup highlights early deals, with prices potentially dropping further but no guarantee; the list will be updated. Apple’s
9th-gen iPad (64GB) is a record-low $230 at Amazon and Target, offering a 10.2-inch screen and A13 chip but an older design and limited storage. Other deals
include the 10th-gen iPad for $399.99, Kindle Oasis for $199.99, and third-gen Echo Show 5
</item 6>

<item 7>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
The end result of these tactics, the FTC argues, is elevated prices across the web. The company steadily hikes the fees it charges sellers and prevents them
from discounting on other sites, so sellers often inflate their prices off of Amazon, creating an “artificial price floor everywhere,” according to the
complaint. The FTC is seeking to hold Amazon liable for allegedly violating anti-monopoly law, though it has not yet outlined the specific remedies it believes
would best resolve its concerns. In antitrust cases, remedies are often determined only after a court finds the defendant liable. In a blog post, Amazon general
counsel David Zapolsky said third-party sellers set their own prices on the marketplace. The company also invests in tools to help sellers offer “competitive
prices,” he said. “Even with those tools, some of the businesses selling on Amazon might still choose to set prices that aren’t competitive,” Zapolsky said.
</item 7>

<item 8>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
Now it’s back down to that low at Amazon, Target and Best Buy. The smaller iPad got a refresh last year, adding a new Liquid Retina screen, a Touch-ID top
button instead of a Home button, and a USB-C charging. The performance is snappy and the integration with the second-generation Apple Pencil makes it excel as a
digital notebook. As we said in our review, with the mini, Apple “quashes notion that ‘smaller’ means ‘lesser.’”

Apple accessories Black Friday deals

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 8>

<item 9>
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
</item 9>

<item 10>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Effective active noise cancellation (ANC), a superb transparency mode and a pleasingly warm sound profile help as well, as does a new "adaptive audio" mode that
can adjust the earphones' noise control settings based on your surroundings. That said, their battery life is just average at six-ish hours per charge, and you
really have to use an iPhone to get anything out of them.

We gave the Lightning-based version of the second-generation AirPods Pro a review score of 88 last year; this new iteration is almost identical, only it comes
with a USB-C charging case and has a higher IP54 dust-resistance rating. If you don't care about the updated charging port, note that the older Lightning
version will be on sale for $169 at Walmart on November 22.

Apple AirPods (3rd Gen)

The third-gen Apple AirPods are back down to $140 at Amazon and Best Buy, matching the lowest price we've seen.
</item 10>

<item 11>
Black Friday deals include non-Pro AirPods (2021), $10 below their usual roughly $150 price. Reviewed at 88, they pair quickly with iPhones, offer Adaptive EQ,
a comfortable fit and water resistance, but lack ANC (available on AirPods Pro). The newly released 14-inch MacBook Pro with M3 is $150 off; reviewers warn its
base 8GB RAM may become limiting.
</item 11>

<item 12>
Engadget’s October 2023 Prime Day headphone roundup highlights Apple AirPods Pro (USB-C) at Amazon for $189, $50 off and a new low; the Lightning version costs
the same. Both offer strong ANC, excellent transparency, warm sound, and Apple features like hands-free Siri, Find My, and fast pairing. Sony LinkBuds S earn an
honorable mention for compact design, decent ANC, useful features, warm sound, and lower price than the WF-1000XM
</item 12>

<item 13>
Mashable highlights Walmart’s 200+ Black Friday doorbusters, including Apple AirPods Pro (2nd gen), praised for excellent sound and noise cancellation (up to
six hours per charge); an onn. tablet for under $30 for basic reading and video; and Apple’s entry-level smartwatch at a record-low price, 28% off. Gaming deals
include Meta Quest 2 (128GB) for $249, plus $50 store credit. The JBL Charge portable speaker
</item 13>

<item 14>
Engadget’s October 10, 2023 roundup highlights headphone, earbud, and gaming-headset discounts during day two of Amazon’s Prime Big Deal Days. Deals include new
lows for AirPods Pro, Sony WF-1000XM5, Beats Studio Pro, and Amazon Echo Buds; some offers require Prime membership. Engadget notes it may earn commissions from
affiliate links.
</item 14>

<item 15>
Engadget’s 2023 Apple Cyber Monday roundup highlights AirPods (2021): $10 below their usual price, with quick iPhone pairing, Adaptive EQ, comfortable fit and
water resistance, but no noise cancellation. Apple Watch Ultra 2 costs $739, with rugged adventure features and Double Tap; SE is $179, offering core fitness
tracking but no always-on display or some health sensors. Series 9 is $330, a $70 record-low discount, with Double Tap, faster on
</item 15>

<item 16>
WIRED’s 2023 Apple Black Friday roundup covers iPads, MacBooks, Apple Watches, Beats/AirPods, chargers, and accessories. The article says the current iPad
remains a solid choice despite rumors of a faster next-generation model next year. A compact USB-C hub adds passthrough charging, USB-A, HDMI, and headphone
ports. The first-generation Apple Pencil offers pressure and tilt sensitivity plus handwriting support. A newly released M3 MacBook Pro is already discounted,
with a
</item 16>

<item 17>
2023 WIRED, Engadget, Polygon and Verge guides tracked Prime Day, Black Friday and Cyber Monday deals across tech, gaming, home and gifts, with price checks,
shipping deadlines and price matching. Sony headphones stood out: XM5 at record-low $328, XM4 at $248; AirPods Pro cost $169–189. Other picks included OLED TVs,
Sonos, Switch OLED, Quest 2, Apple and Samsung devices, and gaming controllers. Walmart promoted 180
</item 17>

<item 18>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Plus, when paired with Apple’s Vision Pro headset, they support lossless audio.

During Black Friday, we saw steep discounts on both versions of the latest AirPods Pro, with retailers taking up to $60 off. However, these deals have since
disappeared, and you can only buy the AirPods Pro without USB-C for $189.99 in-store from the Micro Center. The second best discount is available at B&H Photo,
where anybody can order the 2022 buds without USB-C for $229 ($20 off). The buds with USB-C support, meanwhile, are only $3 off at $237 from Amazon, Walmart,
and B&H Photo— though Best Buy’s Plus and Total members can save $12.50.

AirPods (second-gen) deals

Alternatively, you can buy a pair of the second-gen AirPods with a wired charging case.
</item 18>

<item 19>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
We highlight the LinkBuds S as an honorable mention in our wireless earbuds guide, as we like its compact design, decent noise cancellation, handy bonus
features and warm sound. It can’t match the ANC strength or battery life of the WF-1000XM5, but it also costs a fair bit less, which helps.

Apple Prime Day headphone deals

AirPods Pro

Apple AirPods Pro (USB-C) $189 $239 Save $50 See at Amazon

The USB-C version of Apple’s AirPods Pro is down to $189, which is $60 off Apple’s list price and a new low. The Lightning version is available for the same
price. This is the “best for iOS” pick in our buying guide. Both models still deliver strong ANC, a superb transparency mode and a pleasingly warm sound. They
also come with a variety of Apple-specific features, including hands-free Siri access, Find My tracking and fast pairing with other Apple devices.
</item 19>

<item 20>
Apple’s older entry-level AirPods have weaker sound than newer models but remain the cheapest option and pair easily with Apple devices via the H1 chip. They’re
$99 at Amazon and Walmart, down from $129. Second-gen AirPods with a MagSafe case are difficult to find new, but Adorama has them for $119.99 ($30 off). The
article also introduces third-gen AirPods deals.
</item 20>

<item 21>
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
</item 21>

<item 22>
Engadget’s 2023 Cyber Monday roundup highlighted discounts on Apple devices, including newer M3 MacBook Pro and Apple Watch Series 9 models, plus AirPods and
iPads. A budget MacBook pick was available for $750 at Amazon and Best Buy, matching its October Prime Day low. Shoppers buying an Apple gift card worth at
least $100 could receive $15 in Amazon credit with code APPLET5USA. Most deals were still live but expected to expire soon.
</item 22>

<item 23>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
It dropped to an all-time low of $750 for October’s Prime Day at Amazon and now Amazon and Best Buy are selling it for the same price. It’s the budget pick in
our guide to MacBooks and the top pick in our guide to budget laptops. Check out our review from when it first came out in which we praised its quick speeds,
excellent screen and good battery life.

Cyber Monday deals on Apple accessories

$100 Apple Gift Card + $15 Amazon credit

If you purchase an Apple gift card totaling $100 or more from the retailer, you can get $15 in Amazon store credit for no extra cost. Just use the code
APPLET5USA at checkout to see the offer.
</item 23>

<item 24>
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
</item 24>

<item 25>
Engadget’s Nov. 24, 2023 Black Friday roundup highlights three headphone deals: Apple AirPods (2nd Gen) for $80 at Amazon and Target—about $20 below their
recent typical price, though their fit and sound lag newer options; AirPods Max for $450 at Amazon and Best Buy, $30 below usual but still premium-priced,
heavy, and supplied with a flimsy case; and Bose QuietComfort Ultra Headphones for $379 at multiple retailers
</item 25>

<item 26>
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
</item 26>

<item 27>
WIRED’s 2023 guide highlights tested Black Friday/Cyber Monday discounts on Apple devices and accessories, including iPads, MacBooks, Apple Watches, AirPods,
chargers and cases. Deals were checked against recent street prices and updated through November 27, including a new 14-inch M3 Pro MacBook Pro offer. Apple’s
own promotion offered up to $200 in store credit with select purchases; Amazon also bundled some Apple gift cards with promotional credit. Links may earn WIRED
</item 27>

<item 28>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
They carry a list price of $169 but often sell for closer to $150, so this is $10 off the usual. These non-Pro AirPods came out in 2021 and got a review score
of 88 from us. They pair quickly with iPhones and are a good complement to Siri’s helpfulness. They don’t have ANC however — you’ll need to go for the AirPods
Pro for that feature — but they do have Adaptive EQ which monitors and adapts sound in real time. The fit is comfortable and they’re water-resistant so they can
handle workouts or the weather.

Apple Watch Cyber Monday deals

Apple Watch Ultra 2

The Apple Watch Ultra 2 is now $739, which is $60 off. It sold for $9 less during Black Friday and is one of the few Apple products to not maintain its pricing
for Cyber Monday. Both Amazon and Best Buy are selling it for $739.
</item 28>

<item 29>
Engadget’s Black Friday roundup highlights AirPods that have recently retailed for $10–$20 more. Reviewed at 88/100 in 2021, they offer balanced sound,
hands-free Siri, Find My tracking and quick Apple-device pairing, but lack deep bass and noise cancellation; their open fit may suit iPhone users who dislike
traditional in-ear headphones. The M1 iPad Air is also down to a record-low $500, with every color discounted.
</item 29>

<item 30>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
A recent update added an “Adaptive Audio” mode that dynamically blends its ANC and transparency modes based on your surroundings, while the new USB-C model
comes with improved dust resistance alongside the new charging port. That said, you really need to be committed to the Apple ecosystem to get the most out of
this, and the six-hour battery life is just OK. We gave the AirPods Pro a score of 88 last year.

Apple AirPods (2nd Gen)

Apple AirPods (2nd Gen) $89 $129 Save $40 See at Amazon

Apple’s second-gen AirPods, meanwhile, are back down to $89. That’s $10 off their usual street price. We can’t broadly recommend the base AirPods to most people
these days, as their one-size-fits-all design won’t work for everyone and there are better-sounding options for the money.
</item 30>

<item 31>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
We gave it a 94 in our review back in 2020.

Apple AirPods Pro

Apple’s AirPods Pro are on sale for $190 at Amazon, Walmart, Target and Best Buy. That's $60 less than buying from Apple directly and ties an all-time low. This
is the “best for iOS” pick in our wireless earbuds guide thanks to its suite of helpful Apple-specific features, including hands-free access to Siri, quick
pairing with iPhones and device tracking through Apple’s Find My network. Effective (if not class-leading) ANC, a superb transparency mode and a pleasantly warm
sound also stand out. That said, the Pro’s six-hour battery life is just average and, as with any set of AirPods, you pretty much have to be a dedicated Apple
fan to get the most out of it.

This deal applies to the latest iteration of the earphones, which come with a USB-C charging case.
</item 31>

<item 32>
Engadget’s 2023 holiday guides highlighted Apple discounts: a single AirTag was $24 at Walmart and Target. Apple Pencil deals varied by date: on Black Friday,
the first-generation model was $73, second-generation $89, and USB-C $71 at Amazon; by Cyber Monday, the second-generation was $80 and USB-C $71. The Apple TV
4K was $125 at B&H Photo. Engadget praised its 4K/HDR/Dolby
</item 32>

<item 33>
Engadget’s October 10, 2023 roundup highlighted October Prime Day tech deals, encouraging shoppers to start holiday gift-buying before Black Friday and Cyber
Monday. Some offers required Prime membership, while many were open to all. Featured deals included second-generation Apple AirPods Pro for $189, with improved
sound, noise cancellation and Transparency Mode, and Apple Watch SE for $199.
</item 33>

<item 34>
The Verge’s Dec. 7, 2023 roundup highlights Nothing Ear Stick earbuds for $59 (40% off), with balanced sound and an open design. Amazon’s second-gen Echo Buds
are $64.99 with wired charging or $85.99 with wireless charging—both about $55 off—with ANC, passthrough, and hands-free Alexa. Third-gen Echo Buds are $34.99,
an all-time low; they lack ANC but offer an open-
</item 34>

<item 35>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
AirPod Black Friday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon, Target, Best Buy. They’ve gone or as low as $189 recently, so this is within a dollar of that price.
Other than the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to
pairing well with Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the
previous generation Pros. The Lightning version is on sale for $169 at Walmart and $185 at Verizon.
</item 35>

<item 36>
WIRED’s 2023 deal guides tracked and tested Black Friday/Cyber Monday and Prime Day discounts on Apple devices and accessories, updating offers through November
27. Coverage included iPads, MacBooks (including M3 models), Apple Watches, AirPods/Beats, chargers, cases, keyboards, monitors, hubs, stands and mounts.
Featured picks ranged from the affordable iPad and 5K Studio Display to AirTags, Zagg privacy protectors, Nomad cables and Ot
</item 36>

<item 37>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
“Below is a list of product(s) in your catalog that are not currently eligible to be the Featured Offer because they are not priced competitively compared to
prices for those products from retailers outside Amazon,” according to the email, which was viewed by CNBC. Unbeknownst to him, Chewy was running a discount
promotion, and dropped the price of his product by a few dollars to $39.99 – less than the $43 offer on Amazon. The algorithm had flagged it as a lower offer,
even though the item on Chewy cost $48.54 after shipping and taxes. Ruckel had to make a choice: Lower the price on Amazon or ask Chewy to raise the price of
his product. He opted for the latter.

Fred Ruckel's company Snuggly Cat makes Ripple Rug, an interactive play mat for cats.
</item 37>

<item 38>
Engadget’s 2023 Prime Day and holiday roundups featured Apple and Samsung discounts: Galaxy Watch 6 at $270, iPad mini at $400, M1 iPad Air at $500, AirPods and
Apple Watches from $179, and MacBooks, AirTags and accessories at reduced prices. Highlights included AirPods’ easy Apple pairing but no ANC, and watch features
like Double Tap. Separately, the ITC ruled Apple Watch Series 9 and Ultra 2 infringe
</item 38>

<item 39>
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
</item 39>

<item 40>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
In general, you wouldn’t buy the Air for things like high-res media editing, though its M2 chip is still plenty powerful for everyday tasks.

If you do need more storage space, the 512GB model with 8GB of RAM is on sale for a low of $1,249. Variants with double the RAM are up to $250 off as well.
Meanwhile, the 13.6-inch MacBook Air isn’t discounted on Amazon, but it’s down to $899 at Best Buy. That’s $200 off the notebook’s list price.

Sony WF-1000XM5

Sony's WF-1000XM5 wireless earbuds went down to $278 for Prime Day and are still going for that price today. That's a $22 discount and their best price yet. We
think these are the best wireless earbuds on the market right now. Sony improved upon it's already remarkable buds with a more comfortable fit, better sound
quality and features likes adaptive sound and Speak-to-Chat.
</item 40>

<item 41>
In 2023’s Black Friday and Cyber Monday sales, AirPods Pro (2nd gen, USB-C) fell to about $190 at Amazon, Target and Best Buy—near their $189 low. They retain
the previous model’s hardware, with strong transparency mode, noise cancellation and fuller sound; a Lightning version was $169 at Walmart. By Dec. 7, discounts
had largely faded: USB-C models were $237 (about $3 off), while Lightning models ranged from $
</item 41>

<item 42>
Black Friday deals: USB-C AirPods Pro are $190 at Amazon, Walmart, Target and Best Buy—$60 below Apple’s price and an all-time low. Praised for iOS integration,
effective ANC, transparency and warm sound, they have average six-hour battery life and work best for Apple users; reviewed at 88. The Lightning-case previous
version is $169 at Walmart, a new low. Third-gen AirPods are $140 at major retailers. Reviewed at 88,
</item 42>

<item 43>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Their sound quality isn’t quite up to par with newer models, however, they remain the cheapest Apple earbuds on the market and continue to pair seamlessly with
a range of Apple products thanks to their built-in H1 chip. The entry-level AirPods normally retail for $129, but you can currently get them for $99 at Amazon
and Walmart.

The second-gen AirPods are a lot harder to get ahold of with a MagSafe charging case, however, unless you’re shopping for a used or refurbished pair of earbuds.
Luckily, though, you can still buy them in new condition at Adorama for $119.99 ($30 off).

AirPods (third-gen) deals

Last on Apple’s wireless earbuds block are the third-gen AirPods, which represent the latest iteration of the base model.
</item 43>

<item 44>
WIRED’s October Prime Day roundup highlights earbuds and headphones: one pair offers customizable ambient sound, IP57 sweat resistance, and 8-hour battery life
(30 with its case). Apple’s newer USB-C AirPods deliver excellent noise cancellation and microphones. Anker Space A40 buds offer noise cancellation, wireless
charging, comfort, and 10-hour battery life; Liberty 4 NC buds are $80, $20 off. Beats Studio Pro are discounted and have strong noise cancellation,
</item 44>

<item 45>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
These are the best Cyber Monday Apple deals for 2023.

AirPod Cyber Monday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon and Target. They’ve gone or as low as $189 recently, so this is within a dollar of that price. Other than
the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to pairing well with
Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the previous generation
Pros. The Lightning version is on sale for $169 at Walmart.
</item 45>

<item 46>
Engadget’s deal roundups highlight AirPods discounts: third-gen AirPods are $140 at Amazon and Best Buy, matching their lowest price; second-gen models are $89
at Amazon. The USB-C AirPods Pro offer strong ANC, transparency, adaptive audio and IP54 dust resistance, but only average six-hour battery life and work best
with iPhones. The older Lightning Pro version will be $169 at Walmart on Nov. 22.
</item 46>

<item 47>
October Prime Day and Black Friday deals featured Bose ANC earbuds at a record low; Beats Studio Pro around $170–$180, with good sound, ANC and USB-C audio but
limited device pairing and no wear detection; and Beats Fit Pro around $159–$160, praised for workout fit, sound and Apple/Android support. Other highlights
included AirPods Pro, Anker earbuds and Powerbeats Pro. Ray-Ban Meta glasses ($299) impressed with stylish design
</item 47>

<item 48>
Engadget’s October 2023 Prime Day coverage highlighted Sony WF-1000XM5 earbuds at $278—their then-lowest price, $22 off—with improved comfort, sound, adaptive
sound and Speak-to-Chat. Anker Soundcore Space A40 earbuds were $54, matching their low; features include adaptive ANC, multipoint pairing, wireless charging
and up to 10 hours’ battery. A 512GB MacBook Air with 8GB RAM was $1
</item 48>

<item 49>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Typically, the wireless earbuds have retailed between $10 and $20 higher over the past few months. We gave these AirPods a review score of 88 back in 2021: You
can get better-sounding and more featured earbuds for much less, but if you're an iPhone owner who hates the feeling of traditional in-ear headphones, it might
suit you well. It has a mostly balanced sound despite its unsealed design, and it gets the usual AirPods conveniences like hands-free Siri, Find My device
tracking and quick pairing with other Apple gadgets. Just don't expect much in the way of deep bass or noise cancellation, as is the case with all earbuds with
an "open" design.

Apple iPad Air

The iPad Air M1 is back down to a record low of $500 right now ahead of Black Friday. All color options are discounted.
</item 49>

<item 50>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They lack noise cancellation but feature a lightweight, open-ear design that should feel more comfortable.

The second-gen Amazon Echo Buds are on sale at Amazon and Best Buy with the wired charging case for $64.99 ($54 off). The same Echo Buds with a wireless
charging case is $85.99 (also $55 off) at Amazon. Meanwhile, you can purchase the third-generation Echo Buds for $34.99 ($15 off) from Amazon, which matches
their all-time low price.

Amazon Echo Buds (third-generation, 2023) $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off Amazon’s newest Echo Buds lack ANC but feature a semi-open design that
should make it easier to remain aware of your surroundings. They also integrate with Alexa and support multipoint pairing. $35 at Amazon
</item 50>
=== END ITEM id=5bec4f77f8a2c60d ===
